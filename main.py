#!/usr/bin/env python3
"""Mention Gate - memory retrieval for the memeval Memory Systems Challenge.

Harness program/v1 entry point. The harness starts a fresh process per case:
the single file in the input directory holds {"events": [...], "request": {...}}
and this program writes one JSON array of ranked event ids (best first, at
most request.budget.top_k of them, no repeats) into the output directory.

Method, in one paragraph. An eligibility filter first drops everything the
scoring rule cannot reward: another user's beliefs, superseded, archived or
resolved beliefs, open questions, pinned facts, and beliefs whose scope is
only user:universal or a domain the query does not touch (a belief with no
scope attribute at all counts as present in every scope). The survivors are
admitted by a mention gate: the query must actually mention the belief, by
its canonical name (enough of the name's tokens present, the head token
among them), by a full alias phrase, or by a unique one-edit fuzzy name
token. Admitted beliefs are ranked by BM25 over their text plus the mention
strength. When nothing is admitted the answer is the empty list: the scoring
rewards a correct abstention and never punishes extra ids, so the gate is
strict about admission and generous about ranking.

Pure standard library, deterministic, no network, no state between cases.
"""

import json
import math
import os
import re
import sys
from collections import Counter

WORD = re.compile(r"[a-z0-9]+")

# Words that carry no topical signal in a query. They are ignored when a
# query token is asked to corroborate a match, and BM25 downweights them
# anyway through the document frequencies.
STOP = frozenset(
    "a an the is are was were be been being do does did done should would "
    "can could shall will may might must i me my we our you your he she it "
    "its they them this that these those of to in on for with as at by from "
    "and or but if then than so such how what when where who whom why which "
    "whose about into over under again further once here there all any both "
    "each few more most other some no nor not only own same too very just "
    "should've".split()
)


def words(text):
    """Lowercase word tokens of a text (letters and digits)."""
    if not text:
        return []
    return WORD.findall(text.lower())


def name_words(name):
    """Tokens of a canonical name: underscores become spaces first."""
    if not name:
        return []
    return words(name.replace("_", " "))


def eligible(event, user, query_scopes):
    """True when the gold rule can reward this event for this request."""
    if event.get("owner") != user:
        return False
    attrs = event.get("attributes") or {}
    if attrs.get("superseded_by"):
        return False
    status = attrs.get("epistemic_status")
    if status is not None and status != "active":
        return False
    if attrs.get("resolved_at"):
        return False
    if attrs.get("type") == "open_question":
        return False
    if attrs.get("pinned"):
        return False
    scope = attrs.get("scope")
    if scope:
        # A scope that carries user:universal marks an always-on persona
        # fact; the gold rule never rewards those as retrieved beliefs.
        if "user:universal" in scope:
            return False
        domains = {s for s in scope if isinstance(s, str) and s.startswith("domain:")}
        if domains and query_scopes and not domains.intersection(query_scopes):
            return False
    # A missing or empty scope means the belief lives in every scope.
    return True


def one_edit(a, b):
    """True when b follows from a by one insertion, deletion or adjacent
    transposition (substitution does not count)."""
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diff = [i for i in range(la) if a[i] != b[i]]
        if len(diff) != 2:
            return False
        i, j = diff
        return j == i + 1 and a[i] == b[j] and a[j] == b[i]
    if la > lb:
        a, b, la, lb = b, a, lb, la
    # now lb == la + 1: one insertion into a gives b
    i = 0
    while i < la and a[i] == b[i]:
        i += 1
    return a[i:] == b[i + 1:]


def phrase_in(phrase, tokens):
    """True when the token list `phrase` occurs contiguously in `tokens`."""
    n = len(phrase)
    if n == 0 or n > len(tokens):
        return False
    return any(tokens[i:i + n] == phrase for i in range(len(tokens) - n + 1))


class Bm25:
    """Okapi BM25 over a small fixed pool of documents."""

    def __init__(self, docs):
        self.n = len(docs)
        self.tf = []
        self.df = Counter()
        total = 0
        for doc in docs:
            counts = Counter(doc)
            self.tf.append(counts)
            total += sum(counts.values())
            for term in counts:
                self.df[term] += 1
        self.avgdl = (total / self.n) if self.n else 0.0

    def idf(self, term):
        df = self.df.get(term, 0)
        return math.log(1.0 + (self.n - df + 0.5) / (df + 0.5))

    def score(self, query_terms, idx, k1=1.5, b=0.75):
        counts = self.tf[idx]
        dl = sum(counts.values())
        out = 0.0
        for term in query_terms:
            f = counts.get(term, 0)
            if not f:
                continue
            denom = f + k1 * (1.0 - b + b * dl / self.avgdl) if self.avgdl else f + k1
            out += self.idf(term) * (f * (k1 + 1.0)) / denom
        return out


def fuzzy_mentions(pool, query_content):
    """Unique one-edit fuzzy matches between query tokens and mention tokens.

    Returns {pool index: {"name": {matched name tokens}, "alias": bool}}.
    A query token of length >= 4 that is one edit away from a name or alias
    token of exactly one candidate in the pool marks that candidate. A token
    that fuzzy-matches several candidates marks none of them: it is too
    ambiguous to admit anyone on its own. Queries in this benchmark carry
    deliberate misspellings ("eror", "Reedis", "mongod"), and a belief's
    alias list is exactly where the intended spelling variants live, so a
    unique fuzzy alias hit is treated as a mention of that belief.
    """
    marks = {}
    for qt in query_content:
        if len(qt) < 4:
            continue
        owners = {}
        for idx, cand in enumerate(pool):
            head = cand["name_tokens"][0] if cand["name_tokens"] else None
            single_alias = {al[0] for al in cand["alias_tokens"] if len(al) == 1}
            for nt in cand["name_set"]:
                if len(nt) >= 4 and nt != qt and qt != nt + "s" and nt != qt + "s" and one_edit(qt, nt):
                    slot = owners.setdefault(
                        idx, {"name": set(), "alias": False, "primary": False})
                    slot["name"].add(nt)
                    if nt == head:
                        slot["primary"] = True
            # A fuzzy alias hit counts only for a standalone (single
            # token) alias - a name variant in its own right. One token
            # of a multi-token alias phrase is not a mention of the
            # belief; the exact-phrase path covers those.
            for at in single_alias:
                if len(at) >= 4 and at != qt and qt != at + "s" and at != qt + "s" and one_edit(qt, at):
                    slot = owners.setdefault(
                        idx, {"name": set(), "alias": False, "primary": False})
                    slot["alias"] = True
                    if at in single_alias:
                        slot["primary"] = True
        chosen = None
        if len(owners) == 1:
            chosen = next(iter(owners.items()))
        elif len(owners) > 1:
            # Several candidates own a token one edit away (a dependency
            # name, a shared tail token). The mention belongs to the one
            # candidate for whom the token is a primary name - its canonical
            # head or a standalone alias - when there is exactly one such.
            primaries = [item for item in owners.items() if item[1]["primary"]]
            if len(primaries) == 1:
                chosen = primaries[0]
        if chosen is not None:
            idx, found = chosen
            slot = marks.setdefault(idx, {"name": set(), "alias": False})
            slot["name"] |= found["name"]
            slot["alias"] = slot["alias"] or found["alias"]
    return marks


def build_candidate(event):
    attrs = event.get("attributes") or {}
    name_tokens = name_words(attrs.get("canonical_name"))
    alias_tokens = [words(a) for a in (attrs.get("aliases") or [])]
    participant_ids = [
        p for p in (attrs.get("participants") or []) if isinstance(p, str)
    ]
    content_words = words(event.get("content") or "")
    doc = content_words + name_tokens + name_tokens
    for alias in alias_tokens:
        doc += alias
    return {
        "id": event.get("id"),
        "sequence": event.get("sequence") or 0,
        "name_tokens": name_tokens,
        "name_set": set(name_tokens),
        "alias_tokens": alias_tokens,
        "alias_set": {t for al in alias_tokens for t in al},
        "participant_ids": participant_ids,
        "content_set": set(content_words),
        "doc": doc,
    }


def select_ids(events, request):
    """The ranked ids to answer with ([] when nothing is mentioned)."""
    query = request.get("query") or ""
    q_list = words(query)
    if not q_list:
        return []
    q_set = set(q_list)
    q_content = [t for t in dict.fromkeys(q_list) if t not in STOP]
    user = request.get("user")
    q_scopes = {s for s in (request.get("scope") or []) if isinstance(s, str)}
    budget = request.get("budget") or {}
    top_k = budget.get("top_k") or 10

    pool = [build_candidate(e) for e in events if eligible(e, user, q_scopes)]
    if not pool:
        return []

    # A name token shared by several candidates cannot single one of them
    # out; coverage is measured on the tokens that are not contested.
    token_owners = Counter()
    for cand in pool:
        for tok in cand["name_set"]:
            token_owners[tok] += 1
    contested = {t for t, n in token_owners.items() if n > 1}
    # How many candidates carry each exact name token set: a fully
    # contested name can still be mentioned as a whole when the set
    # is unique to one candidate.
    set_owners = Counter(frozenset(cand["name_set"]) for cand in pool)

    fuzzy = fuzzy_mentions(pool, q_content)
    bm25 = Bm25([cand["doc"] for cand in pool])

    ranked = []
    for idx, cand in enumerate(pool):
        fz = fuzzy.get(idx) or {"name": set(), "alias": False}
        # Coverage is measured on the uncontested name tokens only.
        eff = cand["name_set"] - contested
        if eff:
            matched = (eff & q_set) | (eff & fz["name"])
            coverage = len(matched) / len(eff)
            # The head that must be mentioned is the first UNCONTESTED
            # name token; a contested head (shared with siblings)
            # proves nothing about this candidate.
            eff_head = next((t for t in cand["name_tokens"] if t in eff), None)
            head_in = eff_head is not None and (
                eff_head in q_set or eff_head in fz["name"]
            )
        else:
            # Every name token is shared with some sibling, so no
            # single token singles this candidate out. The name can
            # still be mentioned AS A WHOLE: the query must match all
            # of its tokens, and the token set must be unique to this
            # candidate (identical twin names stay ambiguous).
            matched = (cand["name_set"] & q_set) | (cand["name_set"] & fz["name"])
            full = matched == cand["name_set"] and bool(cand["name_set"])
            unique = set_owners[frozenset(cand["name_set"])] == 1
            coverage = 1.0 if full and unique else 0.0
            head_in = coverage == 1.0
        alias_hit = any(
            al and set(al) <= q_set and (len(al) == 1 or phrase_in(al, q_list))
            for al in cand["alias_tokens"]
        )
        fuzzy_alias = fz["alias"]
        has_fuzzy_name = bool(fz["name"])

        admitted = False
        if alias_hit or fuzzy_alias:
            admitted = True
        if coverage >= 0.5 and head_in:
            admitted = True
        if not admitted:
            continue
        # A single matched token and nothing else is too weak to act on:
        # ask the rest of the query to corroborate it in the content. An
        # alias mention, exact or fuzzy, is deliberate enough to stand
        # alone (a real dev case is admitted by a lone alias alone).
        evidence = len(matched) + (1 if has_fuzzy_name else 0)
        if evidence <= 1 and not alias_hit and not fuzzy_alias:
            rest = [t for t in q_content if t in cand["content_set"]]
            if not rest:
                continue
        score = bm25.score(q_content, idx)
        score += 4.0 * coverage
        if alias_hit:
            score += 3.0
        if fuzzy_alias:
            score += 2.0
        if has_fuzzy_name:
            score += 1.0
        ranked.append((round(score, 9), cand))

    # An admitted relation brings its participants with it: they are part
    # of what the relation says. The pool filter has already removed any
    # participant that is ineligible (an open question, another scope, a
    # superseded belief), so membership in the pool is the only test.
    by_id = {cand["id"]: cand for cand in pool}
    have = {cand["id"] for _, cand in ranked}
    extra = []
    for score, cand in ranked:
        for pid in cand["participant_ids"]:
            target = by_id.get(pid)
            if target is not None and pid not in have:
                have.add(pid)
                extra.append((round(score - 0.001, 9), target))
    ranked += extra

    ranked.sort(key=lambda item: (-item[0], item[1]["sequence"], item[1]["id"]))
    return [cand["id"] for _, cand in ranked[:top_k]]


def run_case(data):
    return select_ids(data.get("events") or [], data.get("request") or {})


def main(argv):
    if len(argv) >= 3:
        with open(argv[1], "r", encoding="utf-8") as fh:
            data = json.load(fh)
        with open(argv[2], "w", encoding="utf-8") as fh:
            json.dump(run_case(data), fh)
        return 0
    in_dir, out_dir = "/input", "/output"
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(run_case(data), fh)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
