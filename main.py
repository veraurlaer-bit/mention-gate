"""Per-case program for the Memory Systems Challenge.

Reads one JSON case file, selects ranked evidence ids using mention-based
exact-set retrieval over BM25, and writes the ids as a JSON array.
"""

import json
import math
import os
import re
import sys


STOPWORDS = frozenset(
    "a an the is are was were be been to of for from in on at and or as by with my me i we "
    "our you your it this that these those how what why when where should would can could do "
    "does did about any all so use using us its into has have had tell give please".split()
)

TOKEN_RE = re.compile(r"[a-z0-9]+|[\u3400-\u9fff]")

K1 = 1.5
B = 0.75


def _tokenize(text):
    if not text:
        return []
    t = str(text).replace("\u0130", "i\u0307").lower()
    return [w for w in TOKEN_RE.findall(t) if w not in STOPWORDS]


def _tokenize_keep(text):
    if not text:
        return []
    t = str(text).replace("\u0130", "i\u0307").lower()
    return TOKEN_RE.findall(t)


def _name_tokens(text):
    if not text:
        return []
    return _tokenize_keep(str(text).replace("_", " "))


def _is_subseq(needle, haystack):
    n = len(needle)
    if n == 0:
        return False
    h = len(haystack)
    if n > h:
        return False
    first = needle[0]
    for start in range(h - n + 1):
        if haystack[start] != first:
            continue
        ok = True
        for k in range(1, n):
            if haystack[start + k] != needle[k]:
                ok = False
                break
        if ok:
            return True
    return False


def _one_edit(a, b):
    if a == b:
        return False
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        first = -1
        for i in range(la):
            if a[i] != b[i]:
                first = i
                break
        if first < 0:
            return False
        if first + 1 >= la:
            return False
        if a[first] == b[first + 1] and a[first + 1] == b[first]:
            for k in range(first + 2, la):
                if a[k] != b[k]:
                    return False
            return True
        return False
    if la < lb:
        s, l = a, b
    else:
        s, l = b, a
    i = j = 0
    skipped = False
    while i < len(s) and j < len(l):
        if s[i] == l[j]:
            i += 1
            j += 1
        else:
            if skipped:
                return False
            skipped = True
            j += 1
    return True


def _truthy(v):
    if v is None or v is False:
        return False
    if isinstance(v, (str, list, dict, tuple, set)) and len(v) == 0:
        return False
    if isinstance(v, (int, float)) and not isinstance(v, bool) and v == 0:
        return False
    return True


def _attr(event, key):
    attrs = event.get("attributes")
    if isinstance(attrs, dict) and key in attrs:
        return attrs[key]
    return event.get(key)


def _as_str(value):
    return value if isinstance(value, str) else ""


def _as_str_list(value):
    if isinstance(value, tuple):
        value = list(value)
    if not isinstance(value, list):
        return []
    return [v for v in value if isinstance(v, str)]


def _text(event):
    c = event.get("content")
    return "" if c is None else str(c)


def _doc_text(event):
    parts = [_text(event)]
    canon = _as_str(_attr(event, "canonical_name"))
    parts.append(canon.replace("_", " "))
    aliases = _as_str_list(_attr(event, "aliases"))
    for a in aliases:
        parts.append(str(a))
    return " ".join(parts)


def _is_dead(event):
    status = _as_str(_attr(event, "epistemic_status"))
    if status in ("superseded", "archived"):
        return True
    if _truthy(_attr(event, "resolved_at")):
        return True
    if _truthy(_attr(event, "superseded_by")):
        return True
    return False


def _as_int(value, default):
    try:
        if value is None:
            return default
        return int(value)
    except Exception:
        return default


def select_relevant(candidates, query, top_k):
    if not candidates:
        return []
    qtokens = _tokenize_keep(query)
    qset = set(qtokens)
    qterms = set(_tokenize(query))
    n_docs = len(candidates)
    doc_tokens = [_tokenize(_doc_text(d)) for d in candidates]
    doc_sets = [set(toks) for toks in doc_tokens]
    lengths = [len(toks) for toks in doc_tokens]
    avg = (sum(lengths) / float(n_docs)) if n_docs else 0.0
    if avg == 0:
        avg = 1.0

    df = {}
    for i in range(n_docs):
        for t in qterms & doc_sets[i]:
            df[t] = df.get(t, 0) + 1

    idf = {}
    for t in qterms:
        d = df.get(t, 0)
        idf[t] = math.log(1.0 + (n_docs - d + 0.5) / (d + 0.5))

    bm25 = []
    for i, toks in enumerate(doc_tokens):
        tf = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
        dl = lengths[i]
        score = 0.0
        for t in sorted(qterms):
            c = tf.get(t)
            if not c:
                continue
            score += idf[t] * (c * 2.5) / (c + K1 * (0.25 + B * dl / avg))
        bm25.append(score)

    canon_tokens = []
    alias_tokens = []
    name_sets = []
    for event in candidates:
        canon = _name_tokens(_as_str(_attr(event, "canonical_name")))
        aliases = _as_str_list(_attr(event, "aliases"))
        ats = [_name_tokens(a) for a in aliases]
        ns = set(canon)
        for at in ats:
            ns.update(at)
        canon_tokens.append(canon)
        alias_tokens.append(ats)
        name_sets.append(ns)

    global_name_tokens = set()
    for ns in name_sets:
        global_name_tokens.update(ns)

    fuzzy_pairs = set()
    canonical_fuzzy_credits = set()
    for w in sorted(qset):
        if w in global_name_tokens:
            continue
        pairs = set()
        for i, ns in enumerate(name_sets):
            for t in ns:
                if len(t) >= 5 and w != t and _one_edit(w, t):
                    pairs.add((i, t))
        if pairs:
            cand_ids = set(i for i, _ in pairs)
            if len(cand_ids) == 1 or len(set(t for _, t in pairs)) == 1:
                fuzzy_pairs.update(pairs)
                pair_ids = set(i for i, _ in pairs)
                for i in pair_ids:
                    for t in canon_tokens[i]:
                        if (i, t) in pairs:
                            canonical_fuzzy_credits.add((i, t))
                            break

    infos = []
    for i, event in enumerate(candidates):
        canon = canon_tokens[i]
        if canon:
            distinct = set(canon)
            matched = set()
            for t in distinct:
                if t in qset or (i, t) in canonical_fuzzy_credits:
                    matched.add(t)
            covA = len(matched) / float(len(distinct)) if distinct else 0.0
        else:
            covA = 0.0
            matched = set()
        alias_hit = False
        if canon and _is_subseq(canon, qtokens):
            alias_hit = True
        if not alias_hit:
            for at in alias_tokens[i]:
                if at and _is_subseq(at, qtokens):
                    alias_hit = True
                    break
        if not alias_hit:
            for at in alias_tokens[i]:
                if len(at) == 1 and (i, at[0]) in fuzzy_pairs:
                    alias_hit = True
                    break
        support = set(matched)
        if canon and _is_subseq(canon, qtokens):
            support.update(canon)
        for at in alias_tokens[i]:
            if not at:
                continue
            if _is_subseq(at, qtokens) or (
                len(at) == 1 and (i, at[0]) in fuzzy_pairs
            ):
                support.update(at)
        head_ok = bool(canon) and canon[0] in matched
        coverage_ok = covA >= 0.5 and (head_ok or len(matched) >= 2)
        if coverage_ok and len(matched) == 1:
            coverage_ok = any(
                t not in matched and t in doc_sets[i] for t in qterms
            )
        admitA = alias_hit or coverage_ok
        infos.append(
            {
                "i": i,
                "covA": covA,
                "admitA": admitA,
                "admitB": False,
                "bm25": bm25[i],
                "alias_hit": alias_hit,
                "matched": matched,
                "support": support,
            }
        )

    pre_admit_set = set(x["i"] for x in infos if x["admitA"])
    voided = set()
    for x in infos:
        if x["i"] not in pre_admit_set:
            continue
        if x["alias_hit"]:
            continue
        matched = x["matched"]
        if not matched:
            continue
        all_contested = True
        for t in matched:
            contested = False
            for y in infos:
                if y["i"] == x["i"]:
                    continue
                if y["i"] not in pre_admit_set:
                    continue
                if t not in y["support"]:
                    continue
                if y["alias_hit"] or y["covA"] > x["covA"]:
                    contested = True
                    break
            if not contested:
                all_contested = False
                break
        if all_contested:
            voided.add(x["i"])
    for x in infos:
        if x["i"] in voided:
            x["admitA"] = False

    findable = sorted(t for t in qterms if df.get(t, 0) > 0)
    if len(qterms) >= 2:
        if findable:
            idf_sum = sum(idf[t] for t in findable)
            for info in infos:
                if info["admitA"]:
                    continue
                i = info["i"]
                ds = doc_sets[i]
                matched_terms = [t for t in findable if t in ds]
                if len(matched_terms) >= 2:
                    covB = (
                        sum(idf[t] for t in matched_terms) / idf_sum
                        if idf_sum > 0
                        else 0.0
                    )
                    if covB >= 0.5:
                        info["admitB"] = True

    a_set = set(x["i"] for x in infos if x["admitA"])
    b_set = set(x["i"] for x in infos if x["admitB"] and not x["admitA"])
    admitted = a_set | b_set
    expansion_set = set()
    id_to_idx = {}
    for i, event in enumerate(candidates):
        eid = event.get("id")
        key = eid if isinstance(eid, str) else str(eid)
        id_to_idx.setdefault(key, i)

    for x in infos:
        if not x["admitA"]:
            continue
        event = candidates[x["i"]]
        if _as_str(_attr(event, "type")) != "relation":
            continue
        participants = _attr(event, "participants")
        if not isinstance(participants, list):
            continue
        for pid in participants:
            if isinstance(pid, str):
                sid = pid
            else:
                try:
                    sid = str(pid)
                except Exception:
                    continue
            j = id_to_idx.get(sid)
            if j is None:
                continue
            if j in a_set:
                continue
            expansion_set.add(j)

    a_list = [x for x in infos if x["admitA"]]
    exp_list = [x for x in infos if x["i"] in expansion_set]
    b_list = [
        x
        for x in infos
        if x["admitB"] and not x["admitA"] and x["i"] not in expansion_set
    ]
    a_list.sort(
        key=lambda x: (
            0 if x["alias_hit"] else 1,
            -x["covA"],
            -x["bm25"],
            x["i"],
        )
    )
    exp_list.sort(key=lambda x: (-x["bm25"], x["i"]))
    b_list.sort(key=lambda x: (-x["bm25"], x["i"]))
    ranked = a_list + exp_list + b_list
    if top_k is not None and top_k >= 0:
        ranked = ranked[:top_k]

    out = []
    for x in ranked:
        score = x["bm25"] if x["bm25"] > 0 else None
        out.append((candidates[x["i"]], score))
    return out


def select_ids(events, request):
    user = request.get("user")
    query = request.get("query") or ""
    if not query.strip():
        return []
    budget = request.get("budget") or {}
    top_k = _as_int(budget.get("top_k", 10), 10)
    scopes = request.get("scope") or []

    eligible = [e for e in events if e.get("owner") == user]
    survivors = [e for e in eligible if not _is_dead(e)]

    domain_pool = []
    for e in survivors:
        es = _as_str_list(_attr(e, "scope"))
        if "user:universal" in es:
            continue
        elif any(s in es for s in scopes):
            domain_pool.append(e)
        elif _attr(e, "scope") is None:
            domain_pool.append(e)
        else:
            continue

    candidates = []
    for e in domain_pool:
        if _truthy(_attr(e, "pinned")):
            continue
        if _as_str(_attr(e, "type")) == "open_question":
            continue
        candidates.append(e)

    ranked = select_relevant(candidates, query, top_k)
    return [e.get("id") for e, _score in ranked]


def main():
    if len(sys.argv) >= 3:
        in_path = sys.argv[1]
        out_path = sys.argv[2]
    else:
        names = sorted(name for name in os.listdir("/input") if name.endswith(".in"))
        name = names[0]
        in_path = os.path.join("/input", name)
        out_path = "/output/" + (name[:-3] + ".out")
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    ids = select_ids(data.get("events") or [], data.get("request") or {})
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(ids) + "\n")


if __name__ == "__main__":
    main()
