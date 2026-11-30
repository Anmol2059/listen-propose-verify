"""Score the listening app (server.py answers/<name>.json) against the audit categories (key.json).

Binary label per answer: said (yes) vs not said as written (no | different); unclear = missing.
Reports per listener and by majority vote (>= 2 of 3 agreeing on a clear label): share "not said as written" per
corpus x category with a Wilson 95% CI, and agreement (Fleiss' kappa on items all listeners answered clearly;
pairwise Cohen's kappa). The audit is supported if unheard_local items are mostly "not said" while recoverable and
kept controls are mostly "said".

    venv/bin/python experiments/exp62_reference_audit/listening/score_app.py
"""
from __future__ import annotations

import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if not n:
        return (float("nan"), float("nan"))
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def binary(label: str | None) -> int | None:
    return {"yes": 0, "no": 1, "different": 1}.get(label)


def fleiss(rows: list[list[int]]) -> float:
    """rows: per item the binary labels of all raters (same count)"""
    if not rows:
        return float("nan")
    m = len(rows[0])
    p_i = [(sum(r) * (sum(r) - 1) + (m - sum(r)) * (m - sum(r) - 1)) / (m * (m - 1)) for r in rows]
    p1 = sum(sum(r) for r in rows) / (len(rows) * m)
    pe = p1 ** 2 + (1 - p1) ** 2
    return (sum(p_i) / len(rows) - pe) / (1 - pe) if pe < 1 else float("nan")


def cohen(a: list[int], b: list[int]) -> float:
    n = len(a)
    if not n:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def table(title: str, lab: dict, key: dict) -> dict:
    by = defaultdict(Counter)
    for i, y in lab.items():
        by[(key[i]["corpus"], key[i]["category"])][y] += 1
    out = {}
    print(title)
    for g in sorted(by):
        c = by[g]
        n, k = c[0] + c[1], c[1]
        lo, hi = wilson(k, n)
        out[f"{g[0]}:{g[1]}"] = {"n": n, "not_said": k, "share": k / n if n else None, "ci95": [lo, hi]}
        print(f"   {g[0]:16s} {g[1]:14s} not said as written {k:3d}/{n:<3d} = {k / max(1, n):.2f}  [{lo:.2f}, {hi:.2f}]")
    return out


def main() -> None:
    key = json.loads((HERE / "key.json").read_text())
    raters = {f.stem: json.loads(f.read_text()) for f in sorted((HERE / "answers").glob("*.json"))}
    rep = {"raters": {}, "n_raters": len(raters)}
    for r, a in raters.items():
        lab = {i: binary(x["label"]) for i, x in a.items() if i in key and binary(x["label"]) is not None}
        print(f"{r}: answered {len(a)}/{len(key)}, clear {len(lab)}, unclear {sum(x['label'] == 'unclear' for x in a.values())}")
        rep["raters"][r] = table(f"  listener {r}", lab, key)
    names = list(raters)
    clear = {i: [binary(raters[r].get(i, {}).get("label")) for r in names] for i in key}
    maj = {}
    for i, v in clear.items():
        v = [x for x in v if x is not None]
        c = Counter(v)
        if v and c.most_common(1)[0][1] >= min(2, len(names)):  # one joint (consensus) listener: its own label
            maj[i] = c.most_common(1)[0][0]
    rep["majority"] = table(f"final labels ({len(names)} answer file(s); majority if several), {len(maj)} items", maj, key)
    full = [v for v in clear.values() if all(x is not None for x in v)]
    rep["fleiss_kappa"] = fleiss(full) if len(names) >= 2 else None
    rep["n_items_all_clear"] = len(full)
    rep["pairwise_cohen"] = {}
    for a, b in itertools.combinations(names, 2):
        both = [(clear[i][names.index(a)], clear[i][names.index(b)]) for i in key
                if clear[i][names.index(a)] is not None and clear[i][names.index(b)] is not None]
        rep["pairwise_cohen"][f"{a}~{b}"] = {"n": len(both), "kappa": cohen([x for x, _ in both], [y for _, y in both])}
    print(f"agreement: Fleiss kappa {rep['fleiss_kappa']} on {len(full)} items; pairwise {rep['pairwise_cohen']}")
    notes = [(key[i]["token"], r, x["note"]) for r, a in raters.items() for i, x in a.items() if x.get("note")]
    rep["said_instead"] = notes
    print("said instead:", notes[:40])
    (HERE / "listening_app_scores.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print("wrote", HERE / "listening_app_scores.json")


if __name__ == "__main__":
    main()
