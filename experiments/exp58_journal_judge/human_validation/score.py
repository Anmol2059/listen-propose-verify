"""Score the filled human validation workbook against the LLM components.

  A  term verifier: human T/G vs Qwen2.5-32B
  B  recognition judge: human vs Qwen (raw), Qwen (orthographic correction), Claude (blind)
  C  translation judge: human vs Qwen (raw), Qwen (corrected)
Cohen's kappa on the binary decision used in the paper (A: T vs G; B, C: lost = C/D/E vs kept = A/B),
5-way kappa for B/C, raw agreement, 95% bootstrap CI (2000). Needs only openpyxl + numpy.

    <python with openpyxl> experiments/exp58_journal_judge/human_validation/score.py [labels_human.json]
With a labels file (exported by label.html) the workbook is not read.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def kappa(a, b):
    a, b = list(a), list(b)
    cats = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def ci(a, b, n=2000, seed=0):
    a, b = np.array(a, dtype=object), np.array(b, dtype=object)
    r = np.random.default_rng(seed)
    ks = [kappa(a[i], b[i]) for i in (r.integers(0, len(a), len(a)) for _ in range(n))]
    return [round(float(x), 2) for x in np.percentile(ks, [2.5, 97.5])]


def labels(ws, col):
    out = {}
    for row in ws.iter_rows(min_row=4, values_only=True):
        if row[0] and row[col - 1]:
            out[row[0]] = str(row[col - 1]).strip().upper()
    return out


def main() -> int:
    js = json.loads(Path(sys.argv[1]).read_text())["labels"] if len(sys.argv) > 1 else None
    if js is None:
        from openpyxl import load_workbook
        wb = load_workbook(HERE / "human_validation_said_heard_lost.xlsx")
    key = json.loads((HERE / "key.json").read_text())
    rep = {}
    lost = lambda x: x in "CDE"  # noqa: E731
    parts = {"A": ("A Terms", 5, [("qwen", "qwen")]),
             "B": ("B Recognition", 6, [("qwen_raw", "qwen"), ("qwen_corrected", "qwen_corrected"), ("claude", "claude")]),
             "C": ("C Translation", 7, [("qwen_raw", "qwen"), ("qwen_corrected", "qwen_corrected")])}
    for p, (sheet, col, refs) in parts.items():
        h = ({i: v.strip().upper() for i, v in js.items() if i.startswith(p)} if js is not None
             else labels(wb[sheet], col))
        items = [(f"{p}{i + 1}", k) for i, k in enumerate(key[p])]
        items = [(i, k) for i, k in items if i in h]
        rep[p] = {"n_labelled": len(items), "of": len(key[p])}
        if len(items) < 5:
            continue
        for name, field in refs:
            hv = [h[i] for i, _ in items]
            rv = [k[field] for _, k in items]
            if p == "A":
                a, b = hv, rv
                rep[p][name] = {"kappa": round(kappa(a, b), 3), "ci": ci(a, b),
                                "agree": round(np.mean([x == y for x, y in zip(a, b)]), 3),
                                "human_T": a.count("T"), "llm_T": b.count("T")}
            else:
                a, b = [lost(x) for x in hv], [lost(x) for x in rv]
                rep[p][name] = {"kappa_lost": round(kappa(a, b), 3), "ci": ci(a, b),
                                "kappa_5way": round(kappa(hv, rv), 3),
                                "agree": round(np.mean([x == y for x, y in zip(a, b)]), 3),
                                "lost_human": round(np.mean(a), 3), "lost_llm": round(np.mean(b), 3)}
        if p == "C":
            for kind in ("st", "mt", "int"):
                sel = [(i, k) for i, k in items if k["kind"] == kind]
                if len(sel) >= 5:
                    a = [lost(h[i]) for i, _ in sel]
                    b = [lost(k["qwen_corrected"]) for _, k in sel]
                    rep[p][f"by_kind_{kind}"] = {"n": len(sel), "agree": round(np.mean([x == y for x, y in zip(a, b)]), 3)}
    print(json.dumps(rep, indent=1))
    (HERE / "agreement_human.json").write_text(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
