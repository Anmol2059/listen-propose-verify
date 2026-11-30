"""Score the listening check (listen.py): how often is an 'unheard' term really not said as written?

    <python with openpyxl> experiments/exp62_reference_audit/listening/score.py
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if not n:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def main() -> None:
    key = json.loads((HERE / "key.json").read_text())
    ws = load_workbook(HERE / "listening_check_said_or_not.xlsx", data_only=True)["Check"]
    ans = {r[0]: (str(r[5]).strip().lower() if r[5] else None, r[6]) for r in ws.iter_rows(min_row=3, values_only=True)
           if r[0] in key}
    by = defaultdict(lambda: defaultdict(int))
    for i, (a, _) in ans.items():
        if a:
            by[(key[i]["corpus"], key[i]["category"])][a] += 1
    out = {}
    for g, c in sorted(by.items()):
        clear = c["yes"] + c["no"] + c["different"]
        notsaid = c["no"] + c["different"]
        lo, hi = wilson(notsaid, clear)
        out[f"{g[0]}:{g[1]}"] = {**c, "not_said_as_written": notsaid / clear if clear else None, "ci95": [lo, hi]}
        print(f"{g[0]:16s} {g[1]:14s} n={sum(c.values()):3d}  yes {c['yes']:3d}  no {c['no']:3d}  different "
              f"{c['different']:3d}  unclear {c['unclear']:3d}  -> not said as written {notsaid}/{clear}"
              f" [{lo:.2f}, {hi:.2f}]")
    print("said instead:", [(key[i]["token"], w) for i, (a, w) in ans.items() if w])
    (HERE / "listening_scores.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
