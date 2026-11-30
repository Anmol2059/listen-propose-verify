"""exp63: choose (margin delta, spotting floor) per listener and arm on the 20 EPIC calibration speeches only.
Rule: largest reduction of exact term loss; ties -> lower WER, then the stricter setting. Never sees evaluation data.

    venv/bin/python experiments/exp63_lpv/calibrate.py --listener base
Writes results/chosen_<listener>.json and results/calgrid_<listener>.json.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lpv_core  # noqa: E402,F401
from decode import ARMS, GRID  # noqa: E402
from evaluate import score  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--listener", required=True)
a = ap.parse_args()
subprocess.run([sys.executable, str(HERE / "decode.py"), "--corpus", "epic", "--listener", a.listener,
                "--tag", "calgrid", "--grid"], check=True)
r = score("epic", "calgrid", "cal", effects=False, systems=(f"lpv{a.listener}",))
(HERE / "results").mkdir(exist_ok=True)
(HERE / f"results/calgrid_{a.listener}.json").write_text(json.dumps(r, indent=1))
chosen = {}
for name in ARMS:
    best = None
    for d, c in GRID:
        x = r["arms"][f"lpv{a.listener}:asr_{name}_d{d}c{abs(c)}"]
        key = (round(x.get("delta", 0), 6), round(x["wer"], 6), -d, -c)  # smaller is better, stricter wins ties
        if best is None or key < best[0]:
            best = (key, (d, c), x)
    chosen[name] = list(best[1])
    print(f"{a.listener} {name:7s} delta={best[1][0]} cmin={best[1][1]}  d_exact {100*best[2].get('delta',0):+.2f} "
          f"harm {100*best[2].get('harm',0):.2f} WER {100*best[2]['wer']:.2f}")
(HERE / f"results/chosen_{a.listener}.json").write_text(json.dumps({"listener": a.listener, "arms": chosen,
                                                                     "n_units_cal": r["n_units"]}, indent=1))
