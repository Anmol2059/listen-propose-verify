"""Collect the journal numbers from exp54/56/57 result files into one summary.

    python experiments/exp54_journal_predict/summarize.py
prints the tables used in journal_csl/main.tex and writes results/summary.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
R54 = REPO / "experiments/exp54_journal_predict/results"
SIZES = ["base", "small", "medium", "large-v3-turbo", "large-v3", "w2v-xlsr-es"]


def latest(pattern: str, d: Path) -> dict | None:
    fs = sorted(d.glob(pattern))
    return json.loads(fs[-1].read_text()) if fs else None


def main() -> int:
    out = {"predict": {}, "e1": {}, "wavlm": {}}
    for m in SIZES:
        rep = None
        for f in sorted(R54.glob(f"predict_{m}_rare_*.json"), reverse=True):
            r = json.loads(f.read_text())
            # v3 runs carry the AFF sets
            if "LEX+UNC+AFF" in r["targets"].get("y_asr", {}).get("lr", {}):
                rep = r
                break
        if rep is None:
            continue
        for y, t in rep["targets"].items():
            for kind in ("lr", "gbm"):
                for k, v in t.get(kind, {}).items():
                    out["predict"][f"{m}/{y}/{kind}/{k}"] = [round(v["auc"], 3), [round(c, 3) for c in v["auc_ci"]],
                                                             round(v.get("p_le0", float("nan")), 3)]
            out["e1"][f"{m}/{y}"] = {r["feature"]: [round(r["or_per_sd"], 2), r["p_holm"]] for r in t["e1"]}
            if "wavlm_layers" in t:
                out["wavlm"][f"{m}/{y}"] = t["wavlm_layers"]
    (R54 / "summary.json").write_text(json.dumps(out, indent=1))

    sets = ["LEX", "UNC", "CORE", "PROS", "DISF", "LEX+UNC", "LEX+UNC+CORE", "LEX+UNC+CORE+DISF",
            "LEX+UNC+PROS", "LEX+UNC+AFF", "ALL+SPK", "LEX+INT", "LEX+INT+IV", "LEX+CORE+INT+IV"]
    for m in SIZES:
        if not any(k.startswith(m + "/") for k in out["predict"]):
            continue
        print(f"\n### ladder {m}")
        for s in sets:
            row = []
            for y in ("y_asr", "y_st", "y_mt", "y_int"):
                for kind in ("lr", "gbm"):
                    v = out["predict"].get(f"{m}/{y}/{kind}/{s}")
                    row.append(f"{v[0]:.3f}" if v else "  -  ")
            print(f"{s:20s} " + " ".join(row))
    for k, v in out["wavlm"].items():
        best = max(v, key=lambda L: v[L]["auc"])
        print(f"\n### wavlm {k}: best layer {best} AUC={v[best]['auc']:.3f}; "
              f"best +LEX+UNC {max(x['auc_with_lexunc'] for x in v.values()):.3f}")
    for k, v in out["e1"].items():
        print(f"\n### e1 {k}")
        for f, (o, p) in list(v.items())[:14]:
            print(f"   {f:28s} OR={o:.2f} p_holm={p:.2g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
