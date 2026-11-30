"""exp62 -- what the reference audit changes (reads results/audit_<corpus>.parquet from audit.py).

 1. glossary rescue of each oracle arm on large-v3 orth losses: raw vs among losses that the OTHER six witnesses
    say were audible (leave-one-out consensus, so the arm's own output never decides its own denominator)
 2. delivery effects (exp54 e1: CORE features, controls frequency/length/proper noun, speaker-clustered SE, Holm)
    on exact loss, orth loss, and audited loss (recoverable only; unheard units dropped)
 3. who is "unheard": local unheard rate vs delivery (same e1), i.e. is deviation from the record a speaker trait

    venv/bin/python experiments/exp62_reference_audit/impact.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/exp54_journal_predict"))
sys.path.insert(0, str(REPO / "experiments/exp59_journal_scale"))
from run import e1  # noqa: E402
from replicate import CORE, load  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
CORPORA = ["epic", "europarlst_full", "covost2_all"]


def main() -> int:
    rep = {"generated": datetime.now().isoformat(timespec="seconds"), "corpora": {}}
    for corpus in CORPORA:
        a = pd.read_parquet(OUT / f"audit_{corpus}.parquet")
        full = load(corpus, "large-v3", "term_domain")
        df = full.merge(a[["session", "idx", "category", "lost_exact", "lost_orth", "cons_w7"]], on=["session", "idx"])
        r = {"rescue": {}, "e1": {}}
        print(f"== {corpus} (n={len(df)})", flush=True)
        lost = a[a.lost_orth == 1]
        for c in sorted(x for x in a.columns if x.startswith("loo_")):
            arm = c[4:]
            raw = 1 - lost[f"hyp_lost_{arm}"].mean()
            aud = lost[lost[c] == 0]
            r["rescue"][arm] = {"n_lost": int(len(lost)), "rescue_raw": float(raw), "n_audible": int(len(aud)),
                                "rescue_audible": float(1 - aud[f"hyp_lost_{arm}"].mean()) if len(aud) else None}
            print(f"   rescue {arm:28s} raw {raw:.2f} (n {len(lost)})   among audible {r['rescue'][arm]['rescue_audible']:.2f}"
                  f" (n {len(aud)})", flush=True)
        df["y_aud"] = np.where(df.cons_w7 == 1, np.nan, df.lost_orth)
        df["y_unheard"] = (df.category == "unheard_local").astype(float)
        for y in ("lost_exact", "lost_orth", "y_aud", "y_unheard"):
            rows = e1(df, y, CORE)
            r["e1"][y] = rows
            sig = [f"{x['feature']} OR {x['or_per_sd']:.2f} p_holm {x['p_holm']:.3g}" for x in rows if x["p_holm"] < .05]
            print(f"   e1 {y:10s} mean {df[y].mean():.3f}  significant after Holm: {sig or 'none'}", flush=True)
        rep["corpora"][corpus] = r
    f = OUT / f"impact_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    f.write_text(json.dumps(rep, indent=1))
    print("wrote", f.relative_to(REPO))
    return 0


if __name__ == "__main__":
    sys.exit(main())
