"""exp63 reviewer check: "said" loss without the evaluated listener among the witnesses.

The audit (exp62) calls a unit unheard when every one of seven witness outputs misses it. Whisper base,
Whisper large-v3 and SeamlessM4T v2 are both witnesses and LPV listeners, so their own outputs help decide which
units count as said. Here the said set of each such listener is recomputed with its own witnesses removed (the
plain and the glossary-prompted or biased outputs of the same model), and its said loss, plain and with LPV, is
reported under both definitions.

    venv/bin/python experiments/exp63_lpv/said_loo.py
Writes results/said_loo_<ts>.json and .md.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lpv_core import LAB, corpus_dir, resume  # noqa: E402
from analysis import AUDIT, C3, units, lost  # noqa: E402

spec = importlib.util.spec_from_file_location("audit62", HERE.parent / "exp62_reference_audit/audit.py")
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)
OWN = {"base": ("whisperbase:", "whisperbaseprompt:"), "large": ("whisper:", "whisperprompt:"),
       "seamless": ("seamless:",)}
ARMS = {"lpv": ["none", "memllm", "oracle"], "real": ["causalllm"]}


def main() -> int:
    out, md = {}, ["| corpus | listener | system | said loss, all witnesses | said loss, own witnesses removed | units moved to unheard |",
                   "|---|---|---|---|---|---|"]
    for c in C3:
        df, words, keys = units(c)
        hyp, w7, _ = A.witnesses(c)
        d = corpus_dir(c)
        ks = list(zip(df.session, df.sent))
        said_all = ~df.category.isin(["unheard_local", "unheard_seg"]).values
        lost_orth_l = df.lost_orth.values.astype(bool) if "lost_orth" in df else None
        out[c] = {}
        for L, pref in OWN.items():
            cols = [x for x in w7 if not x.startswith(pref)]
            ok = [k in hyp for k in ks]
            unheard = np.array([bool(o) and bool(lo) and all(A.missed(t, hyp[k][x]) for x in cols)
                                for t, k, lo, o in zip(df.token, ks, lost_orth_l, ok)])
            said_loo = said_all & ~unheard
            res = {"moved": int((said_all & unheard).sum()), "n_said_all": int(said_all.sum()),
                   "n_said_loo": int(said_loo.sum()), "systems": {}}
            for tag, arms in ARMS.items():
                r = resume(d / f"bias_lpv{L}_{tag}.jsonl")
                if not r or not set(keys) <= set(r):
                    continue
                for arm in arms:
                    y = lost(df, {k: r[k][f"asr_{arm}"] for k in keys})
                    res["systems"][arm] = {"said_all": float(y[said_all].mean()), "said_loo": float(y[said_loo].mean())}
                    md.append(f"| {c} | {L} | {arm} | {100 * y[said_all].mean():.1f} | {100 * y[said_loo].mean():.1f} | "
                              f"{res['moved']} |")
            out[c][L] = res
        print("done", c, flush=True)
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    (HERE / f"results/said_loo_{ts}.json").write_text(json.dumps(out, indent=1))
    (HERE / f"results/said_loo_{ts}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
