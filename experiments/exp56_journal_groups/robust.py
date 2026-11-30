"""exp56 -- robustness of the speaker-group effects (headline model: Whisper large-v3, term_domain).

Two checks a reviewer will ask for, on the same GLMs as run.py:
  Holm     one family = every group term (female, impromptu, mixed, session
           rate, and the four interpreter interactions) of every headline outcome
           (y_asr, y_asr_sem, y_int, y_int_sem, machine-vs-interpreter exact and
           judged); cluster-robust p as in run.py, then Holm.
  perm     speech-level permutation: the speech attributes (speaker sex,
           delivery mode, session rate) are shuffled jointly across speeches,
           the GLM refitted, p = share of |coef| >= observed (N_PERM, +1
           smoothing). Exact in finite samples, no reliance on the 39-speaker
           cluster-robust asymptotics (12 female speakers, 11 impromptu).

    TERMDEF=term_domain venv/bin/python experiments/exp56_journal_groups/robust.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("g56", HERE / "run.py")
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)
N_PERM = int(os.environ.get("N_PERM", 1000))
GV = ["female", "impromptu", "mixed", "session_rate_z"]
ATTR = ["female", "impromptu", "mixed", "session_rate_z"]  # speech-level columns that are shuffled


def fit(d, y, X):
    r = sm.GLM(d[y], sm.add_constant(d[X]), family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d.speaker_id)[0]})
    return r.params, r.pvalues


def stacked(df, ym, yi):
    st = df.dropna(subset=[ym]).assign(y=lambda t: t[ym], interp=0)
    it = df.dropna(subset=[yi]).assign(y=lambda t: t[yi], interp=1)
    s = pd.concat([st, it], ignore_index=True)
    for v in GV:
        s[f"interp_x_{v}"] = s.interp * s[v]
    return s


def permute(df, rng):
    sess = df.drop_duplicates("session")[["session"] + ATTR]
    sh = sess[ATTR].values[rng.permutation(len(sess))]
    m = dict(zip(sess.session, sh))
    out = df.copy()
    out[ATTR] = np.stack([m[s] for s in out.session])
    return out


def main() -> int:
    rates = G.session_rates()
    X = GV + [c + "_z" for c in G.CTRL]
    df = pd.read_parquet(G.J / "table_large-v3.parquet")
    sem = pd.read_parquet(G.J / "sem_labels.parquet")
    df = df.merge(sem, on=["session", "idx"], how="left")
    df = G.prep(df, rates)
    sys.path.insert(0, str(G.REPO / "experiments/exp60_journal_terms"))
    from terms import with_terms
    td = os.environ.get("TERMDEF", "term_domain")
    df = with_terms(df, G.J, td)
    Xs = X + ["interp"] + [f"interp_x_{v}" for v in GV]
    specs = {y: (lambda d, y=y: (d.dropna(subset=[y]), y, X, GV)) for y in ("y_asr", "y_asr_sem", "y_int", "y_int_sem")}
    specs["machine_vs_interpreter"] = lambda d: (stacked(d, "y_st", "y_int"), "y", Xs, [f"interp_x_{v}" for v in GV])
    specs["machine_vs_interpreter_sem"] = lambda d: (stacked(d, "y_st_sem", "y_int_sem"), "y", Xs,
                                                     [f"interp_x_{v}" for v in GV])
    rng = np.random.default_rng(2026)
    rows = []
    for name, sp in specs.items():
        d, y, XX, terms = sp(df)
        b0, p0 = fit(d, y, XX)
        cnt = {t: 0 for t in terms}
        for _ in range(N_PERM):
            dp, yp, _, _ = sp(permute(df, rng))
            try:
                b, _ = fit(dp, yp, XX)
            except Exception:  # noqa: BLE001  (separation in a permuted sample)
                continue
            for t in terms:
                cnt[t] += abs(b[t]) >= abs(b0[t])
        for t in terms:
            rows.append({"outcome": name, "term": t, "or": float(np.exp(b0[t])), "p_cluster": float(p0[t]),
                         "p_perm": (cnt[t] + 1) / (N_PERM + 1), "n": int(len(d))})
        print(name, "done", flush=True)
    for k in ("p_cluster", "p_perm"):
        adj = multipletests([r[k] for r in rows], method="holm")[1]
        for r, a in zip(rows, adj):
            r[f"{k}_holm"] = float(a)
    print(f"{'outcome':28s} {'term':26s}   OR   p_clu  p_clu_holm  p_perm  p_perm_holm")
    for r in rows:
        print(f"{r['outcome']:28s} {r['term']:26s} {r['or']:5.2f} {r['p_cluster']:7.3g} {r['p_cluster_holm']:10.3g} "
              f"{r['p_perm']:7.3g} {r['p_perm_holm']:10.3g}")
    f = G.OUT / f"robust_{td}_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    f.write_text(json.dumps({"termdef": td, "n_perm": N_PERM, "family_size": len(rows), "rows": rows}, indent=1))
    print("wrote", f.relative_to(G.REPO))
    return 0


if __name__ == "__main__":
    sys.exit(main())
