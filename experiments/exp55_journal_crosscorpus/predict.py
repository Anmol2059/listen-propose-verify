"""exp55 -- E3 cross-corpus: train on one corpus, test on another.

Corpora: epic (interpreted parliament, 2004), europarlst (parliament, 2008-12,
translation references), covost2 (read Common Voice sentences).
Only automatically available features are used (no EPIC manual annotation,
no speaker metadata); lex_df is dropped because "document" means different
things per corpus. Speaker z-normalisation is done within each corpus.

Reports, for every train->test pair and feature set, ROC-AUC with a 95% CI
from a cluster bootstrap over test speakers; the diagonal is 5-fold
speaker-grouped CV within the corpus.

    python experiments/exp55_journal_crosscorpus/predict.py --model large-v3
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/exp54_journal_predict"))
from run import groups, oof  # noqa: E402

OUT = REPO / "experiments/exp55_journal_crosscorpus/results"
import os
CORPORA = ["epic", "europarlst_full", "covost2_all"]  # whole sets only (as replicate.py)
TERMDEF = os.environ.get("TERMDEF", "term_domain")  # same unit definition as the rest of the paper


def load(corpus: str, model: str) -> pd.DataFrame:
    d = REPO / "data/journal" / ("" if corpus == "epic" else corpus)
    df = pd.read_parquet(d / f"table_{model}.parquet")
    sys.path.insert(0, str(REPO / "experiments/exp60_journal_terms"))
    from terms import with_terms
    df = with_terms(df, d, TERMDEF)
    sem = d / ("sem_labels.parquet" if corpus == "epic" else f"sem_labels_{model}.parquet")
    if model == "large-v3" and sem.exists():  # judged (meaning) labels, orth-corrected
        s = pd.read_parquet(sem)
        s = s[["session", "idx"] + [c for c in s.columns if c.endswith("_sem")]]
        s["idx"] = s["idx"].astype(df["idx"].dtype)
        df = df.drop(columns=[c for c in s.columns if c in df.columns and c not in ("session", "idx")])
        df = df.merge(s, on=["session", "idx"], how="left")
    G = groups(df)
    g = df.groupby("speaker_id")[G["PROS"]]
    z = (df[G["PROS"]] - g.transform("mean")) / g.transform("std").replace(0, np.nan)
    z.columns = [f"z_{x}" for x in G["PROS"]]
    df = pd.concat([df, z], axis=1)
    df["corpus"] = corpus
    return df


def fit_predict(tr: pd.DataFrame, te: pd.DataFrame, feats: list[str], y: str, kind: str) -> np.ndarray:
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if kind == "lr":
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))
    else:
        import lightgbm as lgb
        m = make_pipeline(SimpleImputer(strategy="median"),
                          lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15,
                                             min_child_samples=40, subsample=0.8, subsample_freq=1,
                                             colsample_bytree=0.5, is_unbalance=True, verbose=-1))
    m.fit(tr[feats].values.astype(float), tr[y].values.astype(int))
    return m.predict_proba(te[feats].values.astype(float))[:, 1]


def auc_ci(y, p, g, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    spk = np.unique(g)
    idx = {s: np.where(g == s)[0] for s in spk}
    b = []
    for _ in range(n):
        ii = np.concatenate([idx[s] for s in rng.choice(spk, len(spk))])
        if y[ii].min() != y[ii].max():
            b.append(roc_auc_score(y[ii], p[ii]))
    return float(roc_auc_score(y, p)), [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="large-v3")
    ap.add_argument("--kind", default="gbm", choices=["gbm", "lr"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    data = {}
    for c in CORPORA:
        try:
            data[c] = load(c, a.model)
        except FileNotFoundError:
            print(f"skip {c}: no table for {a.model}")
    G = groups(next(iter(data.values())))
    lex = [x for x in G["LEX"] if x != "lex_df"]
    core = G["CORE"]
    sets = {"LEX": lex, "UNC": G["UNC"], "LEX+UNC": lex + G["UNC"], "CORE": core,
            "LEX+UNC+CORE": lex + G["UNC"] + core,
            "LEX+UNC+PROS": lex + G["UNC"] + G["PROS"] + [f"z_{x}" for x in G["PROS"]]}
    report = {"generated": datetime.now().isoformat(timespec="seconds"), "model": a.model, "kind": a.kind,
              "termdef": TERMDEF, "corpora": list(data),
              "results": []}
    for y in ("y_asr", "y_asr_sem", "y_st", "y_st_sem", "y_mt"):
        for src in data:
            for tgt in data:
                tr = data[src].dropna(subset=[y]) if y in data[src] else None
                te = data[tgt].dropna(subset=[y]) if y in data[tgt] else None
                if tr is None or te is None or tr[y].sum() < 30 or te[y].sum() < 30:
                    continue
                for name, feats in sets.items():
                    if src == tgt:
                        p = oof(te[feats].values.astype(float), te[y].values.astype(int), te.speaker_id.values, a.kind)
                    else:
                        p = fit_predict(tr, te, feats, y, a.kind)
                    auc, ci = auc_ci(te[y].values.astype(int), p, te.speaker_id.values)
                    report["results"].append({"target": y, "train": src, "test": tgt, "features": name,
                                              "n_test": int(len(te)), "loss_rate": float(te[y].mean()),
                                              "auc": auc, "ci": ci})
                    print(f"{y:5s} {src:10s} -> {tgt:10s} {name:14s} AUC={auc:.3f} [{ci[0]:.3f},{ci[1]:.3f}] "
                          f"n={len(te)} lost={te[y].mean():.3f}", flush=True)
    f = OUT / f"crosscorpus_{a.model}_{a.kind}_{TERMDEF}_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    f.write_text(json.dumps(report, indent=1))
    print(f"wrote {f.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
