"""exp54 -- journal E1 (descriptive effects) and E2 (speaker-independent prediction).

E1: for each feature, odds ratio per SD of being lost, from a logistic GLM
    with lexical controls (log-frequency, length, proper noun) and standard
    errors clustered by speaker; Holm-corrected p over features.
E2: feature-set ladder evaluated with 5-fold GroupKFold on speaker ID
    (speaker-disjoint), logistic regression and LightGBM; out-of-fold ROC-AUC
    and average precision, CIs and paired differences by cluster bootstrap over
    speakers. Also a WavLM layer-wise linear probe.

    python experiments/exp54_journal_predict/run.py --model large-v3 [--ssl]
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parents[2]
J = REPO / "data/journal"
OUT = REPO / "experiments/exp54_journal_predict/results"
TARGETS = ["y_asr", "y_st", "y_mt", "y_int", "y_asr_sem", "y_st_sem", "y_mt_sem", "y_int_sem"]


def groups(df: pd.DataFrame) -> dict[str, list[str]]:
    c = df.columns
    pros = [x for x in c if x.startswith(("w_", "c_", "f0_"))] + \
        ["voiced_frac", "int_mean_db", "dur_s", "chars_per_s", "gap_before_s", "gap_after_s", "local_rate_wps"]
    return {
        "LEX": [x for x in c if x.startswith("lex_")],
        "UNC": ["unc_H", "unc_minlogp", "unc_D", "unc_ntok"],
        "PROS": pros,
        "PROSz": [f"z_{x}" for x in pros],
        "DISF": [x for x in c if x.startswith("ann_")],
        "SPK": ["spk_female", "spk_native", "spk_read", "spk_impromptu"],
        # compact, interpretable delivery set (speaker-normalised where it matters)
        "CORE": ["z_f0_mean_st", "f0_range_st", "f0_sd_st", "z_int_mean_db", "voiced_frac", "z_dur_s",
                 "z_chars_per_s", "z_local_rate_wps", "gap_before_s", "gap_after_s"],
        "INT": [x for x in c if x.startswith("int_") and x != "int_evs_s"],
        # speaker affect (+-1.5 s around the word), exp57
        "AFF": [x for x in c if x.startswith("aff_spk_")],
        # interpreter voice and affect in [t, t+6] s, exp57
        "IV": [x for x in c if x.startswith(("iv_", "aff_int_"))],
    }


def add_derived(df: pd.DataFrame, pros: list[str]) -> pd.DataFrame:
    df = df.copy()
    df["spk_female"] = (df.speaker_sex == "female").astype(int)
    df["spk_native"] = df.speaker_native_es.astype(int)
    df["spk_read"] = (df.delivery_mode == "read-out").astype(int)
    df["spk_impromptu"] = (df.delivery_mode == "impromptu").astype(int)
    g = df.groupby("speaker_id")[pros]
    z = (df[pros] - g.transform("mean")) / g.transform("std").replace(0, np.nan)
    z.columns = [f"z_{x}" for x in pros]
    return pd.concat([df, z], axis=1)


def oof(X: np.ndarray, y: np.ndarray, g: np.ndarray, kind: str, seed: int = 0) -> np.ndarray:
    p = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y, g):
        if kind == "lr_pca":
            from sklearn.decomposition import PCA
            m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), PCA(64, random_state=seed),
                              LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))
        elif kind == "lr":
            m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))
        else:
            import lightgbm as lgb
            m = make_pipeline(SimpleImputer(strategy="median"),
                              lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15,
                                                 min_child_samples=40, subsample=0.8, subsample_freq=1,
                                                 colsample_bytree=0.5, is_unbalance=True, verbose=-1,
                                                 random_state=seed, n_jobs=8))
        m.fit(X[tr], y[tr])
        p[te] = m.predict_proba(X[te])[:, 1]
    return p


def boot(y, preds: dict[str, np.ndarray], g, ref: str | None, n=2000, seed=0) -> dict:
    """Cluster bootstrap over speakers: AUC CI per set, paired delta vs ref."""
    rng = np.random.default_rng(seed)
    spk = np.unique(g)
    idx = {s: np.where(g == s)[0] for s in spk}
    res = {k: {"auc": roc_auc_score(y, p), "ap": average_precision_score(y, p), "b": []} for k, p in preds.items()}
    for _ in range(n):
        ii = np.concatenate([idx[s] for s in rng.choice(spk, len(spk))])
        if y[ii].min() == y[ii].max():
            continue
        for k, p in preds.items():
            res[k]["b"].append(roc_auc_score(y[ii], p[ii]))
    out = {}
    for k, r in res.items():
        b = np.array(r["b"])
        out[k] = {"auc": r["auc"], "ap": r["ap"], "auc_ci": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}
        if ref and k != ref:
            d = b - np.array(res[ref]["b"])
            out[k]["delta_vs_" + ref] = r["auc"] - res[ref]["auc"]
            out[k]["p_le0"] = float((d <= 0).mean())
    return out


def e1(df: pd.DataFrame, y: str, feats: list[str]) -> list[dict]:
    import statsmodels.api as sm
    from statsmodels.stats.multitest import multipletests

    d = df.dropna(subset=[y])
    ctrl = ["lex_logfreq", "lex_len", "lex_propn"]
    rows = []
    for f in feats:
        if f in ctrl:
            continue
        x = d[f]
        if x.std() == 0 or x.isna().mean() > 0.3:
            continue
        # rank-based inverse-normal transform: eGeMAPS functionals are heavy-tailed,
        # and a raw per-SD odds ratio is dominated by a few extreme values
        from scipy.stats import norm as _n
        x = pd.Series(_n.ppf((x.rank() - 0.5) / x.notna().sum()), index=x.index)
        X = pd.concat([x.rename("f"), (d[ctrl] - d[ctrl].mean()) / d[ctrl].std()], axis=1)
        m = X.notna().all(1)
        try:
            r = sm.GLM(d.loc[m, y], sm.add_constant(X[m]), family=sm.families.Binomial()).fit(
                cov_type="cluster", cov_kwds={"groups": pd.factorize(d.loc[m, "speaker_id"])[0]})
            rows.append({"feature": f, "or_per_sd": float(np.exp(r.params["f"])), "p": float(r.pvalues["f"]),
                         "mean_lost": float(d.loc[d[y] == 1, f].mean()), "mean_kept": float(d.loc[d[y] == 0, f].mean())})
        except Exception:  # noqa: BLE001 -- separation etc.
            continue
    if rows:
        adj = multipletests([r["p"] for r in rows], method="holm")[1]
        for r, p in zip(rows, adj):
            r["p_holm"] = float(p)
    return sorted(rows, key=lambda r: r["p"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="large-v3")
    ap.add_argument("--subset", default="rare_main",
                    choices=["term_domain", "term_key", "rare_main", "rare_doc", "term_sugd", "term_llm", "term_fused", "rare", "all"],
                    help="exp60 term definition (rare = legacy rare_term column)")
    ap.add_argument("--ssl", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(J / f"table_{a.model}.parquet")
    if (J / "sem_labels.parquet").exists():  # exp58: LLM-judged meaning loss (cascade judged for large-v3 only)
        sem = pd.read_parquet(J / "sem_labels.parquet")
        if a.model != "large-v3":
            sem = sem.drop(columns=[c for c in ("y_st_sem", "y_asr_sem") if c in sem])
        df = df.merge(sem, on=["session", "idx"], how="left")
    for extra in ("feat_affect.parquet", "feat_intvoice.parquet"):
        if (J / extra).exists():
            df = df.merge(pd.read_parquet(J / extra), on=["session", "idx"], how="left")
    G = groups(df)
    df = add_derived(df, G["PROS"])
    G = groups(df)
    if a.subset == "rare":
        df = df[df.rare_term].reset_index(drop=True)
    elif a.subset != "all":
        sys.path.insert(0, str(REPO / "experiments/exp60_journal_terms"))
        from terms import with_terms
        df = with_terms(df, J, a.subset).reset_index(drop=True)
    ladder = {
        "LEX": G["LEX"],
        "UNC": G["UNC"],
        "PROS": G["PROS"] + G["PROSz"],
        "DISF": G["DISF"],
        "CORE": G["CORE"],
        "LEX+UNC": G["LEX"] + G["UNC"],
        "LEX+UNC+CORE": G["LEX"] + G["UNC"] + G["CORE"],
        "LEX+UNC+CORE+DISF": G["LEX"] + G["UNC"] + G["CORE"] + G["DISF"],
        "LEX+PROS": G["LEX"] + G["PROS"] + G["PROSz"],
        "LEX+UNC+PROS": G["LEX"] + G["UNC"] + G["PROS"] + G["PROSz"],
        "LEX+UNC+PROS+DISF": G["LEX"] + G["UNC"] + G["PROS"] + G["PROSz"] + G["DISF"],
        "ALL+SPK": G["LEX"] + G["UNC"] + G["PROS"] + G["PROSz"] + G["DISF"] + G["SPK"],
        "LEX+UNC+AFF": G["LEX"] + G["UNC"] + G["AFF"],
        "LEX+UNC+CORE+AFF": G["LEX"] + G["UNC"] + G["CORE"] + G["AFF"],
    }
    ladder_int = {"LEX+INT": G["LEX"] + G["INT"], "LEX+INT+IV": G["LEX"] + G["INT"] + G["IV"],
                  "LEX+CORE+INT+IV": G["LEX"] + G["CORE"] + G["INT"] + G["IV"]}
    report = {"generated": datetime.now().isoformat(timespec="seconds"), "model": a.model,
              "subset": a.subset, "targets": {}}
    for y in TARGETS:
        if y not in df:
            continue
        d = df.dropna(subset=[y]).reset_index(drop=True)
        yy = d[y].astype(int).values
        g = d.speaker_id.values
        if yy.sum() < 30:
            print(f"{y}: only {yy.sum()} positives, skipped", flush=True)
            continue
        tr = {"n": int(len(d)), "pos_rate": float(yy.mean()), "n_speakers": int(len(set(g)))}
        print(f"\n== {a.model} {a.subset} {y}: n={len(d)} lost={yy.mean():.3f}", flush=True)
        tr["e1"] = e1(d, y, G["UNC"] + G["CORE"] + G["DISF"] + G["SPK"] + G["AFF"]
                      + (G["INT"] + G["IV"] if y.startswith("y_int") else []))
        tr["e1_egemaps"] = e1(d, y, G["PROS"])
        for r in tr["e1"][:8]:
            print(f"   E1 {r['feature']:45s} OR/SD={r['or_per_sd']:.2f} p_holm={r['p_holm']:.3g}")
        for kind in ("lr", "gbm"):
            lad = ladder | (ladder_int if y.startswith("y_int") else {})
            preds = {k: oof(d[v].values.astype(float), yy, g, kind) for k, v in lad.items()}
            res = boot(yy, preds, g, ref="LEX+UNC")
            tr[kind] = res
            for k, r in res.items():
                dl = f"  d={r.get('delta_vs_LEX+UNC', 0):+.3f} p={r.get('p_le0', float('nan')):.3f}" \
                    if "delta_vs_LEX+UNC" in r else ""
                print(f"   {kind:3s} {k:20s} AUC={r['auc']:.3f} [{r['auc_ci'][0]:.3f},{r['auc_ci'][1]:.3f}] "
                      f"AP={r['ap']:.3f}{dl}", flush=True)
        if a.ssl:
            emb = np.load(J / "feat_wavlm.npy", mmap_mode="r")
            units = pd.read_parquet(J / "units.parquet").reset_index().rename(columns={"index": "row"})
            rows = d.merge(units[["session", "idx", "row"]], on=["session", "idx"]).row.values
            layer = {}
            base = d[ladder["LEX+UNC"]].values.astype(float)
            for L in range(emb.shape[1]):
                X = emb[rows, L].astype(np.float32)
                p = oof(X, yy, g, "lr_pca")
                p2 = oof(np.hstack([base, X]), yy, g, "lr_pca")
                layer[L] = {"auc": float(roc_auc_score(yy, p)), "auc_with_lexunc": float(roc_auc_score(yy, p2))}
                print(f"   wavlm L{L:02d} AUC={layer[L]['auc']:.3f}  +LEX+UNC={layer[L]['auc_with_lexunc']:.3f}",
                      flush=True)
            tr["wavlm_layers"] = layer
        report["targets"][y] = tr
    f = OUT / f"predict_{a.model}_{a.subset}_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    f.write_text(json.dumps(report, indent=1))
    print(f"\nwrote {f.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
