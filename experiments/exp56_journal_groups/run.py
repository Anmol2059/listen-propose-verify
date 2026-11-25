"""exp56 -- journal E4: speaker groups, machine vs. interpreter.

For each loss label (y_asr, y_st, y_mt, y_int) and Whisper size:
  * loss rate by speaker sex and delivery mode, with 95% CIs from a cluster
    bootstrap over speakers (speakers resampled, all their units kept)
  * logistic GLM, SEs clustered by speaker:
        y ~ female + impromptu + mixed + session_rate_z + lex controls
    session_rate = EPIC metadata source delivery rate (syllables/s); this asks
    whether a group difference survives once speaking rate and the word's own
    rarity/length/proper-noun status are held fixed.
  * the machine-vs-interpreter contrast: the same GLM on a stacked table of
    y_st and y_int units with a system x group interaction.

All 39 EPIC speakers are native Spanish speakers, so nativeness is not tested.

    python experiments/exp56_journal_groups/run.py
"""

from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

REPO = Path(__file__).resolve().parents[2]
J = REPO / "data/journal"
OUT = REPO / "experiments/exp56_journal_groups/results"
MODELS = ["large-v3", "large-v3-turbo", "medium", "small", "base", "w2v-xlsr-es"]
LABELS = ["y_asr", "y_st", "y_mt", "y_int"]
CTRL = ["lex_logfreq", "lex_len", "lex_propn"]


def session_rates() -> dict:
    meta = json.loads((REPO / "datasets/extracted/04_metadata_v2.0/EPIC_v2.0_metadata.json").read_text())
    out = {}
    for s in meta["sourceText"]:
        m = re.match(r"([\d.]+)", s.get("source_delivery_rate") or "")
        if m:
            out[s["source_text_id"]] = float(m.group(1))
    return out


def prep(df: pd.DataFrame, rates: dict) -> pd.DataFrame:
    df = df.copy()
    df["female"] = (df.speaker_sex == "female").astype(int)
    df["impromptu"] = (df.delivery_mode == "impromptu").astype(int)
    df["mixed"] = (df.delivery_mode == "mixed").astype(int)
    df["session_rate"] = df.session.map(rates)
    df["session_rate_z"] = (df.session_rate - df.session_rate.mean()) / df.session_rate.std()
    for c in CTRL:
        df[c + "_z"] = (df[c] - df[c].mean()) / df[c].std()
    return df


def boot_rates(d: pd.DataFrame, y: str, by: str, n=2000, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    spk = d.speaker_id.unique()
    parts = {s: d[d.speaker_id == s] for s in spk}
    point = d.groupby(by)[y].mean()
    bs = []
    for _ in range(n):
        bs.append(pd.concat([parts[s] for s in rng.choice(spk, len(spk))]).groupby(by)[y].mean())
    bs = pd.DataFrame(bs)
    return {str(k): {"rate": float(point[k]), "ci": [float(bs[k].quantile(.025)), float(bs[k].quantile(.975))],
                     "n_units": int((d[by] == k).sum()), "n_speakers": int(d.loc[d[by] == k, "speaker_id"].nunique())}
            for k in point.index}


def glm(d: pd.DataFrame, y: str, X: list[str]) -> dict:
    d = d.dropna(subset=[y] + X)
    r = sm.GLM(d[y], sm.add_constant(d[X]), family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d.speaker_id)[0]})
    ci = r.conf_int()
    return {k: {"or": float(np.exp(r.params[k])), "ci": [float(np.exp(ci.loc[k, 0])), float(np.exp(ci.loc[k, 1]))],
                "p": float(r.pvalues[k])} for k in X} | {"n": int(len(d))}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rates = session_rates()
    X = ["female", "impromptu", "mixed", "session_rate_z"] + [c + "_z" for c in CTRL]
    rep = {"generated": datetime.now().isoformat(timespec="seconds"), "models": {}}
    for m in MODELS:
        df = pd.read_parquet(J / f"table_{m}.parquet")
        labels = list(LABELS)
        if (J / "sem_labels.parquet").exists() and m == "large-v3":  # exp58 LLM-judged meaning loss
            sem = pd.read_parquet(J / "sem_labels.parquet")
            df = df.merge(sem, on=["session", "idx"], how="left")
            labels += [c for c in ("y_asr_sem", "y_st_sem", "y_mt_sem", "y_int_sem") if c in sem]
        df = prep(df, rates)
        td = os.environ.get("TERMDEF", "rare_main")  # exp60 term definition
        if td == "rare":
            df = df[df.rare_term]
        else:
            sys.path.insert(0, str(REPO / "experiments/exp60_journal_terms"))
            from terms import with_terms
            df = with_terms(df, J, td)
        rm = {}
        for y in labels:
            d = df.dropna(subset=[y])
            rm[y] = {"by_sex": boot_rates(d, y, "speaker_sex"), "by_delivery": boot_rates(d, y, "delivery_mode"),
                     "glm": glm(d, y, X)}
            g = rm[y]["glm"]
            print(f"{m:8s} {y:5s} " + "  ".join(f"{k}: OR={g[k]['or']:.2f} p={g[k]['p']:.3f}" for k in X[:4]),
                  flush=True)
        # machine (cascade) vs interpreter on stacked units
        st = df.dropna(subset=["y_st"]).assign(y=lambda t: t.y_st, interp=0)
        it = df.dropna(subset=["y_int"]).assign(y=lambda t: t.y_int, interp=1)
        s = pd.concat([st, it], ignore_index=True)
        for v in ["female", "impromptu", "mixed", "session_rate_z"]:
            s[f"interp_x_{v}"] = s.interp * s[v]
        Xs = X + ["interp"] + [f"interp_x_{v}" for v in ["female", "impromptu", "mixed", "session_rate_z"]]
        rm["machine_vs_interpreter"] = glm(s, "y", Xs)
        g = rm["machine_vs_interpreter"]
        print(f"{m:8s} interaction  " + "  ".join(f"{k}: OR={g[k]['or']:.2f} p={g[k]['p']:.3f}"
                                                for k in Xs if k.startswith("interp_x")), flush=True)
        if "y_int_sem" in labels:
            st = df.dropna(subset=["y_st_sem"]).assign(y=lambda t: t.y_st_sem, interp=0)
            it = df.dropna(subset=["y_int_sem"]).assign(y=lambda t: t.y_int_sem, interp=1)
            s = pd.concat([st, it], ignore_index=True)
            for v in ["female", "impromptu", "mixed", "session_rate_z"]:
                s[f"interp_x_{v}"] = s.interp * s[v]
            rm["machine_vs_interpreter_sem"] = g = glm(s, "y", Xs)
            print(f"{m:8s} interaction (semantic)  " + "  ".join(
                f"{k}: OR={g[k]['or']:.2f} p={g[k]['p']:.3f}" for k in Xs if k.startswith("interp_x")), flush=True)
        rep["models"][m] = rm
    f = OUT / f"groups_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    f.write_text(json.dumps(rep, indent=1))
    print(f"wrote {f.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
