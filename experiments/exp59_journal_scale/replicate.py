"""exp59 -- the same E1 / E2 analyses on every corpus, for one comparison table.

For each corpus (EPIC, Europarl-ST dev+test, CoVoST 2 sample, and the scaled
sets Europarl-ST dev+test+train and CoVoST 2 6,612 utterances) and recognizer
(Whisper large-v3, base), on rare-term units:

  E1  rank inverse-normal GLM per delivery feature, controls log-frequency,
      length, proper noun; speaker-clustered SEs; Holm over the feature list
  E2  speaker-grouped 5-fold CV, AUC with cluster-bootstrap CI over speakers,
      for baselines and delivery sets:
        LEX (lexical baseline), UNC (recognizer-confidence baseline),
        LEX+UNC (strong baseline), CORE (delivery only), PROS (all prosody),
        LEX+CORE, LEX+UNC+CORE, LEX+UNC+PROS; delta and p vs LEX+UNC

Only features that exist in every corpus are used (no EPIC manual
annotation, no speaker metadata); lex_df is dropped (document differs).
Speaker z-normalisation within corpus. Targets: y_asr, y_st, y_mt, and the
LLM-judged *_sem labels where a judged file exists.

    venv/bin/python experiments/exp59_journal_scale/replicate.py --kind gbm
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/exp54_journal_predict"))
from run import boot, e1, oof  # noqa: E402

sys.path.insert(0, str(REPO / "experiments/exp60_journal_terms"))
from terms import with_terms  # noqa: E402

J = REPO / "data/journal"
OUT = REPO / "experiments/exp59_journal_scale/results"
CORPORA = ["epic", "europarlst_full", "covost2_all"]  # whole sets only
PROS = ["f0_mean_st", "f0_sd_st", "f0_range_st", "voiced_frac", "int_mean_db", "dur_s", "chars_per_s",
        "gap_before_s", "gap_after_s", "local_rate_wps"]
CORE = ["z_f0_mean_st", "f0_range_st", "f0_sd_st", "z_int_mean_db", "voiced_frac", "z_dur_s",
        "z_chars_per_s", "z_local_rate_wps", "gap_before_s", "gap_after_s"]
LEX = ["lex_logfreq", "lex_len", "lex_propn", "lex_noun", "lex_adj", "lex_verb", "lex_cap"]
UNC = ["unc_H", "unc_minlogp", "unc_D", "unc_ntok"]


def load(corpus: str, model: str, termdef: str = "rare_main") -> pd.DataFrame | None:
    d = J if corpus == "epic" else J / corpus
    f = d / f"table_{model}.parquet"
    if not f.exists():
        return None
    df = with_terms(pd.read_parquet(f), d, termdef)
    sem = d / f"sem_labels_{model}.parquet"
    if sem.exists():
        s = pd.read_parquet(sem)
        df = df.merge(s, on=["session", "idx"], how="left")
    egem = [c for c in df.columns if c.startswith(("w_", "c_"))]
    pros = PROS + egem
    g = df.groupby("speaker_id")[pros]
    z = (df[pros] - g.transform("mean")) / g.transform("std").replace(0, np.nan)
    z.columns = [f"z_{x}" for x in pros]
    df = pd.concat([df, z], axis=1)
    df.attrs["pros"] = pros + list(z.columns)
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="gbm", choices=["gbm", "lr"])
    ap.add_argument("--models", default="large-v3,base")
    ap.add_argument("--corpora", default=",".join(CORPORA))
    ap.add_argument("--nboot", type=int, default=1000)
    ap.add_argument("--termdef", default="rare_main",
                    help="rare_main (default) | rare_doc | term_sugd | term_llm (exp60 terms.parquet)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rep = {"generated": datetime.now().isoformat(timespec="seconds"), "kind": a.kind, "termdef": a.termdef,
           "results": []}
    for corpus in a.corpora.split(","):
        for model in a.models.split(","):
            df = load(corpus, model, a.termdef)
            if df is None:
                print(f"skip {corpus}/{model}: no table", flush=True)
                continue
            sets = {"LEX": LEX, "UNC": UNC, "LEX+UNC": LEX + UNC, "CORE": CORE, "PROS": df.attrs["pros"],
                    "LEX+CORE": LEX + CORE, "LEX+UNC+CORE": LEX + UNC + CORE,
                    "LEX+UNC+PROS": LEX + UNC + df.attrs["pros"]}
            for y in ("y_asr", "y_st", "y_mt", "y_asr_sem", "y_st_sem", "y_mt_sem"):
                if y not in df:
                    continue
                d = df.dropna(subset=[y])
                if d[y].sum() < 30:
                    continue
                yy, gg = d[y].values.astype(int), d.speaker_id.values
                preds = {k: oof(d[v].values.astype(float), yy, gg, a.kind) for k, v in sets.items()}
                b = boot(yy, preds, gg, "LEX+UNC", n=a.nboot)
                eff = e1(d, y, CORE)
                row = {"corpus": corpus, "model": model, "termdef": a.termdef, "target": y, "n": int(len(d)),
                       "speakers": int(d.speaker_id.nunique()), "loss_rate": float(d[y].mean()),
                       "auc": b, "e1": eff}
                rep["results"].append(row)
                s = " ".join(f"{k}={v['auc']:.3f}" for k, v in b.items())
                print(f"{corpus:16s} {model:9s} {y:9s} n={len(d)} spk={row['speakers']} "
                      f"rate={row['loss_rate']:.3f} | {s}", flush=True)
                for r in eff[:4]:
                    print(f"      E1 {r['feature']:18s} OR={r['or_per_sd']:.2f} p_holm={r['p_holm']:.3g}", flush=True)
    f = OUT / f"replicate_{a.kind}_{a.termdef}_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    f.write_text(json.dumps(rep, indent=1))
    print("wrote", f.relative_to(REPO))
    return 0


if __name__ == "__main__":
    sys.exit(main())
