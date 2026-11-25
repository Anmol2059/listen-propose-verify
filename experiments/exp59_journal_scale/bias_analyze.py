"""exp59 -- does glossary biasing recover delivery-driven term loss? (Seamless)

Reads data/journal/<corpus>/seamless_bias.jsonl (seamless_bias.py) and the
rare-term units of table_large-v3 (features, eligibility). Per corpus:

  term loss   y_asr_* : the Spanish term (accent-folded) absent from the
              Seamless Spanish transcript; y_st_* : the stemmed content core
              of its English form absent from Seamless direct ST, on units
              whose English form occurs in the reference (interpreter for EPIC)
  rescue      P(kept with bias | lost without);  harm  P(lost with | kept without)
  quality     WER of the transcript vs the gold text; BLEU of ST vs the
              reference translation (Europarl-ST, CoVoST 2)
  delivery    E1 odds ratios of the core delivery features for loss without
              and with bias, and for "not rescued" among units lost without bias

    venv/bin/python experiments/exp59_journal_scale/bias_analyze.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/exp54_journal_predict"))
from run import e1  # noqa: E402

spec = importlib.util.spec_from_file_location("lab53", REPO / "experiments/exp53_journal_labels/run.py")
LAB = importlib.util.module_from_spec(spec)
spec.loader.exec_module(LAB)
sys.path.insert(0, str(REPO / "experiments/exp59_journal_scale"))
from replicate import CORE, load  # noqa: E402

ARMS = ("oracle", "sugd", "tfidf", "llm", "fused")

J = REPO / "data/journal"
OUT = REPO / "experiments/exp59_journal_scale/results"


def main() -> int:
    import jiwer
    import sacrebleu

    te = json.loads((J / "term_en.json").read_text())
    rep = {"generated": datetime.now().isoformat(timespec="seconds"), "results": {}}
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    termdef = next((x.split("=", 1)[1] for x in sys.argv[1:] if x.startswith("--termdef=")), "term_domain")
    rep["termdef"] = termdef
    for corpus in args or ["epic", "europarlst_full", "covost2_all"]:
        d0 = J if corpus == "epic" else J / corpus
        f = d0 / "seamless_bias_v3.jsonl"
        if not f.exists():
            continue
        sb = {(r["session"], r["sent"]): r for r in map(json.loads, f.open())}
        arms = [g for g in ARMS if all(f"asr_{g}" in r for r in sb.values())]
        st_arms = [g for g in ARMS if all(f"st_{g}" in r for r in sb.values())]
        df = load(corpus, "large-v3", termdef)
        df = df[[k in sb for k in zip(df.session, df.sent)]].copy()
        r_ = {"n_sent": len(sb), "n_units": int(len(df))}
        for arm in ("none",) + tuple(dict.fromkeys(arms + st_arms)):
            hyp_es = [set(LAB.toks(sb[k][f"asr_{arm}"])) for k in zip(df.session, df.sent)]
            df[f"y_asr_{arm}"] = [int(LAB.norm(t) not in h) for t, h in zip(df.token, hyp_es)]
            if arm != "none" and arm not in st_arms:
                continue
            st = []
            for k, t, ok in zip(zip(df.session, df.sent), df.token, df.y_st.notna()):
                en = LAB.stems(LAB.core(LAB.toks(te.get(t, ""))))
                st.append(int(not LAB.contains(LAB.stems(LAB.toks(sb[k][f"st_{arm}"])), en)) if ok and en else np.nan)
            df[f"y_st_{arm}"] = st
        for kind in ("asr", "st"):
            r_[kind] = {}
            for g in (arms if kind == "asr" else st_arms):
                a, b = df[f"y_{kind}_none"], df[f"y_{kind}_{g}"]
                m = a.notna() & b.notna()
                a, b = a[m], b[m]
                r_[kind][g] = {"n": int(m.sum()), "loss_none": float(a.mean()), "loss_bias": float(b.mean()),
                               "rescue": float(((a == 1) & (b == 0)).sum() / max(1, (a == 1).sum())),
                               "harm": float(((a == 0) & (b == 1)).sum() / max(1, (a == 0).sum()))}
        r_["asr"]["whisper_large_v3_loss"] = float(df.y_asr.mean())
        # quality side effects
        sents = {(s["session"], s["sent"]): s for s in map(json.loads, (d0 / "epic_sentences.jsonl").open())}
        casc = {(c["session"], c["sent"]): c for c in map(json.loads, (d0 / "cascade_large-v3.jsonl").open())}
        keys = [k for k in sb if k in casc and casc[k]["gold"]]
        norm = lambda s: " ".join(LAB.toks(s)) or "x"  # noqa: E731
        gold = [norm(casc[k]["gold"]) for k in keys]
        r_["wer"] = {arm: float(jiwer.wer(gold, [norm(sb[k][f"asr_{arm}"]) for k in keys]))
                     for arm in ("none",) + tuple(arms)}
        r_["wer"]["whisper_large_v3"] = float(jiwer.wer(gold, [norm(casc[k]["asr"]) for k in keys]))
        if corpus != "epic":
            ref = [sents[k]["ref_en"] for k in keys]
            r_["bleu"] = {arm: sacrebleu.corpus_bleu([sb[k][f"st_{arm}"] for k in keys], [ref]).score
                          for arm in ("none",) + tuple(st_arms)}
            r_["bleu"]["whisper_nllb_cascade"] = sacrebleu.corpus_bleu([casc[k]["mt_asr"] for k in keys], [ref]).score
        # delivery: effects before / after biasing, and what resists the bias
        r_["e1"] = {}
        for kind in ("asr", "st"):
            ka = arms if kind == "asr" else st_arms
            for g in ("none",) + tuple(ka):
                r_["e1"][f"y_{kind}_{g}"] = e1(df, f"y_{kind}_{g}", CORE)
            for g in ka:
                lost = df[df[f"y_{kind}_none"] == 1].copy()
                lost["not_rescued"] = lost[f"y_{kind}_{g}"]
                if lost.not_rescued.nunique() == 2 and len(lost) > 100:
                    r_["e1"][f"{kind}_not_rescued_{g}"] = e1(lost, "not_rescued", CORE)
        rep["results"][corpus] = r_
        print(corpus, json.dumps({k: v for k, v in r_.items() if k != "e1"}, indent=1))
        for y, rows in r_["e1"].items():
            print(f"  {y:18s}", "  ".join(f"{x['feature']}={x['or_per_sd']:.2f}{'*' if x['p_holm'] < .05 else ''}"
                                          for x in rows[:5]))
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"bias_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    out.write_text(json.dumps(rep, indent=1))
    print("wrote", out.relative_to(REPO))
    return 0


if __name__ == "__main__":
    sys.exit(main())
