"""exp61 -- one evaluation for every biased system, side and glossary.

Units: the MAIN domain terms (exp60 term_domain) of the evaluated documents
(EPIC: the 106 non-calibration speeches; other corpora: all). For every output
column of every system file of a tag:
  Spanish outputs (asr_*):  term lost = its accent-folded form is absent from
                            the sentence hypothesis
  English outputs (mt_*, mtg_*, st_*, llm_*): term lost = the stemmed content
                            core of its English form is absent, on units whose
                            English form occurs in the reference (interpreter
                            for EPIC, reference translation otherwise)
Per biased arm vs its own no-bias arm (same system, same input):
  loss, rescue P(kept|lost before), harm P(lost|kept before), net change,
  exact McNemar p on the discordant pairs, 95% speaker-cluster bootstrap CI of
  the loss difference; WER (Spanish) or BLEU / chrF (English, not EPIC);
  E1 delivery odds ratios for loss without / with bias and for "not rescued";
  Holm-adjusted McNemar p over the whole matrix of the report (one family).

    venv/bin/python experiments/exp61_bias_matrix/evaluate.py --tag main [--docs eval] [--corpora ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CAS, J0, LAB, REPO, chosen_source, corpus_dir, load_corpus, resume, select_docs  # noqa: E402

sys.path.insert(0, str(REPO / "experiments/exp59_journal_scale"))
from replicate import CORE, load  # noqa: E402

sys.path.insert(0, str(REPO / "experiments/exp54_journal_predict"))
from run import e1  # noqa: E402

OUT = REPO / "experiments/exp61_bias_matrix/results"
SYSTEMS = ("whisper", "nllb", "llm", "seamless", "whisperbase", "nllbbase", "llmbase",  # *base: ASR=base chain
           "whisperprompt", "whisperbaseprompt",  # Whisper decoder-prompt arms (whisper_bias.py --mode prompt)
           # model-size ladder (night run): Whisper small/medium/turbo prompt arms carry their own asr_none;
           # Qwen2.5 1.5B/3B/7B prompting (llm_mt.py LLM=...) on large-v3's asr_none
           "whispersmallprompt", "whispermediumprompt", "whisperlarge-v3-turboprompt", "llm1.5b", "llm3b", "llm7b")
sys.path.insert(0, str(REPO / "experiments/exp58_journal_judge"))
from orth_fix import near_match  # noqa: E402  (orthographic tolerance, as the judged labels)


def baseline(col: str) -> str | None:
    """'system:arm' -> 'system:<no-bias arm of the same input>'"""
    sysname, col = col.split(":", 1)
    if col.endswith("_none"):
        return None
    return f"{sysname.removesuffix('prompt')}:{_base(col)}"  # prompt arms: baseline = plain decode


def _base(col: str) -> str:
    if col.startswith("mt_asr_") or col.startswith("mt_mt_") or col.startswith("mt_both_"):
        return "mt_none"
    if col.startswith("mtg_"):
        return "mtg_none"
    return col.split("_")[0] + "_none"  # asr_x -> asr_none, st_x -> st_none, llm_x -> llm_none


def mcnemar(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import binomtest
    r, h = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    return float(binomtest(r, r + h, 0.5).pvalue) if r + h else 1.0


def cluster_ci(a, b, g, n=1000, seed=0):
    df = pd.DataFrame({"d": b - a, "g": g})
    s = df.groupby("g").d.agg(["sum", "count"])
    r = np.random.default_rng(seed)
    idx = np.arange(len(s))
    bs = []
    for _ in range(n):
        k = r.choice(idx, len(idx))
        bs.append(s["sum"].values[k].sum() / s["count"].values[k].sum())
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def score(corpus: str, tag: str, docs: str, termdef: str = "term_domain", effects: bool = True,
          systems: tuple = SYSTEMS, base_tag: str | None = None) -> dict:
    import jiwer
    import sacrebleu
    d = corpus_dir(corpus)
    sents, words, doc_of = load_corpus(corpus)
    keep = select_docs(sents, doc_of, docs)
    out = {}
    for sname in systems:
        f = d / f"bias_{sname}_{tag}.jsonl"
        if f.exists():
            for k, r in resume(f).items():
                out.setdefault(k, {}).update({f"{sname}:{c}": v for c, v in r.items()
                                              if c.split("_")[0] in ("asr", "st", "mt", "mtg", "llm")})
            fb = d / f"bias_{sname}_{base_tag}.jsonl"
            if base_tag and fb.exists():  # no-glossary arms of another tag (identical decoding) as the baseline
                for k, r in resume(fb).items():
                    if k in out:
                        out[k].update({f"{sname}:{c}": v for c, v in r.items() if c.endswith("_none")
                                       and f"{sname}:{c}" not in out[k]})
    if not out:
        return {}
    cols = sorted({c for r in out.values() for c in r})
    cols = [c for c in cols if all(c in r for r in out.values())]
    df = load(corpus, "large-v3", termdef)
    df = df[[doc_of.get(s) in keep and (s, t) in out for s, t in zip(df.session, df.sent)]].copy()
    te = json.loads((J0 / "term_en.json").read_text())
    keys = list(zip(df.session, df.sent))
    en = [LAB.stems(LAB.core(LAB.toks(te.get(t, "")))) for t in df.token]
    ok_en = df.y_st.notna().values
    for c in cols:
        if c.split(":")[1].startswith("asr_"):
            df[f"L_{c}"] = [int(LAB.norm(t) not in set(LAB.toks(out[k][c]))) for t, k in zip(df.token, keys)]
            # O_: exact loss that is not an orthographic near-miss either (Aston for Ashton is kept), the rule
            # of the corrected recognition judge -> bias effect on losses of the WORD, not of its spelling
            df[f"O_{c}"] = [int(l and not near_match(t, out[k][c])) for t, k, l in zip(df.token, keys, df[f"L_{c}"])]
        else:
            df[f"L_{c}"] = [int(not LAB.contains(LAB.stems(LAB.toks(out[k][c])), e)) if ok and e else np.nan
                            for k, e, ok in zip(keys, en, ok_en)]
    res = {"corpus": corpus, "tag": tag, "docs": docs, "termdef": termdef, "n_units": int(len(df)),
           "n_sent": len({k for k in out if doc_of.get(k[0]) in keep}), "arms": {}}
    ref_s = {(s["session"], s["sent"]): s for s in sents}
    skeys = [k for k in out if doc_of.get(k[0]) in keep]
    gold = {k: " ".join(LAB.toks(CAS.gold_text(words[k]))) or "x" for k in skeys}
    for c in cols:
        r = {"loss": float(df[f"L_{c}"].mean()), "n": int(df[f"L_{c}"].notna().sum())}
        if c.split(":")[1].startswith("asr_"):
            r["wer"] = float(jiwer.wer([gold[k] for k in skeys], [" ".join(LAB.toks(out[k][c])) or "x" for k in skeys]))
        elif corpus != "epic" and "ref_en" in ref_s[skeys[0]]:
            hyp, ref = [out[k][c] for k in skeys], [ref_s[k]["ref_en"] for k in skeys]
            r["bleu"] = sacrebleu.corpus_bleu(hyp, [ref]).score
            r["chrf"] = sacrebleu.corpus_chrf(hyp, [ref]).score
        b = baseline(c)
        own = f"{c.split(':')[0]}:{_base(c.split(':', 1)[1])}"
        if own != c and own in cols:  # a run that carries its own no-glossary arm is compared with it
            b = own
        if f"O_{c}" in df:
            r["loss_orth"] = float(df[f"O_{c}"].mean())
        if b in cols and f"O_{c}" in df and f"O_{b}" in df:
            oa, ob = df[f"O_{b}"].values.astype(int), df[f"O_{c}"].values.astype(int)
            r.update({"loss_orth_base": float(oa.mean()), "delta_orth": float(ob.mean() - oa.mean()),
                      "rescue_orth": float(((oa == 1) & (ob == 0)).sum() / max(1, (oa == 1).sum())),
                      "mcnemar_p_orth": mcnemar(oa, ob)})
        if b in cols:
            m = df[f"L_{c}"].notna() & df[f"L_{b}"].notna()
            a_, b_ = df.loc[m, f"L_{b}"].values.astype(int), df.loc[m, f"L_{c}"].values.astype(int)
            r.update({"baseline": b, "loss_base": float(a_.mean()),
                      "rescue": float(((a_ == 1) & (b_ == 0)).sum() / max(1, (a_ == 1).sum())),
                      "harm": float(((a_ == 0) & (b_ == 1)).sum() / max(1, (a_ == 0).sum())),
                      "delta": float(b_.mean() - a_.mean()), "mcnemar_p": mcnemar(a_, b_),
                      "delta_ci": cluster_ci(a_, b_, df.loc[m, "speaker_id"].values)})
            src = chosen_source("base" if c.split(":")[0].removesuffix("prompt").endswith("base") else "large-v3")
            if effects and c.split("_")[-1] in ("oracle", src, "prep") and a_.sum() >= 30:
                r["e1_base"] = e1(df[m], f"L_{b}", CORE)
                r["e1_bias"] = e1(df[m], f"L_{c}", CORE)
                lost = df[m & (df[f"L_{b}"] == 1)].copy()
                lost["not_rescued"] = lost[f"L_{c}"]
                if lost.not_rescued.nunique() == 2 and len(lost) >= 100:
                    r["e1_not_rescued"] = e1(lost, "not_rescued", CORE)
        res["arms"][c] = r
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--docs", default="eval")
    ap.add_argument("--corpora", default="epic,europarlst_full,covost2_all")
    ap.add_argument("--termdef", default="term_domain")
    ap.add_argument("--systems", default=",".join(SYSTEMS), help="subset (one report per system for partial runs)")
    ap.add_argument("--base-tag", default=None, help="take the *_none arms from this tag (weight-sensitivity runs)")
    a = ap.parse_args()
    rep = {"generated": datetime.now().isoformat(timespec="seconds"), "results": []}
    for c in a.corpora.split(","):
        r = score(c, a.tag, a.docs, a.termdef, systems=tuple(a.systems.split(",")), base_tag=a.base_tag)
        if not r:
            continue
        rep["results"].append(r)
        print(f"== {c} ({r['n_units']} units, {r['n_sent']} sentences)")
        for col, x in r["arms"].items():
            q = " ".join(f"{k}={x[k]:.3f}" for k in ("loss", "rescue", "harm", "delta") if k in x)
            q += f" p={x['mcnemar_p']:.2g}" if "mcnemar_p" in x else ""
            q += f" | orth: loss={x['loss_orth']:.3f}" if "loss_orth" in x else ""
            q += f" delta={x['delta_orth']:+.3f} p={x['mcnemar_p_orth']:.2g}" if "mcnemar_p_orth" in x else ""
            q += " " + " ".join(f"{k}={x[k]:.2f}" for k in ("wer", "bleu", "chrf") if k in x)
            print(f"   {col:24s} {q}")
    # Holm over the whole matrix of this report (every biased arm of every system and corpus = one family)
    fam = [(r, c) for r in rep["results"] for c, x in r["arms"].items() if "mcnemar_p" in x]
    order = sorted(range(len(fam)), key=lambda i: fam[i][0]["arms"][fam[i][1]]["mcnemar_p"])
    run = 0.0
    for k, i in enumerate(order):
        r, c = fam[i]
        run = max(run, min(1.0, (len(fam) - k) * r["arms"][c]["mcnemar_p"]))
        r["arms"][c]["mcnemar_p_holm"] = run
    rep["holm_family_size"] = len(fam)
    famo = [(r, c) for r in rep["results"] for c, x in r["arms"].items() if "mcnemar_p_orth" in x]
    order, run = sorted(range(len(famo)), key=lambda i: famo[i][0]["arms"][famo[i][1]]["mcnemar_p_orth"]), 0.0
    for k, i in enumerate(order):  # same Holm, separate family, for the spelling-tolerant recognition metric
        r, c = famo[i]
        run = max(run, min(1.0, (len(famo) - k) * r["arms"][c]["mcnemar_p_orth"]))
        r["arms"][c]["mcnemar_p_orth_holm"] = run
    print(f"Holm family: {len(fam)} biased arms; significant after Holm (p<0.05):")
    for r, c in fam:
        x = r["arms"][c]
        if x["mcnemar_p_holm"] < 0.05:
            print(f"   {r['corpus']:16s} {c:26s} delta={x['delta']:+.4f} rescue={x['rescue']:.3f} harm={x['harm']:.3f} "
                  f"p_holm={x['mcnemar_p_holm']:.2g}")
    OUT.mkdir(parents=True, exist_ok=True)
    sx = "" if a.systems == ",".join(SYSTEMS) else "_" + a.systems.replace(",", "+")
    f = OUT / f"eval_{a.tag}{sx}_{a.docs}_{a.termdef}_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    f.write_text(json.dumps(rep, indent=1))
    print("wrote", f.relative_to(REPO))
    return 0


if __name__ == "__main__":
    sys.exit(main())
