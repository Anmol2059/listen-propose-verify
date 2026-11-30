"""exp62 -- reference audit: was a "lost" domain term said at all?

Term loss is scored against a reference: EPIC = verbatim transcript, Europarl-ST = edited official record of the
Parliament (non-verbatim), CoVoST = the sentence the speaker was asked to read. A term the reference holds but the
speaker did not say (address formula re-inserted, "la ONU" written out as "las Naciones Unidas", a skipped word)
is counted as a recognition loss by every metric. Training-free audit with the outputs we already have:

  witnesses W7 (all corpora): Whisper large-v3 (none, oracle logit bias), Whisper base (none), large-v3 and base
      with the oracle glossary as decoder PROMPT, SeamlessM4T v2 ASR (none, oracle bias). Five of the seven are
      handed the term itself.
  extra witnesses (robustness, where complete): Whisper small/medium/turbo (none + oracle prompt, tag night),
      wav2vec2 XLS-R CTC (EPIC; a different model family, character level).

Per MAIN domain-term unit (exp60 term_domain), on large-v3 without glossary:
  kept            term form in the hypothesis
  spelling        exact form missing but an orthographic near-miss present (orth_fix.near_match, tau 80)
  recoverable     missing for large-v3, produced (exact or near) by at least one witness -> said, model error
  unheard_seg     missed by EVERY witness and the whole segment does not match (best witness shares < 30 % of
                  the gold words): segmentation / alignment / hallucination
  unheard_local   missed by EVERY witness inside a segment that otherwise matches -> candidate "not said as
                  written" (speaker deviation from the reference, or a word no system can hear)
"unheard" is a heuristic (Whisper-family models can share a failure); a blind listening sample (listen.py) measures
how often it is right.

    venv/bin/python experiments/exp62_reference_audit/audit.py [corpora]
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/exp61_bias_matrix"))
sys.path.insert(0, str(REPO / "experiments/exp58_journal_judge"))
sys.path.insert(0, str(REPO / "experiments/exp59_journal_scale"))
from common import CAS, LAB, corpus_dir, load_corpus, resume  # noqa: E402
from orth_fix import near_match  # noqa: E402
from replicate import load  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
CORPORA = ["epic", "europarlst_full", "covost2_all"]
W7 = {"whisper": ["asr_none", "asr_oracle"], "whisperbase": ["asr_none"], "whisperprompt": ["asr_oracle"],
      "whisperbaseprompt": ["asr_oracle"], "seamless": ["asr_none", "asr_oracle"]}
EXTRA = {f"whisper{s}prompt": ("night", ["asr_none", "asr_oracle"]) for s in ("small", "medium", "large-v3-turbo")}
CASC = {"ctc": "cascade_w2v-xlsr-es.jsonl"}
GLOSSARY_ARMS = {"whisper:asr_oracle", "whisperprompt:asr_oracle", "whisperbaseprompt:asr_oracle",
                 "seamless:asr_oracle"} | {f"{s}:asr_oracle" for s in EXTRA}
SEG_MIN = 0.30


def witnesses(corpus: str) -> tuple[dict, list, list]:
    """{(session, sent): {col: text}}, W7 columns, extra columns (complete files only)"""
    d = corpus_dir(corpus)
    out: dict = {}
    for s, cols in W7.items():
        for k, r in resume(d / f"bias_{s}_main.jsonl").items():
            out.setdefault(k, {}).update({f"{s}:{c}": r[c] for c in cols if c in r})
    w7 = sorted({c for r in out.values() for c in r})
    keys = {k for k, r in out.items() if all(c in r for c in w7)}
    extra = []
    for s, (tag, cols) in EXTRA.items():
        f = d / f"bias_{s}_{tag}.jsonl"
        rows = resume(f)
        if rows and keys <= set(rows):
            for k in keys:
                out[k].update({f"{s}:{c}": rows[k][c] for c in cols})
            extra += [f"{s}:{c}" for c in cols]
    for s, fn in CASC.items():
        rows = resume(d / fn)
        if rows and keys <= set(rows):
            for k in keys:
                out[k][f"{s}:asr"] = rows[k]["asr"]
            extra.append(f"{s}:asr")
    return {k: out[k] for k in keys}, w7, extra


def missed(term: str, text: str) -> bool:
    return LAB.norm(term) not in set(LAB.toks(text)) and not near_match(term, text)


def audit(corpus: str) -> tuple[pd.DataFrame, dict]:
    sents, words, doc_of = load_corpus(corpus)
    hyp, w7, extra = witnesses(corpus)
    df = load(corpus, "large-v3", "term_domain")
    df = df[[(s, n) in hyp for s, n in zip(df.session, df.sent)]].copy()
    keys = list(zip(df.session, df.sent))
    v3 = [hyp[k]["whisper:asr_none"] for k in keys]
    df["lost_exact"] = [int(LAB.norm(t) not in set(LAB.toks(h))) for t, h in zip(df.token, v3)]
    df["lost_orth"] = [int(e and not near_match(t, h)) for t, h, e in zip(df.token, v3, df.lost_exact)]
    gold = {k: set(LAB.toks(CAS.gold_text(words[k]))) for k in set(keys)}
    best = {k: max(len(gold[k] & set(LAB.toks(v))) / max(1, len(gold[k])) for c, v in hyp[k].items() if c in w7)
            for k in set(keys)}
    df["seg_overlap"] = [best[k] for k in keys]
    for name, cols in (("w7", w7), ("ext", w7 + extra), ("nogloss", [c for c in w7 if c not in GLOSSARY_ARMS]),
                       ("noseam", [c for c in w7 if not c.startswith("seamless:")])):
        df[f"cons_{name}"] = [int(l and all(missed(t, hyp[k][c]) for c in cols))
                              for t, k, l in zip(df.token, keys, df.lost_orth)]
    # leave-one-out consensus per glossary arm (that arm's own output excluded), for unbiased rescue estimates
    for arm in sorted(GLOSSARY_ARMS & set(w7)):
        cols = [c for c in w7 if c != arm]
        df[f"loo_{arm}"] = [int(l and all(missed(t, hyp[k][c]) for c in cols))
                            for t, k, l in zip(df.token, keys, df.lost_orth)]
        df[f"hyp_lost_{arm}"] = [int(missed(t, hyp[k][arm])) for t, k in zip(df.token, keys)]
    # terms produced ONLY by Seamless (trained on parliament data) while every Whisper arm misses them
    df["seamless_only"] = ((df.cons_noseam == 1) & (df.cons_w7 == 0)).astype(int)
    cat = np.where(df.lost_exact == 0, "kept", np.where(df.lost_orth == 0, "spelling",
                   np.where(df.cons_w7 == 0, "recoverable",
                            np.where(df.seg_overlap < SEG_MIN, "unheard_seg", "unheard_local"))))
    df["category"] = cat
    df["doc"] = [doc_of.get(s) for s in df.session]
    info = {"w7": w7, "extra": extra, "n_sent": len(hyp)}
    return df, info


def speaker_heterogeneity(df: pd.DataFrame, flag: str, nperm: int = 2000, min_units: int = 10) -> dict:
    """Do speakers differ in how often their terms are unheard? chi2 of speaker x flag vs label permutation"""
    d = df[df.groupby("speaker_id").speaker_id.transform("size") >= min_units]
    if d[flag].sum() < 5 or d.speaker_id.nunique() < 5:
        return {}
    y, g = d[flag].to_numpy(), pd.factorize(d.speaker_id)[0]

    def chi2(v):
        n, k = np.bincount(g), np.bincount(g, weights=v)
        e = n * v.mean()
        return float((((k - e) ** 2) / np.maximum(e, 1e-9)).sum())
    obs = chi2(y.astype(float))
    rng = np.random.default_rng(0)
    perm = [chi2(rng.permutation(y).astype(float)) for _ in range(nperm)]
    rates = d.groupby("speaker_id")[flag].mean()
    return {"n_speakers": int(len(rates)), "chi2": obs, "p_perm": float((1 + sum(p >= obs for p in perm)) / (1 + nperm)),
            "rate_p10": float(rates.quantile(.1)), "rate_p50": float(rates.median()), "rate_p90": float(rates.quantile(.9))}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rep = {"generated": datetime.now().isoformat(timespec="seconds"), "corpora": {}}
    for corpus in sys.argv[1:] or CORPORA:
        df, info = audit(corpus)
        df.drop(columns=[c for c in df.columns if c.startswith(("w_", "c_", "z_"))]).to_parquet(
            OUT / f"audit_{corpus}.parquet")
        lost = df[df.lost_orth == 1]
        sh = df.category.value_counts(normalize=True).to_dict()
        r = {**info, "n_units": int(len(df)), "share_of_units": sh,
             "loss_exact": float(df.lost_exact.mean()), "loss_orth": float(df.lost_orth.mean()),
             "loss_audited": float((df.category == "recoverable").mean()),
             "unheard_share_of_orth_loss_w7": float(lost.cons_w7.mean()) if len(lost) else None,
             "unheard_share_of_orth_loss_ext": float(lost.cons_ext.mean()) if len(lost) else None,
             "unheard_share_of_orth_loss_nogloss": float(lost.cons_nogloss.mean()) if len(lost) else None,
             "unheard_share_of_orth_loss_noseamless": float(lost.cons_noseam.mean()) if len(lost) else None,
             "seamless_only_share_of_orth_loss": float(lost.seamless_only.mean()) if len(lost) else None,
             "top_unheard_local": Counter(df[df.category == "unheard_local"].token.str.lower()).most_common(25),
             "unheard_propn_share": float(df[df.cons_w7 == 1].lex_propn.mean()) if df.cons_w7.sum() else None,
             "recoverable_propn_share": float(df[df.category == "recoverable"].lex_propn.mean()),
             "speaker_heterogeneity_unheard_local": speaker_heterogeneity(
                 df.assign(f=(df.category == "unheard_local").astype(int)), "f")}
        # English side: translation losses whose source term was never heard
        if "y_st" in df:
            st = df[df.y_st == 1]
            r["st_loss_share_unheard"] = float(st.cons_w7.mean()) if len(st) else None
            r["st_loss_share_spelling"] = float((st.category == "spelling").mean()) if len(st) else None
        rep["corpora"][corpus] = r
        print(f"{corpus}: n={len(df)} witnesses W7={len(info['w7'])} extra={info['extra']}", flush=True)
        print(f"   loss exact {r['loss_exact']:.3f}  orth {r['loss_orth']:.3f}  audited (recoverable) "
              f"{r['loss_audited']:.3f}", flush=True)
        print(f"   of orth loss unheard: W7 {r['unheard_share_of_orth_loss_w7']:.2f}  +extra "
              f"{r['unheard_share_of_orth_loss_ext']:.2f}  no-glossary witnesses only "
              f"{r['unheard_share_of_orth_loss_nogloss']:.2f}", flush=True)
        print(f"   without Seamless as witness: unheard {r['unheard_share_of_orth_loss_noseamless']:.2f}; produced by "
              f"Seamless only {r['seamless_only_share_of_orth_loss']:.2f} of orth loss", flush=True)
        print("   categories", {k: round(v, 3) for k, v in sh.items()}, flush=True)
        print("   speakers", r["speaker_heterogeneity_unheard_local"], flush=True)
        if "st_loss_share_unheard" in r:
            print(f"   translation losses: unheard source {r['st_loss_share_unheard']:.2f}, "
                  f"spelling-only source {r['st_loss_share_spelling']:.2f}", flush=True)
        print("   top unheard_local", r["top_unheard_local"][:15], flush=True)
    f = OUT / f"audit_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    f.write_text(json.dumps(rep, indent=1, default=str))
    print("wrote", f.relative_to(REPO))
    return 0


if __name__ == "__main__":
    sys.exit(main())
