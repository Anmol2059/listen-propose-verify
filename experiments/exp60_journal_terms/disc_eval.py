"""exp60 -- how well do the paper's discovery methods find the domain terms?

Per corpus, against the MAIN domain terms (term_domain: statistical candidate
verified by the LLM), at the level of word types per document:
  precision  share of a method's proposals (single words of its list that occur
             in the document's gold transcript) that are domain terms
  recall     share of the document's domain-term types the method proposes
  coverage of loss: share of LOST domain-term units (y_asr, judged y_asr_sem)
             whose type the method proposed -- what a glossary from that method
             could at best rescue
Methods: SUGD (uncertainty), TF-IDF, LLM proposal, SUGD+LLM fusion, the preparation
glossary (prep_terms.py), and the
statistical candidates alone (term_key) for reference. Macro-averaged over
documents, with a document bootstrap 95% CI.

    venv/bin/python experiments/exp60_journal_terms/disc_eval.py epic europarlst_full covost2_all
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/exp60_journal_terms"))
from terms import doc_map, norm  # noqa: E402

J = REPO / "data/journal"
OUT = REPO / "experiments/exp60_journal_terms/results"
# ASR=base (env): the Whisper-base discovery lists against Whisper base's own losses
import os  # noqa: E402
ASR = os.environ.get("ASR", "large-v3")
GSFX = "" if ASR == "large-v3" else f"_{ASR}"
METHODS = ("sugd", "tfidf", "llm", "fused", "prep")


def ci(x, n=1000, seed=0):
    x = np.asarray([v for v in x if v == v])
    if not len(x):
        return [np.nan, np.nan, np.nan]
    r = np.random.default_rng(seed)
    b = [r.choice(x, len(x)).mean() for _ in range(n)]
    return [float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def doc_ci(hit, docs, n=1000, seed=0):
    """95% document-cluster bootstrap CI of a share over units"""
    df = pd.DataFrame({"h": hit, "d": docs}).groupby("d").h.agg(["sum", "count"])
    r = np.random.default_rng(seed)
    k = [r.integers(0, len(df), len(df)) for _ in range(n)]
    bs = [df["sum"].values[i].sum() / df["count"].values[i].sum() for i in k]
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def mcnemar(a, b) -> float:
    from scipy.stats import binomtest
    r, h = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    return float(binomtest(r, r + h, 0.5).pvalue) if r + h else 1.0


def main() -> int:
    rep = {"generated": datetime.now().isoformat(timespec="seconds"), "asr": ASR, "corpora": {}}
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("corpora", nargs="*", default=["epic", "europarlst_full", "covost2_all"])
    ap.add_argument("--termdef", default="term_domain",
                    help="target units; rare_main = corpus-independent sensitivity (Zipf<4, no keyness, no LLM)")
    a = ap.parse_args()
    rep["termdef"] = a.termdef
    for corpus in a.corpora:
        d = J if corpus == "epic" else J / corpus
        doc_of = doc_map(d, corpus)
        t = pd.read_parquet(d / "terms.parquet")
        t["doc"] = t.session.map(doc_of)
        t["n"] = t.token.map(norm)
        tab = pd.read_parquet(d / f"table_{ASR}.parquet")[["session", "idx", "y_asr"]]
        tab["idx"] = tab["idx"].astype(t["idx"].dtype)
        t = t.merge(tab, on=["session", "idx"], how="left")
        sem = d / f"sem_labels_{ASR}.parquet"
        if sem.exists():
            s = pd.read_parquet(sem)
            if "y_asr_sem" in s:
                s["idx"] = s["idx"].astype(t["idx"].dtype)
                t = t.merge(s[["session", "idx", "y_asr_sem"]], on=["session", "idx"], how="left")
        dom = t[t[a.termdef] & ~t.foreign]
        dtypes = dom.groupby("doc").n.agg(set).to_dict()
        words = t.groupby("doc").n.agg(set).to_dict()  # content-word types of the gold transcript
        res = {"n_docs": len(words), "domain_units": int(len(dom)),
               "domain_types_per_doc": float(np.mean([len(v) for v in dtypes.values()])) if dtypes else 0.0}
        lists = {m: json.loads((d / f"glossary_{m}{GSFX}.json").read_text()) for m in METHODS
                 if (d / f"glossary_{m}{GSFX}.json").exists()}
        hits = {}
        lists["statistical"] = t[t.term_key].groupby("doc").n.agg(lambda v: sorted(set(v))).to_dict()
        for m, gl in lists.items():
            P, R = [], []
            prop = {}
            for doc in words:
                g = {norm(w) for x in gl.get(doc, []) for w in str(x).split()} & words[doc]
                prop[doc] = g
                dt = dtypes.get(doc, set())
                if g:
                    P.append(len(g & dt) / len(g))
                if dt:
                    R.append(len(g & dt) / len(dt))
            cov = {}
            for y in ("y_asr", "y_asr_sem"):
                if y in dom:
                    lost = dom[dom[y] == 1]
                    hit = np.array([n in prop.get(doc, set()) for doc, n in zip(lost.doc, lost.n)], int)
                    hits.setdefault(y, {})[m] = hit
                    cov[y] = {"lost": int(len(lost)), "covered": float(hit.mean()) if len(lost) else np.nan,
                              "ci": doc_ci(hit, lost.doc.values) if len(lost) else [np.nan, np.nan]}
            res[m] = {"precision": ci(P), "recall": ci(R),
                      "proposals_in_text_per_doc": float(np.mean([len(v) for v in prop.values()])),
                      "loss_coverage": cov}
            print(f"{corpus:16s} {m:12s} P={res[m]['precision'][0]:.3f} R={res[m]['recall'][0]:.3f} "
                  f"in-text/doc={res[m]['proposals_in_text_per_doc']:.1f} "
                  + " ".join(f"cover[{y}]={v['covered']:.2f} (n={v['lost']})" for y, v in cov.items()), flush=True)
        # paired comparison on the same lost units: prep vs every transcript-based method (exact McNemar)
        for y, h in hits.items():
            if "prep" in h:
                res.setdefault("prep_vs", {})[y] = {
                    m: {"prep_only": int(((h["prep"] == 1) & (v == 0)).sum()), "other_only": int(((h["prep"] == 0) & (v == 1)).sum()),
                        "p": mcnemar(h["prep"], v)} for m, v in h.items() if m not in ("prep", "statistical")}
                print(f"{corpus:16s} prep vs [{y}]: " + " ".join(f"{m} +{x['prep_only']}/-{x['other_only']} p={x['p']:.2g}"
                                                                 for m, x in res["prep_vs"][y].items()), flush=True)
        rep["corpora"][corpus] = res
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"disc_eval{GSFX}{'' if a.termdef == 'term_domain' else '_' + a.termdef}_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    f.write_text(json.dumps(rep, indent=1))
    print("wrote", f.relative_to(REPO))
    return 0


if __name__ == "__main__":
    sys.exit(main())
