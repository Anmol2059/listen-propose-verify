"""exp60 -- the ICASSP paper's other discovery methods, per document.

  TF-IDF : methods/discovery/tfidf/tfidf_extraction.extract_candidates on the
           document's first-pass ASR transcript (Whisper large-v3) against the
           other documents of the same corpus (top_n=20, 1-2 grams, sublinear tf),
           exactly the paper's baseline proposer
  fused  : reciprocal rank fusion (methods/discovery/fusion, k=60) of the SUGD
           and LLM-proposal lists, the paper's best combination, top 20

Run after sugd_terms.py and llm_terms.py. Writes glossary_tfidf.json,
glossary_fused.json and term_tfidf / term_fused in terms.parquet (a unit
matches if its form equals a proposed term or a word of a proposed bigram).

    venv/bin/python experiments/exp60_journal_terms/discovery_terms.py epic europarlst_full covost2_all
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments/exp60_journal_terms"))
from methods.discovery.fusion import reciprocal_rank_fusion  # noqa: E402
from methods.discovery.tfidf.tfidf_extraction import extract_candidates  # noqa: E402
from terms import doc_map, norm  # noqa: E402

J = REPO / "data/journal"
# ASR=base (env): discovery on Whisper base's own first pass -> glossary_<m>_base.json; terms.parquet untouched
import os  # noqa: E402
ASR = os.environ.get("ASR", "large-v3")
GSFX = "" if ASR == "large-v3" else f"_{ASR}"
TOP_N = 20


def mark(t: pd.DataFrame, doc_of: dict, gl: dict) -> list[bool]:
    gset = {doc: {norm(w) for x in v for w in x.split()} for doc, v in gl.items()}
    return [norm(tok) in gset.get(doc_of.get(s), set()) and not f
            for s, tok, f in zip(t.session, t.token, t.foreign)]


def main() -> int:
    for corpus in sys.argv[1:] or ["epic", "europarlst_full", "covost2_all"]:
        d = J if corpus == "epic" else J / corpus
        doc_of = doc_map(d, corpus)
        text = defaultdict(list)
        for c in sorted(map(json.loads, (d / f"cascade_{ASR}.jsonl").open()),
                        key=lambda c: (c["session"], c["sent"])):
            text[doc_of[c["session"]]].append(c["asr"])
        docs = list(text)
        full = [" ".join(text[k]) for k in docs]
        tf = {}
        for i, k in enumerate(docs):
            tf[k] = [w for w, _ in extract_candidates(full[i], full[:i] + full[i + 1:], top_n=TOP_N)]
        (d / f"glossary_tfidf{GSFX}.json").write_text(json.dumps(tf, ensure_ascii=False))
        sg = json.loads((d / f"glossary_sugd{GSFX}.json").read_text())
        ll = json.loads((d / f"glossary_llm{GSFX}.json").read_text())
        fu = {k: [w for w, _ in reciprocal_rank_fusion({"sugd": sg.get(k, []), "llm": ll.get(k, [])})][:TOP_N]
              for k in docs}
        (d / f"glossary_fused{GSFX}.json").write_text(json.dumps(fu, ensure_ascii=False))
        if GSFX:
            print(f"{corpus} [{ASR}]: {len(docs)} documents, TF-IDF and fused lists written", flush=True)
            continue
        t = pd.read_parquet(d / "terms.parquet")
        t["term_tfidf"] = mark(t, doc_of, tf)
        t["term_fused"] = mark(t, doc_of, fu)
        t.to_parquet(d / "terms.parquet")
        print(f"{corpus}: {len(docs)} documents; TF-IDF units {int(t.term_tfidf.sum())} ({t.term_tfidf.mean():.3f}), "
              f"fused units {int(t.term_fused.sum())} ({t.term_fused.mean():.3f})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
