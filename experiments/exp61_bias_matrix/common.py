"""exp61 -- shared pieces of the training-free glossary-biasing matrix.

Documents, sentences and their audio chunks are exactly those of the cascade
(exp51 chunks_for_sentence). Glossaries per document:
  oracle : the verified domain terms of the document (exp60 term_domain), gold
  sugd / tfidf / llm / fused : the ICASSP paper's discovery lists (ASR-based)
  prep   : statistical preparation glossary (other sittings' records, retrieved by the first pass)
Spanish forms bias recognition; English forms (isolated NLLB translation,
content core, data/journal/term_en.json) bias translation.

The bias is the same mechanism in every decoder: a uniform logit bonus w on the
token sequences of each glossary entry and its case/space variants
(transformers SequenceBiasLogitsProcessor). w is calibrated per decoder on
CALIBRATION documents (20 EPIC speeches) with one rule (choose_w.py), and those
speeches are excluded from the EPIC evaluation.
"""
from __future__ import annotations

import importlib.util
import os
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
J0 = REPO / "data/journal"
sys.path.insert(0, str(REPO / "experiments/exp60_journal_terms"))
from terms import doc_map, norm  # noqa: E402,F401

SR = 16000
# Recognition front end of the cascade. ASR=base (env) runs the whole chain on Whisper base instead:
# discovery from base's own first pass (glossary_<g>_base.json), files bias_<system>base_<tag>.jsonl,
# w and source chosen for it by the same rule (results/chosen_w_base.json). Unset = large-v3, unchanged.
ASR = os.environ.get("ASR", "large-v3")
SFX = "" if ASR == "large-v3" else ASR
GSFX = f"_{SFX}" if SFX else ""
# prep: statistical preparation glossary from the other sittings (exp60 prep_terms.py); an extra realistic
# arm, not a candidate of the source selection (choose_w.py keeps its fixed list)
SOURCES = ("oracle", "sugd", "tfidf", "llm", "fused", "prep")
N_CAL = 20


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


LAB = _mod("lab53", REPO / "experiments/exp53_journal_labels/run.py")
CAS = _mod("cas51", REPO / "experiments/exp51_journal_cascade/run.py")


def corpus_dir(corpus: str) -> Path:
    return J0 if corpus == "epic" else J0 / corpus


def calibration_docs() -> list[str]:
    """20 EPIC speeches, fixed seed, used only to choose w."""
    sents = [s for s in map(json.loads, (J0 / "epic_sentences.jsonl").open()) if s["side"] == "speaker"]
    docs = sorted({s["session"] for s in sents})
    return sorted(random.Random(2026).sample(docs, N_CAL))


def load_corpus(corpus: str):
    """sentences (speaker side, ordered), words per sentence, doc_of"""
    d = corpus_dir(corpus)
    words = defaultdict(list)
    for l in (d / "epic_words.jsonl").open():
        r = json.loads(l)
        if r["side"] == "speaker":
            words[(r["session"], r["sent"])].append(r)
    sents = [s for s in map(json.loads, (d / "epic_sentences.jsonl").open()) if s["side"] == "speaker"]
    return sents, words, doc_map(d, corpus)


def glossaries(corpus: str, doc_of: dict) -> tuple[dict, dict]:
    """{source: {doc: sorted Spanish forms}}, {source: {doc: sorted English forms}}"""
    d = corpus_dir(corpus)
    te = json.loads((J0 / "term_en.json").read_text())
    es = {g: defaultdict(set) for g in SOURCES}
    u = pd.read_parquet(d / "units.parquet")
    t = pd.read_parquet(d / "terms.parquet")
    col = os.environ.get("ORACLE_COL", "term_domain")  # smoke tests only: term_key before verification
    m = t[col].values & ~t.foreign.values
    for s, tok in zip(u.session[m], u.token[m]):
        if s in doc_of:
            es["oracle"][doc_of[s]].add(tok)
    for g in SOURCES[1:]:
        f = d / f"glossary_{g}{GSFX}.json"
        if f.exists():
            for doc, v in json.loads(f.read_text()).items():
                es[g][doc] |= {str(x) for x in v if str(x).strip()}
    en = {g: defaultdict(set) for g in SOURCES}
    for g in SOURCES:
        for doc, v in es[g].items():
            for x in v:
                c = LAB.core(LAB.toks(te.get(x, "")))
                if c:
                    en[g][doc].add(" ".join(c))
    return ({g: {k: sorted(v) for k, v in x.items()} for g, x in es.items()},
            {g: {k: sorted(v) for k, v in x.items()} for g, x in en.items()})


def bias_proc(terms: list[str], w: float, tok):
    """SequenceBiasLogitsProcessor over each entry and its case/space variants."""
    from transformers import LogitsProcessorList, SequenceBiasLogitsProcessor
    sb = {}
    for t in terms:
        for v in {t, f" {t}", t.capitalize(), f" {t.capitalize()}", t.lower(), f" {t.lower()}"}:
            ids = tuple(tok.encode(v, add_special_tokens=False))
            # transformers rejects id 0 (Whisper's "!"): skip such variants; no EPIC/Europarl entry had one
            if ids and min(ids) > 0:
                sb[ids] = w
    if not sb or w == 0:
        return None
    return LogitsProcessorList([SequenceBiasLogitsProcessor(sequence_bias=[[list(k), v] for k, v in sb.items()])])


XCAL_N, SUB_FRAC = 20, 0.10


def select_docs(sents, doc_of, mode: str) -> set:
    """mode: cal (calibration speeches) | eval (everything else) | all
    | xcal    calibration-TRANSFER check: 20 random documents of a non-EPIC corpus (seed 2026); EPIC = cal
    | evalsub weight-sensitivity sample: EPIC = eval; other corpora = seeded 10% of the documents not in xcal"""
    docs = {doc_of[s["session"]] for s in sents}
    if mode == "all":
        return docs
    cal = set(calibration_docs())
    if mode in ("xcal", "evalsub"):
        if docs & cal:  # EPIC
            return {d for d in docs if (d in cal) == (mode == "xcal")}
        order = sorted(docs)
        random.Random(2026).shuffle(order)
        xcal = set(order[:XCAL_N])
        if mode == "xcal":
            return xcal
        rest = order[XCAL_N:]
        return set(rest[:max(1, round(SUB_FRAC * len(docs)))])
    return {d for d in docs if (d in cal) == (mode == "cal")}


def chosen_file(asr: str | None = None) -> Path:
    a = ASR if asr is None else asr
    return REPO / f"experiments/exp61_bias_matrix/results/chosen_w{'' if a == 'large-v3' else '_' + a}.json"


def chosen_source(asr: str | None = None) -> str:
    """realistic glossary source chosen on the calibration speeches (choose_w.py); fused before that"""
    f = chosen_file(asr)
    return json.loads(f.read_text()).get("source", "fused") if f.exists() else "fused"


def resume(path: Path) -> dict:
    return {(r["session"], r["sent"]): r for r in map(json.loads, path.open())} if path.exists() else {}
