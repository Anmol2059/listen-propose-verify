"""exp60 -- LLM-proposed term lists per document (the thesis's LLM proposal).

methods/discovery/llm_proposal/llm_proposal.propose_terms: Qwen2.5-1.5B-Instruct,
greedy, the thesis prompt, on the first-pass ASR transcript (Whisper large-v3,
from the cascade; no gold text). propose_terms reads at most 2,000 characters,
so a document's transcript is split into consecutive 2,000-character windows
and the proposals are pooled (first-seen order). The prompt's European
Parliament framing is kept for EPIC and Europarl-ST; for CoVoST 2 the topic
field says the sentences are read sentences on mixed topics. EPIC gets its agenda
title as the topic, as in the paper; Europarl-ST has no titles.

Document = speech (EPIC, Europarl-ST) or a block of 16 consecutive utterances
(CoVoST 2). Writes data/journal/<corpus>/glossary_llm.json and term_llm in
terms.parquet (a proposed single-word term, or a word of a proposed multiword
term, equals the unit's form). Resumable per document.

Normalisation (fix 2026-11-25): the 1.5B model often returns snake_case
("fondos_estructurales"), which the published extractor keeps verbatim and
which can never match speech; underscores are read as spaces and whitespace
collapsed (clean()), applied to stored and new proposals alike. The verbatim
output is kept in glossary_llm_raw.json. Nothing else is filtered (English
proposals such as "rule of law" stay: they are the method's own behaviour).

    CUDA_VISIBLE_DEVICES=0 venv/bin/python experiments/exp60_journal_terms/llm_terms.py epic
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
from terms import doc_map  # noqa: E402
from terms import norm  # noqa: E402

J = REPO / "data/journal"
# ASR=base (env): discovery on Whisper base's own first pass -> glossary_<m>_base.json; terms.parquet untouched
import os  # noqa: E402
ASR = os.environ.get("ASR", "large-v3")
GSFX = "" if ASR == "large-v3" else f"_{ASR}"
WIN = 2000


def clean(t) -> str:
    return " ".join(str(t).replace("_", " ").split())


def clean_list(v) -> list[str]:
    return list(dict.fromkeys(x for x in map(clean, v) if x))


def main() -> int:
    from methods.discovery.llm_proposal.llm_proposal import propose_terms
    for corpus in sys.argv[1:] or ["epic", "europarlst_full", "covost2_all"]:
        d = J if corpus == "epic" else J / corpus
        doc_of = doc_map(d, corpus)
        # topic: EPIC agenda title, as in the paper; Europarl-ST has none; CoVoST: mixed topics
        topics = {}
        if corpus == "epic":
            for s_ in map(json.loads, (d / "epic_sentences.jsonl").open()):
                if s_["side"] == "speaker" and s_.get("topic"):
                    topics[doc_of[s_["session"]]] = s_["topic"]
        default = ("read sentences from Common Voice on mixed topics (not a parliament session)"
                   if corpus.startswith("covost2") else "")
        text = defaultdict(list)
        for c in sorted(map(json.loads, (d / f"cascade_{ASR}.jsonl").open()),
                        key=lambda c: (c["session"], c["sent"])):
            text[doc_of[c["session"]]].append(c["asr"])
        out = d / f"glossary_llm{GSFX}.json"
        raw_f = d / f"glossary_llm_raw{GSFX}.json"
        if out.exists() and not raw_f.exists():
            raw_f.write_text(out.read_text())  # verbatim proposals, before clean()
        raw = json.loads(raw_f.read_text()) if raw_f.exists() else {}
        gl = {k: clean_list(v) for k, v in raw.items()}
        todo = [k for k in text if k not in gl]
        print(f"{corpus}: {len(text)} documents, {len(todo)} to do", flush=True)
        for i, doc in enumerate(todo):
            s = " ".join(text[doc])
            terms = []
            for j in range(0, max(1, len(s)), WIN):
                terms += propose_terms(s[j:j + WIN], topic=topics.get(doc, default))
            raw[doc] = list(dict.fromkeys(t for t in terms if t))
            gl[doc] = clean_list(raw[doc])
            if i % 20 == 0 or i == len(todo) - 1:
                raw_f.write_text(json.dumps(raw, ensure_ascii=False))
                out.write_text(json.dumps(gl, ensure_ascii=False))
                print(f"  {i + 1}/{len(todo)}", flush=True)
        raw_f.write_text(json.dumps(raw, ensure_ascii=False))
        out.write_text(json.dumps(gl, ensure_ascii=False))
        if GSFX:
            print(f"{corpus} [{ASR}]: {sum(map(len, gl.values())) / max(1, len(gl)):.1f} LLM terms/doc", flush=True)
            continue
        t = pd.read_parquet(d / "terms.parquet")
        gset = {doc: {norm(w) for x in v for w in x.split()} for doc, v in gl.items()}
        t["term_llm"] = [norm(tok) in gset.get(doc_of.get(s), set()) and not f
                         for s, tok, f in zip(t.session, t.token, t.foreign)]
        t.to_parquet(d / "terms.parquet")
        n = sum(map(len, gl.values()))
        print(f"{corpus}: {n / max(1, len(gl)):.1f} LLM terms/doc, units matched {int(t.term_llm.sum())} "
              f"({t.term_llm.mean():.3f}); overlap with rare_main {int((t.term_llm & t.rare_main).sum())}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
