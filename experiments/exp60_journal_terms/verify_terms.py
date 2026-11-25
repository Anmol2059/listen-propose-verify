"""exp60 -- LLM verification of the statistical term candidates (MAIN definition).

For every document, Qwen2.5-32B-Instruct (greedy) reads the gold transcript
and the document's statistical candidates (term_key word types: key in the
domain corpus or rare in general Spanish) and returns those that are domain
terms. term_domain = term_key AND verified. One call per document, so the
verifier sees each candidate in context. Validated against blind human labels
(verify_validation/), see JOURNAL_CHECKLIST.md.

Long documents are split into passages (<= 5,000 characters, <= 80 candidates
first seen in the passage), so each candidate is judged next to its context.
Writes data/journal/<corpus>/verified_terms.json {doc#passage: [type, ...]} (resumable)
and term_domain in terms.parquet.

    venv/bin/python experiments/exp60_journal_terms/verify_terms.py epic europarlst_full covost2_all
    (needs both thau06 GPUs; or --mark to only write term_domain from the json)
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/exp60_journal_terms"))
from terms import doc_map, norm  # noqa: E402

J = REPO / "data/journal"
import os
MODEL = os.environ.get("VERIFY_MODEL", "Qwen/Qwen2.5-32B-Instruct")
MAXCH, MAXC = 5000, 80

# v2 (2026-11-24 23:30): v1 (open "domain term" definition) agreed with blind human labels at
# kappa 0.44 (precision 0.46, recall 0.97): it accepted everyday political vocabulary.
# v2 restricts T to proper names and terms of art and adds a newspaper-reader test.
# Validated on a FRESH blind sample (verify_validation/), not the one that exposed v1.
PROMPT = """You are a terminologist preparing a glossary for professional translators and interpreters.

Below is {what}, followed by candidate words that occur in it. Classify EVERY candidate as T or G.

T (glossary term) only if the word, as used here, is
 (a) a proper name: person, place, organisation, institution, named programme, law, treaty, agreement, product; or
 (b) a term of art: technical, legal, scientific, economic or institutional vocabulary with a specialised meaning in a field, which a translator must render with a fixed, precise equivalent (e.g. "codecisión", "subsidiariedad", "comitología", "monocasco", "trasvase", "biomasa", "arancel"), including a word that is part of a fixed technical expression (e.g. "pesquera" in "política pesquera común", "clasificación" in "sociedades de clasificación").
G (general word) for everything else, including the general vocabulary of politics, economics and public life that newspapers use every day ("gobierno", "ley", "votación", "ciudadano", "mercado", "programa", "reunión", "objetivo", "medida", "acuerdo", "crisis", "económico", "social", "internacional", "nacional"), and ordinary verbs, adjectives and abstract nouns.
Test: if any educated newspaper reader knows the word in the sense used here, it is G.

Text:
\"\"\"{text}\"\"\"

Candidates: {cands}

Return JSON only, one entry per candidate, copied exactly: {{"labels": {{"candidate": "T or G", ...}}}}"""

WHAT = {"epic": "the transcript of a speech in the European Parliament (Spanish)",
        "europarlst_full": "the transcript of a speech in the European Parliament (Spanish)",
        "covost": "a set of unrelated sentences read aloud, mostly from encyclopedic texts (Spanish)"}


def safe_p2p():
    spec = importlib.util.spec_from_file_location("j58", REPO / "experiments/exp58_journal_judge/run.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m._safe_p2p()


def parse(s: str) -> list[str] | None:
    """candidates labelled T; None if the answer does not parse"""
    m = re.search(r"\{.*\}", s or "", re.S)
    try:
        lab = json.loads(m.group(0)).get("labels", {}) if m else None
    except (json.JSONDecodeError, AttributeError):
        return None
    if not isinstance(lab, dict):
        return None
    return [str(k) for k, v in lab.items() if str(v).strip().upper().startswith("T")]


def candidates(d: Path, corpus: str):
    doc_of = doc_map(d, corpus)
    t = pd.read_parquet(d / "terms.parquet")
    cand = defaultdict(dict)  # doc -> norm -> surface (first seen)
    for s, tok, k in zip(t.session, t.token, t.term_key):
        if k and s in doc_of:
            cand[doc_of[s]].setdefault(norm(tok), tok.lower())
    sents = defaultdict(list)
    for s in map(json.loads, (d / "epic_sentences.jsonl").open()):
        if s["side"] == "speaker" and s["session"] in doc_of:
            sents[doc_of[s["session"]]].append((s["session"], s["sent"], s["text"]))
    # items: (doc, passage of <= MAXCH chars, <= MAXC candidates first seen in it)
    items = {}
    for doc, ss in sents.items():
        left = dict(cand.get(doc, {}))
        passages, cur = [], ""
        for _, _, x in sorted(ss):
            if cur and len(cur) + len(x) > MAXCH:
                passages.append(cur)
                cur = ""
            cur = (cur + " " + x).strip()
        passages.append(cur)
        n = 0
        for ptxt in passages:
            here = {norm(w) for w in re.findall(r"\w+", ptxt)}
            got = [left.pop(w) for w in list(left) if w in here]
            for j in range(0, len(got), MAXC):
                items[f"{doc}#{n}"] = (doc, ptxt, got[j:j + MAXC])
                n += 1
    return doc_of, t, cand, items


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    mark_only = "--mark" in sys.argv
    model = tok = None
    for corpus in args or ["epic", "europarlst_full", "covost2_all"]:
        d = J if corpus == "epic" else J / corpus
        doc_of, t, cand, items = candidates(d, corpus)
        out = d / "verified_terms.json"
        done = json.loads(out.read_text()) if out.exists() else {}
        todo = [k for k in items if k not in done]
        print(f"{corpus}: {len(cand)} documents, {len(items)} passages, {len(todo)} to verify", flush=True)
        if todo and not mark_only:
            if model is None:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer
                safe_p2p()
                tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
                model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="auto").eval()
            import torch
            what = WHAT["covost" if corpus.startswith("covost2") else corpus]
            bs = int(os.environ.get("VERIFY_BS", "12"))  # 6 for EPIC (long passages), 12 after
            for i in range(0, len(todo), bs):
                b = todo[i:i + bs]
                prompts = [PROMPT.format(what=what, text=items[k][1],
                                         cands=json.dumps(sorted(items[k][2]), ensure_ascii=False)) for k in b]
                def run(ps):
                    enc = tok([tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                                       add_generation_prompt=True) for p in ps],
                              return_tensors="pt", padding=True).to(model.device)
                    try:
                        with torch.inference_mode():
                            g = model.generate(**enc, max_new_tokens=1200, do_sample=False)
                    except torch.cuda.OutOfMemoryError:
                        if len(ps) == 1:
                            raise
                        torch.cuda.empty_cache()
                        h = len(ps) // 2  # halve the batch instead of crashing
                        return run(ps[:h]) + run(ps[h:])
                    return tok.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
                for k, row in zip(b, run(prompts)):
                    got = parse(row)
                    ok = {norm(x) for x in items[k][2]}
                    done[k] = sorted({norm(x) for x in got} & ok) if got is not None else None
                out.write_text(json.dumps(done, ensure_ascii=False))
                print(f"  {min(i + bs, len(todo))}/{len(todo)}", flush=True)
        ver = defaultdict(set)
        for k, v in done.items():
            ver[k.split("#")[0]] |= set(v or [])
        t["term_domain"] = [bool(k) and norm(tok_) in ver.get(doc_of.get(s), set())
                            for s, tok_, k in zip(t.session, t.token, t.term_key)]
        t.to_parquet(d / "terms.parquet")
        bad = sum(v is None for v in done.values())
        print(f"{corpus}: term_domain units {int(t.term_domain.sum())} ({t.term_domain.mean():.3f}) of term_key "
              f"{int(t.term_key.sum())}; unparsed documents {bad}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
