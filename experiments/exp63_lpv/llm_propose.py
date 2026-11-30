"""exp63 LPV proposer: Qwen2.5-7B-Instruct reads the LISTENER's transcript (chunks of up to 8 consecutive sentences
of a document) and names the words that look like garbled proper names / acronyms / terms, with a corrected form.
Its proposals are only candidates: the acoustic verifier decides (trace.py). No gold text is shown to the model.

Writes <corpus dir>/lpv_llm_<listener>.jsonl {session, sent, cands: [single words], pairs: [[wrong, right]]}.

    CUDA_VISIBLE_DEVICES=0 venv/bin/python experiments/exp63_lpv/llm_propose.py --corpus epic --listener base
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lpv_core import LAB, corpus_dir, load_corpus, resume  # noqa: E402
from trace import hypotheses  # noqa: E402

MODEL = os.environ.get("LPV_LLM", "Qwen/Qwen2.5-7B-Instruct")
CHUNK = 8
CTX = {"epic": "a speech in the European Parliament", "europarlst_full": "a speech in the European Parliament",
       "covost2_all": "sentences read aloud (unrelated to each other)"}


def prompt(lines: list[str], corpus: str) -> str:
    body = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(lines))
    return (f"Below is an automatic speech-recognition transcript of {CTX[corpus]} in Spanish, one numbered line per "
            "sentence. The recogniser often garbles proper names (people, places, organisations), acronyms and "
            "technical or institutional terms, writing a similar-sounding wrong word. For every word or phrase "
            "that is probably misrecognised in this way, write one line:\n"
            "<line number> | <words exactly as in the transcript> | <correct Spanish form>\n"
            "Report only names and terms, not grammar, punctuation or numbers. If nothing looks wrong, write NONE.\n\n"
            f"Transcript:\n{body}\n")


def parse(text: str, n: int) -> dict:
    out = defaultdict(list)
    cur = None
    for l in text.splitlines():
        p = [x.strip() for x in l.split("|")]
        if len(p) < 3:
            continue
        m = re.match(r"\d+", p[0])
        if m:
            cur = int(m.group())
        if cur is None or not (1 <= cur <= n) or not p[2] or LAB.norm(p[1]) == LAB.norm(p[2]):
            continue
        out[cur - 1].append((p[1].strip(" \"'"), p[2].strip(" \"'.")))
    return out


def changed_words(wrong: str, right: str) -> set:
    """words of the corrected form that the transcript span does not already contain"""
    w = set(LAB.toks(wrong))
    return {x for x in re.findall(r"[^\W\d_]+", right) if len(x) >= 4 and LAB.norm(x) not in w}


def main() -> int:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--listener", required=True)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    d = corpus_dir(a.corpus)
    sents, _, doc_of = load_corpus(a.corpus)
    hyp = hypotheses(a.corpus, a.listener)
    out = d / f"lpv_llm_{a.listener}.jsonl"
    done = resume(out)
    bydoc = defaultdict(list)
    for s in sents:
        k = (s["session"], s["sent"])
        if k in hyp:
            bydoc[doc_of[s["session"]]].append(k)
    chunks = []
    for doc, ks in bydoc.items():
        for i in range(0, len(ks), CHUNK):
            c = ks[i:i + CHUNK]
            if not all(k in done for k in c):
                chunks.append(c)
    if a.limit:
        chunks = chunks[:a.limit]
    print(f"{a.corpus} {a.listener}: {len(chunks)} chunks ({MODEL})", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()
    t0 = time.time()
    with out.open("a") as f:
        for i in range(0, len(chunks), a.bs):
            b = chunks[i:i + a.bs]
            texts = [tok.apply_chat_template([{"role": "user", "content": prompt([hyp[k] for k in c], a.corpus)}],
                                             tokenize=False, add_generation_prompt=True) for c in b]
            enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=256, do_sample=False)
            res = tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for c, r in zip(b, res):
                pr = parse(r, len(c))
                for j, k in enumerate(c):
                    pairs = pr.get(j, [])
                    cands = sorted({x for wrong, right in pairs for x in changed_words(wrong, right)})
                    f.write(json.dumps({"session": k[0], "sent": k[1], "cands": cands,
                                        "pairs": [list(p) for p in pairs], "raw": r if j == 0 else None},
                                       ensure_ascii=False) + "\n")
            f.flush()
            if (i // a.bs) % 20 == 0:
                print(f"  {i + len(b)}/{len(chunks)} chunks  {(time.time() - t0) / (i + len(b)):.2f}s/chunk", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
