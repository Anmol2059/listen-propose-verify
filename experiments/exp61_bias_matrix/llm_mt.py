"""exp61 -- LLM translation with glossary prompting (training-free injection).

Qwen2.5-14B-Instruct, greedy, translates the Whisper transcript (asr_none of
whisper_bias.py, same tag) of each sentence into English:
  llm_none      no glossary
  llm_<g>       with the document's glossary g (Spanish -> English entries).
Only entries whose Spanish form matches a word of the transcript (accent-folded
fuzzy ratio >= 0.8, any word of a multiword entry), at most 20, are put in the
prompt, so the LLM can also repair near-miss recognitions ("Valkenende").

Writes <corpus dir>/bias_llm_<tag>.jsonl.

    CUDA_VISIBLE_DEVICES=1 venv/bin/python experiments/exp61_bias_matrix/llm_mt.py --corpus epic --tag main
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import J0, SFX, chosen_source, corpus_dir, load_corpus, norm, resume  # noqa: E402

import os
# LLM=1.5b|3b|7b (env): smaller Qwen2.5 for the model-size ladder; files bias_llm<size><SFX>_<tag>.jsonl
LSZ = os.environ.get("LLM", "")
MODEL = f"Qwen/Qwen2.5-{LSZ.upper()}-Instruct" if LSZ else "Qwen/Qwen2.5-14B-Instruct"
MAXG = 20
CTX = {"covost": "an automatic transcript of a sentence read aloud",
       "parl": "an automatic transcript of a sentence from a European Parliament speech"}


def prompt(text: str, gl: list[tuple[str, str]], ctx: str) -> str:
    p = (f"Translate the following Spanish text, {ctx}, into English. "
         "Output only the English translation, nothing else.\n")
    if gl:
        p += ("Glossary: use these English renderings for the Spanish terms when they occur "
              "(the transcript is automatic and may misspell them):\n"
              + "\n".join(f"- {es} -> {en}" for es, en in gl) + "\n")
    return p + f"\nSpanish: {text}\nEnglish:"


def retrieve(text: str, entries: list[tuple[str, str]]) -> list[tuple[str, str]]:
    ws = {norm(w) for w in re.findall(r"\w+", text) if len(w) >= 3}
    out = []
    for es, en in entries:
        parts = [norm(x) for x in es.split() if len(x) >= 3]
        if any(p in ws or any(SequenceMatcher(None, p, w).ratio() >= 0.8 for w in ws) for p in parts):
            out.append((es, en))
        if len(out) >= MAXG:
            break
    return out


def main() -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--arms", default=None, help="default none,oracle,<chosen realistic source>")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--asr-tag", default=None, help="Whisper file tag (default: --tag); only asr_none is read")
    a = ap.parse_args()
    a.arms = a.arms or f"none,oracle,{chosen_source()}"
    d = corpus_dir(a.corpus)
    sents, words, doc_of = load_corpus(a.corpus)
    te = json.loads((J0 / "term_en.json").read_text())
    from common import glossaries
    gl_es, _ = glossaries(a.corpus, doc_of)
    wh = resume(d / f"bias_whisper{SFX}_{a.asr_tag or a.tag}.jsonl")
    out_f = d / f"bias_llm{LSZ}{SFX}_{a.tag}.jsonl"
    done = resume(out_f)
    ctx = CTX["covost" if a.corpus.startswith("covost2") else "parl"]
    rows = [r for k, r in sorted(wh.items()) if k not in done]
    if a.limit:
        docs = list(dict.fromkeys(r["doc"] for r in rows))[:a.limit]
        rows = [r for r in rows if r["doc"] in docs]
    arms = a.arms.split(",")
    print(f"{a.corpus}: {len(rows)} sentences, arms {arms}", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()

    def gen(prompts):
        texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
                 for p in prompts]
        enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
        with torch.inference_mode():
            g = model.generate(**enc, max_new_tokens=400, do_sample=False)
        return [x.strip() for x in tok.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=True)]

    n = 0
    with out_f.open("a") as f:
        for i in range(0, len(rows), a.bs):
            b = rows[i:i + a.bs]
            res = {}
            used = {}
            for g in arms:
                ps = []
                for r in b:
                    ent = [] if g == "none" else [(x, te.get(x, "")) for x in gl_es.get(g, {}).get(r["doc"], [])]
                    ent = retrieve(r["asr_none"], [(x, y) for x, y in ent if y])
                    used.setdefault(g, []).append(len(ent))
                    ps.append(prompt(r["asr_none"] or ".", ent, ctx))
                res[g] = gen(ps)
            for k, r in enumerate(b):
                f.write(json.dumps({"session": r["session"], "sent": r["sent"], "doc": r["doc"],
                                    **{f"llm_{g}": (res[g][k] if r["asr_none"] else "") for g in arms},
                                    **{f"nglos_{g}": used[g][k] for g in arms if g != "none"}},
                                   ensure_ascii=False) + "\n")
                n += 1
            f.flush()
            if (i // a.bs) % 10 == 0:
                print(f"  {n} sentences", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
