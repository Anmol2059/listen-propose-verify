"""exp61 -- recognition-side biasing of Whisper large-v3 (cascade front end).

Greedy decoding as in the cascade (exp51), the cascade's own sentence chunks,
fp16, batched per document; every arm (none included) uses the same length cap
(min(440, 6 tokens/s + 16)), so the arms differ only in the glossary bias.
Arms: none + glossary sources (oracle, sugd, tfidf, llm, fused) at weight w.

Writes <corpus dir>/bias_whisper_<tag>.jsonl {session, sent, doc, asr_<arm>}.

--mode prompt: the other training-free route Whisper offers, the decoder
prompt ("previous text", prompt_ids) set to the document's glossary
("term1, term2, ..." truncated to 200 tokens), no logit bias, no w. Writes
bias_whisper<SFX>prompt_<tag>.jsonl; its no-glossary baseline is asr_none of the
plain run (evaluate.py maps whisper*prompt -> whisper*).

    CUDA_VISIBLE_DEVICES=0 venv/bin/python experiments/exp61_bias_matrix/whisper_bias.py \
        --corpus epic --docs eval --w 2 --arms none,oracle,sugd,tfidf,llm,fused --tag main
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ASR, CAS, SFX, SR, bias_proc, corpus_dir, glossaries, load_corpus, resume, select_docs  # noqa: E402

MODEL = f"openai/whisper-{ASR}"


def main() -> int:
    import librosa
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--docs", default="eval", choices=["eval", "cal", "all", "xcal", "evalsub"])
    ap.add_argument("--w", type=float, required=True)
    ap.add_argument("--arms", default="none,oracle,fused")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="first N documents only (smoke test)")
    ap.add_argument("--mode", default="bias", choices=["bias", "prompt"])
    a = ap.parse_args()
    d = corpus_dir(a.corpus)
    sents, words, doc_of = load_corpus(a.corpus)
    keep = select_docs(sents, doc_of, a.docs)
    gl_es, _ = glossaries(a.corpus, doc_of)
    arms = a.arms.split(",")
    out_f = d / f"bias_whisper{SFX}{'prompt' if a.mode == 'prompt' else ''}_{a.tag}.jsonl"
    done = resume(out_f)
    by_doc = {}
    for s in sents:
        dd = doc_of[s["session"]]
        if dd in keep and (s["session"], s["sent"]) not in done:
            by_doc.setdefault(dd, []).append(s)
    if a.limit:
        by_doc = dict(list(by_doc.items())[:a.limit])
    print(f"{a.corpus} [{a.docs}] w={a.w}: {sum(map(len, by_doc.values()))} sentences in {len(by_doc)} documents", flush=True)
    proc = WhisperProcessor.from_pretrained(MODEL)
    model = WhisperForConditionalGeneration.from_pretrained(MODEL, dtype=torch.float16).to("cuda").eval()
    tok = proc.tokenizer

    def prompt_of(terms):
        if a.mode != "prompt" or not terms:
            return None
        ids = tok.get_prompt_ids(", ".join(terms) + ".", return_tensors="pt")
        return ids[:201].to("cuda")  # <|startofprev|> + <= 200 tokens (Whisper allows 223)

    def decode(segs, lp, pr=None):
        outs = []
        for i in range(0, len(segs), a.bs):
            b = segs[i:i + a.bs]
            feats = proc(b, sampling_rate=SR, return_tensors="pt").input_features.to("cuda", torch.float16)
            cap = min(440, int(6 * max(len(x) for x in b) / SR) + 16)
            kw = {"language": "es", "task": "transcribe", "do_sample": False, "num_beams": 1, "max_new_tokens": cap}
            if lp is not None:
                kw["logits_processor"] = lp
            if pr is not None:
                kw["prompt_ids"] = pr
            with torch.inference_mode():
                g = model.generate(feats, **kw)
            outs += [x.strip() for x in proc.batch_decode(g, skip_special_tokens=True)]
        return outs

    audio = {}
    n = 0
    with out_f.open("a") as f:
        for dd, ss in by_doc.items():
            segs, owner = [], []
            for k, s in enumerate(ss):
                if s["session"] not in audio:
                    audio = {s["session"]: librosa.load(str(d / "audio" / f"{s['session']}.wav"), sr=SR)[0]}
                wav = audio[s["session"]]
                for c0, c1 in CAS.chunks_for_sentence(words[(s["session"], s["sent"])], s["start"], s["end"]):
                    seg = wav[int(max(0, c0 - 0.15) * SR): int((c1 + 0.15) * SR)]  # as exp51
                    if len(seg) >= SR * 0.3:
                        segs.append(seg)
                        owner.append(k)
            res = {}
            for g in arms:
                terms = gl_es.get(g, {}).get(dd, []) if g != "none" else []
                if g != "none" and not terms and a.mode != "prompt":
                    continue  # empty glossary = no bias: filled from none below (prompt mode: plain decode)
                if a.mode == "prompt":
                    res[g] = decode(segs, None, prompt_of(terms)) if segs else []
                else:
                    res[g] = decode(segs, bias_proc(terms, a.w, tok) if g != "none" else None) if segs else []
            for k, s in enumerate(ss):
                row = {"session": s["session"], "sent": s["sent"], "doc": dd}
                for g in arms:
                    hyps = res.get(g, res.get("none"))  # None: no glossary and no none arm in this run
                    row[f"asr_{g}"] = None if hyps is None else " ".join(h for h, o in zip(hyps, owner) if o == k)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1
            f.flush()
            print(f"  {n} sentences", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
