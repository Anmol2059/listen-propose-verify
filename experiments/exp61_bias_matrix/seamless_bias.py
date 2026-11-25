"""exp61 -- SeamlessM4T v2 large: recognition-side and direct-ST biasing.

One model, a second family: its speech encoder + text decoder give a Spanish
transcript (tgt spa) and a direct English translation (tgt eng). Greedy, fp16,
the cascade's own sentence chunks (0.15 s padding), the same length cap on every
arm (min(256, 6 tokens/s + 16)). Arms: --arms for the transcript, --st-arms for
direct ST (none + glossary sources), weight w from the calibration (choose_w.py).

Writes <corpus dir>/bias_seamless_<tag>.jsonl {session, sent, doc, asr_<g>, st_<g>}.

    CUDA_VISIBLE_DEVICES=0 venv/bin/python experiments/exp61_bias_matrix/seamless_bias.py \
        --corpus epic --docs eval --w 3 --w-st 3 --tag main
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CAS, SR, bias_proc, chosen_source, corpus_dir, glossaries, load_corpus, resume, select_docs  # noqa: E402

MODEL = "facebook/seamless-m4t-v2-large"


def main() -> int:
    import librosa
    import torch
    from transformers import AutoProcessor, SeamlessM4Tv2ForSpeechToText

    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--docs", default="eval", choices=["eval", "cal", "all"])
    ap.add_argument("--w", type=float, required=True, help="transcript-side weight")
    ap.add_argument("--w-st", type=float, required=True, help="direct-ST weight")
    ap.add_argument("--arms", default=None, help="default none,oracle,<chosen realistic source>")
    ap.add_argument("--st-arms", default=None, help="default none,oracle,<chosen realistic source>")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    a.arms = a.arms or f"none,oracle,{chosen_source()}"
    a.st_arms = a.st_arms or f"none,oracle,{chosen_source()}"
    d = corpus_dir(a.corpus)
    sents, words, doc_of = load_corpus(a.corpus)
    keep = select_docs(sents, doc_of, a.docs)
    gl_es, gl_en = glossaries(a.corpus, doc_of)
    pairs = [("asr", "spa", g, a.w) for g in a.arms.split(",") if g] + \
            [("st", "eng", g, a.w_st) for g in a.st_arms.split(",") if g]
    out_f = d / f"bias_seamless_{a.tag}.jsonl"
    done = resume(out_f)
    by_doc = {}
    for s in sents:
        dd = doc_of[s["session"]]
        if dd in keep and (s["session"], s["sent"]) not in done:
            by_doc.setdefault(dd, []).append(s)
    if a.limit:
        by_doc = dict(list(by_doc.items())[:a.limit])
    print(f"{a.corpus} [{a.docs}] w={a.w} w_st={a.w_st}: {sum(map(len, by_doc.values()))} sentences", flush=True)
    proc = AutoProcessor.from_pretrained(MODEL)
    model = SeamlessM4Tv2ForSpeechToText.from_pretrained(MODEL, dtype=torch.float16).to("cuda").eval()
    tok = proc.tokenizer

    def decode(segs, tgt, lp):
        outs = []
        for i in range(0, len(segs), a.bs):
            b = segs[i:i + a.bs]
            inp = proc(audio=b, sampling_rate=SR, return_tensors="pt", padding=True).to("cuda")
            inp["input_features"] = inp["input_features"].half()
            kw = {"tgt_lang": tgt, "num_beams": 1, "do_sample": False,
                  "max_new_tokens": min(256, int(6 * max(len(x) for x in b) / SR) + 16)}
            if lp is not None:
                kw["logits_processor"] = lp
            with torch.inference_mode():
                g = model.generate(**inp, **kw)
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
                    seg = wav[int(max(0, c0 - 0.15) * SR): int((c1 + 0.15) * SR)]
                    if len(seg) >= SR * 0.3:
                        segs.append(seg)
                        owner.append(k)
            res = {}
            for side, tgt, g, w in pairs:
                terms = [] if g == "none" else (gl_es if side == "asr" else gl_en).get(g, {}).get(dd, [])
                if g != "none" and not terms:
                    continue
                res[f"{side}_{g}"] = decode(segs, tgt, bias_proc(terms, w, tok) if terms else None) if segs else []
            for k, s in enumerate(ss):
                row = {"session": s["session"], "sent": s["sent"], "doc": dd}
                for side, _, g, _ in pairs:
                    hyps = res.get(f"{side}_{g}", res.get(f"{side}_none"))  # None: filled from none by merge_fix
                    row[f"{side}_{g}"] = None if hyps is None else " ".join(h for h, o in zip(hyps, owner) if o == k)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1
            f.flush()
            print(f"  {n} sentences", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
