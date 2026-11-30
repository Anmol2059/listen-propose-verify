"""exp63: plain transcripts of the extra small listeners (no glossary).

  ctc300   wav2vec2 XLS-R 300M Spanish CTC, greedy (non-autoregressive, character level)
  granite  ibm-granite/granite-speech-3.3-2b (speech LLM: conformer encoder + Granite 2B LM), greedy, the model
           card's transcription instruction
  tiny     Whisper tiny (39M); medium  Whisper medium (769M): fp16, greedy, language es, sentence audio cut into
           <= 28 s pieces whose transcripts are joined (no glossary, as the exp61 plain arm)
  mms      facebook/mms-1b-all (Meta MMS, wav2vec2 1B CTC with the Spanish adapter), greedy
Writes <corpus dir>/lpv_hyp_<listener>.jsonl {session, sent, asr} for every sentence of the Whisper bias files.

    CUDA_VISIBLE_DEVICES=0 venv/bin/python experiments/exp63_lpv/listen.py --corpus epic --listener granite
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lpv_core import V300, Verifier, corpus_dir, load_audio_cache, load_corpus, resume  # noqa: E402
from trace import hypotheses  # noqa: E402

GRANITE = "ibm-granite/granite-speech-3.3-2b"
SYS = ("Knowledge Cutoff Date: April 2024.\nToday's Date: April 9, 2025.\n"
       "You are Granite, developed by IBM. You are a helpful AI assistant")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--listener", required=True, choices=["ctc300", "granite", "tiny", "medium", "mms"])
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    d = corpus_dir(a.corpus)
    sents, _, _ = load_corpus(a.corpus)
    keys = set(hypotheses(a.corpus, "base"))
    out = d / f"lpv_hyp_{a.listener}.jsonl"
    done = resume(out)
    todo = [s for s in sents if (s["session"], s["sent"]) in keys and (s["session"], s["sent"]) not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{a.corpus} {a.listener}: {len(todo)} to transcribe", flush=True)
    audio = load_audio_cache()
    t0 = time.time()
    if a.listener == "ctc300":
        V = Verifier(V300)
        with out.open("a") as f:
            for n, s in enumerate(todo):
                f.write(json.dumps({"session": s["session"], "sent": s["sent"],
                                    "asr": V.greedy(V.emis(audio(a.corpus, s)))}, ensure_ascii=False) + "\n")
                if n % 500 == 0:
                    print(f"  {n}/{len(todo)} {(time.time() - t0) / (n + 1):.3f}s", flush=True)
        return 0
    if a.listener in ("tiny", "medium", "mms"):
        return other(a, todo, audio, out, t0)
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    proc = AutoProcessor.from_pretrained(GRANITE)
    tok = proc.tokenizer
    tok.padding_side = "left"
    model = AutoModelForSpeechSeq2Seq.from_pretrained(GRANITE, torch_dtype=torch.bfloat16).cuda().eval()
    chat = [{"role": "system", "content": SYS},
            {"role": "user", "content": "<|audio|>can you transcribe the Spanish speech into written Spanish?"}]
    prompt = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    with out.open("a") as f:
        for i in range(0, len(todo), a.bs):
            b = todo[i:i + a.bs]
            wavs = [torch.tensor(audio(a.corpus, s)) for s in b]
            x = proc([prompt] * len(b), wavs, device="cuda", return_tensors="pt").to("cuda")
            with torch.no_grad():
                y = model.generate(**x, max_new_tokens=300, do_sample=False, num_beams=1)
            txt = tok.batch_decode(y[:, x["input_ids"].shape[-1]:], skip_special_tokens=True)
            for s, t in zip(b, txt):
                f.write(json.dumps({"session": s["session"], "sent": s["sent"], "asr": t.strip()},
                                   ensure_ascii=False) + "\n")
            f.flush()
            if (i // a.bs) % 50 == 0:
                print(f"  {i + len(b)}/{len(todo)} {(time.time() - t0) / (i + len(b)):.3f}s/sent", flush=True)
    return 0


def pieces(w, sr=16000, max_s=28.0):
    n = int(max_s * sr)
    return [w[i:i + n] for i in range(0, max(1, len(w)), n) if len(w[i:i + n]) >= int(0.1 * sr)] or [w]


def other(a, todo, audio, out, t0) -> int:
    if a.listener == "mms":
        from transformers import AutoProcessor, Wav2Vec2ForCTC
        mid = "facebook/mms-1b-all"
        proc = AutoProcessor.from_pretrained(mid, target_lang="spa")
        model = Wav2Vec2ForCTC.from_pretrained(mid, target_lang="spa", ignore_mismatched_sizes=True).cuda().eval()

        def run(ws):
            outs = []
            for w in ws:
                x = proc(w, sampling_rate=16000, return_tensors="pt").input_values.cuda()
                with torch.inference_mode():
                    ids = model(x).logits.argmax(-1)[0]
                outs.append(proc.decode(ids))
            return outs
    else:
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        mid = f"openai/whisper-{a.listener}"
        proc = WhisperProcessor.from_pretrained(mid)
        model = WhisperForConditionalGeneration.from_pretrained(mid, dtype=torch.float16).cuda().eval()

        def run(ws):
            outs = []
            for i in range(0, len(ws), 16):
                b = ws[i:i + 16]
                f = proc(b, sampling_rate=16000, return_tensors="pt").input_features.to("cuda", torch.float16)
                cap = min(440, int(6 * max(len(x) for x in b) / 16000) + 16)
                with torch.inference_mode():
                    g = model.generate(f, language="es", task="transcribe", do_sample=False, num_beams=1,
                                       max_new_tokens=cap)
                outs += [x.strip() for x in proc.batch_decode(g, skip_special_tokens=True)]
            return outs
    B = 64
    with out.open("a") as f:
        for i in range(0, len(todo), B):
            b = todo[i:i + B]
            ps, own = [], []
            for j, s in enumerate(b):
                for p in pieces(audio(a.corpus, s)):
                    ps.append(p)
                    own.append(j)
            txt = run(ps)
            joined = [[] for _ in b]
            for j, t in zip(own, txt):
                joined[j].append(t.strip())
            for s, t in zip(b, joined):
                f.write(json.dumps({"session": s["session"], "sent": s["sent"], "asr": " ".join(x for x in t if x)},
                                   ensure_ascii=False) + "\n")
            f.flush()
            if (i // B) % 20 == 0:
                print(f"  {i + len(b)}/{len(todo)} {(time.time() - t0) / (i + len(b)):.3f}s/sent", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
