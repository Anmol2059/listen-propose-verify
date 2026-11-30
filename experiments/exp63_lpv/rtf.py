"""exp63 cost: real-time factor (processing seconds per second of audio) and peak GPU memory of each component,
measured back to back on one GPU over the same 200 EPIC evaluation sentences (seed 2026):
  listeners      Whisper base / small / large-v3 (fp16, greedy, batch 16, as exp61)
  LPV propose    Qwen2.5-7B (bf16, chunks of 8 sentences, batch 8, as llm_propose.py) on the base transcript
  LPV verify     XLS-R 300M CTC emissions + spotting + localisation + verification for the base listener with the
                 full memory and the LLM candidates (as trace.py; the trace files are read only for the LLM cands)
The GPU may be shared with other users' jobs: the ratios between components are the informative part.

    CUDA_VISIBLE_DEVICES=0 venv/bin/python experiments/exp63_lpv/rtf.py
Writes results/rtf_<ts>.json.
"""
from __future__ import annotations

import json
import random
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from trace import K, S_MIN, hypotheses, memory  # noqa: E402
from lpv_core import V300, LAB, Verifier, corpus_dir, edits_for, load_audio_cache, load_corpus, resume  # noqa
from common import select_docs  # noqa: E402

N, SR = int(__import__("os").environ.get("RTF_N", 200)), 16000


def gpu_name() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i",
                               str(torch.cuda.current_device())], capture_output=True, text=True).stdout.strip()
    except Exception:
        return torch.cuda.get_device_name()


def timed(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    out = fn()
    torch.cuda.synchronize()
    return out, time.time() - t, torch.cuda.max_memory_allocated() / 2 ** 30


def main() -> int:
    from transformers import (AutoModelForCausalLM, AutoTokenizer, WhisperForConditionalGeneration,
                              WhisperProcessor)
    from llm_propose import CHUNK, prompt
    corpus = "epic"
    sents, words, doc_of = load_corpus(corpus)
    keep = select_docs(sents, doc_of, "eval")
    hyp = hypotheses(corpus, "base")
    pool = [s for s in sents if doc_of.get(s["session"]) in keep and (s["session"], s["sent"]) in hyp]
    random.Random(2026).shuffle(pool)
    S = sorted(pool[:N], key=lambda s: (s["session"], s["sent"]))
    audio = load_audio_cache()
    wavs = [audio(corpus, s) for s in S]
    dur = sum(len(w) for w in wavs) / SR
    res = {"gpu": gpu_name(), "n_sent": N, "audio_s": dur, "components": {}}
    print(f"{N} sentences, {dur:.0f} s of audio", flush=True)

    for name, mid in (("Whisper base", "openai/whisper-base"), ("Whisper small", "openai/whisper-small"),
                      ("Whisper medium", "openai/whisper-medium"),
                      ("Whisper large-v3-turbo", "openai/whisper-large-v3-turbo"),
                      ("Whisper large-v3", "openai/whisper-large-v3")):
        proc = WhisperProcessor.from_pretrained(mid)
        model = WhisperForConditionalGeneration.from_pretrained(mid, dtype=torch.float16).to("cuda").eval()

        def run():
            out = []
            for i in range(0, N, 16):
                b = wavs[i:i + 16]
                f = proc(b, sampling_rate=SR, return_tensors="pt").input_features.to("cuda", torch.float16)
                cap = min(440, int(6 * max(len(x) for x in b) / SR) + 16)
                with torch.inference_mode():
                    g = model.generate(f, language="es", task="transcribe", do_sample=False, num_beams=1,
                                       max_new_tokens=cap)
                out += proc.batch_decode(g, skip_special_tokens=True)
            return out
        run() if name == "Whisper base" else None  # warm-up (CUDA context, kernels)
        _, t, mem = timed(run)
        res["components"][name] = {"s": t, "rtf": t / dur, "peak_gb": mem,
                                   "params_M": sum(p.numel() for p in model.parameters()) / 1e6}
        print(name, res["components"][name], flush=True)
        del model
        torch.cuda.empty_cache()

    # LPV propose: Qwen2.5-7B on the base transcript
    mid = "Qwen/Qwen2.5-7B-Instruct"
    tok = AutoTokenizer.from_pretrained(mid, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16).to("cuda").eval()
    lines = [hyp[(s["session"], s["sent"])] for s in S]
    chunks = [lines[i:i + CHUNK] for i in range(0, N, CHUNK)]

    def llm():
        for i in range(0, len(chunks), 8):
            texts = [tok.apply_chat_template([{"role": "user", "content": prompt(c, corpus)}], tokenize=False,
                                             add_generation_prompt=True) for c in chunks[i:i + 8]]
            enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
            with torch.inference_mode():
                model.generate(**enc, max_new_tokens=256, do_sample=False)
    _, t, mem = timed(llm)
    res["components"]["LPV propose (Qwen2.5-7B)"] = {"s": t, "rtf": t / dur, "peak_gb": mem,
                                                     "params_M": sum(p.numel() for p in model.parameters()) / 1e6}
    print("propose", res["components"]["LPV propose (Qwen2.5-7B)"], flush=True)
    del model
    torch.cuda.empty_cache()

    # LPV verify: XLS-R CTC, full memory + LLM candidates, K per source as trace.py
    mem_, day = memory(corpus, sents, doc_of)
    llmc = resume(corpus_dir(corpus) / "lpv_llm_base.jsonl")
    V = Verifier(V300)

    def verify():
        n_c = 0
        for s, w in zip(S, wavs):
            k = (s["session"], s["sent"])
            H = hyp[k] or ""
            ws, hn = H.split(), set(LAB.toks(H))
            lp = V.emis(w)
            pools = {"mem": mem_.get(day[s["session"]], []), "llm": llmc.get(k, {}).get("cands") or []}
            uniq = sorted({c for v in pools.values() for c in v if LAB.norm(c) and LAB.norm(c) not in hn})
            cost = dict(zip(uniq, V.spot(lp, uniq))) if uniq else {}
            sel = set()
            for src, v in pools.items():
                cs = sorted({c for c in v if c in cost and cost[c][0] > S_MIN}, key=lambda c: -cost[c][0])
                sel |= set(cs[:K[src]])
            spans = V.word_spans(lp, ws)
            base = V.logp(lp, H)
            for c in sel:
                _, a0, b0 = cost[c]
                for j1, j2, txt in edits_for(ws, spans, a0, b0, c):
                    V.logp(lp, txt)
                n_c += 1
        return n_c
    nc, t, mem = timed(verify)
    res["components"]["LPV verify (XLS-R 300M CTC)"] = {"s": t, "rtf": t / dur, "peak_gb": mem, "params_M": 315.0,
                                                        "verified_cands_per_sent": nc / N}
    print("verify", res["components"]["LPV verify (XLS-R 300M CTC)"], flush=True)
    c = res["components"]
    res["totals"] = {
        "Whisper base + LPV": sum(c[x]["rtf"] for x in ("Whisper base", "LPV propose (Qwen2.5-7B)",
                                                        "LPV verify (XLS-R 300M CTC)")),
        "Whisper base + LPV verify only (mem arm)": c["Whisper base"]["rtf"] + c["LPV verify (XLS-R 300M CTC)"]["rtf"],
        "Whisper large-v3": c["Whisper large-v3"]["rtf"]}
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    (HERE / f"results/rtf_{ts}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["totals"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
