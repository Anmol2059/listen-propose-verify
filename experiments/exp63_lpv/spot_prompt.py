"""exp63 reviewer baseline: spot, then prompt (the CB-Whisper recipe with our spotter).

For every sentence, the memory terms that the CTC verifier spots in the audio (the K best-spotted memory candidates
of the trace whose spotting score passes the listener's calibrated floor c_min of the memory arm) are put in the
Whisper decoder prompt ("term1, term2, ..."), and the sentence is decoded again exactly as the plain listener
(cascade chunks, greedy, fp16, same length cap; exp61 whisper_bias.py --mode prompt). Nothing is verified after
decoding. Two memories, as for LPV: the full memory (lpv_trace_<L>, src mem) and earlier days only
(lpv_mtrace_<L>, src causal). Sentences with no spotted term keep the plain transcript.

    CUDA_VISIBLE_DEVICES=0 venv/bin/python experiments/exp63_lpv/spot_prompt.py --corpus epic --listener base
Writes <corpus dir>/bias_spotprompt<L>_main.jsonl {session, sent, doc, asr_none, asr_full, asr_causal}.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lpv_core import corpus_dir, load_corpus, resume  # noqa: E402
from common import CAS, SR, select_docs  # noqa: E402
from trace import hypotheses  # noqa: E402

SIZE = {"base": "base", "small": "small", "large": "large-v3"}
K = 8


def spotted(tr: dict, src: str, cmin: float) -> list:
    cs = [c for c in tr.get("cands", []) if src in c["src"] and c["cost"] is not None and c["cost"] > cmin]
    return [c["t"] for c in sorted(cs, key=lambda c: -c["cost"])[:K]]


def main() -> int:
    import librosa
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--listener", required=True, choices=list(SIZE))
    a = ap.parse_args()
    d = corpus_dir(a.corpus)
    sents, words, doc_of = load_corpus(a.corpus)
    keep = select_docs(sents, doc_of, "eval")
    plain = hypotheses(a.corpus, a.listener)
    full, caus = {}, {}
    for g in sorted(d.glob(f"lpv_trace_{a.listener}*.jsonl")):
        full.update(resume(g))
    caus = resume(d / f"lpv_mtrace_{a.listener}.jsonl")
    cmin = json.loads((HERE / f"results/chosen_{a.listener}.json").read_text())["arms"]["mem"][1]
    out_f = d / f"bias_spotprompt{a.listener}_main.jsonl"
    done = resume(out_f)
    todo = [s for s in sents if doc_of.get(s["session"]) in keep and (s["session"], s["sent"]) in plain
            and (s["session"], s["sent"]) not in done]
    mid = f"openai/whisper-{SIZE[a.listener]}"
    proc = WhisperProcessor.from_pretrained(mid)
    model = WhisperForConditionalGeneration.from_pretrained(mid, dtype=torch.float16).to("cuda").eval()
    tok = proc.tokenizer
    print(f"{a.corpus} {a.listener}: {len(todo)} sentences, c_min {cmin}", flush=True)

    def decode(segs, terms):
        pr = tok.get_prompt_ids(", ".join(terms) + ".", return_tensors="pt")[:201].to("cuda")
        f = proc(segs, sampling_rate=SR, return_tensors="pt").input_features.to("cuda", torch.float16)
        cap = min(440, int(6 * max(len(x) for x in segs) / SR) + 16)
        with torch.inference_mode():
            g = model.generate(f, language="es", task="transcribe", do_sample=False, num_beams=1,
                               max_new_tokens=cap, prompt_ids=pr)
        return " ".join(x.strip() for x in proc.batch_decode(g, skip_special_tokens=True))

    audio, t0, n_dec = {}, time.time(), 0
    with out_f.open("a") as f:
        for n, s in enumerate(todo):
            k = (s["session"], s["sent"])
            row = {"session": k[0], "sent": k[1], "doc": doc_of[k[0]], "asr_none": plain[k]}
            segs = None
            for col, tr, src in (("full", full, "mem"), ("causal", caus, "causal")):
                terms = spotted(tr.get(k, {}), src, cmin)
                if not terms:
                    row[f"asr_{col}"] = plain[k]
                    continue
                if segs is None:
                    if s["session"] not in audio:
                        audio = {s["session"]: librosa.load(str(d / "audio" / f"{s['session']}.wav"), sr=SR)[0]}
                    wav = audio[s["session"]]
                    segs = [wav[int(max(0, c0 - 0.15) * SR): int((c1 + 0.15) * SR)]
                            for c0, c1 in CAS.chunks_for_sentence(words[k], s["start"], s["end"])]
                    segs = [x for x in segs if len(x) >= SR * 0.3]
                row[f"asr_{col}"] = decode(segs, terms) if segs else plain[k]
                n_dec += 1
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if n % 200 == 0:
                f.flush()
                print(f"  {n + 1}/{len(todo)}  {(time.time() - t0) / (n + 1):.2f}s/sent  decodes {n_dec}", flush=True)
    print("done", out_f, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
