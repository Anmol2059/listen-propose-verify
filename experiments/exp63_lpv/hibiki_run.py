"""exp63: Hibiki-Zero (Kyutai, 3B, simultaneous es->en speech-to-speech, full-duplex decoder) as an end-to-end
baseline. Only its English TEXT stream is kept (the model emits text tokens aligned with its speech); the speech
output is never decoded. Sentence segments are those of the cascade; segments of similar length are batched and
the model runs TAIL seconds past the end of the input so it can finish the translation.

Runs in its own venv (moshi + hibiki-zero, installed by the author):
    venv/bin/python experiments/exp63_lpv/hibiki_run.py --manifest    # writes the segment manifests
    CUDA_VISIBLE_DEVICES=0 /mnt/thau08a/aguragain/hibiki_venv/bin/python experiments/exp63_lpv/hibiki_run.py \
        --corpus epic
Writes <corpus dir>/bias_hibiki_main.jsonl {session, sent, doc, st_none}.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
J0 = REPO / "data/journal"
REPO_ID = "kyutai/hibiki-zero-3b-pytorch-bf16"
TAIL = 6.0
MAXDUR = 110.0


def cdir(corpus: str) -> Path:
    return J0 if corpus == "epic" else J0 / corpus


def manifest() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from lpv_core import load_corpus, resume
    for c in ("epic", "europarlst_full", "covost2_all"):
        sents, _, doc_of = load_corpus(c)
        keys = set(resume(cdir(c) / "bias_whisperbase_main.jsonl"))
        rows = [{"session": s["session"], "sent": s["sent"], "doc": doc_of[s["session"]], "start": s["start"],
                 "end": s["end"], "wav": str(cdir(c) / "audio" / f"{s['session']}.wav")}
                for s in sents if (s["session"], s["sent"]) in keys]
        with (cdir(c) / "hibiki_manifest.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(c, len(rows))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus")
    ap.add_argument("--manifest", action="store_true")
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.manifest:
        manifest()
        return 0
    import sphn
    import torch
    import types
    # hibiki_zero.client_utils imports IPython only for notebook playback; we never call it
    if "IPython" not in sys.modules:
        ip, disp = types.ModuleType("IPython"), types.ModuleType("IPython.display")
        disp.Audio = disp.display = lambda *x, **k: None
        ip.display = disp
        sys.modules.update({"IPython": ip, "IPython.display": disp})
    from hibiki_zero.inference import get_lmgen, seed_all
    from moshi.models import loaders

    seed_all(42)
    d = cdir(a.corpus)
    rows = [json.loads(l) for l in (d / "hibiki_manifest.jsonl").open()]
    out = d / "bias_hibiki_main.jsonl"
    done = {(r["session"], r["sent"]) for r in map(json.loads, out.open())} if out.exists() else set()
    todo = [r for r in rows if (r["session"], r["sent"]) not in done]
    if a.limit:
        todo = todo[:a.limit]
    ck = loaders.CheckpointInfo.from_hf_repo(REPO_ID)
    mimi = ck.get_mimi(device="cuda")
    tt = ck.get_text_tokenizer()
    lm = ck.get_moshi(device="cuda", dtype=torch.bfloat16, fuse_lora=True)
    sr, fr = mimi.sample_rate, mimi.frame_rate
    # load segments (24 kHz mono), grouped by session file
    cache = {}

    def seg(r):
        if r["wav"] not in cache:
            cache.clear()
            path = r["wav"] if Path(r["wav"]).exists() else r["wav"].replace("/mnt/thau08a/", "/autofs/thau08a/")
            w, s0 = sphn.read(path)
            if s0 != sr:
                w = sphn.resample(w, s0, sr)
            cache[r["wav"]] = torch.tensor(w).mean(0) if w.ndim == 2 else torch.tensor(w)
        w = cache[r["wav"]]
        return w[int(r["start"] * sr):int(min(r["end"] - r["start"], MAXDUR) * sr) + int(r["start"] * sr)]

    print(f"{a.corpus}: {len(todo)} segments; loading audio", flush=True)
    wavs = {(r["session"], r["sent"]): seg(r) for r in todo}
    todo.sort(key=lambda r: wavs[(r["session"], r["sent"])].shape[-1])
    t0 = time.time()
    n = 0
    with out.open("a") as f:
        for i in range(0, len(todo), a.bs):
            b = todo[i:i + a.bs]
            ws = [wavs[(r["session"], r["sent"])] for r in b]
            durs = [w.shape[-1] / sr for w in ws]
            L = int((max(durs) + TAIL) * sr)
            x = torch.zeros(len(b), 1, L)
            for k, w in enumerate(ws):
                x[k, 0, :w.shape[-1]] = w
            lm_gen = get_lmgen(lm, ck, len(b))
            frame = int(sr / fr)
            with torch.no_grad():
                codes = mimi.encode(x.cuda())
                eos = torch.tensor([min(math.ceil(dd * fr), codes.shape[-1] - 1) for dd in durs])[:, None, None]
                ix = torch.arange(codes.shape[-1])[None, None]
                codes = torch.where((ix == eos).to(codes.device), torch.full([1], mimi.cardinality,
                                                                             device=codes.device), codes)
                warm = mimi.encode(torch.zeros(len(b), 1, frame * lm_gen.max_delay, device="cuda"))
                text = []
                with lm_gen.streaming(len(b)):
                    for s in range(warm.shape[-1]):
                        lm_gen.step(warm[:, :, s:s + 1])
                    for s in range(codes.shape[-1]):
                        tok = lm_gen.step(codes[:, :, s:s + 1])
                        if tok is not None:
                            text.append(tok[:, 0, :])
            tx = torch.cat(text, -1).cpu()
            for k, r in enumerate(b):
                ids = tx[k].tolist()
                if tt.eos_id() in ids:
                    ids = ids[:ids.index(tt.eos_id())]
                ids = [t for t in ids if t > tt.pad_id()]
                f.write(json.dumps({"session": r["session"], "sent": r["sent"], "doc": r["doc"],
                                    "st_none": tt.decode(ids).strip()}, ensure_ascii=False) + "\n")
            f.flush()
            n += len(b)
            print(f"  {n}/{len(todo)}  {(time.time() - t0) / n:.2f}s/seg  (max dur {max(durs):.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
