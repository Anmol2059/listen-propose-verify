"""exp63: English side of LPV. NLLB-200-3.3B (cascade settings: fp16, beam 5, max 400 new tokens) translates the
listener transcript (mt_none) and every LPV arm (mt_<arm>); identical source strings are translated once, so the
cost is one pass plus the edited sentences. Base listener: mt_none is copied from the cascade's NLLB file
(bias_nllbbase_main, same transcript) when the source string is identical.

    CUDA_VISIBLE_DEVICES=0 venv/bin/python experiments/exp63_lpv/lpv_mt.py --corpus epic --listener base --tag lpv
Reads bias_lpv<L>_<tag>.jsonl, writes bias_lpv<L>mt_<tag>.jsonl (mt_* columns; exp61 evaluate scores them).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lpv_core import corpus_dir, resume  # noqa: E402

MODEL = "facebook/nllb-200-3.3B"


def main() -> int:
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--listener", required=True)
    ap.add_argument("--tag", default="lpv")
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--small", action="store_true", help="NLLB-200-distilled-600M instead of 3.3B (output mt600)")
    a = ap.parse_args()
    d = corpus_dir(a.corpus)
    rows = list(resume(d / f"bias_lpv{a.listener}_{a.tag}.jsonl").values())
    cols = [c for c in rows[0] if c.startswith("asr_")]
    cache = {}
    model_id = "facebook/nllb-200-distilled-600M" if a.small else MODEL
    reuse = {} if a.small else {"base": ("bias_nllbbase_main", "bias_whisperbase_main"), "large": ("bias_nllb_main", "bias_whisper_main")}
    if a.listener in reuse:
        nb = resume(d / f"{reuse[a.listener][0]}.jsonl")
        wb = resume(d / f"{reuse[a.listener][1]}.jsonl")
        for k, r in nb.items():
            if k in wb and "mt_none" in r:
                cache[wb[k]["asr_none"]] = r["mt_none"]
    src = sorted({r[c] for r in rows for c in cols if r[c].strip() and r[c] not in cache}, key=len)
    print(f"{a.corpus} {a.listener}: {len(rows)} sentences, {len(cols)} arms, {len(src)} strings to translate "
          f"({len(cache)} reused)", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, src_lang="spa_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id, dtype=torch.float16).to("cuda").eval()
    eng = tok.convert_tokens_to_ids("eng_Latn")
    for i in range(0, len(src), a.bs):
        b = src[i:i + a.bs]
        x = tok(b, return_tensors="pt", padding=True, truncation=True, max_length=400).to("cuda")
        with torch.inference_mode():
            g = model.generate(**x, forced_bos_token_id=eng, num_beams=5, max_new_tokens=400)
        for s, t in zip(b, tok.batch_decode(g, skip_special_tokens=True)):
            cache[s] = t
        if (i // a.bs) % 100 == 0:
            print(f"  {i + len(b)}/{len(src)}", flush=True)
    out = d / f"bias_lpv{a.listener}{'mt600' if a.small else 'mt'}_{a.tag}.jsonl"
    with out.open("w") as f:
        for r in rows:
            o = {"session": r["session"], "sent": r["sent"], "doc": r["doc"]}
            for c in cols:
                o["mt_" + c[4:]] = cache.get(r[c], "") if r[c].strip() else ""
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print("wrote", out, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
