"""exp61 -- translation-side and two-sided biasing of NLLB-200-3.3B (cascade back end).

Beam 5, max 400 new tokens, as the cascade (exp51 NLLB). Inputs are the
Whisper transcripts of whisper_bias.py (same tag) and the gold transcript:
  mt_none        plain NLLB on asr_none                 (cascade, no bias)
  mt_asr_<g>     plain NLLB on asr_<g>                   (recognition-side bias only)
  mt_mt_<g>      NLLB biased with English glossary g on asr_none   (translation side only)
  mt_both_<g>    NLLB biased with g on asr_<g>           (both sides)
  mtg_none       plain NLLB on the gold transcript       (translation alone)
  mtg_<g>        NLLB biased with g on the gold transcript
Translation-side glossaries: --mt-arms (default oracle,<chosen realistic source>).
Partial reruns (fix 2026-11-25): --asr-tag reads the Whisper file of another tag,
--asr-arms limits the recognition-side arms, --base-tag copies mt_none / mtg_none
(unchanged inputs) from bias_nllb_<base-tag>.jsonl instead of recomputing them.

Writes <corpus dir>/bias_nllb_<tag>.jsonl.

    CUDA_VISIBLE_DEVICES=0 venv/bin/python experiments/exp61_bias_matrix/nllb_bias.py --corpus epic --w 2 --tag main
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CAS, SFX, bias_proc, chosen_source, corpus_dir, glossaries, load_corpus, resume  # noqa: E402

MODEL = "facebook/nllb-200-3.3B"


def main() -> int:
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--w", type=float, required=True)
    ap.add_argument("--mt-arms", default=None, help="default oracle,<chosen realistic source>")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--no-gold", action="store_true", help="skip the gold-transcript passes")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--asr-tag", default=None, help="Whisper file tag (default: --tag)")
    ap.add_argument("--asr-arms", default=None, help="recognition-side arms to translate (default: all in the file)")
    ap.add_argument("--base-tag", default=None, help="copy mt_none/mtg_none from this tag's NLLB file")
    ap.add_argument("--docs", default="all", help="document subset (common.select_docs mode) of the Whisper file")
    a = ap.parse_args()
    a.mt_arms = a.mt_arms or f"oracle,{chosen_source()}"
    mt_arms_ = a.mt_arms.split(",")
    d = corpus_dir(a.corpus)
    sents, words, doc_of = load_corpus(a.corpus)
    _, gl_en = glossaries(a.corpus, doc_of)
    wh = resume(d / f"bias_whisper{SFX}_{a.asr_tag or a.tag}.jsonl")
    base = resume(d / f"bias_nllb{SFX}_{a.base_tag}.jsonl") if a.base_tag else None
    out_f = d / f"bias_nllb{SFX}_{a.tag}.jsonl"
    done = resume(out_f)
    asr_arms = [k[4:] for k in next(iter(wh.values())) if k.startswith("asr_")]
    if a.asr_arms:
        asr_arms = list(dict.fromkeys(["none"] + [g for g in a.asr_arms.split(",") if g and g != "none"]))
        assert all(f"asr_{g}" in next(iter(wh.values())) for g in asr_arms), asr_arms
    keep_out = None if not a.base_tag else ({f"mt_asr_{g}" for g in asr_arms if g != "none"}
                                            | {f"{p}_{g}" for g in mt_arms_ for p in ("mt_mt", "mt_both", "mtg")})
    mt_arms = a.mt_arms.split(",")
    gold = {(s["session"], s["sent"]): CAS.gold_text(words[(s["session"], s["sent"])]) for s in sents}
    from common import select_docs
    keepd = select_docs(sents, doc_of, a.docs)
    by_doc = {}
    for k, r in wh.items():
        if k not in done and r["doc"] in keepd:
            by_doc.setdefault(r["doc"], []).append(r)
    if a.limit:
        by_doc = dict(list(by_doc.items())[:a.limit])
    print(f"{a.corpus} w={a.w}: {sum(map(len, by_doc.values()))} sentences, ASR arms {asr_arms}, MT arms {mt_arms}",
          flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL, src_lang="spa_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, dtype=torch.float16).to("cuda").eval()
    eng = tok.convert_tokens_to_ids("eng_Latn")

    def tr(texts, lp):
        out = []
        idx = [i for i, t in enumerate(texts) if t.strip()]
        src = [texts[i] for i in idx]
        res = []
        for i in range(0, len(src), a.bs):
            b = tok(src[i:i + a.bs], return_tensors="pt", padding=True, truncation=True, max_length=400).to("cuda")
            kw = {"forced_bos_token_id": eng, "num_beams": 5, "max_new_tokens": 400}
            if lp is not None:
                kw["logits_processor"] = lp
            with torch.inference_mode():
                g = model.generate(**b, **kw)
            res += tok.batch_decode(g, skip_special_tokens=True)
        out = [""] * len(texts)
        for i, r in zip(idx, res):
            out[i] = r
        return out

    n = 0
    with out_f.open("a") as f:
        for dd, rows in by_doc.items():
            rows = sorted(rows, key=lambda r: (r["session"], r["sent"]))
            res = {}
            asr = {g: [r[f"asr_{g}"] for r in rows] for g in asr_arms}
            if base is not None:
                res["mt_none"] = [base[(r["session"], r["sent"])]["mt_none"] for r in rows]
            else:
                res["mt_none"] = tr(asr["none"], None)
            for g in asr_arms:
                if g != "none":
                    res[f"mt_asr_{g}"] = res["mt_none"] if asr[g] == asr["none"] else tr(asr[g], None)
            gtxt = [gold[(r["session"], r["sent"])] for r in rows]
            if not a.no_gold:
                res["mtg_none"] = ([base[(r["session"], r["sent"])]["mtg_none"] for r in rows] if base is not None
                                   else tr(gtxt, None))
            for g in mt_arms:
                terms = gl_en.get(g, {}).get(dd, [])
                lp = bias_proc(terms, a.w, tok) if terms else None
                res[f"mt_mt_{g}"] = tr(asr["none"], lp) if lp else res["mt_none"]
                if g in asr:
                    res[f"mt_both_{g}"] = tr(asr[g], lp) if lp else res[f"mt_asr_{g}"]
                if not a.no_gold:
                    res[f"mtg_{g}"] = tr(gtxt, lp) if lp else res["mtg_none"]
            for i, r in enumerate(rows):
                f.write(json.dumps({"session": r["session"], "sent": r["sent"], "doc": dd,
                                    **{k: v[i] for k, v in res.items() if keep_out is None or k in keep_out}},
                                   ensure_ascii=False) + "\n")
                n += 1
            f.flush()
            print(f"  {n} sentences", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
