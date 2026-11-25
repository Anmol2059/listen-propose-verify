"""exp59 -- glossary biasing on a non-Whisper model, on all three corpora.

SeamlessM4T v2 large (speech encoder + text decoder) decodes every speaker
sentence four times:

  asr_none  Spanish transcript, no bias        st_none  direct English ST, no bias
  asr_bias  Spanish transcript, glossary bias  st_bias  direct English ST, glossary bias

The bias is the repo's SequenceBiasLogitsProcessor mechanism
(methods/injection/seamless_logit_biasing.py): a uniform logit bonus on the
token sequences of each glossary entry (case/space variants). The glossary is
a document-level ORACLE list: all rare-term units of the speech (EPIC,
Europarl-ST) or of a block of 16 consecutive utterances (CoVoST 2, where each
"speech" is one sentence). Spanish forms bias the ASR decode, the cached
isolated English forms (term_en.json, content core) bias the ST decode. The
other entries in the list act as distractors for any one sentence.

Writes data/journal/<corpus>/seamless_bias.jsonl, resumable.

    CUDA_VISIBLE_DEVICES=0 venv/bin/python experiments/exp59_journal_scale/seamless_bias.py --corpus epic
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
J0 = REPO / "data/journal"
SR = 16000
MODEL = "facebook/seamless-m4t-v2-large"
BLOCK = 16  # CoVoST pseudo-document size


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


LAB = _mod("lab53", REPO / "experiments/exp53_journal_labels/run.py")
CAS = _mod("cas51", REPO / "experiments/exp51_journal_cascade/run.py")


def bias_proc(terms: list[str], w: float, tok):
    from transformers import LogitsProcessorList, SequenceBiasLogitsProcessor
    sb = {}
    for t in terms:
        for v in {t, f" {t}", t.capitalize(), f" {t.capitalize()}", t.lower(), f" {t.lower()}"}:
            ids = tuple(tok.encode(v, add_special_tokens=False))
            if ids:
                sb[ids] = w
    if not sb:
        return None
    return LogitsProcessorList([SequenceBiasLogitsProcessor(sequence_bias=[[list(k), v] for k, v in sb.items()])])


def main() -> int:
    import librosa
    import torch
    from transformers import AutoProcessor, SeamlessM4Tv2ForSpeechToText

    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="epic")
    ap.add_argument("--w", type=float, default=5.0)
    ap.add_argument("--bs", type=int, default=12)
    ap.add_argument("--beams", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="decode only this many documents (smoke test)")
    ap.add_argument("--arms", default="none,oracle,sugd,tfidf,llm,fused",
                    help="glossary sources for the Spanish transcript (none = no bias)")
    ap.add_argument("--st-arms", default="none,oracle,fused",
                    help="glossary sources for direct English ST")
    a = ap.parse_args()
    J = J0 if a.corpus == "epic" else J0 / a.corpus

    words = defaultdict(list)
    for l in (J / "epic_words.jsonl").open():
        r = json.loads(l)
        if r["side"] == "speaker":
            words[(r["session"], r["sent"])].append(r)
    sents = [s for s in map(json.loads, (J / "epic_sentences.jsonl").open()) if s["side"] == "speaker"]
    units = pd.read_parquet(J / "units.parquet")
    # v3: oracle glossary = the MAIN domain terms (exp60 terms.parquet term_domain:
    # statistical candidate verified by the LLM), the same rule on every corpus
    tm = pd.read_parquet(J / "terms.parquet")
    units = units[tm.term_domain.values & ~tm.foreign.values]
    te = json.loads((J0 / "term_en.json").read_text())

    # document = speech, or a block of BLOCK utterances for CoVoST
    order = list(dict.fromkeys(s["session"] for s in sents))
    doc_of = {sid: (sid if not a.corpus.startswith("covost2") else f"blk{i // BLOCK}")
              for i, sid in enumerate(order)}
    arms, st_arms = a.arms.split(","), a.st_arms.split(",")
    pairs = [("asr", "spa", g) for g in arms] + [("st", "eng", g) for g in st_arms]
    allg = set(arms) | set(st_arms)
    gl_es = {g: defaultdict(set) for g in allg if g != "none"}
    gl_en = {g: defaultdict(set) for g in allg if g != "none"}

    def add(g, d, t):
        gl_es[g][d].add(t)
        en = LAB.core(LAB.toks(te.get(t, "")))
        if en:
            gl_en[g][d].add(" ".join(en))

    if "oracle" in gl_es:
        for sid, t in zip(units.session, units.token):
            if doc_of.get(sid) is not None:
                add("oracle", doc_of[sid], t)
    for g in ("sugd", "tfidf", "llm", "fused"):
        if g in gl_es:
            for d, v in json.loads((J / f"glossary_{g}.json").read_text()).items():
                for t in v:
                    add(g, d, t)

    out_f = J / "seamless_bias_v3.jsonl"
    done = {(r["session"], r["sent"]) for r in map(json.loads, out_f.open())} if out_f.exists() else set()
    # the no-bias decodes are deterministic and identical to v1: reuse them
    old = {}
    if (J / "seamless_bias.jsonl").exists():
        old = {(r["session"], r["sent"]): r for r in map(json.loads, (J / "seamless_bias.jsonl").open())}
    proc = AutoProcessor.from_pretrained(MODEL)
    model = SeamlessM4Tv2ForSpeechToText.from_pretrained(MODEL, dtype=torch.float16).to("cuda").eval()
    tok = proc.tokenizer

    by_doc = defaultdict(list)
    for s in sents:
        if (s["session"], s["sent"]) not in done:
            by_doc[doc_of[s["session"]]].append(s)
    print(f"{a.corpus}: {sum(map(len, by_doc.values()))} sentences to decode in {len(by_doc)} documents, "
          "mean glossary terms: " + ", ".join(f"{g} {sum(map(len, v.values())) / max(1, len(v)):.1f}"
                                               for g, v in gl_es.items()), flush=True)

    audio = {}

    def decode(segs, tgt, lp):
        outs = []
        for i in range(0, len(segs), a.bs):
            inp = proc(audio=segs[i:i + a.bs], sampling_rate=SR, return_tensors="pt", padding=True).to("cuda")
            inp["input_features"] = inp["input_features"].half()
            # same guards on all four arms: a repetition block and a length cap from the
            # chunk duration (a strong bias can trigger "please please ..." loops)
            dur = max(len(x) for x in segs[i:i + a.bs]) / SR
            kw = {"tgt_lang": tgt, "num_beams": a.beams, "no_repeat_ngram_size": 4,
                  "max_new_tokens": min(256, int(6 * dur) + 16)}
            if lp is not None:
                kw["logits_processor"] = lp
            with torch.inference_mode():
                g = model.generate(**inp, **kw)
            outs += [x.strip() for x in proc.batch_decode(g, skip_special_tokens=True)]
        return outs

    if a.limit:
        by_doc = dict(list(by_doc.items())[:a.limit])
        out_f = J / "seamless_bias_smoke.jsonl"
    n = 0
    with out_f.open("a") as f:
        for d, ss in by_doc.items():
            segs, owner = [], []
            for k0, s in enumerate(ss):
                if s["session"] not in audio:
                    audio = {s["session"]: librosa.load(str(J / "audio" / f"{s['session']}.wav"), sr=SR)[0]}
                wav = audio[s["session"]]
                for c0, c1 in CAS.chunks_for_sentence(words[(s["session"], s["sent"])], s["start"], s["end"]):
                    seg = wav[int(max(0, c0 - 0.15) * SR): int((c1 + 0.15) * SR)]
                    if len(seg) >= SR * 0.3:
                        segs.append(seg)
                        owner.append(k0)
            res = {}
            reuse = all((s["session"], s["sent"]) in old for s in ss)
            for side, tgt, g in pairs:
                if True:
                    arm = f"{side}_{g}"
                    if g == "none":
                        if reuse:
                            continue
                        lp = None
                    else:
                        terms = sorted((gl_es if side == "asr" else gl_en)[g][d])
                        if not terms:
                            continue  # filled from the no-bias decode below
                        lp = bias_proc(terms, a.w, tok)
                    res[arm] = decode(segs, tgt, lp) if segs else []
            for k, s in enumerate(ss):
                row = {"session": s["session"], "sent": s["sent"], "doc": d}
                for arm, hyps in res.items():
                    row[arm] = " ".join(h for h, o in zip(hyps, owner) if o == k)
                if reuse:
                    o = old[(s["session"], s["sent"])]
                    row["asr_none"], row["st_none"] = o["asr_none"], o["st_none"]
                for side, _, g in pairs:  # an empty glossary decodes like no bias
                    if g != "none" and f"{side}_{g}" not in row and f"{side}_none" in row:
                        row[f"{side}_{g}"] = row[f"{side}_none"]
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1
            f.flush()
            print(f"  {n} sentences", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
