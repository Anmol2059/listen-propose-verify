"""exp63: model checks in place of the remaining human listening items.

1  EDITS. Whisper large-v3, the strongest recognizer of the study and of another family than the CTC verifier,
   listens to every accepted LPV edit (memory + LLM, calibrated setting) of Whisper tiny, base, small and XLS-R CTC
   on the evaluation documents, and to a random sample of rejected spotted candidates. For each edit it scores the
   listener's sentence H and the sentence with only that edit, log p(text | audio) under teacher forcing; the edit
   is "confirmed" when the edited sentence is more likely. Sentences longer than 30 s are skipped.
   Reported by corpus x listener, by proposal source, and split by whether the term is in the reference sentence.
2  BOUNDARIES. The MMS word times of EPIC are compared with an independent forced alignment of the same reference
   words by the Spanish wav2vec2 verifier (20 ms frames) on a random sample of sentences.

    CUDA_VISIBLE_DEVICES=0 venv/bin/python experiments/exp63_lpv/model_check.py
Writes results/model_check_<ts>.json and .md, and results/model_check_edits.jsonl.
"""
from __future__ import annotations

import json
import math
import random
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from decode import ARMS, accept, apply  # noqa: E402
from lpv_core import V300, Verifier, corpus_dir, load_audio_cache, load_corpus, resume, write_jsonl  # noqa: E402
from common import CAS, LAB, select_docs  # noqa: E402

C3 = ["epic", "europarlst_full", "covost2_all"]
LS = ["tiny", "base", "small", "ctc300"]
SRC = ARMS["memllm"]
N_REJ = 200
JUDGE = "openai/whisper-large-v3"


def wilson(k, n, z=1.96):
    if not n:
        return [float("nan")] * 2
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


class Judge:
    def __init__(self):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.p = WhisperProcessor.from_pretrained(JUDGE)
        self.m = WhisperForConditionalGeneration.from_pretrained(JUDGE, torch_dtype=torch.float16).cuda().eval()
        tk = self.p.tokenizer
        self.prefix = tk.convert_tokens_to_ids(["<|startoftranscript|>", "<|es|>", "<|transcribe|>", "<|notimestamps|>"])
        self.eot = tk.eos_token_id

    @torch.no_grad()
    def score(self, wav, texts):
        f = self.p.feature_extractor(wav, sampling_rate=16000, return_tensors="pt").input_features.cuda().half()
        enc = self.m.model.encoder(f).last_hidden_state
        ids = [self.prefix + self.p.tokenizer.encode(" " + t.strip(), add_special_tokens=False) + [self.eot]
               for t in texts]
        L = max(map(len, ids))
        x = torch.full((len(ids), L), self.eot, dtype=torch.long)
        m = torch.zeros((len(ids), L), dtype=torch.bool)
        for i, s in enumerate(ids):
            x[i, :len(s)] = torch.tensor(s)
            m[i, len(self.prefix):len(s)] = True
        x, m = x.cuda(), m.cuda()
        lg = self.m(encoder_outputs=(enc.expand(len(ids), -1, -1),), decoder_input_ids=x[:, :-1]).logits.float()
        lp = torch.log_softmax(lg, -1).gather(-1, x[:, 1:, None])[..., 0]
        return (lp * m[:, 1:]).sum(1).tolist()


def edited(H, c):
    ws = H.split()
    return " ".join(ws[:c["j1"]] + [c["t"]] + ws[c["j2"]:])


def part_edits(judge, rng):
    rows, out = [], {}
    get = load_audio_cache()
    for c in C3:
        d = corpus_dir(c)
        sents, words, doc_of = load_corpus(c)
        sd = {(s["session"], s["sent"]): s for s in sents}
        for L in LS:
            lpv = resume(d / f"bias_lpv{L}_lpv.jsonl")
            tr = {}
            for f in sorted(d.glob(f"lpv_trace_{L}*.jsonl")):
                tr.update(resume(f))
            keys = sorted(k for k in lpv if k in tr)
            dl, cm = json.loads((HERE / f"results/chosen_{L}.json").read_text())["arms"]["memllm"]
            todo, rej = [], []
            for k in keys:
                H, cands = tr[k]["H"], tr[k]["cands"]
                _, used = apply(H, cands, lambda x: accept(x, SRC, dl, cm))
                ids = {id(x) for x in used}
                for x in used:
                    todo.append((k, x, "accepted"))
                rej += [(k, x, "rejected") for x in cands if id(x) not in ids and set(x["src"]) & SRC
                        and x["cost"] is not None and x["delta"] is not None]
            todo += rng.sample(rej, min(N_REJ, len(rej)))
            todo.sort(key=lambda r: r[0])
            skipped = 0
            for k, x, kind in todo:
                s = sd[k]
                if s["end"] - s["start"] > 30:
                    skipped += 1
                    continue
                H = tr[k]["H"]
                lo, le = judge.score(get(c, s), [H, edited(H, x)])
                ref = set(LAB.toks(CAS.gold_text(words[k])))
                term = (LAB.toks(x["t"]) or [x["t"].lower()])[0]
                src = "mem+llm" if "mem" in x["src"] and set(x["src"]) & {"llm", "llmpair"} else \
                    "mem" if "mem" in x["src"] else "llm"
                rows.append({"corpus": c, "listener": L, "session": k[0], "sent": k[1], "kind": kind, "t": x["t"],
                             "src": src, "spotted": x["cost"] is not None, "in_ref": term in ref,
                             "lp_orig": lo, "lp_edit": le, "confirmed": le > lo})
            out[f"{c}|{L}"] = {"skipped_long": skipped}
            print(c, L, len(todo), "skipped", skipped, flush=True)
    return rows, out


def summarize(rows):
    g = defaultdict(list)
    for r in rows:
        y = int(r["confirmed"])
        g[(r["corpus"], r["listener"], r["kind"])].append(y)
        g[(r["corpus"], "all", r["kind"])].append(y)
        g[("all", "all", r["kind"])].append(y)
        if r["kind"] == "accepted":
            g[(r["corpus"], "all", "acc-src-" + r["src"])].append(y)
            g[(r["corpus"], "all", "acc-inref" if r["in_ref"] else "acc-notref")].append(y)
            g[("all", "all", "acc-src-" + r["src"])].append(y)
            g[("all", "all", "acc-inref" if r["in_ref"] else "acc-notref")].append(y)
            g[(r["corpus"], r["listener"], "acc-inref" if r["in_ref"] else "acc-notref")].append(y)
    return {"|".join(k): {"n": len(v), "confirmed": int(sum(v)), "share": sum(v) / len(v),
                          "ci95": wilson(sum(v), len(v))} for k, v in g.items()}


def part_boundaries(rng, n_sent=600):
    v = Verifier(V300)
    get = load_audio_cache()
    sents, words, doc_of = load_corpus("epic")
    pool = [s for s in sents if 1.0 < s["end"] - s["start"] <= 30]
    samp = sorted(rng.sample(pool, min(n_sent, len(pool))), key=lambda s: (s["session"], s["sent"]))
    ds, de, inside, nw = [], [], [], 0
    for s in samp:
        ws = [w for w in words[(s["session"], s["sent"])] if w.get("start") is not None and w["pos"] not in
              ("PUNCT", "SPAUSE") and any(ch.isalpha() for ch in w["token"])]
        if not ws:
            continue
        lp = v.emis(get("epic", s))
        sp = v.word_spans(lp, [w["token"].lower() for w in ws])
        for w, (a, b) in zip(ws, sp):
            if a < 0:
                continue
            nw += 1
            s0, e0 = w["start"] - s["start"], w["end"] - s["start"]
            s1, e1 = a * 0.02, (b + 1) * 0.02
            ds.append(abs(s0 - s1))
            de.append(abs(e0 - e1))
            inside.append(s1 <= (s0 + e0) / 2 <= e1)
    ds, de = np.array(ds), np.array(de)
    return {"sentences": len(samp), "words": nw, "median_abs_start_s": float(np.median(ds)),
            "median_abs_end_s": float(np.median(de)), "within_100ms_start": float((ds <= 0.1).mean()),
            "within_100ms_end": float((de <= 0.1).mean()), "within_100ms_both": float(((ds <= 0.1) & (de <= 0.1)).mean()),
            "mms_mid_inside_verifier_span": float(np.mean(inside))}


def main() -> int:
    rng = random.Random(7)
    out = {"boundaries": part_boundaries(rng)}
    print(out["boundaries"], flush=True)
    torch.cuda.empty_cache()
    judge = Judge()
    rows, out["skips"] = part_edits(judge, rng)
    write_jsonl(HERE / "results/model_check_edits.jsonl", rows)
    out["edits"] = summarize(rows)
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    (HERE / f"results/model_check_{ts}.json").write_text(json.dumps(out, indent=1))
    md = ["# exp63 model checks", "", f"Boundaries: {out['boundaries']}", "",
          "| group | n | confirmed by large-v3 | 95% CI |", "|---|---|---|---|"]
    for k, v in sorted(out["edits"].items()):
        md.append(f"| {k} | {v['n']} | {100*v['share']:.1f}% | {100*v['ci95'][0]:.1f}-{100*v['ci95'][1]:.1f} |")
    (HERE / f"results/model_check_{ts}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
