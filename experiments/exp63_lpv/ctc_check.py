"""exp63 step 0b: can an independent acoustic model VERIFY a proposed term? (training-free, symbolic accept rule)

Verifier: wav2vec2 XLS-R Spanish character CTC (jonatasgrosman/wav2vec2-large-xlsr-53-spanish; a different family
from Whisper). For a sentence's audio and the small recogniser's hypothesis H, the candidate edit puts term t where
the gold term sits in H (difflib alignment of gold vs hypothesis tokens: replace the aligned span, or insert).
Score = log p_CTC(H') - log p_CTC(H) (full CTC likelihood, all alignments). Accept if > delta.
Positives: terms Whisper base loses (orth) that some witness produces (SAID, exp62 audit).
Negatives: (u) the same edit for UNHEARD terms (never said: must be rejected);
           (d) the edit with a DISTRACTOR term instead (a random other verified domain term of similar length);
           (k) a distractor replacing a correctly recognised term in its sentence.
Reports AUC of score for positives vs each negative set, and accept rates at delta = 0 and at the delta that keeps
the distractor false-accept rate at 5%.

    CUDA_VISIBLE_DEVICES=1 venv/bin/python experiments/exp63_lpv/ctc_check.py
"""
from __future__ import annotations

import difflib
import json
import random
import sys
import unicodedata
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
for p in ("exp61_bias_matrix", "exp58_journal_judge", "exp59_journal_scale", "exp62_reference_audit"):
    sys.path.insert(0, str(REPO / "experiments" / p))
from audit import missed, witnesses  # noqa: E402
from common import LAB, corpus_dir, load_corpus, select_docs  # noqa: E402
from replicate import load  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
MODEL = "jonatasgrosman/wav2vec2-large-xlsr-53-spanish"
N_PER = {"epic": 400, "europarlst_full": 400, "covost2_all": 400}
rng = random.Random(2026)


class CTC:
    def __init__(self):
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
        self.p = Wav2Vec2Processor.from_pretrained(MODEL)
        self.m = Wav2Vec2ForCTC.from_pretrained(MODEL).cuda().eval().half()
        self.vocab = self.p.tokenizer.get_vocab()
        self.blank = self.p.tokenizer.pad_token_id
        self.sep = self.vocab.get("|")
        self.cache = {}

    def emis(self, key, wav):
        if key not in self.cache:
            x = self.p(wav, sampling_rate=16000, return_tensors="pt").input_values.cuda().half()
            with torch.no_grad():
                self.cache[key] = torch.log_softmax(self.m(x).logits.float(), -1)[0].cpu()
        return self.cache[key]

    def ids(self, text: str) -> list[int]:
        out = []
        for ch in text.lower():
            if ch == " ":
                if out and out[-1] != self.sep:
                    out.append(self.sep)
            elif ch in self.vocab:
                out.append(self.vocab[ch])
            else:
                base = unicodedata.normalize("NFD", ch)[0]
                if base in self.vocab:
                    out.append(self.vocab[base])
        return [i for i in out] or [self.sep]

    def logp(self, lp, text: str) -> float:
        y = torch.tensor(self.ids(text))
        if len(y) * 1 > lp.shape[0]:
            return -1e9
        return -float(torch.nn.functional.ctc_loss(lp.unsqueeze(1), y.unsqueeze(0), torch.tensor([lp.shape[0]]),
                                                    torch.tensor([len(y)]), blank=self.blank, reduction="sum",
                                                    zero_infinity=True))


def edit(gold: list[str], hyp: list[str], gi: int, term: str) -> str:
    """hypothesis with the span aligned to gold position gi replaced by (or the term inserted at) its place"""
    g = [LAB.norm(w) for w in gold]
    h = [LAB.norm(w) for w in hyp]
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=g, b=h, autojunk=False).get_opcodes():
        if i1 <= gi < i2 or (op == "insert" and i1 == gi):
            if op == "equal":
                return " ".join(hyp)
            if op == "replace":
                return " ".join(hyp[:j1] + [term] + hyp[j2:])
            if op == "delete":
                return " ".join(hyp[:j1] + [term] + hyp[j1:])
    return " ".join(hyp + [term])


def auc(pos, neg) -> float:
    pos, neg = np.asarray(pos), np.asarray(neg)
    if not len(pos) or not len(neg):
        return float("nan")
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def main() -> int:
    import soundfile as sf
    OUT.mkdir(parents=True, exist_ok=True)
    ctc = CTC()
    rep = {}
    for corpus in ("epic", "europarlst_full", "covost2_all"):
        sents, words, doc_of = load_corpus(corpus)
        keep = select_docs(sents, doc_of, "eval")
        hyp, w7, _ = witnesses(corpus)
        smeta = {(s["session"], s["sent"]): s for s in sents}
        df = load(corpus, "large-v3", "term_domain")
        df = df[[(doc_of.get(s) in keep) and ((s, n) in hyp) for s, n in zip(df.session, df.sent)]]
        pool = sorted({LAB.norm(t) for t in df.token if len(t) >= 5})
        bylen = {}
        for w in pool:
            bylen.setdefault(len(w) // 3, []).append(w)
        items = {"pos": [], "unheard": [], "distr_lost": [], "distr_kept": []}
        for tok, s, n in zip(df.token, df.session, df.sent):
            h = hyp[(s, n)]
            base = h["whisperbase:asr_none"]
            gold = [w["token"] if isinstance(w, dict) and "token" in w else w for w in LAB.toks(CAS_gold(words[(s, n)]))]
            gi = next((i for i, w in enumerate(gold) if LAB.norm(w) == LAB.norm(tok)), None)
            if gi is None:
                continue
            ht = base.split()
            d = rng.choice([w for w in bylen.get(len(LAB.norm(tok)) // 3, pool) if w != LAB.norm(tok)] or pool)
            if missed(tok, base):
                said = not all(missed(tok, v) for v in h.values())
                items["pos" if said else "unheard"].append(((s, n), base, edit(gold, ht, gi, tok)))
                items["distr_lost"].append(((s, n), base, edit(gold, ht, gi, d)))
            else:
                # correctly recognised: replace the term occurrence in the hypothesis by a distractor
                hn = [LAB.norm(w) for w in ht]
                if LAB.norm(tok) in hn:
                    j = hn.index(LAB.norm(tok))
                    items["distr_kept"].append(((s, n), base, " ".join(ht[:j] + [d] + ht[j + 1:])))
        for k in items:
            rng.shuffle(items[k])
            items[k] = items[k][:N_PER[corpus]]
        scores = {k: [] for k in items}
        audio = {}
        for k, lst in items.items():
            for key, h0, h1 in lst:
                m = smeta[key]
                if m["session"] not in audio:
                    audio = {m["session"]: sf.read(str(corpus_dir(corpus) / "audio" / f"{m['session']}.wav"))}
                wav, sr = audio[m["session"]]
                seg = wav[int(m["start"] * sr):int(m["end"] * sr)]
                if seg.ndim > 1:
                    seg = seg.mean(1)
                lp = ctc.emis(key, seg.astype(np.float32))
                scores[k].append(ctc.logp(lp, h1) - ctc.logp(lp, h0))
            print(f"  {corpus} {k}: n={len(scores[k])}", flush=True)
        ctc.cache.clear()
        neg = scores["distr_lost"] + scores["distr_kept"]
        delta5 = float(np.quantile(neg, 0.95)) if neg else 0.0
        acc = lambda v, t: float(np.mean(np.asarray(v) > t)) if len(v) else float("nan")
        r = {k: {"n": len(v), "median": float(np.median(v)) if v else None, "accept_at_0": acc(v, 0),
                 "accept_at_far5": acc(v, delta5)} for k, v in scores.items()}
        r["delta_far5"] = delta5
        r["auc_pos_vs_unheard"] = auc(scores["pos"], scores["unheard"])
        r["auc_pos_vs_distr_lost"] = auc(scores["pos"], scores["distr_lost"])
        r["auc_pos_vs_distr_kept"] = auc(scores["pos"], scores["distr_kept"])
        rep[corpus] = r
        print(f"{corpus}: AUC said vs unheard {r['auc_pos_vs_unheard']:.3f} | vs distractor (lost) "
              f"{r['auc_pos_vs_distr_lost']:.3f} | vs distractor (kept) {r['auc_pos_vs_distr_kept']:.3f}", flush=True)
        for k in items:
            print(f"   {k:11s} n={r[k]['n']:4d} median {r[k]['median']}  accept@0 {r[k]['accept_at_0']:.2f}  "
                  f"accept@FAR5% (delta {delta5:.2f}) {r[k]['accept_at_far5']:.2f}", flush=True)
    (OUT / "ctc_check.json").write_text(json.dumps(rep, indent=1))
    return 0


def CAS_gold(ws):
    from common import CAS
    return CAS.gold_text(ws)


if __name__ == "__main__":
    sys.exit(main())
