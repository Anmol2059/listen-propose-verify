"""exp63 Listen-Propose-Verify(-Repair): shared pieces.

A small recogniser (the LISTENER) writes a hypothesis H. A character CTC model of another family (the VERIFIER,
wav2vec2 XLS-R Spanish) gives frame log-posteriors for the same audio. Symbolic candidates (term memory of other
sittings, LLM proposals, or the oracle list) are
  spotted   : best local CTC alignment of the candidate's characters in the frames (free start / end, Viterbi),
              scored relative to the frame-wise best path -> a frame span and a spotting cost (<= 0)
  located   : the hypothesis words whose forced-aligned frames overlap the span
  verified  : edit H -> H' (overlapping words replaced, or the term inserted); score
              delta = log p_CTC(H' | audio) - log p_CTC(H | audio)  (full CTC likelihood, all alignments)
An edit is applied if delta exceeds a margin chosen on the calibration speeches. Nothing is trained.
"""
from __future__ import annotations

import json
import sys
import unicodedata
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
for p in ("exp61_bias_matrix", "exp58_journal_judge", "exp59_journal_scale", "exp60_journal_terms",
          "exp62_reference_audit"):
    sys.path.insert(0, str(REPO / "experiments" / p))
from common import LAB, corpus_dir, load_corpus, resume  # noqa: E402,F401

V300 = "jonatasgrosman/wav2vec2-large-xlsr-53-spanish"
V1B = "jonatasgrosman/wav2vec2-xls-r-1b-spanish"
HERE = Path(__file__).resolve().parent
NEG = -1e4


class Verifier:
    def __init__(self, name: str = V300, device: str = "cuda"):
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
        self.name = name
        self.p = Wav2Vec2Processor.from_pretrained(name)
        self.m = Wav2Vec2ForCTC.from_pretrained(name).to(device).eval().half()
        self.dev = device
        self.vocab = self.p.tokenizer.get_vocab()
        self.inv = {i: c for c, i in self.vocab.items()}
        self.blank = self.p.tokenizer.pad_token_id
        self.sep = self.vocab.get("|")

    @torch.no_grad()
    def emis(self, wav: np.ndarray) -> torch.Tensor:
        """[T, V] log-posteriors (float32, on device); long audio in 30 s windows"""
        x = self.p(wav, sampling_rate=16000, return_tensors="pt").input_values[0]
        win = 16000 * 30
        outs = []
        for i in range(0, len(x), win):
            seg = x[i:i + win]
            if len(seg) < 800:
                seg = torch.nn.functional.pad(seg, (0, 800 - len(seg)))
            outs.append(self.m(seg[None].to(self.dev).half()).logits.float()[0])
        return torch.log_softmax(torch.cat(outs), -1)

    def greedy(self, lp: torch.Tensor) -> str:
        ids = lp.argmax(-1).tolist()
        out, prev = [], None
        for i in ids:
            if i != prev and i != self.blank:
                out.append(self.inv.get(i, ""))
            prev = i
        return " ".join("".join(out).replace("|", " ").split())

    def ids(self, text: str, sep: bool = True) -> list[int]:
        out = []
        for ch in text.lower():
            if ch == " " or ch == "-":
                if sep and out and out[-1] != self.sep:
                    out.append(self.sep)
            elif ch in self.vocab and ch != "|":
                out.append(self.vocab[ch])
            else:
                b = unicodedata.normalize("NFD", ch)[0]
                if b in self.vocab and b != "|":
                    out.append(self.vocab[b])
        while out and out[-1] == self.sep:
            out.pop()
        return out

    def logp(self, lp: torch.Tensor, text: str) -> float:
        y = self.ids(text)
        if not y:
            y = [self.sep]
        T = lp.shape[0]
        need = len(y) + sum(a == b for a, b in zip(y, y[1:]))
        if need > T:
            return NEG * 10
        return -float(torch.nn.functional.ctc_loss(lp[:, None], torch.tensor([y], device=lp.device),
                                                    torch.tensor([T]), torch.tensor([len(y)]), blank=self.blank,
                                                    reduction="sum", zero_infinity=True))

    @torch.no_grad()
    def spot(self, lp: torch.Tensor, cands: list[str], chunk: int = 4096) -> list[tuple[float, int, int]]:
        """per candidate (cost, start frame, end frame): best Viterbi path of the candidate's characters over any
        frame span, minus the frame-wise best path over the same span (cost <= 0; 0 = the frames read the term)"""
        lpn = lp - lp.max(-1, keepdim=True).values  # [T, V] <= 0
        # whole words only: the candidate is framed by word separators; one synthetic separator frame at each
        # end of the utterance stands for the missing boundary
        pad = torch.full((1, lpn.shape[1]), NEG, device=lp.device)
        pad[0, self.sep] = 0.0
        lpn = torch.cat([pad, lpn, pad])
        T = lpn.shape[0]
        res = [(NEG, 0, 0)] * len(cands)
        seqs = [[self.sep] + s + [self.sep] if s else [] for s in (self.ids(c, sep=True) for c in cands)]
        order = [i for i, s in enumerate(seqs) if s and len(s) <= T]
        for c0 in range(0, len(order), chunk):
            idx = order[c0:c0 + chunk]
            L = max(len(seqs[i]) for i in idx)
            S = 2 * L + 1
            N = len(idx)
            ext = torch.full((N, S), self.blank, dtype=torch.long)
            last = torch.empty(N, dtype=torch.long)
            for r, i in enumerate(idx):
                s = seqs[i]
                ext[r, 1:2 * len(s):2] = torch.tensor(s)
                last[r] = 2 * len(s) - 1  # last character state
            ext = ext.to(lp.device)
            last = last.to(lp.device)
            valid = torch.arange(S, device=lp.device)[None] <= (last + 1)[:, None]
            skip = torch.zeros((N, S), dtype=torch.bool, device=lp.device)
            skip[:, 2:] = (ext[:, 2:] != self.blank) & (ext[:, 2:] != ext[:, :-2])
            alpha = torch.full((N, S), NEG, device=lp.device)
            start = torch.zeros((N, S), dtype=torch.long, device=lp.device)
            best = torch.full((N,), NEG, device=lp.device)
            bs = torch.zeros(N, dtype=torch.long, device=lp.device)
            be = torch.zeros(N, dtype=torch.long, device=lp.device)
            rows = torch.arange(N, device=lp.device)
            for t in range(T):
                e = lpn[t][ext]  # [N, S]
                a1 = torch.cat([torch.full((N, 1), NEG, device=lp.device), alpha[:, :-1]], 1)
                a2 = torch.cat([torch.full((N, 2), NEG, device=lp.device), alpha[:, :-2]], 1)
                a2 = torch.where(skip, a2, torch.full_like(a2, NEG))
                s1 = torch.cat([start[:, :1], start[:, :-1]], 1)
                s2 = torch.cat([start[:, :2], start[:, :-2]], 1)
                stk = torch.stack([alpha, a1, a2])
                m, arg = stk.max(0)
                st = torch.stack([start, s1, s2]).gather(0, arg[None])[0]
                # fresh start at the first character at frame t
                fresh = m[:, 1] < 0.0
                m[:, 1] = torch.where(fresh, torch.zeros_like(m[:, 1]), m[:, 1])
                st[:, 1] = torch.where(fresh, torch.full_like(st[:, 1], t), st[:, 1])
                alpha = torch.where(valid, m + e, torch.full_like(m, NEG))
                start = st
                endv = alpha[rows, last]
                upd = endv > best
                best = torch.where(upd, endv, best)
                bs = torch.where(upd, start[rows, last], bs)
                be = torch.where(upd, torch.full_like(be, t), be)
            for r, i in enumerate(idx):
                res[i] = (float(best[r]), max(0, int(bs[r]) - 1), max(0, min(T - 3, int(be[r]) - 1)))
        return res

    def word_spans(self, lp: torch.Tensor, words: list[str]) -> list[tuple[int, int]]:
        """forced alignment of the hypothesis words -> (first frame, last frame) per word (empty words: (-1,-1))"""
        import torchaudio.functional as AF
        ids, owner = [], []
        for wi, w in enumerate(words):
            s = self.ids(w, sep=False)
            if not s:
                continue
            if ids:
                ids.append(self.sep)
                owner.append(-1)
            ids += s
            owner += [wi] * len(s)
        spans = [(-1, -1)] * len(words)
        if not ids:
            return spans
        T = lp.shape[0]
        need = len(ids) + sum(a == b for a, b in zip(ids, ids[1:]))
        if need > T:
            return spans
        ali, _ = AF.forced_align(lp[None].float(), torch.tensor([ids], dtype=torch.int32, device=lp.device),
                                 blank=self.blank)
        ali = ali[0].tolist()
        # walk the frame labels back to target positions
        pos, prev = -1, self.blank
        first, lastf = {}, {}
        for t, a in enumerate(ali):
            if a != self.blank and (a != prev or prev == self.blank):
                pos += 1
            if a != self.blank and 0 <= pos < len(owner) and owner[pos] >= 0:
                wi = owner[pos]
                first.setdefault(wi, t)
                lastf[wi] = t
            prev = a
        for wi in first:
            spans[wi] = (first[wi], lastf[wi])
        return spans


def edits_for(words: list[str], spans: list[tuple[int, int]], a: int, b: int, term: str, max_w: int = 3):
    """candidate edits (j1, j2, text): replace words[j1:j2] by term, for contiguous runs of words overlapping
    frames [a, b] (up to max_w words); if none overlaps, insertion at the frame position"""
    ov = [j for j, (s, e) in enumerate(spans) if s >= 0 and e >= a and s <= b]
    out = []
    if ov:
        lo, hi = min(ov), max(ov)
        for j1 in range(lo, hi + 1):
            for j2 in range(j1 + 1, min(hi, j1 + max_w - 1) + 2):
                out.append((j1, j2))
    else:
        j = next((j for j, (s, e) in enumerate(spans) if s >= 0 and s > b), len(words))
        out.append((j, j))
    return [(j1, j2, " ".join(words[:j1] + [term] + words[j2:])) for j1, j2 in out]


def load_audio_cache():
    import soundfile as sf
    cache = {}

    def get(corpus: str, s: dict):
        key = (corpus, s["session"])
        if key not in cache:
            cache.clear()
            cache[key] = sf.read(str(corpus_dir(corpus) / "audio" / f"{s['session']}.wav"), dtype="float32")
        wav, sr = cache[key]
        seg = wav[int(s["start"] * sr):int(s["end"] * sr)]
        if seg.ndim > 1:
            seg = seg.mean(1)
        return seg
    return get


def write_jsonl(path: Path, rows) -> None:
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
