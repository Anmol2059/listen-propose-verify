"""exp51 -- journal stage B: sentence-segmented cascade with uncertainty.

For every EPIC source sentence (gold sentence spans from exp50, long ones
split at forced-aligned word boundaries into <=28 s chunks):

  * Whisper greedy decode with per-token entropy, grouped into words (H_i)
  * N=5 sampled decodes (T=0.7) -> per-word disagreement D_i (SUGD signals)
  * NLLB-200-3.3B translation (beam 5) of the ASR sentence AND of the gold
    sentence, so MT errors can be separated from ASR errors per sentence

Also translates every rare Spanish content word in isolation (the English
target form used for term-level labels), cached to data/journal/term_en.json.

    CUDA_VISIBLE_DEVICES=0 python experiments/exp51_journal_cascade/run.py --model large-v3
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
J = REPO / "data/journal"
SR = 16000
MAX_CHUNK = 28.0
N_SAMPLES, TEMP = 5, 0.7


def chunks_for_sentence(words: list[dict], s0: float, s1: float) -> list[tuple[float, float]]:
    if s1 - s0 <= MAX_CHUNK:
        return [(s0, s1)]
    out, a = [], s0
    timed = [w for w in words if "end" in w]
    for w in timed:
        if w["end"] - a > MAX_CHUNK - 1 and w["start"] > a + 1:
            out.append((a, w["start"]))
            a = w["start"]
    out.append((a, s1))
    return out


class Whisper:
    def __init__(self, name: str, device: str):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.proc = WhisperProcessor.from_pretrained(f"openai/whisper-{name}")
        self.model = WhisperForConditionalGeneration.from_pretrained(
            f"openai/whisper-{name}", torch_dtype=torch.float16).to(device).eval()
        self.device = device

    def _feats(self, audio):
        f = self.proc(audio, sampling_rate=SR, return_tensors="pt").input_features
        return f.to(self.device, torch.float16)

    @torch.inference_mode()
    def run(self, audio: np.ndarray) -> dict:
        feats = self._feats(audio)
        g = self.model.generate(feats, language="es", task="transcribe", do_sample=False, num_beams=1,
                                output_scores=True, return_dict_in_generate=True, max_new_tokens=440)
        ids = g.sequences[0].tolist()
        n_prompt = len(ids) - len(g.scores)
        gen_ids = ids[n_prompt:]
        ents, lps = [], []
        for t, step in zip(gen_ids, g.scores):
            lp = torch.log_softmax(step[0].float(), -1)
            p = lp.exp()  # suppressed tokens have -inf logits: 0 * -inf would be NaN
            ents.append(float(-(p * lp.clamp_min(-1e4)).sum()))
            lps.append(float(lp[t]))
        tok = self.proc.tokenizer
        strs = tok.convert_ids_to_tokens(gen_ids)
        words, cur, ce, cl = [], [], [], []
        for tid, s, e, l in zip(gen_ids, strs, ents, lps):
            if s.startswith("<|"):
                continue
            if (s.startswith("Ġ") or not cur) and cur:
                words.append([tok.decode(cur).strip(), float(np.mean(ce)), float(np.min(cl)), len(cur)])
                cur, ce, cl = [], [], []
            cur.append(tid); ce.append(e); cl.append(l)
        if cur:
            words.append([tok.decode(cur).strip(), float(np.mean(ce)), float(np.min(cl)), len(cur)])
        words = [w for w in words if w[0]]
        s = self.model.generate(feats.repeat(N_SAMPLES, 1, 1), language="es", task="transcribe",
                                do_sample=True, temperature=TEMP, max_new_tokens=440)
        samples = [t.strip() for t in self.proc.batch_decode(s, skip_special_tokens=True)]
        gw = [w[0].lower().strip(".,;:!?¿¡\"") for w in words]
        dis = np.zeros(len(gw))
        for smp in samples:
            sw = [x.lower().strip(".,;:!?¿¡\"") for x in smp.split()]
            matched = set()
            for tag, i1, i2, _, _ in SequenceMatcher(a=gw, b=sw, autojunk=False).get_opcodes():
                if tag == "equal":
                    matched.update(range(i1, i2))
            dis += [0 if i in matched else 1 for i in range(len(gw))]
        dis /= N_SAMPLES
        return {"words": [{"w": w[0], "H": w[1], "minlogp": w[2], "ntok": w[3], "D": float(d)}
                          for w, d in zip(words, dis)],
                "text": " ".join(w[0] for w in words), "samples": samples}


CTC_MODELS = {"w2v-xlsr-es": "jonatasgrosman/wav2vec2-large-xlsr-53-spanish"}


class CTC:
    """A second ASR family: character CTC (wav2vec2 XLS-R fine-tuned on Spanish), no LM.

    Same per-word signals as Whisper so the feature table is unchanged:
      H       mean frame entropy over the word's non-blank frames
      minlogp min over those frames of the log-prob of the emitted symbol
      ntok    number of characters
      D       MC-dropout disagreement: word absent from N_SAMPLES dropout-on decodes
    """

    def __init__(self, name: str, device: str):
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
        self.proc = Wav2Vec2Processor.from_pretrained(CTC_MODELS[name])
        self.model = Wav2Vec2ForCTC.from_pretrained(CTC_MODELS[name]).to(device).eval()
        self.device = device
        self.blank = self.proc.tokenizer.pad_token_id
        self.sep = self.proc.tokenizer.convert_tokens_to_ids("|")

    def _decode_ids(self, ids):
        return self.proc.decode(ids).strip()

    @torch.inference_mode()
    def run(self, audio: np.ndarray) -> dict:
        x = self.proc(audio, sampling_rate=SR, return_tensors="pt").input_values.to(self.device)
        lp = torch.log_softmax(self.model(x).logits[0].float(), -1)
        ent = -(lp.exp() * lp).sum(-1).cpu().numpy()
        best = lp.argmax(-1).cpu().numpy()
        blp = lp.max(-1).values.cpu().numpy()
        words, cur, ce, cl, prev = [], [], [], [], None
        for t, (b, e, l) in enumerate(zip(best, ent, blp)):
            if b != self.blank and b != self.sep and b != prev:
                cur.append(int(b))
            if b != self.blank and b != self.sep:
                ce.append(e); cl.append(l)
            if b == self.sep and cur:
                words.append([self._decode_ids(cur), float(np.mean(ce)), float(np.min(cl)), len(cur)])
                cur, ce, cl = [], [], []
            prev = b
        if cur:
            words.append([self._decode_ids(cur), float(np.mean(ce)), float(np.min(cl)), len(cur)])
        words = [w for w in words if w[0]]
        self.model.train()  # MC dropout
        samples = []
        for _ in range(N_SAMPLES):
            samples.append(self.proc.batch_decode(self.model(x).logits.argmax(-1))[0].strip())
        self.model.eval()
        gw = [w[0].lower() for w in words]
        dis = np.zeros(len(gw))
        for smp in samples:
            sw = smp.lower().split()
            matched = set()
            for tag, i1, i2, _, _ in SequenceMatcher(a=gw, b=sw, autojunk=False).get_opcodes():
                if tag == "equal":
                    matched.update(range(i1, i2))
            dis += [0 if i in matched else 1 for i in range(len(gw))]
        dis /= N_SAMPLES
        return {"words": [{"w": w[0], "H": w[1], "minlogp": w[2], "ntok": w[3], "D": float(d)}
                          for w, d in zip(words, dis)],
                "text": " ".join(w[0] for w in words), "samples": samples}


class NLLB:
    def __init__(self, device: str):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        name = "facebook/nllb-200-3.3B"
        self.tok = AutoTokenizer.from_pretrained(name, src_lang="spa_Latn")
        self.model = AutoModelForSeq2SeqLM.from_pretrained(name, torch_dtype=torch.float16).to(device).eval()
        self.device = device
        self.eng = self.tok.convert_tokens_to_ids("eng_Latn")

    @torch.inference_mode()
    def __call__(self, texts: list[str], bs: int = 16) -> list[str]:
        out = []
        for i in range(0, len(texts), bs):
            b = self.tok(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True,
                         max_length=400).to(self.device)
            g = self.model.generate(**b, forced_bos_token_id=self.eng, num_beams=5, max_new_tokens=400)
            out += self.tok.batch_decode(g, skip_special_tokens=True)
        return out


def gold_text(toks: list[dict]) -> str:
    skip = {"SPAUSE", "PUNCT", "FPAUSE", "CONTEXT"}
    return " ".join(t["token"].rstrip("=") for t in toks if t["pos"] not in skip and t.get("pause_s") is None)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="large-v3")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--terms", action="store_true", help="also build isolated term translations")
    ap.add_argument("--corpus", default="epic", help="epic, or a subfolder of data/journal (EPIC-format files)")
    a = ap.parse_args()
    global J
    if a.corpus != "epic":
        J = REPO / "data/journal" / a.corpus
    import librosa

    words = defaultdict(list)
    for l in (J / "epic_words.jsonl").open():
        r = json.loads(l)
        if r["side"] == "speaker":
            words[(r["session"], r["sent"])].append(r)
    sents = [json.loads(l) for l in (J / "epic_sentences.jsonl").open()]
    sents = [s for s in sents if s["side"] == "speaker"]

    out_f = J / f"cascade_{a.model}.jsonl"
    done = set()
    if out_f.exists():
        done = {(r["session"], r["sent"]) for r in map(json.loads, out_f.open())}
    asr = CTC(a.model, a.device) if a.model in CTC_MODELS else Whisper(a.model, a.device)
    mt = NLLB(a.device)
    audio_cache = {}
    with out_f.open("a") as f:
        for i, s in enumerate(sents):
            key = (s["session"], s["sent"])
            if key in done:
                continue
            if s["session"] not in audio_cache:
                audio_cache = {s["session"]: librosa.load(str(J / "audio" / f"{s['session']}.wav"), sr=SR)[0]}
            wav = audio_cache[s["session"]]
            toks = words[key]
            gold = gold_text(toks)
            parts = []
            for c0, c1 in chunks_for_sentence(toks, s["start"], s["end"]):
                seg = wav[int(max(0, c0 - 0.15) * SR): int((c1 + 0.15) * SR)]
                if len(seg) < SR * 0.3:
                    continue
                parts.append(asr.run(seg))
            hyp = " ".join(p["text"] for p in parts).strip()
            tr = mt([hyp or ".", gold or "."])
            f.write(json.dumps({"session": s["session"], "sent": s["sent"], "start": s["start"],
                                "end": s["end"], "gold": gold, "asr": hyp,
                                "asr_words": [w for p in parts for w in p["words"]],
                                "asr_samples": [p["samples"] for p in parts],
                                "mt_asr": tr[0] if hyp else "", "mt_gold": tr[1] if gold else ""},
                               ensure_ascii=False) + "\n")
            f.flush()
            if i % 50 == 0:
                print(f"{a.model} {i}/{len(sents)}", flush=True)

    if a.terms:
        sys.path.insert(0, str(REPO))
        tf = REPO / "data/journal/term_en.json"  # one cache shared by all corpora
        cache = json.loads(tf.read_text()) if tf.exists() else {}
        cand = sorted({r["token"] for v in words.values() for r in v
                       if r["pos"] in {"NOUN", "PROPN", "ADJ", "VERB"} and len(r["token"]) >= 4
                       and r["token"].isalpha()} - set(cache))
        print("isolated term translations:", len(cand), flush=True)
        for i in range(0, len(cand), 64):
            b = cand[i:i + 64]
            cache.update(dict(zip(b, mt(b, bs=64))))
            tf.write_text(json.dumps(cache, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
