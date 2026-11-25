"""exp52 -- journal stage C: per-word acoustic / paralinguistic features.

Units: every speaker-side content word (NOUN, PROPN, ADJ, VERB; alphabetic,
>= 4 chars) with a forced-aligned time span (exp50). The subset that is a
"rare term" (document frequency <= 5% of sessions, >= 5 chars) is flagged.

  --part prosody   (CPU, multiprocess)
      * eGeMAPSv02 functionals (88) on the word span (+-0.1 s) and on a
        +-1.5 s context window around it
      * Parselmouth F0 (mean, sd, range in semitones), intensity mean
      * timing: word duration, chars/s, local articulation rate
        (words/s in +-3 s), aligned gap before/after
      * EPIC manual paralinguistic annotation near the word (+-3 s):
        silent-pause time, filled pauses, truncations, self-corrections,
        mispronunciations, and whether the word itself is mispronounced
  --part ssl       (GPU)
      * WavLM-large hidden states, mean-pooled over the word span, all 25
        layers (float16)

    python experiments/exp52_journal_features/run.py --part prosody
    CUDA_VISIBLE_DEVICES=1 python experiments/exp52_journal_features/run.py --part ssl
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
J = REPO / "data/journal"
SR = 16000
CONTENT = {"NOUN", "PROPN", "ADJ", "VERB"}
STOP_TERMS = {"señor", "señora", "presidente", "comisión", "parlamento", "europeo", "europea",
              "consejo", "gracias", "muchas", "señorías", "comisario", "unión"}


def norm(w: str) -> str:
    w = unicodedata.normalize("NFKD", w.lower())
    return "".join(c for c in w if not unicodedata.combining(c))


def load_units() -> tuple[list[dict], dict]:
    by_text = defaultdict(list)
    for l in (J / "epic_words.jsonl").open():
        r = json.loads(l)
        by_text[(r["side"], r["text_id"])].append(r)
    df = Counter()
    for (side, _), toks in by_text.items():
        if side == "speaker":
            df.update({norm(t["token"]) for t in toks if t["token"].isalpha()})
    n_sess = sum(1 for k in by_text if k[0] == "speaker")
    units = []
    for (side, tid), toks in by_text.items():
        if side != "speaker":
            continue
        for t in toks:
            if (t["pos"] in CONTENT and t["token"].isalpha() and len(t["token"]) >= 4 and "start" in t):
                n = norm(t["token"])
                units.append({**{k: t[k] for k in ("session", "speaker_id", "speaker_sex", "speaker_native_es",
                                                    "delivery_mode", "event_id", "text_id", "idx", "token",
                                                    "lemma", "pos", "sent", "start", "end")},
                              "df": df[n] / n_sess,
                              "rare_term": df[n] / n_sess <= 0.05 and len(t["token"]) >= 5 and n not in STOP_TERMS})
    return units, by_text


def annotation_context(toks: list[dict], i: int, t0: float, t1: float) -> dict:
    """Manual EPIC paralinguistic labels within +-3 s of the word."""
    # tokens without times (markup) get the time of the nearest timed neighbour
    lo, hi = t0 - 3, t1 + 3
    feats = Counter()
    for j in range(max(0, i - 60), min(len(toks), i + 60)):
        u = toks[j]
        tt = u.get("start")
        if tt is None:  # markup: borrow neighbour time
            k = j
            while k > 0 and toks[k].get("end") is None:
                k -= 1
            tt = toks[k].get("end", t0)
        if not lo <= tt <= hi:
            continue
        if u.get("pause_s") is not None:
            feats["ann_pause_s"] += u["pause_s"]
        feats[{"FPAUSE": "ann_fpause", "TRUNCATION": "ann_trunc", "CORRECTION": "ann_corr",
               "MISPRONOUNCIATION": "ann_mispr"}.get(u["pos"], "_")] += 1
    feats.pop("_", None)
    prev = toks[i - 1] if i > 0 else {}
    nxt = toks[i + 1] if i + 1 < len(toks) else {}
    return {"ann_pause_s": feats["ann_pause_s"], "ann_fpause": feats["ann_fpause"],
            "ann_trunc": feats["ann_trunc"], "ann_corr": feats["ann_corr"], "ann_mispr": feats["ann_mispr"],
            "ann_pause_before": prev.get("pause_s") or 0.0, "ann_pause_after": nxt.get("pause_s") or 0.0,
            "ann_fpause_adjacent": int(prev.get("pos") == "FPAUSE" or nxt.get("pos") == "FPAUSE")}


def _prosody_session(args):
    import librosa
    import opensmile
    import parselmouth

    tid, units, toks = args
    wav, _ = librosa.load(str(J / "audio" / f"{tid}.wav"), sr=SR)
    smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                            feature_level=opensmile.FeatureLevel.Functionals)
    snd = parselmouth.Sound(wav.astype(np.float64), SR)
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=60, pitch_ceiling=500)
    f0 = pitch.selected_array["frequency"]
    f0_t = pitch.xs()
    inten = snd.to_intensity(time_step=0.01)
    it_v, it_t = inten.values[0], inten.xs()
    timed = [(t["start"], t["end"]) for t in toks if "start" in t]
    starts = np.array([a for a, _ in timed])
    idx_of = {t["idx"]: k for k, t in enumerate(toks)}
    out = []
    for u in units:
        s0, s1 = u["start"], u["end"]
        row = {"session": u["session"], "idx": u["idx"]}
        for name, a, b in [("w", s0 - 0.1, s1 + 0.1), ("c", s0 - 1.5, s1 + 1.5)]:
            seg = wav[int(max(0, a) * SR): int(min(len(wav) / SR, b) * SR)]
            if len(seg) < int(0.1 * SR):
                seg = np.pad(seg, (0, int(0.1 * SR) - len(seg)))
            f = smile.process_signal(seg, SR).iloc[0]
            row.update({f"{name}_{k}": float(v) for k, v in f.items()})
        m = (f0_t >= s0) & (f0_t <= s1) & (f0 > 0)
        v = f0[m]
        st = 12 * np.log2(v / 100) if len(v) else np.array([np.nan])
        row.update({"f0_mean_st": float(np.nanmean(st)), "f0_sd_st": float(np.nanstd(st)),
                    "f0_range_st": float(np.nanmax(st) - np.nanmin(st)) if len(v) else np.nan,
                    "voiced_frac": float(m.sum() / max(1, ((f0_t >= s0) & (f0_t <= s1)).sum())),
                    "int_mean_db": float(np.nanmean(it_v[(it_t >= s0) & (it_t <= s1)]))
                    if ((it_t >= s0) & (it_t <= s1)).any() else np.nan})
        dur = max(1e-3, s1 - s0)
        k = int(np.searchsorted(starts, s0))
        prev_end = timed[k - 1][1] if k > 0 else s0
        next_start = timed[k + 1][0] if k + 1 < len(timed) else s1
        row.update({"dur_s": dur, "chars_per_s": len(u["token"]) / dur,
                    "gap_before_s": max(0.0, s0 - prev_end), "gap_after_s": max(0.0, next_start - s1),
                    "local_rate_wps": float(((starts >= s0 - 3) & (starts <= s1 + 3)).sum() / (dur + 6))})
        row.update(annotation_context(toks, idx_of[u["idx"]], s0, s1))
        row["ann_self_mispr"] = int(toks[idx_of[u["idx"]]]["pos"] == "MISPRONOUNCIATION")
        out.append(row)
    return out


def part_prosody(units, by_text):
    import pandas as pd

    groups = defaultdict(list)
    for u in units:
        groups[u["text_id"]].append(u)
    jobs = [(tid, us, by_text[("speaker", tid)]) for tid, us in groups.items()]
    rows = []
    with Pool(48) as p:
        for i, r in enumerate(p.imap_unordered(_prosody_session, jobs)):
            rows += r
            if i % 10 == 0:
                print(f"prosody {i + 1}/{len(jobs)}", flush=True)
    pd.DataFrame(rows).to_parquet(J / "feat_prosody.parquet")


def part_ssl(units, device="cuda"):
    import librosa
    import torch
    from transformers import AutoFeatureExtractor, WavLMModel

    fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-large")
    model = WavLMModel.from_pretrained("microsoft/wavlm-large").to(device).eval().half()
    groups = defaultdict(list)
    for k, u in enumerate(units):
        groups[u["text_id"]].append(k)
    emb = np.zeros((len(units), 25, 1024), dtype=np.float16)
    for gi, (tid, ks) in enumerate(groups.items()):
        wav, _ = librosa.load(str(J / "audio" / f"{tid}.wav"), sr=SR)
        # process in 20 s windows with 2 s context on each side; take frames inside the word span
        win, ctx = 20.0, 2.0
        t = 0.0
        while t < len(wav) / SR:
            a, b = max(0, t - ctx), min(len(wav) / SR, t + win + ctx)
            inside = [k for k in ks if t <= units[k]["start"] < t + win]
            if inside:
                x = fe(wav[int(a * SR): int(b * SR)], sampling_rate=SR, return_tensors="pt").input_values
                with torch.inference_mode():
                    hs = model(x.to(device).half(), output_hidden_states=True).hidden_states
                H = torch.stack(hs, 0)[:, 0]  # (25, T, 1024)
                fps = H.shape[1] / (b - a)
                for k in inside:
                    i0 = int((units[k]["start"] - a) * fps)
                    i1 = max(i0 + 1, int((units[k]["end"] - a) * fps))
                    emb[k] = H[:, i0:i1].mean(1).float().cpu().numpy().astype(np.float16)
            t += win
        if gi % 10 == 0:
            print(f"ssl {gi + 1}/{len(groups)}", flush=True)
    np.save(J / "feat_wavlm.npy", emb)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["prosody", "ssl", "units"], required=True)
    ap.add_argument("--corpus", default="epic", help="epic, or a subfolder of data/journal (EPIC-format files)")
    a = ap.parse_args()
    global J
    if a.corpus != "epic":
        J = REPO / "data/journal" / a.corpus
    units, by_text = load_units()
    print(f"{len(units)} content-word units, {sum(u['rare_term'] for u in units)} rare-term units", flush=True)
    if a.part == "units":
        import pandas as pd
        pd.DataFrame(units).to_parquet(J / "units.parquet")
    elif a.part == "prosody":
        part_prosody(units, by_text)
    else:
        part_ssl(units)
    return 0


if __name__ == "__main__":
    sys.exit(main())
