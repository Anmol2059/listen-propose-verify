"""exp57 -- journal: speaker state and identity (special-issue theme).

  --part affect    (GPU) dimensional emotion (arousal, dominance, valence) of
                   the SPEAKER in a +-1.5 s window around each content word and
                   of the INTERPRETER in [t, t+6] s after it, with the
                   audEERING wav2vec2-large-robust MSP-Podcast model
                   (Wagner et al., 2023). -> feat_affect.parquet
  --part intvoice  (CPU) interpreter voice right after the term, [t, t+6] s:
                   F0 mean/SD (semitones, z-normalised within the interpreter
                   recording), intensity, articulation rate from forced
                   alignment. -> feat_intvoice.parquet
  --part spkemb    (GPU) one speaker embedding per session (WavLM-base-plus-SV
                   x-vector, mean over 3 s chunks). -> spk_emb.npz
  --part icc       (CPU) share of loss variance between speakers vs. within:
                   latent-scale ICC from a random-intercept logistic model per
                   label, plus session-level prediction of loss rate from the
                   speaker embedding (leave-one-speaker-out ridge).

    CUDA_VISIBLE_DEVICES=0 python experiments/exp57_journal_speaker_state/run.py --part affect
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
J = REPO / "data/journal"
OUT = REPO / "experiments/exp57_journal_speaker_state/results"
SR = 16000
INT_AFTER = 6.0


def pairs() -> dict:
    """source session id -> interpreter text id."""
    return {json.loads(l)["source_text_id"]: json.loads(l)["target_text_id"]
            for l in (REPO / "data/eval_subset/es_en_pairs.jsonl").read_text().splitlines() if l.strip()}


# ----------------------------------------------------------------- affect
def load_affect_model(device):
    import torch
    import torch.nn as nn
    from transformers import Wav2Vec2Processor
    from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2Model, Wav2Vec2PreTrainedModel

    class RegressionHead(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.dense = nn.Linear(config.hidden_size, config.hidden_size)
            self.dropout = nn.Dropout(config.final_dropout)
            self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

        def forward(self, x):
            return self.out_proj(self.dropout(torch.tanh(self.dense(self.dropout(x)))))

    class EmotionModel(Wav2Vec2PreTrainedModel):
        def __init__(self, config):
            super().__init__(config)
            self.config = config
            self.wav2vec2 = Wav2Vec2Model(config)
            self.classifier = RegressionHead(config)
            self.init_weights()

        def forward(self, input_values):
            h = self.wav2vec2(input_values)[0].mean(1)
            return self.classifier(h)

    name = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
    proc = Wav2Vec2Processor.from_pretrained(name)
    model = EmotionModel.from_pretrained(name).to(device).eval()
    return proc, model  # outputs: arousal, dominance, valence (in [0, 1])


def part_affect(device="cuda"):
    import librosa
    import torch

    units = pd.read_parquet(J / "units.parquet")
    p2t = pairs()
    proc, model = load_affect_model(device)
    rows = []
    for gi, (sess, g) in enumerate(units.groupby("session")):
        wav_s = librosa.load(str(J / "audio" / f"{sess}.wav"), sr=SR)[0]
        wav_i = librosa.load(str(J / "audio" / f"{p2t[sess]}.wav"), sr=SR)[0]
        segs_s = [wav_s[int(max(0, u.start - 1.5) * SR): int((u.end + 1.5) * SR)] for u in g.itertuples()]
        segs_i = [wav_i[int(u.start * SR): int((u.end + INT_AFTER) * SR)] for u in g.itertuples()]
        out = {}
        for side, segs in (("spk", segs_s), ("int", segs_i)):
            preds = []
            for k in range(0, len(segs), 32):
                b = [s if len(s) >= SR // 2 else np.pad(s, (0, SR // 2 - len(s))) for s in segs[k:k + 32]]
                x = proc(b, sampling_rate=SR, return_tensors="pt", padding=True).input_values.to(device)
                with torch.inference_mode():
                    preds.append(model(x).float().cpu().numpy())
            out[side] = np.concatenate(preds)
        for k, u in enumerate(g.itertuples()):
            rows.append({"session": sess, "idx": u.idx,
                         **{f"aff_spk_{n}": float(out["spk"][k, j]) for j, n in enumerate(("arousal", "dominance", "valence"))},
                         **{f"aff_int_{n}": float(out["int"][k, j]) for j, n in enumerate(("arousal", "dominance", "valence"))}})
        if gi % 10 == 0:
            print(f"affect {gi + 1}/{units.session.nunique()}", flush=True)
    pd.DataFrame(rows).to_parquet(J / "feat_affect.parquet")


# ----------------------------------------------------------- interpreter voice
def _intvoice_session(args):
    import librosa
    import parselmouth

    sess, tid, units, istarts = args
    wav = librosa.load(str(J / "audio" / f"{tid}.wav"), sr=SR)[0]
    snd = parselmouth.Sound(wav.astype(np.float64), SR)
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=60, pitch_ceiling=500)
    f0, ft = pitch.selected_array["frequency"], pitch.xs()
    voiced = f0 > 0
    st_all = 12 * np.log2(f0[voiced] / 100)
    mu, sd = st_all.mean(), st_all.std()
    inten = snd.to_intensity(time_step=0.01)
    iv, it = inten.values[0], inten.xs()
    imu, isd = np.nanmean(iv), np.nanstd(iv)
    istarts = np.array(istarts)
    rows = []
    for u in units:
        a, b = u["start"], u["end"] + INT_AFTER
        m = (ft >= a) & (ft <= b) & voiced
        st = 12 * np.log2(f0[m] / 100)
        mi = (it >= a) & (it <= b)
        rows.append({"session": sess, "idx": u["idx"],
                     "iv_f0_z": float((st.mean() - mu) / sd) if len(st) else np.nan,
                     "iv_f0_sd": float(st.std()) if len(st) > 1 else np.nan,
                     "iv_int_z": float((np.nanmean(iv[mi]) - imu) / isd) if mi.any() else np.nan,
                     "iv_voiced_frac": float(m.sum() / max(1, ((ft >= a) & (ft <= b)).sum())),
                     "iv_rate_wps": float(((istarts >= a) & (istarts <= b)).sum() / (b - a))})
    return rows


def part_intvoice():
    from multiprocessing import Pool

    units = pd.read_parquet(J / "units.parquet")
    p2t = pairs()
    istarts = defaultdict(list)
    for l in (J / "epic_words.jsonl").open():
        r = json.loads(l)
        if r["side"] == "interpreter" and "start" in r:
            istarts[r["session"]].append(r["start"])
    jobs = [(s, p2t[s], g[["idx", "start", "end"]].to_dict("records"), istarts[s]) for s, g in units.groupby("session")]
    rows = []
    with Pool(48) as p:
        for r in p.imap_unordered(_intvoice_session, jobs):
            rows += r
    pd.DataFrame(rows).to_parquet(J / "feat_intvoice.parquet")
    print("intvoice rows", len(rows))


# ---------------------------------------------------------------- speaker emb
def part_spkemb(device="cuda"):
    import librosa
    import torch
    from transformers import AutoFeatureExtractor, WavLMForXVector

    fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
    model = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to(device).eval()
    sess = sorted(pd.read_parquet(J / "units.parquet").session.unique())
    embs = []
    for s in sess:
        wav = librosa.load(str(J / "audio" / f"{s}.wav"), sr=SR)[0]
        chunks = [wav[i:i + 3 * SR] for i in range(0, max(1, len(wav) - 3 * SR), 3 * SR)][:60]
        x = fe(chunks, sampling_rate=SR, return_tensors="pt", padding=True).to(device)
        with torch.inference_mode():
            e = model(**x).embeddings
        e = torch.nn.functional.normalize(e, dim=-1).mean(0)
        embs.append(e.cpu().numpy())
    np.savez(J / "spk_emb.npz", sessions=np.array(sess), emb=np.stack(embs))
    print("speaker embeddings", len(sess))


# -------------------------------------------------------------------- icc
def part_icc():
    from scipy.stats import spearmanr
    from sklearn.linear_model import RidgeCV
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

    OUT.mkdir(parents=True, exist_ok=True)
    rep = {"generated": datetime.now().isoformat(timespec="seconds"), "icc": {}, "spkemb": {}}
    emb = np.load(J / "spk_emb.npz", allow_pickle=True) if (J / "spk_emb.npz").exists() else None
    for m in ("large-v3", "large-v3-turbo", "medium", "small", "base", "w2v-xlsr-es"):
        df = pd.read_parquet(J / f"table_{m}.parquet")
        df = df[df.rare_term]
        for y in ("y_asr", "y_st", "y_mt", "y_int"):
            if m != "large-v3" and y in ("y_mt", "y_int"):
                continue  # identical across Whisper sizes
            d = df.dropna(subset=[y]).copy()
            for c in ("lex_logfreq", "lex_len"):
                d[c] = (d[c] - d[c].mean()) / d[c].std()
            out = {}
            for lvl in ("speaker_id", "session"):
                mod = BinomialBayesMixedGLM.from_formula(f"{y} ~ lex_logfreq + lex_len + lex_propn",
                                                         {"g": f"0 + C({lvl})"}, d)
                r = mod.fit_vb()
                var_u = float(np.exp(2 * r.vcp_mean[0]))
                out[lvl] = {"var": var_u, "icc": var_u / (var_u + np.pi ** 2 / 3)}
            rep["icc"][f"{m}/{y}"] = out
            print(f"ICC {m:8s} {y:5s} speaker={out['speaker_id']['icc']:.3f} session={out['session']['icc']:.3f}",
                  flush=True)
            if emb is not None:
                rate = d.groupby("session")[y].mean()
                spk = d.groupby("session").speaker_id.first()
                idx = {s: i for i, s in enumerate(emb["sessions"])}
                ss = [s for s in rate.index if s in idx]
                X = emb["emb"][[idx[s] for s in ss]]
                t = rate[ss].values
                g = spk[ss].values
                pred = np.zeros(len(ss))
                for sp in np.unique(g):  # leave-one-speaker-out
                    te = g == sp
                    pred[te] = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(X[~te], t[~te]).predict(X[te])
                rho, p = spearmanr(pred, t)
                rep["spkemb"][f"{m}/{y}"] = {"spearman": float(rho), "p": float(p), "n_sessions": len(ss)}
                print(f"    speaker-embedding -> session loss rate (LOSO): rho={rho:.3f} p={p:.3g}", flush=True)
    f = OUT / f"icc_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    f.write_text(json.dumps(rep, indent=1))
    print("wrote", f)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["affect", "intvoice", "spkemb", "icc"])
    a = ap.parse_args()
    {"affect": part_affect, "intvoice": part_intvoice, "spkemb": part_spkemb, "icc": part_icc}[a.part]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
