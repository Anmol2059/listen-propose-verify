"""exp55 -- journal E3: build Europarl-ST and CoVoST 2 in the EPIC word format.

Writes data/journal/<corpus>/{epic_words.jsonl, epic_sentences.jsonl, audio/}
(same schema as exp50, so exp51 cascade and exp52 features run unchanged
with --corpus <corpus>). POS tags come from spaCy es_core_news_md (UD tags,
same tag set as EPIC's annotation); word times from MMS forced alignment of
the gold Spanish segment text inside its segment span.

  europarlst : Europarl-ST v1.1 es->en, dev + test (session = speech,
               speaker = linkedpolitics member ID, sentence = segment)
  europarlst_full : dev + test + train (11,165 segments), for the scaled replication
  covost2_all : the WHOLE CoVoST 2 es->en test split (13,221 utterances, all 8
               shards, data/covost2_all from exp59 dl_covost_all.py)
  covost2    : the 6,612-utterance half of CoVoST 2 es->en test used in the
               ICASSP paper (session = utterance, speaker = client_id)

    CUDA_VISIBLE_DEVICES=1 python experiments/exp55_journal_crosscorpus/build.py --corpus europarlst
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/exp50_journal_build"))
from build import SR, align_sentence  # noqa: E402

EST = REPO / "datasets/europarl_st/v1.1/es"


def to_wav(src: Path, dst: Path) -> None:
    if not dst.exists():
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-ac", "1", "-ar", str(SR), str(dst)],
                       check=True)


def europarl_segments(splits=("dev", "test")) -> list[dict]:
    segs = []
    for split in splits:
        d = EST / "en" / split
        spk = dict(zip(d.joinpath("speeches.lst").read_text().split(),
                       [l.rsplit("_", 1)[-1] for l in d.joinpath("speakers.lst").read_text().splitlines()]))
        lst = d.joinpath("segments.lst").read_text().splitlines()
        es = d.joinpath("segments.es").read_text().splitlines()
        en = d.joinpath("segments.en").read_text().splitlines()
        assert len(lst) == len(es) == len(en)
        for l, s, t in zip(lst, es, en):
            aud, a, b = l.split()
            segs.append({"session": aud, "speaker_id": f"ep_{spk.get(aud, aud)}", "split": split,
                         "start": float(a), "end": float(b), "text": s.strip(), "ref_en": t.strip(),
                         "src_audio": EST / "audios" / f"{aud}.m4a"})
    return segs


def covost_segments(manifest: str = "covost2_half8shards") -> list[dict]:
    segs = []
    for l in (REPO / "data" / manifest / "manifest.jsonl").open():
        d = json.loads(l)
        segs.append({"session": d["id"], "speaker_id": f"cv_{d['client_id'][:16]}", "split": "test",
                     "start": 0.0, "end": None, "text": d["sentence_es"], "ref_en": d["translation_en"],
                     "src_audio": REPO / d["audio_path"]})
    return segs


def main() -> int:
    import librosa
    import spacy
    import torch
    import torchaudio

    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, choices=["europarlst", "europarlst_full", "covost2", "covost2_all"])
    a = ap.parse_args()
    out = REPO / "data/journal" / a.corpus
    (out / "audio").mkdir(parents=True, exist_ok=True)
    segs = (europarl_segments() if a.corpus == "europarlst" else
            europarl_segments(("dev", "test", "train")) if a.corpus == "europarlst_full" else
            covost_segments("covost2_all") if a.corpus == "covost2_all" else covost_segments())
    srcs = {s["session"]: s["src_audio"] for s in segs}
    with ThreadPoolExecutor(32) as ex:
        list(ex.map(lambda kv: to_wav(kv[1], out / "audio" / f"{kv[0]}.wav"), srcs.items()))
    print(f"{a.corpus}: {len(segs)} segments, {len(srcs)} audio files, "
          f"{len({s['speaker_id'] for s in segs})} speakers", flush=True)

    nlp = spacy.load("es_core_news_md", disable=["ner", "parser", "lemmatizer"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bundle = torchaudio.pipelines.MMS_FA
    model = bundle.get_model(with_star=False).to(device).eval()
    tokenizer, aligner = bundle.get_tokenizer(), bundle.get_aligner()

    sent_no: dict[str, int] = {}
    wav_cache: dict[str, object] = {}
    fw = (out / "epic_words.jsonl").open("w")
    fs = (out / "epic_sentences.jsonl").open("w")
    docs = nlp.pipe((s["text"] for s in segs), batch_size=256)
    for i, (s, doc) in enumerate(zip(segs, docs)):
        sid = s["session"]
        if sid not in wav_cache:
            wav_cache = {sid: librosa.load(str(out / "audio" / f"{sid}.wav"), sr=SR)[0]}
        wav = wav_cache[sid]
        s1 = s["end"] if s["end"] is not None else len(wav) / SR
        si = sent_no.get(sid, 0)
        sent_no[sid] = si + 1
        toks = [{"token": t.text, "lemma": t.text.lower(), "pos": "PUNCT" if t.is_punct else t.pos_}
                for t in doc if not t.is_space]
        lex = [k for k, t in enumerate(toks) if t["pos"] != "PUNCT"]
        try:
            times = align_sentence(model, tokenizer, aligner, wav, s["start"], s1,
                                   [toks[k]["token"] for k in lex], device)
        except Exception:  # noqa: BLE001
            times = {}
        base = {"session": sid, "speaker_id": s["speaker_id"], "speaker_sex": None, "speaker_native_es": None,
                "speaker_country": None, "delivery_mode": None, "event_id": s["split"], "topic": None}
        fs.write(json.dumps({**base, "side": "speaker", "text_id": sid, "sent": si, "start": s["start"],
                             "end": s1, "text": s["text"], "ref_en": s["ref_en"]}, ensure_ascii=False) + "\n")
        for j, k in enumerate(lex):
            if j in times:
                toks[k]["start"], toks[k]["end"] = round(times[j][0], 3), round(times[j][1], 3)
        for k, t in enumerate(toks):
            fw.write(json.dumps({**base, "side": "speaker", "text_id": sid, "sent": si,
                                 "idx": f"{si}_{k}", **t, "pause_s": None}, ensure_ascii=False) + "\n")
        if i % 500 == 0:
            print(f"  {i}/{len(segs)}", flush=True)
    fw.close()
    fs.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
