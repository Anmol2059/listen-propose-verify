"""exp50 -- journal (CSL special issue) data build, stage A.

For the 126 ES->EN EPIC v2.0 pairs, builds a word-level table for BOTH the
source speaker and the interpreter:

  * 16 kHz mono wav copies of source (.mp4) and interpreter (.wav) audio
  * every annotated token with its EPIC POS / paralinguistic tag
    (SPAUSE, FPAUSE, TRUNCATION, CORRECTION, MISPRONOUNCIATION, ...)
  * the sentence it belongs to (EPIC sentence alignment: start, duration)
  * word start/end times from MMS forced alignment of the gold transcript
    inside its sentence span (torchaudio MMS_FA, character CTC)

Output: data/journal/epic_words.jsonl (one row per token) and
        data/journal/epic_sentences.jsonl (one row per sentence).

    CUDA_VISIBLE_DEVICES=1 python experiments/exp50_journal_build/build.py
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PAIRS = REPO / "data/eval_subset/es_en_pairs.jsonl"
OUT = REPO / "data/journal"
AUDIO = OUT / "audio"
SR = 16000

MARKUP_POS = {"SPAUSE", "PUNCT", "FPAUSE", "CONTEXT"}


def to_wav(src: str, dst: Path) -> None:
    if dst.exists():
        return
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", src, "-ac", "1", "-ar", str(SR), str(dst)],
                   check=True)


def pause_seconds(tok: str) -> float | None:
    """EPIC silent-pause markup: (.) short, (..) medium, (1.08) explicit seconds."""
    if tok == "(.)":
        return 0.25  # EPIC guideline: short pause (< 0.5 s)
    if tok == "(..)":
        return 0.75  # medium pause (0.5-1 s)
    m = re.fullmatch(r"\((\d+(?:\.\d+)?)\)", tok)
    return float(m.group(1)) if m else None


def romanize(word: str) -> str:
    w = unicodedata.normalize("NFKD", word.lower())
    w = "".join(c for c in w if not unicodedata.combining(c))
    return re.sub(r"[^a-z']", "", w)


def read_tokens(ann_file: str) -> list[dict]:
    rows = []
    for line in open(ann_file, encoding="utf-8"):
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 3 or not parts[0].strip():
            continue
        rows.append({"token": parts[0].strip(), "lemma": parts[1].strip(), "pos": parts[2].strip()})
    return rows


def assign_sentences(tokens: list[dict], sentences: list[dict]) -> None:
    """Walk sentences' full_text tokens and the annotation rows in parallel."""
    i = 0
    for si, s in enumerate(sentences):
        for ft in s["full_text"].split():
            # skip annotation rows until one matches this full_text token
            j = i
            while j < len(tokens) and tokens[j]["token"].replace(" ", "") != ft:
                j += 1
            if j == len(tokens):  # unmatched -- leave pointer where it was
                continue
            for k in range(i, j + 1):
                tokens[k].setdefault("sent", si)
            i = j + 1
    last = 0
    for t in tokens:  # any stragglers inherit the previous sentence
        last = t.setdefault("sent", last)


def align_sentence(model, tokenizer, aligner, wav, s0: float, s1: float, words: list[str], device):
    import torch

    a, b = int(max(0, s0 - 0.1) * SR), int(min(len(wav), (s1 + 0.1) * SR))
    seg = torch.from_numpy(wav[a:b]).float().unsqueeze(0).to(device)
    keep = [k for k, w in enumerate(words) if romanize(w)]
    if not keep or seg.shape[1] < SR * 0.2:
        return {}
    with torch.inference_mode():
        emission, _ = model(seg)
        spans = aligner(emission[0], tokenizer([romanize(words[k]) for k in keep]))
    ratio = seg.shape[1] / emission.shape[1] / SR
    off = a / SR
    return {k: (off + sp[0].start * ratio, off + sp[-1].end * ratio) for k, sp in zip(keep, spans)}


def main() -> int:
    import librosa
    import torch
    import torchaudio

    OUT.mkdir(parents=True, exist_ok=True)
    AUDIO.mkdir(parents=True, exist_ok=True)
    pairs = [json.loads(l) for l in PAIRS.read_text().splitlines() if l.strip()]
    meta = json.loads((REPO / "datasets/extracted/04_metadata_v2.0/EPIC_v2.0_metadata.json").read_text())
    src_meta = {s["source_text_id"]: s for s in meta["sourceText"]}
    tgt_meta = {t["target_text_id"]: t for t in meta["targetText"]}
    actors = {a["actor_id"]: a for a in meta["actor"]}

    jobs = []
    for p in pairs:
        jobs.append((p["source_media_file"], AUDIO / f"{p['source_text_id']}.wav"))
        jobs.append((p["target_media_file"], AUDIO / f"{p['target_text_id']}.wav"))
    with ThreadPoolExecutor(32) as ex:
        list(ex.map(lambda j: to_wav(*j), jobs))
    print("audio converted", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    bundle = torchaudio.pipelines.MMS_FA
    model = bundle.get_model(with_star=False).to(device).eval()
    tokenizer, aligner = bundle.get_tokenizer(), bundle.get_aligner()

    fw = (OUT / "epic_words.jsonl").open("w")
    fs = (OUT / "epic_sentences.jsonl").open("w")
    n_fail = 0
    for pi, p in enumerate(pairs):
        sm = src_meta[p["source_text_id"]]
        act = actors.get(sm["actor_id"], {})
        session = {
            "session": p["source_text_id"], "speaker_id": sm["actor_id"],
            "speaker_sex": act.get("actor_sex"),
            "speaker_native_es": any(m["lang"] == "spa" and m["value"]
                                     for m in act.get("actor_language_mother_tongue", [])),
            "speaker_country": act.get("actor_country"), "delivery_mode": sm["delivery_mode"],
            "event_id": p["event_id"], "topic": p["specific_topic"],
        }
        for side, tid, tfile in [("speaker", p["source_text_id"], p["source_transcript_file"]),
                                 ("interpreter", p["target_text_id"], p["target_transcript_file"])]:
            wav, _ = librosa.load(str(AUDIO / f"{tid}.wav"), sr=SR, mono=True)
            sents = json.loads(Path(tfile.replace("05_transcripts", "08_alignments")
                                    .replace(".txt", ".json")).read_text())["sentences"]
            toks = read_tokens(tfile.replace("05_transcripts", "07_annotations"))
            assign_sentences(toks, sents)
            for si, s in enumerate(sents):
                s0, s1 = s["start"], s["start"] + s["duration"]
                idx = [k for k, t in enumerate(toks) if t["sent"] == si]
                lex = [k for k in idx if toks[k]["pos"] not in MARKUP_POS and pause_seconds(toks[k]["token"]) is None]
                try:
                    times = align_sentence(model, tokenizer, aligner, wav, s0, s1,
                                           [toks[k]["token"] for k in lex], device)
                except Exception as e:  # noqa: BLE001 -- too few frames etc.; fall back to uniform
                    n_fail += 1
                    times = {}
                if not times and lex:
                    step = (s1 - s0) / len(lex)
                    times = {j: (s0 + j * step, s0 + (j + 1) * step) for j in range(len(lex))}
                for j, k in enumerate(lex):
                    if j in times:
                        toks[k]["start"], toks[k]["end"] = round(times[j][0], 3), round(times[j][1], 3)
                fs.write(json.dumps({**session, "side": side, "text_id": tid, "sent": si,
                                     "start": s0, "end": s1, "text": s["full_text"]}) + "\n")
            for k, t in enumerate(toks):
                fw.write(json.dumps({**session, "side": side, "text_id": tid, "idx": k, **t,
                                     "pause_s": pause_seconds(t["token"])}) + "\n")
        print(f"{pi + 1}/{len(pairs)} {p['source_text_id']}  align-fallbacks so far {n_fail}", flush=True)
    fw.close()
    fs.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
