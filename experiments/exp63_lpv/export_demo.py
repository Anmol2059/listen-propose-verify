"""Export three Europarl-ST examples for the interactive walk-through (web/ of the code repo).

Writes <out>/data/examples.json and <out>/public/audio/<name>.mp3 (the Next.js site in web/). Everything comes from the actual run: Whisper base
transcript, the LPV trace (candidates, spotting score s, Delta, Delta_del, frame span), the calibrated setting, the
repaired transcripts per proposer arm and their NLLB-200 3.3B translations.

    venv/bin/python experiments/exp63_lpv/export_demo.py --out <repo>/web
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_video as mv  # noqa: E402
from decode import ARMS, accept, apply  # noqa: E402
from lpv_core import corpus_dir, load_corpus, resume  # noqa: E402
from common import CAS  # noqa: E402

STORY = {
    "arancel": ("A term the recognizer missed",
                "The speaker says arancel (tariff). Whisper base writes the non-word la lanzel, and the translation "
                "talks about 'the price of lanzel'."),
    "cicaa": ("A term the record writes but the speaker did not say",
              "The official record writes CICAA (the Spanish acronym), but the speaker said ICAT in English. A glossary "
              "would push the recorded form; LPV only accepts what the audio supports."),
    "marruecos": ("A wrong guess the audio rejects",
                  "The speaker says Marruecos (Morocco). Whisper base writes como arruecos. Reading text only, the "
                  "language model guesses arroces (rice); the term memory proposes Marruecos. Only one of them fits "
                  "the audio."),
    "pepinos": ("A correct word the language model would break",
                "Whisper base is right: pepinos (cucumbers). The language model, reading text only, 'corrects' it to "
                "pimientos (peppers). The acoustic check rejects that edit."),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "public/audio").mkdir(parents=True, exist_ok=True)
    ex, _ = mv.load()
    chosen = json.loads((HERE / "results/chosen_base.json").read_text())["arms"]
    d = corpus_dir("europarlst_full")
    llm = resume(d / "lpv_llm_base.jsonl")
    global WORDS
    WORDS = load_corpus("europarlst_full")[1]
    res = []
    for name in ("arancel", "marruecos", "pepinos"):
        e = ex[name]
        tr, k = e["trace"], e["key"]
        H = tr["H"]
        ws = H.split()
        dl, cm = chosen["memllm"]
        _, used = apply(H, tr["cands"], lambda x: accept(x, ARMS["memllm"], dl, cm))
        used_ids = {id(x) for x in used}
        cands = []
        for x in tr["cands"]:
            srcs = set(x["src"])
            if not srcs & ARMS["memllm"]:
                continue  # oracle-only candidates are not part of the deployable system
            reasons = []
            if x["delta"] <= dl:
                reasons.append("the edited sentence does not fit the audio better than the original (Delta <= 0)")
            if x.get("ddel", x["delta"]) <= 0:
                reasons.append("the term does not explain the frames better than deleting the words (Delta_del <= 0)")
            if x["cost"] is not None and x["cost"] <= cm:
                reasons.append(f"the audio does not read the term clearly (s = {x['cost']:.1f} below the floor {cm})")
            ok = accept(x, ARMS["memllm"], dl, cm)
            cands.append({"term": x["t"], "from": sorted({"memory" if s == "mem" else "language model"
                                                        for s in srcs if s in ("mem", "llm", "llmpair")}),
                          "direct_substitution": x["cost"] is None,
                          "replaces": " ".join(ws[x["j1"]:x["j2"]]) or "(insert)", "span": [x["j1"], x["j2"]],
                          "s": x["cost"], "delta": x["delta"], "ddel": x.get("ddel"),
                          "frames": [x["a"], x["b"]] if x["a"] is not None else None,
                          "accepted": bool(ok), "applied": id(x) in used_ids, "why_rejected": reasons})
        cands.sort(key=lambda c: (not c["accepted"], -(c["s"] if c["s"] is not None else -50)))
        L = llm.get(k, {})
        ref = CAS.gold_text(WORDS[k])
        audio = f"audio/{name}.mp3"
        wav = out / f"public/audio/{name}.wav"
        sf.write(str(wav), e["audio"], e["sr"])
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-ac", "1", "-b:a", "64k",
                        str(out / "public" / audio)], check=True)
        wav.unlink()
        res.append({"id": name, "title": STORY[name][0], "story": STORY[name][1],
                    "session": k[0], "sentence": k[1], "duration": round(e["dur"], 2), "audio": audio,
                    "said": ref, "listener": "Whisper base (74M)", "H": H,
                    "memory_size": tr.get("n_uniq"),
                    "llm_suggestions": [{"wrong": w, "correct": r} for w, r in (L.get("pairs") or [])],
                    "settings": {"delta": dl, "c_min": cm},
                    "arms": {"memory": chosen["mem"], "llm": chosen["llm"], "both": chosen["memllm"]},
                    "candidates": cands,
                    "repaired": {"memory": e["lpv"].get("asr_mem"), "llm": e["lpv"].get("asr_llm"),
                                 "both": e["lpv"].get("asr_memllm"), "unverified_llm": e["lpv"].get("asr_llmblind")},
                    "english": {"plain": e["mt"].get("mt_none"), "memory": e["mt"].get("mt_mem"),
                                "llm": e["mt"].get("mt_llm"), "both": e["mt"].get("mt_memllm"),
                                "unverified_llm": e["mt"].get("mt_llmblind")},
                    "frame_ms": 20})
    # the stored mt_llmblind predates the all-pairs unverified baseline: translate those strings again with the
    # paper's NLLB-200 3.3B settings (fp16, beam 5, at most 400 new tokens)
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("facebook/nllb-200-3.3B", src_lang="spa_Latn")
    m = AutoModelForSeq2SeqLM.from_pretrained("facebook/nllb-200-3.3B", dtype=torch.float16).to("cuda").eval()
    eng = tok.convert_tokens_to_ids("eng_Latn")
    for r in res:
        x = tok([r["repaired"]["unverified_llm"]], return_tensors="pt", truncation=True, max_length=400).to("cuda")
        with torch.inference_mode():
            g = m.generate(**x, forced_bos_token_id=eng, num_beams=5, max_new_tokens=400)
        r["english"]["unverified_llm"] = tok.batch_decode(g, skip_special_tokens=True)[0]
    (out / "data/examples.json").write_text(json.dumps({"examples": res}, ensure_ascii=False, indent=1))
    print("wrote", out / "data/examples.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
