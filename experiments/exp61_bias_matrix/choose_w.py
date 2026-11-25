"""exp61 -- one rule for the bias weight of every decoder (calibration speeches).

Calibration: 20 EPIC speeches (common.calibration_docs, excluded from the EPIC
evaluation), oracle glossary, w in WS (tags cal_w<w>). For each decoder side
  whisper:asr   seamless:asr   seamless:st   nllb:mt (translation-side, on asr_none)
choose the w with the largest drop in domain-term loss (none - oracle) subject to
  Spanish outputs : WER(oracle) - WER(none) <= 0.01 (one point)
  English outputs : no degeneration -- mean length ratio oracle/none in [0.9, 1.15]
                    and the share of outputs with a 4-gram repeated >= 3 times at
                    most 1 point above none (EPIC has no reference translation)
ties -> the smaller w.

Then the REALISTIC glossary source is chosen the same way: Whisper (recognition
side, where the discovery methods were designed; SUGD reads Whisper's own
uncertainty) decodes the calibration speeches at the chosen w with each source
(sugd, tfidf, llm, fused); the source with the largest term-loss drop under the
same WER constraint is carried, with the oracle as upper bound, to every other
system (NLLB, SeamlessM4T, Qwen). Ties -> fused (the ICASSP paper's choice).
Writes results/chosen_w.json {chosen: {side: w}, source: <name>, ...}.

    venv/bin/python experiments/exp61_bias_matrix/choose_w.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO, SFX, chosen_file, corpus_dir, resume  # noqa: E402
from evaluate import score  # noqa: E402

WS = (1, 2, 3, 5, 8)
SIDES = {"whisper:asr": ("whisper:asr_none", "whisper:asr_oracle"),
         "seamless:asr": ("seamless:asr_none", "seamless:asr_oracle"),
         "seamless:st": ("seamless:st_none", "seamless:st_oracle"),
         "nllb:mt": ("nllb:mt_none", "nllb:mt_mt_oracle")}
if SFX:  # ASR=base: only the recognition side changes; NLLB / Seamless keep their own calibration
    SIDES = {"whisper:asr": (f"whisper{SFX}:asr_none", f"whisper{SFX}:asr_oracle")}


def degenerate(texts):
    def rep(t):
        w = t.split()
        c = Counter(tuple(w[i:i + 4]) for i in range(len(w) - 3))
        return bool(c) and max(c.values()) >= 3
    return sum(map(rep, texts)) / max(1, len(texts)), sum(len(t.split()) for t in texts)


def main() -> int:
    d = corpus_dir("epic")
    table = {}
    for w in WS:
        r = score("epic", f"cal_w{w}", "cal", effects=False)
        if not r:
            continue
        rows = {}
        for sname in ("whisper", "nllb", "seamless"):
            f = d / f"bias_{sname}_cal_w{w}.jsonl"
            if f.exists():
                for k, x in resume(f).items():
                    rows.setdefault(k, {}).update({f"{sname}:{c}": v for c, v in x.items()})
        for side, (b, c) in SIDES.items():
            if c not in r["arms"]:
                continue
            x, y = r["arms"][b], r["arms"][c]
            e = {"gain": x["loss"] - y["loss"], "loss_none": x["loss"], "loss_bias": y["loss"],
                 "harm": y.get("harm"), "rescue": y.get("rescue"), "p": y.get("mcnemar_p")}
            if "wer" in y:
                e["dwer"] = y["wer"] - x["wer"]
                e["ok"] = e["dwer"] <= 0.01
            else:
                rb, lb = degenerate([v[b] for v in rows.values()])
                rc, lc = degenerate([v[c] for v in rows.values()])
                e.update({"len_ratio": lc / max(1, lb), "rep_none": rb, "rep_bias": rc})
                e["ok"] = 0.9 <= e["len_ratio"] <= 1.15 and rc - rb <= 0.01
            table.setdefault(side, {})[w] = e
    chosen = {}
    for side, ws in table.items():
        ok = [(e["gain"], -w, w) for w, e in ws.items() if e["ok"]]
        chosen[side] = max(ok)[2] if ok else min(ws)
        print(side, {w: {k: round(v, 4) if isinstance(v, float) else v for k, v in e.items()} for w, e in ws.items()},
              "-> w =", chosen[side], flush=True)
    # realistic glossary source, on the calibration speeches at the chosen Whisper w
    import os
    import subprocess
    w = chosen.get("whisper:asr", 2)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "1")}
    subprocess.run([sys.executable, str(Path(__file__).parent / "whisper_bias.py"), "--corpus", "epic", "--docs", "cal",
                    "--w", str(w), "--arms", "none,sugd,tfidf,llm,fused", "--tag", "cal_src"], check=True, env=env)
    r = score("epic", "cal_src", "cal", effects=False)
    base = r["arms"][f"whisper{SFX}:asr_none"]
    src = {}
    for g in ("sugd", "tfidf", "llm", "fused"):
        x = r["arms"].get(f"whisper{SFX}:asr_{g}")
        if x:
            src[g] = {"gain": base["loss"] - x["loss"], "dwer": x["wer"] - base["wer"], "rescue": x.get("rescue"),
                      "harm": x.get("harm"), "p": x.get("mcnemar_p")}
    ok = [(v["gain"], g == "fused", g) for g, v in src.items() if v["dwer"] <= 0.01]
    source = max(ok)[2] if ok else "fused"
    print("sources", {g: {k: round(v, 4) if isinstance(v, float) else v for k, v in e.items()} for g, e in src.items()},
          "-> source =", source, flush=True)
    out = chosen_file()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"rule": __doc__, "table": table, "chosen": chosen, "source": source,
                               "source_table": src}, indent=1))
    print("wrote", out.relative_to(REPO))
    return 0


if __name__ == "__main__":
    sys.exit(main())
