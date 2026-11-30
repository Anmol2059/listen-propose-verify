"""exp63 final comparison: small listeners + LPV vs plain small, prompt biasing, larger models, end-to-end systems.

Units: MAIN domain terms (term_domain) of the evaluation documents (EPIC: the 106 non-calibration speeches). Same
units and sentences for every system. Per output column:
  Spanish: exact loss, spelling-tolerant loss (orth), SAID loss (exact loss on units some exp62 witness produced,
           i.e. excluding words the reference holds but nobody heard), WER
  English: loss of the term's English core on units whose English form is in the reference
Paired against the listener's own plain output: delta, rescue, harm, exact McNemar p; and "gap closed" towards
Whisper large-v3 without glossary (Spanish exact loss).

    venv/bin/python experiments/exp63_lpv/report.py [--listeners base small granite ctc300]
Writes results/report_<ts>.json and results/report_<ts>.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lpv_core import LAB, corpus_dir, load_corpus, resume  # noqa: E402
from common import CAS, J0, select_docs  # noqa: E402
from evaluate import mcnemar  # noqa: E402
from orth_fix import near_match  # noqa: E402
from replicate import load  # noqa: E402

C3 = ["epic", "europarlst_full", "covost2_all"]
NAMES = {"base": "Whisper base (74M)", "small": "Whisper small (244M)", "ctc300": "XLS-R CTC (300M)",
         "granite": "Granite-speech (2B)",
         "tiny": "Whisper tiny (39M)", "medium": "Whisper medium (769M)", "mms": "MMS-1B CTC (1B)",
         "large": "Whisper large-v3 (1.5B)", "seamless": "SeamlessM4T v2 ASR (2.3B)"}
LPV_ARMS = ["none", "mem", "llm", "memllm", "oracle", "spot3", "nover", "llmblind", "causalllm", "causal", "key", "spk"]
FILES = [("lpv", "", "asr", ""), ("lpv", "mt", "mt", "EN "), ("lpv", "mt600", "mt", "EN600 "),
         ("real", "", "asr", ""), ("real", "mt", "mt", "EN "), ("real", "mt600", "mt", "EN600 ")]


def refs() -> dict:
    """reference systems: label -> (file stem, column)"""
    return {"Whisper base, prompt oracle": ("bias_whisperbaseprompt_main", "asr_oracle"),
            "Whisper base, prompt prep": ("bias_whisperbaseprompt_main", "asr_prep"),
            "Whisper small, prompt oracle": ("bias_whispersmallprompt_night", "asr_oracle"),
            "Whisper medium": ("bias_whispermediumprompt_night", "asr_none"),
            "Whisper large-v3-turbo": ("bias_whisperlarge-v3-turboprompt_night", "asr_none"),
            "Whisper large-v3": ("bias_whisper_main", "asr_none"),
            "Whisper large-v3, prompt oracle": ("bias_whisperprompt_main", "asr_oracle"),
            "Whisper large-v3, prompt prep": ("bias_whisperprompt_main", "asr_prep"),
            "SeamlessM4T v2 large (2.3B) ASR": ("bias_seamless_main", "asr_none"),
            "EN: large-v3 + NLLB-3.3B": ("bias_nllb_main", "mt_none"),
            "EN: base + NLLB-3.3B": ("bias_nllbbase_main", "mt_none"),
            "EN: SeamlessM4T v2 direct ST": ("bias_seamless_main", "st_none"),
            "EN: Hibiki-Zero (3B, full-duplex S2ST)": ("bias_hibiki_main", "st_none"),
            "EN: large-v3 + Qwen2.5-14B": ("bias_llm_main", "llm_none")}


def run(corpus: str, listeners: list) -> dict:
    import jiwer
    d = corpus_dir(corpus)
    sents, words, doc_of = load_corpus(corpus)
    keep = select_docs(sents, doc_of, "eval")
    keys = {k for k in resume(d / "bias_whisperbase_main.jsonl") if doc_of.get(k[0]) in keep}
    cols = {}
    for L in listeners:
        for tag0, tag, prefix, lab in FILES:
            f = d / f"bias_lpv{L}{tag}_{tag0}.jsonl"
            r = resume(f)
            if not r or not keys <= set(r):
                continue
            for arm in LPV_ARMS:
                c = f"{prefix}_{arm}"
                if c in next(iter(r.values())):
                    cols[f"{NAMES[L]}|{lab}LPV {arm}"] = {k: r[k][c] for k in keys}
    for label, (stem, c) in refs().items():
        r = resume(d / f"{stem}.jsonl")
        if r and keys <= set(r) and c in next(iter(r.values())):
            cols[label] = {k: r[k][c] for k in keys}
    df = load(corpus, "large-v3", "term_domain")
    df = df[[(s, n) in keys for s, n in zip(df.session, df.sent)]].copy()
    au = pd.read_parquet(REPO_AUDIT / f"audit_{corpus}.parquet")[["session", "idx", "category"]]
    df = df.merge(au, on=["session", "idx"], how="left")
    said = (~df.category.isin(["unheard_local", "unheard_seg"])).values
    te = json.loads((J0 / "term_en.json").read_text())
    k_ = list(zip(df.session, df.sent))
    en = [LAB.stems(LAB.core(LAB.toks(te.get(t, "")))) for t in df.token]
    ok_en = df.y_st.notna().values
    skeys = sorted(keys)
    gold = [" ".join(LAB.toks(CAS.gold_text(words[k]))) or "x" for k in skeys]
    res, unit = {}, {}
    for name, h in cols.items():
        english = name.startswith("EN") or "|EN" in name
        if english:
            y = np.array([float(not LAB.contains(LAB.stems(LAB.toks(h[k])), e)) if ok and e else np.nan
                          for k, e, ok in zip(k_, en, ok_en)])
            m = ~np.isnan(y)
            res[name] = {"side": "en", "loss": float(np.nanmean(y)), "n": int(m.sum())}
        else:
            y = np.array([float(LAB.norm(t) not in set(LAB.toks(h[k]))) for t, k in zip(df.token, k_)])
            o = np.array([float(l and not near_match(t, h[k])) for t, k, l in zip(df.token, k_, y)])
            res[name] = {"side": "es", "loss": float(y.mean()), "loss_orth": float(o.mean()),
                         "loss_said": float(y[said].mean()), "n": int(len(y)),
                         "wer": float(jiwer.wer(gold, [" ".join(LAB.toks(h[k])) or "x" for k in skeys]))}
        unit[name] = y
    # paired against the listener's plain output
    for name in cols:
        if "|" not in name or name.endswith("LPV none"):
            continue
        base = name.rsplit("LPV ", 1)[0] + "LPV none"
        if base not in unit:
            continue
        a, b = unit[base], unit[name]
        m = ~(np.isnan(a) | np.isnan(b))
        a, b = a[m].astype(int), b[m].astype(int)
        r = res[name]
        r.update({"delta": float(b.mean() - a.mean()), "rescue": float(((a == 1) & (b == 0)).sum() / max(1, a.sum())),
                  "harm": float(((a == 0) & (b == 1)).sum() / max(1, (a == 0).sum())), "mcnemar_p": mcnemar(a, b)})
        if r["side"] == "es":
            r["delta_said"] = float(unit[name][said].mean() - unit[base][said].mean())
            big = res.get("Whisper large-v3")
            if big and res[base]["loss"] > big["loss"]:
                r["gap_closed_to_large_v3"] = float(-r["delta"] / (res[base]["loss"] - big["loss"]))
    return {"n_units": int(len(df)), "n_said": int(said.sum()), "n_sent": len(keys), "systems": res}


REPO_AUDIT = HERE.parent / "exp62_reference_audit/results"


def md(rep: dict) -> str:
    out = []
    for c, r in rep["corpora"].items():
        out.append(f"\n## {c}  (units {r['n_units']}, said {r['n_said']}, sentences {r['n_sent']})\n")
        out.append("| system | loss | orth | said | WER / EN | delta | harm | p | gap |\n|---|---|---|---|---|---|---|---|---|")
        for n, x in r["systems"].items():
            if x["side"] == "es":
                out.append(f"| {n} | {100*x['loss']:.1f} | {100*x['loss_orth']:.1f} | {100*x['loss_said']:.1f} | "
                           f"{100*x['wer']:.1f} | {100*x.get('delta', 0):+.1f} | {100*x.get('harm', 0):.2f} | "
                           f"{x.get('mcnemar_p', 1):.2g} | {x.get('gap_closed_to_large_v3', float('nan')):.2f} |")
            else:
                out.append(f"| {n} | {100*x['loss']:.1f} | | | EN n={x['n']} | {100*x.get('delta', 0):+.1f} | "
                           f"{100*x.get('harm', 0):.2f} | {x.get('mcnemar_p', 1):.2g} | |")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--listeners", nargs="+", default=["tiny", "base", "small", "ctc300", "medium", "mms", "granite", "large", "seamless"])
    ap.add_argument("--corpora", nargs="+", default=C3)
    a = ap.parse_args()
    rep = {"generated": datetime.now().isoformat(timespec="seconds"), "corpora": {}}
    for c in a.corpora:
        rep["corpora"][c] = run(c, a.listeners)
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / f"results/report_{ts}.json").write_text(json.dumps(rep, indent=1))
    (HERE / f"results/report_{ts}.md").write_text(md(rep))
    print(md(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
