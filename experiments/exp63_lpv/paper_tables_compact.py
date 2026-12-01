"""Compact main-text tables for the paper: three Whisper listeners (base, small, large-v3).

Reads the latest results/report_*.json and results/refree_*.json and writes, into journal_csl/tables/:
  lpv_main3.tex      exact term loss: plain, memory, LLM, memory + LLM, earlier days + LLM; WER plain -> earlier+LLM
  lpv_baselines3.tex the realistic LPV against prompt biasing and unverified LLM correction, loss (harm)
  lpv_verify3.tex    what the verifier contributes: memory proposals with full verification, Spot only, Fit only
  lpv_compact_macros.tex  summary numbers used in the abstract and highlights
Best value per row (main) or per listener block and column (baselines) in bold; stars: McNemar against plain.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "journal_csl" / "tables"
C3 = [("epic", "EPIC"), ("europarlst_full", "Europarl-ST"), ("covost2_all", "CoVoST~2")]
L3 = [("Whisper base (74M)", "base", "Whisper base"), ("Whisper small (244M)", "small", "Whisper small"),
      ("Whisper large-v3 (1.5B)", "large", "Whisper large-v3")]
ALL = ["Whisper tiny (39M)", "Whisper base (74M)", "Whisper small (244M)", "XLS-R CTC (300M)", "Whisper medium (769M)",
       "MMS-1B CTC (1B)", "Granite-speech (2B)", "Whisper large-v3 (1.5B)", "SeamlessM4T v2 ASR (2.3B)"]
PREP = {"base": "Whisper base, prompt prep", "large": "Whisper large-v3, prompt prep"}


def star(p):
    if p is None:
        return ""
    return "^{***}" if p < 1e-3 else "^{**}" if p < 1e-2 else "^{*}" if p < 0.05 else ""


def cell(v, p=None, bold=False, harm=None):
    s = f"{100 * v:.1f}"
    s = f"\\textbf{{{s}}}" if bold else s
    st = star(p)
    s += f"${st}$" if st else ""
    if harm is not None:
        s += f" ({100 * harm:.2f})"
    return s


def main() -> int:
    R = json.loads(sorted((HERE / "results").glob("report_*.json"))[-1].read_text())["corpora"]
    F = json.loads(sorted((HERE / "results").glob("refree_*.json"))[-1].read_text())["corpora"]

    # ---- main table
    arms = ["mem", "llm", "memllm", "causalllm"]
    rows = []
    for c, cname in C3:
        S = R[c]["systems"]
        rows.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{cname}}}}} \\\\")
        for key, _, lab in L3:
            none = S[f"{key}|LPV none"]
            vals = [S[f"{key}|LPV {a}"] for a in arms]
            best = min(round(100 * v["loss"], 1) for v in vals)
            cells = [f"{100 * none['loss']:.1f}"] + [cell(v["loss"], v.get("mcnemar_p"), round(100 * v["loss"], 1) == best)
                                                     for v in vals]
            wer = f"{100 * none['wer']:.1f} $\\to$ {100 * vals[-1]['wer']:.1f}"
            rows.append(f"\\quad {lab} & " + " & ".join(cells) + f" & {wer} \\\\")
    (OUT / "lpv_main3.tex").write_text("\n".join(rows) + "\n")

    # ---- baselines table
    rows = []
    for key, short, lab in L3:
        rows.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{lab}}}}} \\\\")
        block = []  # (label, [(loss, p, harm) per corpus])
        def add(label, getter):
            block.append((label, [getter(c) for c, _ in C3]))
        add("plain (no repair)", lambda c: (R[c]["systems"][f"{key}|LPV none"]["loss"], None, None))
        if short in PREP:
            add("prompt with prepared glossary", lambda c: (R[c]["systems"][PREP[short]]["loss"], None, None))
        add("prompt with spotted terms", lambda c: (F[c][short]["systems"]["spotprompt earlier days"]["loss"],
                                                    F[c][short]["systems"]["spotprompt earlier days"]["p"],
                                                    F[c][short]["systems"]["spotprompt earlier days"]["harm"]))
        add("unverified LLM correction", lambda c: (R[c]["systems"][f"{key}|LPV llmblind"]["loss"],
                                                    R[c]["systems"][f"{key}|LPV llmblind"].get("mcnemar_p"),
                                                    R[c]["systems"][f"{key}|LPV llmblind"]["harm"]))
        add("LPV, earlier records + LLM", lambda c: (R[c]["systems"][f"{key}|LPV causalllm"]["loss"],
                                                     R[c]["systems"][f"{key}|LPV causalllm"].get("mcnemar_p"),
                                                     R[c]["systems"][f"{key}|LPV causalllm"]["harm"]))
        add("LPV, own earlier transcripts + LLM", lambda c: (F[c][short]["systems"]["asrselfllm"]["loss"],
                                                             F[c][short]["systems"]["asrselfllm"]["p"],
                                                             F[c][short]["systems"]["asrselfllm"]["harm"]))
        best = [min(round(100 * b[1][i][0], 1) for b in block[1:]) for i in range(3)]
        for label, vals in block:
            cs = []
            for i, (loss, p, harm) in enumerate(vals):
                if label.startswith("plain"):
                    cs.append(f"{100 * loss:.1f}")
                else:
                    cs.append(cell(loss, p, round(100 * loss, 1) == best[i], harm if harm is not None else None)
                              + ("" if harm is not None else " (--)"))
            rows.append(f"\\quad {label} & " + " & ".join(cs) + " \\\\")
    (OUT / "lpv_baselines3.tex").write_text("\n".join(rows) + "\n")

    # ---- verifier table: Whisper base and large-v3
    rows = []
    for key, short, lab in (L3[0], L3[2]):
        rows.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{lab}}}}} \\\\")
        for arm, label in (("mem", "Spot + Fit + Explain (LPV)"), ("spot3", "Spot only"), ("nover", "Fit only")):
            cs = []
            for c, _ in C3:
                S = R[c]["systems"]
                v, n = S[f"{key}|LPV {arm}"], S[f"{key}|LPV none"]
                d = 100 * (v["loss"] - n["loss"])
                st = star(v.get("mcnemar_p"))
                ds = (f"$-${abs(d):.1f}" if d < -0.05 else f"+{d:.1f}" if d > 0.05 else "0.0") + (f"${st}$" if st else "")
                cs.append(f"{ds} / {100 * v['harm']:.2f}")
            rows.append(f"\\quad {label} & " + " & ".join(cs) + " \\\\")
    (OUT / "lpv_verify3.tex").write_text("\n".join(rows) + "\n")

    # ---- summary macros (nine listeners x three corpora, realistic arm)
    rel, werd, harm = [], [], []
    for c, _ in C3:
        S = R[c]["systems"]
        for L in ALL:
            n, v = S[f"{L}|LPV none"], S[f"{L}|LPV causalllm"]
            rel.append((n["loss"] - v["loss"]) / n["loss"])
            werd.append(n["wer"] - v["wer"])
            harm.append(v["harm"])
    rel3 = []
    for c, _ in C3:
        S = R[c]["systems"]
        for key, _, _ in L3:
            n, v = S[f"{key}|LPV none"], S[f"{key}|LPV causalllm"]
            rel3.append((n["loss"] - v["loss"]) / n["loss"])
    mac = {
        "rel-all-mean": f"{100 * sum(rel) / len(rel):.0f}",
        "rel-all-max": f"{100 * max(rel):.0f}",
        "rel3-mean": f"{100 * sum(rel3) / len(rel3):.0f}",
        "harm-all-max": f"{100 * max(harm):.1f}",
        "wer-drop-max": f"{100 * max(werd):.1f}",
        "wer-rise-max": f"{-100 * min(werd):.2f}",
    }
    for c, ab in (("epic", "epic"), ("europarlst_full", "ep"), ("covost2_all", "cv")):
        S = R[c]["systems"]
        for key, short, _ in L3:
            mac[f"{short}-{ab}-wer-none"] = f"{100 * S[f'{key}|LPV none']['wer']:.1f}"
            mac[f"{short}-{ab}-wer-real"] = f"{100 * S[f'{key}|LPV causalllm']['wer']:.1f}"
    (OUT / "lpv_compact_macros.tex").write_text(
        "".join(f"\\expandafter\\def\\csname lpv@{k}\\endcsname{{{v}}}\n" for k, v in mac.items()))
    print(mac)
    english3()
    return 0


def english3() -> None:
    """English table for the main text: the three Whisper listeners and the comparison systems, cut from the
    full table that paper_tables_lpv.py writes (tables/lpv_english.tex)."""
    keep = ("Whisper base + NLLB", "Whisper small + NLLB", "Whisper large-v3 + NLLB")
    lines = (OUT / "lpv_english.tex").read_text().splitlines()
    rows = [l for l in lines if l.startswith(keep)]
    i = lines.index("\\midrule")
    (OUT / "lpv_english3.tex").write_text("\n".join(rows + lines[i:]) + "\n")



if __name__ == "__main__":
    raise SystemExit(main())
