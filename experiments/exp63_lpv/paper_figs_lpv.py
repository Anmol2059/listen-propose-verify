"""exp63: pgfplots figures for the CSL paper, generated from the result files (no hand-copied numbers).

  figs/lpv_size.tex  term loss of each listener without and with LPV (realistic system: memory of earlier days
                     + LLM proposals), listeners ordered by size, one panel per corpus; Whisper large-v3 dashed.
                     Listeners whose runs are pending get a grey "pending" mark at their position.
  figs/lpv_gaps.tex  EPIC term loss by delivery mode and speaker sex, without (open) and with LPV memory + LLM
                     (filled), one panel per listener.

    venv/bin/python experiments/exp63_lpv/paper_figs_lpv.py
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "journal_csl/figs"
REPORT = HERE / "results/report_2026-11-27_16-46-00.json"
C3 = [("epic", "EPIC"), ("europarlst_full", "Europarl-ST"), ("covost2_all", "CoVoST~2")]
# (key, label, size, architecture): order = size
LIST = [("tiny", "tiny", "39M", "ed"), ("base", "base", "74M", "ed"), ("small", "small", "244M", "ed"),
        ("ctc300", "XLS-R", "300M", "ctc"), ("medium", "medium", "769M", "ed"), ("mms", "MMS", "1B", "ctc"),
        ("granite", "Granite", "2B", "llm")]
NAMES = {"tiny": "Whisper tiny (39M)", "base": "Whisper base (74M)", "small": "Whisper small (244M)",
         "ctc300": "XLS-R CTC (300M)", "medium": "Whisper medium (769M)", "mms": "MMS-1B CTC (1B)",
         "granite": "Granite-speech (2B)"}
MARK = {"ed": "*", "ctc": "square*", "llm": "diamond*"}
OPEN = {"ed": "o", "ctc": "square", "llm": "diamond"}


def latest(pat: str) -> dict:
    fs = sorted(glob.glob(str(HERE / "results" / pat)))
    return json.loads(Path(fs[-1]).read_text()) if fs else {}


def size_fig() -> str:
    rep = json.loads(REPORT.read_text())["corpora"]
    abl = latest("ablate_*.json").get("corpora", {})
    L = [r"\begin{tikzpicture}",
         r"\begin{groupplot}[group style={group size=3 by 1, horizontal sep=1.25cm},",
         r"  width=0.37\textwidth, height=5.0cm, ymin=0, xmin=0.4, xmax=7.6,",
         r"  xtick={1,...,7}, xticklabels={" + ",".join(f"{l} {s}" for _, l, s, _ in LIST) + "},",
         r"  xticklabel style={rotate=50, anchor=north east, inner sep=1pt, font=\scriptsize},",
         r"  yticklabel style={font=\scriptsize},",
         r"  ylabel style={font=\small}, title style={font=\small\bfseries, yshift=-4pt},",
         r"  ymajorgrids, grid style={black!8}, axis line style={black!60}, tick style={black!60}]"]
    for ci, (c, title) in enumerate(C3):
        s = rep[c]["systems"]
        top = max(x["loss"] for k, x in s.items() if "LPV none" in k and "EN" not in k) * 100
        ymax = 10 * (int(top / 10) + 1)
        L.append(rf"\nextgroupplot[title={{{title}}}, ymax={ymax}" + (", ylabel={term loss (\\%)}" if ci == 0 else "") + "]")
        big = s["Whisper large-v3"]["loss"] * 100
        L.append(rf"\addplot[dashed, thick, black!55, forget plot] coordinates {{(0.4,{big:.2f}) (7.6,{big:.2f})}};")
        L.append(rf"\node[font=\scriptsize, text=black!60, anchor=south west, inner sep=1pt] at (axis cs:0.45,{big:.2f}) {{large-v3}};")
        for x, (key, _, _, arch) in enumerate(LIST, 1):
            n = NAMES[key]
            if f"{n}|LPV none" not in s:
                L.append(rf"\node[font=\tiny, text=black!40, rotate=90, anchor=west] at (axis cs:{x},1) {{pending}};")
                continue
            p = s[f"{n}|LPV none"]["loss"] * 100
            r = abl.get(c, {}).get(key, {}).get("systems", {}).get("causalllm")
            q = r["loss"] * 100 if r else s[f"{n}|LPV memllm"]["loss"] * 100
            col = {"ed": "lpvblue", "ctc": "lpvteal", "llm": "lpvpurple"}[arch]
            L.append(rf"\draw[->, >={{Stealth[length=1.6mm]}}, thick, {col}] (axis cs:{x},{p:.2f}) -- (axis cs:{x},{q + 0.6:.2f});")
            L.append(rf"\addplot[only marks, mark={OPEN[arch]}, mark size=2.3pt, thick, {col}, forget plot] coordinates {{({x},{p:.2f})}};")
            L.append(rf"\addplot[only marks, mark={MARK[arch]}, mark size=2.3pt, {col}, forget plot] coordinates {{({x},{q:.2f})}};")
    L += [r"\end{groupplot}", r"\end{tikzpicture}"]
    return "\n".join(L) + "\n"


def gaps_fig() -> str:
    an = latest("analysis_*.json")["C"]["epic"]
    rows = [("read-out", "impromptu_vs_read", "read-out"), ("mixed", "mixed_vs_read", "mixed"),
            ("impromptu", "impromptu_vs_read", "impromptu"), ("male", "female_vs_male", "male"),
            ("female", "female_vs_male", "female")]
    L = [r"\begin{tikzpicture}",
         r"\begin{groupplot}[group style={group size=4 by 1, horizontal sep=0.35cm, yticklabels at=edge left},",
         r"  width=0.3\textwidth, height=4.6cm, xmin=5, xmax=35, ymin=0.4, ymax=5.6, y dir=reverse,",
         r"  ytick={1,...,5}, yticklabels={read-out, mixed, impromptu, male, female},",
         r"  yticklabel style={font=\scriptsize}, xticklabel style={font=\scriptsize}, xtick={10,20,30},",
         r"  xlabel={term loss (\%)}, xlabel style={font=\scriptsize}, title style={font=\small\bfseries, yshift=-4pt},",
         r"  xmajorgrids, grid style={black!8}, axis line style={black!60}, tick style={black!60}]"]
    for key in ("base", "small", "ctc300", "granite"):
        g = an[key]
        L.append(rf"\nextgroupplot[title={{{NAMES[key].split(' (')[0]}}}]")
        L.append(r"\draw[black!25] (axis cs:5,3.5) -- (axis cs:35,3.5);")
        for y, (_, grp, k) in enumerate(rows, 1):
            a, b = g[grp]["loss_plain"][k] * 100, g[grp]["loss_lpv"][k] * 100
            L.append(rf"\draw[thick, lpvblue!60] (axis cs:{a:.2f},{y}) -- (axis cs:{b:.2f},{y});")
            L.append(rf"\addplot[only marks, mark=o, mark size=2.2pt, thick, lpvnavy, forget plot] coordinates {{({a:.2f},{y})}};")
            L.append(rf"\addplot[only marks, mark=*, mark size=2.2pt, lpvblue, forget plot] coordinates {{({b:.2f},{y})}};")
    L += [r"\end{groupplot}", r"\end{tikzpicture}"]
    return "\n".join(L) + "\n"


def main() -> int:
    head = ("% generated by experiments/exp63_lpv/paper_figs_lpv.py -- do not edit\n"
            r"\definecolor{lpvnavy}{HTML}{2B3A55}\definecolor{lpvblue}{HTML}{3B6FB6}"
            r"\definecolor{lpvteal}{HTML}{2E8B78}\definecolor{lpvpurple}{HTML}{7A5AA8}" "\n")
    (OUT / "lpv_size.tex").write_text(head + size_fig())
    (OUT / "lpv_gaps.tex").write_text(head + gaps_fig())
    print("wrote", OUT / "lpv_size.tex", OUT / "lpv_gaps.tex")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
