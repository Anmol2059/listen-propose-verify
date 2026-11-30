"""Paper table: memory without reference text and spot-then-prompt (from the latest results/refree_*.json).

    venv/bin/python experiments/exp63_lpv/paper_table_refree.py
Writes journal_csl/tables/lpv_refree.tex (rows only) and journal_csl/tables/lpv_refree_macros.tex.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "journal_csl/tables"
C3 = ["epic", "europarlst_full", "covost2_all"]
CS = {"epic": "epic", "europarlst_full": "ep", "covost2_all": "cv"}
LIST = [("base", "Whisper base"), ("small", "Whisper small"), ("ctc300", "XLSR-53 CTC"), ("granite", "Granite-speech"),
        ("large", "Whisper large-v3"), ("seamless", "SeamlessM4T v2")]
SYS = [("plain", "plain"), ("LPV earlier days + LLM", "LPV, earlier days + LLM"),
       ("asrselfllm", "LPV, own transcripts + LLM"), ("asrlargellm", "LPV, large-v3 transcripts + LLM"),
       ("spotprompt earlier days", "prompt with spotted terms")]
KEY = {"plain": "none", "LPV earlier days + LLM": "real", "asrselfllm": "asrself", "asrlargellm": "asrlarge",
       "spotprompt earlier days": "spotcausal", "spotprompt full memory": "spotfull", "LPV full memory + LLM": "memllm"}


def star(p):
    return "^{***}" if p < 1e-3 else "^{**}" if p < 1e-2 else "^{*}" if p < 0.05 else ""


def main():
    R = json.loads(sorted((HERE / "results").glob("refree_*.json"))[-1].read_text())["corpora"]
    rows, mac = [], []
    for L, name in LIST:
        rows.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{name}}}}} \\\\")
        for s, label in SYS:
            if s == "asrlargellm" and L == "large":
                continue
            cells = []
            for c in C3:
                r = R.get(c, {}).get(L, {}).get("systems", {}).get(s)
                if r is None:
                    cells.append("--")
                    continue
                if s == "plain":
                    cells.append(f"{100 * r['loss']:.1f}")
                else:
                    b = R[c][L]["systems"]["plain"]["loss"]
                    sh = "" if abs(r["loss"] - b) < 0.0005 else r"\worse " if r["loss"] > b else \
                        r"\gainC " if (b - r["loss"]) / b >= 0.25 else r"\gainB " if (b - r["loss"]) / b >= 0.10 else r"\gainA "
                    st = star(r["p"]); cells.append(sh + f"{100 * r['loss']:.1f}" + (f"${st}$" if st else "") + f" ({100 * r['harm']:.2f})")
            if all(x == "--" for x in cells):
                continue
            rows.append(f"\\quad {label} & " + " & ".join(cells) + " \\\\")
    for c in C3:
        for L, _ in LIST:
            for s, r in R.get(c, {}).get(L, {}).get("systems", {}).items():
                k = f"rf-{L}-{CS[c]}-{KEY.get(s, s.replace(' ', '') + '-nollm')}"
                mac.append(f"\\expandafter\\def\\csname lpv@{k}\\endcsname{{{100 * r['loss']:.1f}}}")
                mac.append(f"\\expandafter\\def\\csname lpv@{k}-harm\\endcsname{{{100 * r['harm']:.2f}}}")
    (OUT / "lpv_refree.tex").write_text("\n".join(rows) + "\n")
    (OUT / "lpv_refree_macros.tex").write_text("\n".join(mac) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
