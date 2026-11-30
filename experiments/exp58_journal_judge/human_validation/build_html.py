"""Build label.html: a single-file, offline labelling page with exactly what the blind workbook shows (no LLM
labels, no key). Labels autosave in the browser and are exported as labels_human.json, which score.py reads.

    /mnt/thau08a/aguragain/pso-connectome-reservoirs/venv/bin/python \
        experiments/exp58_journal_judge/human_validation/build_html.py
"""
from __future__ import annotations

import json
from pathlib import Path

from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent

SHEETS = {
    "A": ("A Terms", ["id", "corpus", "sentence", "word"], 4),
    "B": ("B Recognition", ["id", "corpus", "term", "said", "asr"], 5),
    "C": ("C Translation", ["id", "corpus", "term", "literal", "es", "en"], 6),
}


def main() -> int:
    wb = load_workbook(HERE / "human_validation_said_heard_lost.xlsx")
    data = {}
    for p, (name, cols, n) in SHEETS.items():
        rows = []
        for r in wb[name].iter_rows(min_row=3, values_only=True):
            if not r[0]:
                continue
            d = dict(zip(cols, [("" if x is None else str(x)) for x in r[:n]]))
            if r[0] == "ex":
                d["example"] = str(r[n] or "")
                d["note"] = str(r[n + 1] or "")
            rows.append(d)
        data[p] = rows
    js = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    for tpl, out in (("label_template.html", "label.html"), ("site_template.html", "label_site.html")):
        (HERE / out).write_text((HERE / tpl).read_text().replace("/*DATA*/null", js))
        print("wrote", HERE / out, {p: len(v) - 1 for p, v in data.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
