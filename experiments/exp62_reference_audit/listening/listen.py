"""Blind listening check of the reference audit (exp62 audit.py), 2026-11-26.

100 domain-term occurrences, shuffled, category hidden:
  Europarl-ST  50 unheard_local, 25 recoverable, 10 kept (controls)
  EPIC          all unheard_local (9) ; CoVoST  6 unheard_local
For each: the segment audio (sentence start - 0.3 s .. end + 0.3 s), the reference sentence with the term in
[brackets]. The listener answers: is the word spoken as written?  yes | no | different | unclear
(+ what was said). Key (category per item) in key.json; score with score.py.

    venv/bin/python experiments/exp62_reference_audit/listening/listen.py --rows          # sample + cut clips
    <python with openpyxl> experiments/exp62_reference_audit/listening/listen.py         # write the workbook
Keep this folder (audio + sheet) out of public repositories.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
J = REPO / "data/journal"
DIRS = {"epic": J, "europarlst_full": J / "europarlst_full", "covost2_all": J / "covost2_all"}
NAME = {"epic": "EPIC", "europarlst_full": "Europarl-ST", "covost2_all": "CoVoST 2"}
PLAN = [("europarlst_full", "unheard_local", 50), ("europarlst_full", "recoverable", 25),
        ("europarlst_full", "kept", 10), ("epic", "unheard_local", 9), ("covost2_all", "unheard_local", 6)]
rng = random.Random(20261126)


def rows() -> None:
    import pandas as pd
    import soundfile as sf
    (HERE / "clips").mkdir(exist_ok=True)
    items = []
    for corpus, cat, n in PLAN:
        a = pd.read_parquet(REPO / f"experiments/exp62_reference_audit/results/audit_{corpus}.parquet")
        a = a[a.category == cat]
        if cat == "kept":
            a = a[a.lex_propn == 1]  # controls as hard as the rest: kept proper nouns
        pick = a.sample(n=min(n, len(a)), random_state=rng.randrange(10**6))
        sents = {(s["session"], s["sent"]): s for s in map(json.loads, (DIRS[corpus] / "epic_sentences.jsonl").open())
                 if s.get("side", "speaker") == "speaker"}
        for _, u in pick.iterrows():
            s = sents[(u.session, int(u.sent))]
            items.append({"corpus": corpus, "category": cat, "session": u.session, "sent": int(u.sent),
                          "idx": int(u.idx), "token": u.token, "start": float(s["start"]), "end": float(s["end"]),
                          "text": s["text"]})
    rng.shuffle(items)
    for i, it in enumerate(items, 1):
        it["id"] = f"L{i:03d}"
        wav, sr = sf.read(str(DIRS[it["corpus"]] / "audio" / f"{it['session']}.wav"))
        a, b = max(0, int((it["start"] - 0.3) * sr)), min(len(wav), int((it["end"] + 0.3) * sr))
        sf.write(str(HERE / "clips" / f"{it['id']}.wav"), wav[a:b], sr)
        it["clip"] = f"clips/{it['id']}.wav"
        it["shown"] = mark(it["text"], it["token"])
    (HERE / "rows.json").write_text(json.dumps(items, ensure_ascii=False, indent=1))
    (HERE / "key.json").write_text(json.dumps({it["id"]: {k: it[k] for k in ("corpus", "category", "session", "sent",
                                                                              "idx", "token")} for it in items},
                                              ensure_ascii=False, indent=1))
    print(len(items), "items, clips in", HERE / "clips")


def mark(text: str, token: str) -> str:
    import re
    m = re.search(rf"(?<!\w){re.escape(token)}(?!\w)", text, flags=re.I)
    return text[:m.start()] + "[" + text[m.start():m.end()] + "]" + text[m.end():] if m else f"{text}   (word: {token})"


def workbook() -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.worksheet.datavalidation import DataValidation
    items = json.loads((HERE / "rows.json").read_text())
    F, B = "Arial", Font(name="Arial", bold=True)
    head, fill, ex = (PatternFill("solid", fgColor=c) for c in ("1F3864", "FFF2CC", "E2EFDA"))
    thin = Side(style="thin", color="BFBFBF")
    box = Border(left=thin, right=thin, top=thin, bottom=thin)
    wb = Workbook()
    ws = wb.active
    ws.title = "Read me"
    lines = [("Listening check: was the word said?", True), ("", False),
             ("Each row is one short audio clip (click the link in column B; the clips folder must sit next to this "
              "file) and the written reference sentence, with one word in [brackets].", False),
             ("Question: listening to the clip, is the bracketed word spoken as written?", False),
             ("   yes        the speaker says this word (a slightly different pronunciation or accent still counts)", False),
             ("   no         the word is not said at all (skipped, or the clip does not contain it)", False),
             ("   different  the speaker says something else in its place (e.g. 'la ONU' for 'Naciones Unidas')", False),
             ("   unclear    you cannot tell (noise, overlap)", False),
             ("For 'no' / 'different', type what was said instead in column G if you can (optional).", False),
             ("Fill only the yellow cells (columns F-H). Row 2 of the sheet 'Check' is a worked example (green).", False),
             ("Please do not look anything up; answer from the audio. About 100 clips, 30-45 minutes.", False)]
    for i, (t, bold) in enumerate(lines, 1):
        ws.cell(i, 1, t).font = Font(name=F, bold=bold, size=13 if bold else 11)
    ws.column_dimensions["A"].width = 120
    ws = wb.create_sheet("Check")
    cols = ["ID", "Clip", "Corpus", "Reference sentence (word in [brackets])", "Word", "Said as written?",
            "What was said instead (optional)", "Notes"]
    widths = [7, 12, 12, 90, 16, 16, 30, 24]
    for j, (c, w) in enumerate(zip(cols, widths), 1):
        cell = ws.cell(1, j, c)
        cell.font, cell.fill, cell.alignment = Font(name=F, bold=True, color="FFFFFF"), head, Alignment(wrap_text=True)
        ws.column_dimensions[chr(64 + j)].width = w
    example = ["EX", "(example)", "Europarl-ST", "Señora Presidenta, en el marco que dibuja la actual situación de "
               "crisis las [Naciones Unidas] nos han advertido", "Naciones", "different", "la ONU", ""]
    for j, v in enumerate(example, 1):
        c = ws.cell(2, j, v)
        c.font, c.fill, c.border, c.alignment = Font(name=F, italic=True), ex, box, Alignment(wrap_text=True, vertical="top")
    dv = DataValidation(type="list", formula1='"yes,no,different,unclear"', allow_blank=True)
    ws.add_data_validation(dv)
    for i, it in enumerate(items, 3):
        vals = [it["id"], "play", NAME[it["corpus"]], it["shown"], it["token"], None, None, None]
        for j, v in enumerate(vals, 1):
            c = ws.cell(i, j, v)
            c.font, c.border, c.alignment = Font(name=F), box, Alignment(wrap_text=True, vertical="top")
            if j >= 6:
                c.fill = fill
        ws.cell(i, 2).hyperlink = it["clip"]
        ws.cell(i, 2).font = Font(name=F, color="0563C1", underline="single")
        dv.add(ws.cell(i, 6))
    ws.freeze_panes = "A3"
    n = len(items) + 2
    ws.cell(n + 2, 4, "Answered:").font = B
    ws.cell(n + 2, 5, f'=COUNTA(F3:F{n})&" / {len(items)}"').font = Font(name=F)
    wb.save(HERE / "listening_check_said_or_not.xlsx")
    print("wrote", HERE / "listening_check_said_or_not.xlsx")


if __name__ == "__main__":
    rows() if "--rows" in sys.argv else workbook()
