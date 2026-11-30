"""Human validation workbook for the three LLM components (2026-11-25).

  A  term verifier   (Qwen2.5-32B, T/G)      42 fresh items, 7 T + 7 G per corpus (positives oversampled)
  B  recognition judge (Qwen2.5-32B, A-E)    45 items of the Claude-labelled blind set (15 per corpus),
                                             so human vs Qwen (raw, corrected) AND human vs Claude
  C  translation judge (Qwen2.5-32B, A-E)    44 fresh items: cascade, MT of gold text, interpreter (EPIC)

The workbook shows no verdict; the keys (Qwen, corrected Qwen, Claude) are in key.json next to it.
Score with score.py after filling.

    venv/bin/python experiments/exp58_journal_judge/human_validation/build_sheet.py --rows   # draw the sample
    <python with openpyxl> experiments/exp58_journal_judge/human_validation/build_sheet.py  # write the workbook
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

try:  # step 1 (sample) needs the TFM venv; step 2 (workbook) only openpyxl
    import pandas as pd
except ImportError:
    pd = None
try:
    from openpyxl import Workbook
    from openpyxl.formatting.rule import FormulaRule
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.worksheet.datavalidation import DataValidation
except ImportError:
    Workbook = None

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
J = REPO / "data/journal"
R = REPO / "experiments/exp58_journal_judge/results"
sys.path.insert(0, str(REPO / "experiments/exp58_journal_judge"))
sys.path.insert(0, str(REPO / "experiments/exp60_journal_terms"))

CORPORA = {"epic": J, "europarlst_full": J / "europarlst_full", "covost2_all": J / "covost2_all"}
NAME = {"epic": "EPIC (EP speech)", "europarlst_full": "Europarl-ST (EP speech)", "covost2_all": "CoVoST 2 (read sentence)"}
rng = random.Random(20261126)

FONT = "Arial"
if Workbook is not None:
    HEAD = PatternFill("solid", fgColor="1F3864")
    FILL = PatternFill("solid", fgColor="FFF2CC")   # cells to fill
    EXAMPLE = PatternFill("solid", fgColor="E2EFDA")
    DONE = PatternFill("solid", fgColor="D9EAD3")
    THIN = Side(style="thin", color="BFBFBF")
    BOX = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)


def gold_sentences(d: Path) -> dict:
    return {(c["session"], c["sent"]): c for c in map(json.loads, (d / "cascade_large-v3.jsonl").open())}


def part_a() -> list[dict]:
    old = set()
    for f in ("key.json", "key_v2.json"):
        p = REPO / "experiments/exp60_journal_terms/verify_validation" / f
        if p.exists():
            old |= {(x["session"], x["token"]) for x in json.loads(p.read_text())}
    rows = []
    for c, d in CORPORA.items():
        t = pd.read_parquet(d / "terms.parquet")
        tab = pd.read_parquet(d / "table_large-v3.parquet")[["session", "idx", "sent"]]
        tab["idx"] = tab["idx"].astype(t["idx"].dtype)
        t = t.merge(tab, on=["session", "idx"])
        t = t[t.term_key & ~t.foreign]
        t = t[[(s, k) not in old for s, k in zip(t.session, t.token)]]
        g = gold_sentences(d)
        for lab, sel in (("T", t[t.term_domain]), ("G", t[~t.term_domain])):
            sel = sel.drop_duplicates(["session", "token"])
            for r in sel.sample(7, random_state=rng.randint(0, 10**6)).itertuples():
                rows.append({"corpus": c, "session": r.session, "idx": str(r.idx), "word": r.token,
                             "context": g[(r.session, r.sent)]["gold"], "qwen": lab})
    rng.shuffle(rows)
    return rows


def part_b() -> list[dict]:
    from orth_fix import corrected
    V = REPO / "experiments/exp58_journal_judge/asr2_validation"
    B = json.loads((V / "blind.json").read_text())
    K = {(k["session"], k["idx"]): k["qwen32"] for k in json.loads((V / "key_DO_NOT_READ_BEFORE_LABELLING.json").read_text())}
    me = dict(l.split() for l in (V / "claude_blind.txt").open())
    rows = []
    for c in CORPORA:
        pick = [b for b in B if b["corpus"] == c]
        for b in rng.sample(pick, 15):
            q = K[(b["session"], b["idx"])]
            rows.append({"corpus": c, "session": b["session"], "idx": b["idx"], "term": b["term"], "said": b["ref"],
                         "transcript": b["asr"], "qwen": q, "qwen_corrected": corrected(q, b["term"], b["asr"]),
                         "claude": me[str(b["vid"])]})
    rng.shuffle(rows)
    return rows


def part_c() -> list[dict]:
    from orth_fix import near_match
    seen = set()
    for f in ("sample.jsonl",):
        for l in (R / f).open():
            r = json.loads(l)
            seen.add((r["session"], str(r["idx"]), r["kind"]))
    quota = {("epic", "int"): 10, ("epic", "st"): 6, ("epic", "mt"): 4,
             ("europarlst_full", "st"): 8, ("europarlst_full", "mt"): 4,
             ("covost2_all", "st"): 8, ("covost2_all", "mt"): 4}
    src = {"epic": ["full_any", "full_int_a", "full_int_b"], "europarlst_full": ["xc_europarlst_full"],
           "covost2_all": ["xc_covost2_all"]}
    rows = []
    for c, files in src.items():
        t = pd.read_parquet(CORPORA[c] / "terms.parquet")
        dom = {(s, str(i)) for s, i, m, f in zip(t.session, t.idx, t.term_domain, t.foreign) if m and not f}
        V = {}
        for f in files:
            p = R / f"{f}_qwen32.jsonl"
            if p.exists():
                for l in p.open():
                    r = json.loads(l)
                    V[(r["session"], str(r["idx"]), r["kind"])] = r.get("label")
        items = {}
        for f in files:
            for l in (R / f"{f}.jsonl").open():
                r = json.loads(l)
                k = (r["session"], str(r["idx"]), r["kind"])
                if r["kind"] in ("st", "mt", "int") and k in V and V[k] in tuple("ABCDE") and (k[0], k[1]) in dom \
                        and k not in seen:
                    items[k] = r
        for kind in ("int", "st", "mt"):
            n = quota.get((c, kind), 0)
            pool = [r for k, r in items.items() if k[2] == kind]
            for r in rng.sample(pool, min(n, len(pool))):
                k = (r["session"], str(r["idx"]), r["kind"])
                q = V[k]
                forms = ([r["en"]] if r.get("en") else []) + ([r["term"]] if r["term"][:1].isupper() else [])
                qc = "A" if q == "E" and any(near_match(x, r["tgt"]) for x in forms) else q
                rows.append({"corpus": c, "session": r["session"], "idx": str(r["idx"]), "kind": kind,
                             "term": r["term"], "en": r.get("en", ""), "source": r["src"], "english": r["tgt"],
                             "qwen": q, "qwen_corrected": qc})
    rng.shuffle(rows)
    return rows


def clean(s: str) -> str:
    s = (s or "").replace("&lt;", "<").replace("&gt;", ">")
    s = re.sub(r"\(\.+\)|\(\d+(\.\d+)?\)|//|-ehm-|-eh-", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def sheet(wb, title, intro, cols, widths, rows, label_col, choices, example):
    ws = wb.create_sheet(title)
    ws["A1"] = intro
    ws["A1"].font = Font(name=FONT, size=11, italic=True, color="404040")
    ws["A1"].alignment = Alignment(wrap_text=True, vertical="top")
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(cols))
    ws.row_dimensions[1].height = 48
    for j, (h, w) in enumerate(zip(cols, widths), 1):
        c = ws.cell(row=2, column=j, value=h)
        c.font = Font(name=FONT, bold=True, color="FFFFFF")
        c.fill = HEAD
        c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
        c.border = BOX
        ws.column_dimensions[c.column_letter].width = w
    ws.row_dimensions[2].height = 30
    dv = DataValidation(type="list", formula1='"' + ",".join(choices) + '"', allow_blank=True,
                        showErrorMessage=True, errorTitle="Use the list", error="Pick one of: " + ", ".join(choices))
    ws.add_data_validation(dv)
    allrows = [example] + rows
    for i, vals in enumerate(allrows, 3):
        for j, v in enumerate(vals, 1):
            c = ws.cell(row=i, column=j, value=v)
            c.font = Font(name=FONT, size=10, italic=(i == 3), color=("6B6B6B" if i == 3 else "000000"))
            c.alignment = Alignment(wrap_text=True, vertical="top")
            c.border = BOX
            if i == 3:
                c.fill = EXAMPLE
        lc = ws.cell(row=i, column=label_col)
        nc = ws.cell(row=i, column=label_col + 1)
        if i > 3:
            lc.fill = FILL
            nc.fill = FILL
            dv.add(lc)
        lc.alignment = Alignment(horizontal="center", vertical="top")
        lc.font = Font(name=FONT, size=11, bold=True, italic=(i == 3), color=("6B6B6B" if i == 3 else "000000"))
    last = 3 + len(rows)
    L = ws.cell(row=4, column=label_col).column_letter
    ws.conditional_formatting.add(f"{L}4:{L}{last}", FormulaRule(formula=[f'LEN({L}4)>0'], fill=DONE))
    ws.freeze_panes = "A3"
    ws.sheet_view.zoomScale = 110
    return ws, last


def main() -> int:
    rows_f = HERE / "rows.json"   # the drawn items incl. text (local only, not for git)
    if "--rows" in sys.argv:
        rows_f.write_text(json.dumps({"A": part_a(), "B": part_b(), "C": part_c()}, ensure_ascii=False))
        print("wrote", rows_f)
        return 0
    rows = json.loads(rows_f.read_text())
    A, Bp, C = rows["A"], rows["B"], rows["C"]
    wb = Workbook()
    wi = wb.active
    wi.title = "Start here"
    text = [
        ("Human validation of the LLM judges", Font(name=FONT, size=16, bold=True, color="1F3864")),
        ("Said, Heard, Lost — CSL journal study. About 45–60 minutes in total; the sheets are independent.", Font(name=FONT, size=11, italic=True)),
        ("", None),
        ("Why", Font(name=FONT, size=12, bold=True)),
        ("Three components of the study are an LLM (Qwen2.5-32B): it decides which words are domain terms (sheet A), and whether a term "
         "survived recognition (sheet B) and translation / interpreting (sheet C). So far they were checked only against another LLM. "
         "Your labels are the human reference; agreement (Cohen's kappa) goes into the paper.", Font(name=FONT, size=11)),
        ("", None),
        ("How to fill in", Font(name=FONT, size=12, bold=True)),
        ("1. Edit ONLY the yellow cells: 'Your label' (pick from the drop-down) and, if you like, 'Notes'. A cell turns green once labelled.", Font(name=FONT, size=11)),
        ("2. The grey-green first row of every sheet is a worked EXAMPLE — do not change it.", Font(name=FONT, size=11)),
        ("3. Judge each row on its own, from the text shown. Do not look anything up and do not try to guess what the model said.", Font(name=FONT, size=11)),
        ("4. When unsure, choose your best guess and write 'unsure' in Notes.", Font(name=FONT, size=11)),
        ("5. Save the file under the same name. Claude then runs score.py.", Font(name=FONT, size=11)),
        ("", None),
        ("Sheet A — Is the word a DOMAIN TERM here?  (T / G)", Font(name=FONT, size=12, bold=True)),
        ("T = a proper name (person, place, organisation, programme, law, treaty, product) OR a term of art: technical, legal, scientific, "
         "economic or institutional vocabulary a translator must render with a fixed equivalent (codecisión, subsidiariedad, comitología, "
         "monocasco, arancel; also a word inside a fixed technical expression: 'pesquera' in 'política pesquera común').", Font(name=FONT, size=11)),
        ("G = everything else, incl. everyday political/economic vocabulary (gobierno, ley, votación, ciudadano, mercado, acuerdo, crisis). "
         "Test: if any educated newspaper reader knows the word in this sense, it is G.", Font(name=FONT, size=11)),
        ("", None),
        ("Sheet B — How does the AUTOMATIC TRANSCRIPT render the term?  (A–E)", Font(name=FONT, size=12, bold=True)),
        ("A = the same word or name, also with different spelling, accents, capitals, hyphens, inflection or number format, and names written as "
         "they sound, as long as a reader still recognises the same word or name ('Valkenende' for 'Balkenende', 'co-decisión').", Font(name=FONT, size=11)),
        ("B = different wording that keeps the specific meaning.   C = only vague / generic: the specific meaning is lost.", Font(name=FONT, size=11)),
        ("D = missing (also when a repetition or self-correction containing it was left out).   E = replaced by another word, or a spelling a "
         "reader would NOT recognise as the same word or name.", Font(name=FONT, size=11)),
        ("", None),
        ("Sheet C — How does the ENGLISH segment render the Spanish term?  (A–E)", Font(name=FONT, size=12, bold=True)),
        ("A = the literal English form or an inflected form of it (a name: the same name, also if spelled slightly differently but recognisable).", Font(name=FONT, size=11)),
        ("B = different wording that keeps the specific meaning (synonym, paraphrase, other part of speech).   C = only vague / generic.", Font(name=FONT, size=11)),
        ("D = not rendered at all (omitted).   E = rendered with a wrong meaning.", Font(name=FONT, size=11)),
        ("The English segment comes from a machine translation or from a human interpreter (several seconds around the term); it is not said which.", Font(name=FONT, size=11, italic=True)),
        ("", None),
        ("Progress", Font(name=FONT, size=12, bold=True)),
    ]
    for i, (s, f) in enumerate(text, 1):
        c = wi.cell(row=i, column=1, value=s)
        if f:
            c.font = f
        c.alignment = Alignment(wrap_text=True, vertical="top")
    wi.column_dimensions["A"].width = 120
    for i in range(1, len(text) + 1):
        n = len(str(wi.cell(row=i, column=1).value or ""))
        wi.row_dimensions[i].height = max(15, 15 * (n // 115 + 1))

    ex_a = ["ex", "EPIC (EP speech)", "Señor Presidente, el procedimiento de codecisión permite al Parlamento enmendar la propuesta.",
            "codecisión", "T", "example row"]
    ex_b = ["ex", "EPIC (EP speech)", "Ashton", "Ahora señora Ashton el gran reto es articular una respuesta europea",
            "Ahora, señora Aston, el gran reto es articular una respuesta europea.", "A", "example: name as it sounds"]
    ex_c = ["ex", "EPIC (EP speech)", "codecisión", "co-decision", "el procedimiento de codecisión permite enmendar la propuesta",
            "the co-decision procedure allows us to amend the proposal", "A", "example row"]
    wa, la = sheet(wb, "A Terms", "Is the word in column D a DOMAIN TERM in this sentence? T = proper name or term of art; G = general word. "
                   "Definitions on 'Start here'.",
                   ["#", "Corpus", "Sentence (what was said)", "Word", "Your label\n(T / G)", "Notes"], [5, 20, 80, 18, 12, 28],
                   [[f"A{i+1}", NAME[r["corpus"]], clean(r["context"]), r["word"]] for i, r in enumerate(A)], 5, ["T", "G"], ex_a)
    wb_, lb = sheet(wb, "B Recognition", "How does the AUTOMATIC TRANSCRIPT render the term? A same word/name (spelling may differ) · "
                    "B other wording, same meaning · C vague · D missing · E wrong word / unrecognisable.",
                    ["#", "Corpus", "Term", "What was said (reference)", "Automatic transcript", "Your label\n(A–E)", "Notes"],
                    [5, 20, 16, 60, 60, 12, 24],
                    [[f"B{i+1}", NAME[r["corpus"]], r["term"], clean(r["said"]), r["transcript"]] for i, r in enumerate(Bp)],
                    6, list("ABCDE"), ex_b)
    wc, lc = sheet(wb, "C Translation", "How does the ENGLISH segment render the Spanish term? A literal / inflected form · B other wording, "
                   "same meaning · C vague · D omitted · E wrong meaning.",
                   ["#", "Corpus", "Spanish term", "Literal English", "Spanish sentence", "English segment", "Your label\n(A–E)", "Notes"],
                   [5, 18, 15, 15, 55, 55, 12, 22],
                   [[f"C{i+1}", NAME[r["corpus"]], r["term"], r["en"], clean(r["source"]), r["english"]] for i, r in enumerate(C)],
                   7, list("ABCDE"), ex_c)
    # progress (formulas), one line per sheet in the wide text column
    p0 = len(text) + 1
    for k, (nm, col, last) in enumerate([("A Terms", "E", la), ("B Recognition", "F", lb), ("C Translation", "G", lc)]):
        rng_lab, rng_id = f"'{nm}'!{col}4:{col}{last}", f"'{nm}'!B4:B{last}"
        c = wi.cell(row=p0 + k, column=1,
                    value=f'="{nm}:  "&COUNTA({rng_lab})&" of "&COUNTA({rng_id})&" labelled  ("&TEXT(IF(COUNTA({rng_id})=0,0,'
                          f'COUNTA({rng_lab})/COUNTA({rng_id})),"0%")&")"')
        c.font = Font(name=FONT, size=11, bold=True, color="1F3864")
    out = HERE / "human_validation_said_heard_lost.xlsx"
    wb.save(out)
    key = {"A": [{k: v for k, v in r.items() if k != "context"} for r in A],
           "B": [{k: v for k, v in r.items() if k not in ("said", "transcript")} for r in Bp],
           "C": [{k: v for k, v in r.items() if k not in ("source", "english")} for r in C]}
    (HERE / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1))
    print(out, {k: len(v) for k, v in key.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
