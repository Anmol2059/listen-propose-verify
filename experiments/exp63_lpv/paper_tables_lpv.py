"""Write the LaTeX table bodies and number macros of the LPV part of journal_csl/main.tex from the result files.

    venv/bin/python experiments/exp63_lpv/paper_tables_lpv.py
Reads (exp63 results/): the latest report_*.json (main comparison), latest analysis_*.json (edit precision,
rescue model, speaker gaps, heterogeneity), latest ablate_*.json (memory realism; the causal + LLM system when
present), latest rtf_*.json (cost), chosen_<L>.json (calibrated settings); exp62 audit parquets (corpus sizes);
logs/chain_base.log and logs/mem_base.log (memory sizes).
Writes journal_csl/tables/lpv_*.tex (rows only; headers and captions live in main.tex) and lpv_macros.tex
(\\lpv{key} numbers cited in the prose). Missing results (listeners not yet run) are written as \\tbd.
"""
from __future__ import annotations

import glob
import json
import os
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
REPO = HERE.parents[1]
OUT = REPO / "journal_csl/tables"
AUDIT = REPO / "experiments/exp62_reference_audit/results"
C3 = ["epic", "europarlst_full", "covost2_all"]
CS = {"epic": "epic", "europarlst_full": "ep", "covost2_all": "cv"}
# listener id -> (report name, table label, parameters)
LIST = [("tiny", "Whisper tiny (39M)", "Whisper tiny", "39M"),
        ("base", "Whisper base (74M)", "Whisper base", "74M"),
        ("small", "Whisper small (244M)", "Whisper small", "244M"),
        ("ctc300", "XLS-R CTC (300M)", "XLSR-53 CTC", "300M"),
        ("medium", "Whisper medium (769M)", "Whisper medium", "769M"),
        ("mms", "MMS-1B CTC (1B)", "MMS-1B CTC", "1.0B"),
        ("granite", "Granite-speech (2B)", "Granite-speech", "2B"),
        ("large", "Whisper large-v3 (1.5B)", "Whisper large-v3", "1.55B"),
        ("seamless", "SeamlessM4T v2 ASR (2.3B)", "SeamlessM4T v2", "2.3B")]
ARMNAME = {"mem": "memory proposals", "llm": "LLM proposals", "memllm": "memory + LLM (LPV)",
           "oracle": "oracle proposer (upper bound)", "spot3": "spotting without verification",
           "nover": "sentence score only (no contrast)", "llmblind": "unverified LLM correction"}
TBD = r"\tbd"
SMALL4 = ("tiny", "base", "small", "ctc300")
M: dict = {}


def latest(p: str) -> Path | None:
    fs = sorted(glob.glob(str(RES / p)), key=os.path.getmtime)
    return Path(fs[-1]) if fs else None


def pc(x, d=1) -> str:
    return TBD if x is None else f"{100 * x:.{d}f}"


def sg(x, d=1) -> str:
    if x is None:
        return TBD
    v = 100 * x
    return ("$+$" if v > 0.05 else "$-$" if v < -0.05 else "") + f"{abs(v):.{d}f}"


def stars(p) -> str:
    if p is None:
        return ""
    return "$^{***}$" if p < 1e-3 else "$^{**}$" if p < 1e-2 else "$^{*}$" if p < 0.05 else ""


def shade(base, new) -> str:
    """cell background against the plain listener: green shades by the relative reduction of loss
    (< 10 %, 10-25 %, >= 25 %), light red if the loss is higher; nothing for changes under 0.05 points"""
    if base is None or new is None or base <= 0:
        return ""
    d = new - base
    if abs(d) < 0.0005:
        return ""
    if d > 0:
        return r"\worse "
    r = -d / base
    return r"\gainC " if r >= 0.25 else r"\gainB " if r >= 0.10 else r"\gainA "


def num(n: int) -> str:
    return f"{n:,}".replace(",", "{,}")


def mac(key: str, val: str) -> None:
    M[key] = val


REP = json.loads(latest("report_*.json").read_text())["corpora"]  # newest full report (final_watch.sh writes one)
ANA = json.loads(latest("analysis_*.json").read_text())
ABL = json.loads(latest("ablate_*.json").read_text())["corpora"]
RTF = json.loads(latest("rtf_*.json").read_text())


def sysr(c, name):
    return REP[c]["systems"].get(name)


def lpv(c, L, arm, en=False):
    rn = dict((l[0], l[1]) for l in LIST)[L]
    return sysr(c, f"{rn}|{'EN ' if en else ''}LPV {arm}")


def real(c, L):
    """realistic full system: causal memory + LLM (ablate.py), if scored"""
    return ABL.get(c, {}).get(L, {}).get("systems", {}).get("causalllm")


def data_table() -> str:
    rows = {"docs": [], "sent": [], "spk": [], "units": [], "said": []}
    for c in C3:
        au = pd.read_parquet(AUDIT / f"audit_{c}.parquet", columns=["speaker_id", "doc"])
        rows["docs"].append(num(au.doc.nunique()))
        rows["spk"].append(num(au.speaker_id.nunique()))
        rows["sent"].append(num(REP[c]["n_sent"]))
        rows["units"].append(num(REP[c]["n_units"]))
        rows["said"].append(f"{100 * (1 - REP[c]['n_said'] / REP[c]['n_units']):.1f}")
        mac(f"units-{CS[c]}", num(REP[c]["n_units"]))
        mac(f"sent-{CS[c]}", num(REP[c]["n_sent"]))
        mac(f"spk-{CS[c]}", num(au.speaker_id.nunique()))
        mac(f"docs-{CS[c]}", num(au.doc.nunique()))
    # memory sizes (median entries per sentence's memory), from the trace logs
    full = [int(x) for x in re.findall(r"memory sizes: median (\d+)", (HERE / "logs/chain_base.log").read_text())][:3]
    var = re.findall(r"memory (\w+): groups \d+, median (\d+)", (HERE / "logs/mem_base.log").read_text())
    vs = {}
    for i, (v, m) in enumerate(var):
        vs.setdefault(v, []).append(int(m))
    L = [r"Documents with domain terms & " + " & ".join(rows["docs"]) + r" \\",
         r"Evaluation sentences & " + " & ".join(rows["sent"]) + r" \\",
         r"Speakers & " + " & ".join(rows["spk"]) + r" \\",
         r"Domain-term occurrences (units) & " + " & ".join(rows["units"]) + r" \\",
         r"\quad unheard by every witness (\%) & " + " & ".join(rows["said"]) + r" \\",
         r"\midrule",
         r"\multicolumn{4}{@{}l}{\emph{Term memory, median entries}} \\",
         r"\quad other days, key words + labelled terms & " + " & ".join(map(num, full)) + r" \\",
         r"\quad other days, key words only (no term labels) & " + " & ".join(map(num, vs.get("key", [])[:3])) + r" \\",
         r"\quad earlier days only & " + " & ".join(map(num, vs.get("causal", [])[:3])) + r" \\",
         r"\quad same speaker, other days & " + " & ".join(map(num, vs.get("spk", [])[:3])) + r" \\"]
    for c, n in zip(C3, full):
        mac(f"memsize-{CS[c]}", num(n))
    return "\n".join(L) + "\n"


def main_table() -> str:
    L = []
    for lid, rn, lab, par in LIST:
        cells = []
        for c in C3:
            n, m = lpv(c, lid, "none"), lpv(c, lid, "memllm")
            if n is None and lid == "medium":
                n = sysr(c, "Whisper medium")
            cells += [pc(n["loss"]) if n else TBD,
                      (shade(n["loss"] if n else None, m["loss"]) + pc(m["loss"]) + stars(m["mcnemar_p"])) if m else TBD]
            if m:
                for k, x in (("none", n), ("memllm", m)):
                    mac(f"{lid}-{CS[c]}-{k}", pc(x["loss"]))
        L.append(f"{lab} & {par} & " + " & ".join(cells) + r" \\")
    L.append(r"\midrule")
    L.append(r"\multicolumn{8}{@{}l}{\emph{Realistic memory: earlier days only, with LLM proposals}} \\")
    for lid, rn, lab, par in LIST:
        cells = []
        for c in C3:
            n, r = lpv(c, lid, "none"), real(c, lid)
            cells += ["", (shade(n["loss"] if n else None, r["loss"]) + pc(r["loss"]) + stars(r["p"])) if r else TBD]
            if r:
                mac(f"{lid}-{CS[c]}-real", pc(r["loss"]))
                mac(f"{lid}-{CS[c]}-real-harm", pc(r["harm"], 2))
                fm = ABL[c][lid]["systems"].get("full memory + LLM")
                if fm and fm["delta"] < 0:
                    mac(f"{lid}-{CS[c]}-real-share", f"{100 * r['delta'] / fm['delta']:.0f}")
        L.append(f"{lab} & {par} & " + " & ".join(cells) + r" \\")
    L.append(r"\midrule")
    L.append(r"\multicolumn{8}{@{}l}{\emph{Comparison systems: larger models and prompt biasing}} \\")
    for name, lab, par in (("Whisper large-v3-turbo", "Whisper large-v3-turbo", "809M"),
                           ("Whisper large-v3", "Whisper large-v3", "1.55B"),
                           ("SeamlessM4T v2 large (2.3B) ASR", "SeamlessM4T v2 large", "2.3B"),
                           ("Whisper base, prompt prep", "Whisper base, prepared-glossary prompt", "74M"),
                           ("Whisper large-v3, prompt prep", "Whisper large-v3, prepared-glossary prompt", "1.55B"),
                           ("Whisper base, prompt oracle", "Whisper base, oracle prompt", "74M"),
                           ("Whisper small, prompt oracle", "Whisper small, oracle prompt", "244M"),
                           ("Whisper large-v3, prompt oracle", "Whisper large-v3, oracle prompt", "1.55B")):
        cells = []
        base_lid = {"Whisper base": "base", "Whisper small": "small", "Whisper large-v3": "large"}.get(name.split(",")[0]) \
            if "prompt" in name else None
        for c in C3:
            x = sysr(c, name)
            b = lpv(c, base_lid, "none") if base_lid else None
            cells += [(shade(b["loss"] if b else None, x["loss"]) + pc(x["loss"])) if x else "--", ""]
            if x:
                key = {"Whisper large-v3": "large", "SeamlessM4T v2 large (2.3B) ASR": "seamless",
                       "Whisper large-v3-turbo": "turbo", "Whisper base, prompt oracle": "promptbase",
                       "Whisper small, prompt oracle": "promptsmall",
                       "Whisper large-v3, prompt oracle": "promptlarge",
                       "Whisper base, prompt prep": "prepbase", "Whisper large-v3, prompt prep": "preplarge"}.get(name)
                if key:
                    mac(f"{key}-{CS[c]}", pc(x["loss"]))
                    mac(f"{key}-{CS[c]}-wer", pc(x["wer"]))
        L.append(f"{lab} & {par} & " + " & ".join(cells) + r" \\")
    return "\n".join(L) + "\n"


def gap_table() -> str:
    """WER plain -> LPV and gap closed to large-v3 (LPV, oracle glossary)"""
    L = []
    for lid, rn, lab, par in LIST:
        cells = []
        for c in C3:
            n, m, o = (lpv(c, lid, a) for a in ("none", "memllm", "oracle"))
            if not m:
                cells += [TBD, TBD]
                continue
            cells.append(f"{pc(n['wer'])} $\\to$ {pc(m['wer'])}")
            g1, g2 = m.get("gap_closed_to_large_v3"), o.get("gap_closed_to_large_v3")
            big = lpv(c, "large", "none")
            if big and n["loss"] - big["loss"] < 0.01:  # gap under one point: the ratio is meaningless
                g1 = g2 = None
            cells.append("--" if g1 is None else f"{g1:.2f} / {g2:.2f}")
            mac(f"{lid}-{CS[c]}-gap", "--" if g1 is None else f"{100 * g1:.0f}")
            mac(f"{lid}-{CS[c]}-gaporacle", "--" if g2 is None else f"{100 * g2:.0f}")
            mac(f"{lid}-{CS[c]}-wernone", pc(n["wer"]))
            mac(f"{lid}-{CS[c]}-wermemllm", pc(m["wer"]))
        L.append(f"{lab} & " + " & ".join(cells) + r" \\")
    gaps = [lpv(c, l, "memllm").get("gap_closed_to_large_v3") for c in C3 for l in ("tiny", "base", "small", "ctc300")
            if lpv(c, l, "memllm")]
    gaps = [g for g in gaps if g is not None]
    mac("gap-min", f"{100 * min(gaps):.0f}")
    mac("gap-max", f"{100 * max(gaps):.0f}")
    return "\n".join(L) + "\n"


def arms_table() -> str:
    L = []
    harms = []
    for lid, rn, lab, par in LIST:
        if not lpv("epic", lid, "memllm"):
            L.append(f"{lab} & \\multicolumn{{6}}{{c}}{{{TBD}}} \\\\")
            continue
        L.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{{lab}}}}} \\")
        for arm in ("mem", "llm", "memllm", "oracle", "spot3", "nover", "llmblind"):
            cells = []
            for c in C3:
                x = lpv(c, lid, arm)
                b = lpv(c, lid, "none")["loss"]
                cells += [shade(b, b + x["delta"]) + sg(x["delta"]) + stars(x["mcnemar_p"]), pc(x["harm"], 2)]
                mac(f"{lid}-{CS[c]}-{arm}-delta", sg(x["delta"]))
                mac(f"{lid}-{CS[c]}-{arm}-harm", pc(x["harm"], 2))
                mac(f"{lid}-{CS[c]}-{arm}-wer", pc(x["wer"]))
                if arm == "memllm":
                    harms.append(x["harm"])
            L.append(rf"\quad {ARMNAME[arm]} & " + " & ".join(cells) + r" \\")
    mac("harm-max", pc(max(harms), 1))
    return "\n".join(L) + "\n"


def chosen_table() -> str:
    L = []
    for lid, rn, lab, par in LIST:
        f = RES / f"chosen_{lid}.json"
        if not f.exists():
            L.append(f"{lab} & " + " & ".join([TBD] * 4) + r" \\")
            continue
        a = json.loads(f.read_text())["arms"]
        L.append(f"{lab} & " + " & ".join(f"{a[k][0]} / {'none' if a[k][1] <= -99 else ('$-$' + str(abs(a[k][1])) if a[k][1] < 0 else a[k][1])}"
                                         for k in ("mem", "llm", "memllm", "oracle")) + r" \\")
    return "\n".join(L) + "\n"


def memory_table() -> str:
    L = []
    share = {v: {"pp": [], "cv": [], "pp-small": [], "cv-small": []} for v in ("key", "causal", "spk")}
    for c in C3:
        L.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{{ {'epic': 'EPIC', 'europarlst_full': 'Europarl-ST', 'covost2_all': 'CoVoST~2'}[c] }}}}} \\")
        for lid, rn, lab, par in LIST:
            r = ABL.get(c, {}).get(lid)
            if not r:
                L.append(f"\\quad {lab} & " + " & ".join([TBD] * 6) + r" \\")
                continue
            S = r["systems"]
            b = lpv(c, lid, "none")["loss"]
            cells = [shade(b, b + S["full memory"]["delta"]) + sg(S["full memory"]["delta"]) + stars(S["full memory"]["p"])]
            for v in ("key", "causal", "spk"):
                x = S[v]
                sh = x["share_of_full_gain"]
                cells.append(shade(b, b + x["delta"]) + (f"{sg(x['delta'])}{stars(x['p'])} ({100 * sh:.0f}\\%)" if sh is not None else sg(x["delta"])))
                share[v]["cv" if c == "covost2_all" else "pp"].append(sh)
                if lid in SMALL4:
                    share[v]["cv-small" if c == "covost2_all" else "pp-small"].append(sh)
                mac(f"{lid}-{CS[c]}-{v}-share", f"{100 * sh:.0f}" if sh is not None else "--")
                mac(f"{lid}-{CS[c]}-{v}-harm", pc(x["harm"], 2))
            cells.append(pc(S["spk"]["harm"], 2) + " / " + pc(S["full memory"]["harm"], 2))
            x = S.get("causalllm")
            fm = S.get("full memory + LLM")
            cells.append((shade(b, b + x["delta"]) + sg(x["delta"]) + stars(x["p"]) + (f" ({sg(fm['delta'])})" if fm else "")) if x else TBD)
            L.append(f"\\quad {lab} & " + " & ".join(cells) + r" \\")
    for v, d in share.items():
        for g, xs in d.items():
            xs = [x for x in xs if x is not None]
            if xs:
                mac(f"share-{v}-{g}-min", f"{100 * min(xs):.0f}")
                mac(f"share-{v}-{g}-max", f"{100 * max(xs):.0f}")
    return "\n".join(L) + "\n"


def precision_table() -> str:
    L = []
    systems = [("LPV memllm", "LPV (memory + LLM)"), ("LPV oracle", "LPV, oracle proposer"),
               ("LPV nover", "sentence score only"), ("LPV llmblind", "unverified LLM correction"),
               ("prompt oracle", "oracle prompt")]
    A = ANA["A"]
    L.append(r"Unheard units & \multicolumn{2}{c}{" + " } & \\multicolumn{2}{c}{".join(str(A[c]["n_unheard"]) for c in C3)
             + r"} \\")
    L.append(r"\midrule")
    pr = {"lpv": [], "prompt": [], "blind": []}
    for lid, rn, lab, par in LIST:
        rows = {c: {r["system"]: r for r in A[c]["rows"] if r["listener"] == lid} for c in C3}
        if not rows["epic"]:
            L.append(f"{lab} & \\multicolumn{{6}}{{c}}{{{TBD}}} \\\\")
            continue
        L.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{{lab}}}}} \\")
        L.append(r"\quad plain listener & -- & " + " & -- & ".join(pc(rows[c]["LPV memllm"]["unheard_written_plain"], 1)
                                                         for c in C3) + r" \\")
        for key, name in systems:
            if key not in rows["epic"]:
                continue
            cells = []
            for c in C3:
                x = rows[c].get(key)
                cells += [pc(x["edit_precision"], 0), pc(x["unheard_written"], 1)] if x else ["--", "--"]
                if x:
                    kk = {"LPV memllm": "lpv", "LPV oracle": "lpvoracle", "LPV nover": "nover",
                          "LPV llmblind": "llmblind", "prompt oracle": "prompt"}[key]
                    mac(f"{lid}-{CS[c]}-{kk}-prec", pc(x["edit_precision"], 0))
                    mac(f"{lid}-{CS[c]}-{kk}-unheard", pc(x["unheard_written"], 1))
                    mac(f"{lid}-{CS[c]}-plain-unheard", pc(x["unheard_written_plain"], 1))
                    {"LPV memllm": pr["lpv"], "prompt oracle": pr["prompt"], "LPV llmblind": pr["blind"]}.get(
                        key, []).append(x["edit_precision"])
            L.append(rf"\quad {name} & " + " & ".join(cells) + r" \\")
    for k, xs in pr.items():
        mac(f"prec-{k}-min", pc(min(xs), 0))
        mac(f"prec-{k}-max", pc(max(xs), 0))
    return "\n".join(L) + "\n"


def rescue_table() -> str:
    B = ANA["B"]
    covs = list(B["epic"]["coef"])
    L = []
    for cv in covs:
        cells = []
        for c in C3:
            x = B[c]["coef"].get(cv)
            cells.append(f"{x['OR']:.2f}{stars(x['p_holm'])}" if x else "--")
            if x:
                mac(f"or-{CS[c]}-{re.sub('[^a-z]', '', cv.lower())}", f"{x['OR']:.2f}")
        L.append(f"{cv[0].upper() + cv[1:]} & " + " & ".join(cells) + r" \\")
    L.append(r"\midrule")
    L.append(r"Lost units (all listeners) & " + " & ".join(num(B[c]["n_lost"]) for c in C3) + r" \\")
    L.append(r"Rescued (\%) & " + " & ".join(pc(B[c]["rescue_rate"]) for c in C3) + r" \\")
    for c in C3:
        mac(f"rescue-{CS[c]}", pc(B[c]["rescue_rate"]))
    return "\n".join(L) + "\n"


def gaps_table() -> str:
    C = ANA["C"]
    names = {"impromptu_vs_read": "impromptu $-$ read-out", "mixed_vs_read": "mixed $-$ read-out",
             "female_vs_male": "female $-$ male", "rate": "fast $-$ slow speakers"}
    L = []
    for c in C3:
        L.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\emph{{{ {'epic': 'EPIC', 'europarlst_full': 'Europarl-ST', 'covost2_all': 'CoVoST~2'}[c] }}}}} \\")
        for g in ("impromptu_vs_read", "mixed_vs_read", "female_vs_male", "rate"):
            for lid, rn, lab, par in LIST:
                x = C[c].get(lid, {}).get(g)
                if not x:
                    continue
                L.append(f"\\quad {names[g]}, {lab} & {sg(x['gap_plain'])} & {sg(x['gap_lpv'])} & "
                         f"{sg(x['change'])} [{sg(x['ci_change'][0])}, {sg(x['ci_change'][1])}] & {x['p_change']:.2g} \\\\")
                k = f"{lid}-{CS[c]}-{g.replace('_', '')}"
                mac(k + "-plain", sg(x["gap_plain"]))
                mac(k + "-lpv", sg(x["gap_lpv"]))
                mac(k + "-change", sg(x["change"]))
                mac(k + "-cilo", sg(x["ci_change"][0]))
                mac(k + "-cihi", sg(x["ci_change"][1]))
                mac(k + "-p", f"{x['p_change']:.2g}")
                for side in ("loss_plain", "loss_lpv"):
                    for grp, v in x[side].items():
                        mac(f"{k}-{side.split('_')[1]}-{re.sub('[^a-z]', '', grp)}", pc(v))
    return "\n".join(L) + "\n"


def het_table() -> str:
    D = ANA["D"]
    L = []
    for c in C3:
        for lid, rn, lab, par in LIST:
            x = D[c].get(lid)
            if not x:
                continue
            q = x["gain_q10_q50_q90"]
            L.append(f"{ {'epic': 'EPIC', 'europarlst_full': 'Europarl-ST', 'covost2_all': 'CoVoST~2'}[c] } & {lab} & "
                     f"{x['p']:.3f} & {pc(q[0]).replace('-', '$-$')} / {pc(q[1]).replace('-', '$-$')} / {pc(q[2]).replace('-', '$-$')} & "
                     f"{100 * x['share_speakers_gain_gt0']:.0f} / {100 * x['share_lt0']:.0f} \\\\")
            mac(f"{lid}-{CS[c]}-het-p", f"{x['p']:.3f}")
            mac(f"{lid}-{CS[c]}-het-gain", f"{100 * x['share_speakers_gain_gt0']:.0f}")
            mac(f"{lid}-{CS[c]}-het-lose", f"{100 * x['share_lt0']:.0f}")
    return "\n".join(L) + "\n"


def english_table() -> str:
    L = []
    for lid, rn, lab, par in LIST:
        cells = []
        for c in C3:
            n, m, o = (lpv(c, lid, a, en=True) for a in ("none", "memllm", "oracle"))
            if not m:
                cells += [TBD, TBD]
                continue
            cells += [f"{shade(n['loss'], m['loss'])}{pc(n['loss'])} $\\to$ {pc(m['loss'])}{stars(m['mcnemar_p'])}",
                      shade(n["loss"], o["loss"]) + pc(o["loss"])]
            mac(f"{lid}-{CS[c]}-en-none", pc(n["loss"]))
            mac(f"{lid}-{CS[c]}-en-memllm", pc(m["loss"]))
            mac(f"{lid}-{CS[c]}-en-oracle", pc(o["loss"]))
            mac(f"{lid}-{CS[c]}-en-p", f"{m['mcnemar_p']:.2g}")
        L.append(f"{lab} + NLLB & " + " & ".join(cells) + r" \\")
    L.append(r"\midrule")
    for name, lab, key in (("EN: large-v3 + NLLB-3.3B", "Whisper large-v3 + NLLB", "enlarge"),
                           ("EN: large-v3 + Qwen2.5-14B", "Whisper large-v3 + Qwen2.5-14B", "enqwen"),
                           ("EN: SeamlessM4T v2 direct ST", "SeamlessM4T v2, direct speech translation", "enseamless"),
                           ("EN: Hibiki-Zero (3B, full-duplex S2ST)", "Hibiki-Zero, simultaneous speech-to-speech", "enhibiki")):
        cells = []
        for c in C3:
            x = sysr(c, name)
            cells += [pc(x["loss"]) if x else "--", ""]
            if x:
                mac(f"{key}-{CS[c]}", pc(x["loss"]))
        if key != "enlarge":  # the large-v3 + NLLB cascade is already the plain column of its row above
            L.append(f"{lab} & " + " & ".join(cells) + r" \\")
    mac("en-n-epic", num(sysr("epic", "EN: large-v3 + NLLB-3.3B")["n"]))
    mac("en-n-ep", num(sysr("europarlst_full", "EN: large-v3 + NLLB-3.3B")["n"]))
    mac("en-n-cv", num(sysr("covost2_all", "EN: large-v3 + NLLB-3.3B")["n"]))
    return "\n".join(L) + "\n"


def cost_table() -> str:
    C = RTF["components"]
    names = [("Whisper base", "Whisper base (listener)"), ("Whisper small", "Whisper small (listener)"),
             ("LPV verify (XLS-R 300M CTC)", "Verifier: spotting, alignment, scoring (XLSR-53 CTC)"),
             ("LPV propose (Qwen2.5-7B)", "LLM proposer (Qwen2.5-7B)"), ("Whisper large-v3", "Whisper large-v3")]
    L = []
    for k, lab in names:
        x = C[k]
        L.append(f"{lab} & {num(round(x['params_M']))} & {x['rtf']:.3f} & {x['peak_gb']:.1f} \\\\")
    L.append(r"\midrule")
    b, v, q, lg = C["Whisper base"], C["LPV verify (XLS-R 300M CTC)"], C["LPV propose (Qwen2.5-7B)"], C["Whisper large-v3"]
    L.append(f"Whisper base + LPV, memory proposals & {num(round(b['params_M'] + v['params_M']))} & {b['rtf'] + v['rtf']:.3f} & "
             f"{b['peak_gb'] + v['peak_gb']:.1f} \\\\")
    L.append(f"Whisper base + LPV, memory + LLM proposals & {num(round(b['params_M'] + v['params_M'] + q['params_M']))} & "
             f"{b['rtf'] + v['rtf'] + q['rtf']:.3f} & {b['peak_gb'] + v['peak_gb'] + q['peak_gb']:.1f} \\\\")
    mac("rtf-base", f"{b['rtf']:.3f}")
    mac("rtf-verify", f"{v['rtf']:.3f}")
    mac("rtf-llm", f"{q['rtf']:.3f}")
    mac("rtf-large", f"{lg['rtf']:.3f}")
    mac("rtf-memlpv", f"{b['rtf'] + v['rtf']:.3f}")
    mac("rtf-fulllpv", f"{b['rtf'] + v['rtf'] + q['rtf']:.3f}")
    mac("gb-memlpv", f"{b['peak_gb'] + v['peak_gb']:.1f}")
    mac("gb-large", f"{lg['peak_gb']:.1f}")
    mac("gb-llm", f"{q['peak_gb']:.1f}")
    mac("params-memlpv", f"{(b['params_M'] + v['params_M']):.0f}")
    mac("params-large", num(round(lg['params_M'])))
    mac("rtf-gpu", RTF["gpu"].replace("NVIDIA ", ""))
    mac("rtf-n", str(RTF["n_sent"]))
    mac("rtf-min", f"{RTF['audio_s'] / 60:.0f}")
    mac("gb-ratio", f"{lg['peak_gb'] / (b['peak_gb'] + v['peak_gb']):.1f}")
    mac("slow-ratio-mem", f"{(b['rtf'] + v['rtf']) / lg['rtf']:.1f}")
    mac("slow-ratio-full", f"{(b['rtf'] + v['rtf'] + q['rtf']) / lg['rtf']:.1f}")
    return "\n".join(L) + "\n"


def main() -> int:
    OUT.mkdir(exist_ok=True)
    tabs = {"lpv_data": data_table, "lpv_main": main_table, "lpv_gap": gap_table, "lpv_arms": arms_table,
            "lpv_chosen": chosen_table, "lpv_memory": memory_table, "lpv_precision": precision_table,
            "lpv_rescue": rescue_table, "lpv_gaps": gaps_table, "lpv_het": het_table, "lpv_english": english_table,
            "lpv_cost": cost_table}
    for name, fn in tabs.items():
        (OUT / f"{name}.tex").write_text(fn())
    # the arms table is taller than a page: split it before Whisper medium (small listeners / large listeners)
    rows = (OUT / "lpv_arms.tex").read_text().splitlines(keepends=True)
    cut = next(i for i, r in enumerate(rows) if "emph{Whisper medium}" in r)
    (OUT / "lpv_arms_a.tex").write_text("".join(rows[:cut]))
    (OUT / "lpv_arms_b.tex").write_text("".join(rows[cut:]))
    ag = json.loads((REPO / "experiments/exp60_journal_terms/verify_validation/agreement_v2.json").read_text())
    mac("termval-n", str(ag["n"]))
    mac("termval-kappa", f"{ag['kappa']:.2f}")
    mac("termval-agree", f"{100 * ag['raw']:.0f}")
    mac("termval-prec", f"{100 * ag['precision_qwen_vs_human']:.0f}")
    mac("termval-rec", f"{100 * ag['recall_qwen_vs_human']:.0f}")
    for lid, *_ in LIST:
        f = RES / f"calgrid_{lid}.json"
        if f.exists():
            mac(f"cal-units", str(json.loads((RES / f"chosen_{lid}.json").read_text())["n_units_cal"]))
    rh = [float(v) for k, v in M.items() if k.endswith("-real-harm")]
    if rh:
        mac("real-harm-max", f"{max(rh):.1f}")
    rs = [int(v) for k, v in M.items() if k.endswith("-real-share")]
    if rs:
        mac("real-share-min", str(min(rs)))
        mac("real-share-max", str(max(rs)))
    rs = [int(v) for k, v in M.items() if k.endswith("-real-share") and k.split("-")[0] in SMALL4]
    if rs:  # the four smallest listeners: the larger ones gain too little for stable shares
        mac("real-share-small-min", str(min(rs)))
        mac("real-share-small-max", str(max(rs)))
    lines = ["% generated by experiments/exp63_lpv/paper_tables_lpv.py -- do not edit"]
    for k, v in sorted(M.items()):
        lines.append(f"\\expandafter\\def\\csname lpv@{k}\\endcsname{{{v}}}")
    (OUT / "lpv_macros.tex").write_text("\n".join(lines) + "\n")
    print(f"{len(tabs)} tables, {len(M)} macros -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
