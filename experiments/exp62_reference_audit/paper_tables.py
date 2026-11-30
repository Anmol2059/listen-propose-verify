"""Write the LaTeX bodies of the result tables of journal_csl/main.tex from the final result files.

    venv/bin/python experiments/exp62_reference_audit/paper_tables.py
Reads: exp61 results/eval_main_eval_term_domain_*.json (latest; glossary matrix, Whisper base/large-v3),
       exp61 results/eval_night_*_eval_term_domain_*.json (size ladder, latest per system x corpus),
       exp62 results/audit_*.json, impact_*.json, listening/listening_app_scores.json.
Writes journal_csl/tables/{bias,ladder,audit,delivery}.tex (rows only; captions and headers live in main.tex).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
R61 = REPO / "experiments/exp61_bias_matrix/results"
R62 = REPO / "experiments/exp62_reference_audit/results"
OUT = REPO / "journal_csl/tables"
C3 = ["epic", "europarlst_full", "covost2_all"]


def latest(pattern: str, d: Path = R61) -> Path:
    fs = sorted(d.glob(pattern), key=lambda f: f.stat().st_mtime)
    if not fs:
        sys.exit(f"missing {pattern}")
    return fs[-1]


def stars(p: float | None) -> str:
    if p is None:
        return ""
    return "$^{***}$" if p < 1e-3 else "$^{**}$" if p < 1e-2 else "$^{*}$" if p < 0.05 else ""


def pts(x: float) -> str:
    v = 100 * x
    return ("$+$" if v > 0.05 else "$-$" if v < -0.05 else "") + f"{abs(v):.1f}"


def arms_by_corpus(f: Path) -> dict:
    return {r["corpus"]: r["arms"] for r in json.loads(f.read_text())["results"]}


def bias_table() -> str:
    A = arms_by_corpus(latest("eval_main_eval_term_domain_*.json"))
    rows = [("Recognition (Spanish)", None),
            ("Whisper large-v3, logit bias", "whisper:asr"), ("Whisper large-v3, decoder prompt", "whisperprompt:asr"),
            ("Whisper base, logit bias", "whisperbase:asr"), ("Whisper base, decoder prompt", "whisperbaseprompt:asr"),
            ("SeamlessM4T v2, logit bias", "seamless:asr"),
            ("Translation (English)", None),
            ("NLLB-3.3B on large-v3 transcript", "nllb:mt_mt"), ("NLLB-3.3B, glossary on both sides", "nllb:mt_both"),
            ("SeamlessM4T v2 direct ST", "seamless:st"), ("Qwen2.5-14B prompting", "llm:llm")]
    base_of = {"whisperprompt:asr": "whisper:asr_none", "whisperbaseprompt:asr": "whisperbase:asr_none",
               "nllb:mt_mt": "nllb:mt_none", "nllb:mt_both": "nllb:mt_none"}
    lines = []
    for label, key in rows:
        if key is None:
            lines.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{{label}}}}} \\")
            continue
        b = base_of.get(key, f"{key.split('_')[0]}_none" if "_" in key else f"{key}_none")
        if key in ("whisper:asr", "whisperbase:asr", "seamless:asr", "seamless:st", "llm:llm"):
            b = f"{key}_none"
        cells = []
        for c in C3:
            x = A[c].get(b)
            if x is None:
                cells.append("--")
                continue
            cells.append(f"{100 * x['loss']:.1f}" + (f" ({100 * x['loss_orth']:.1f})" if "loss_orth" in x else ""))
        lines.append(rf"{label} & {' & '.join(cells)} & & & \\".replace(" & & & \\", r" \\"))
        lines[-1] = rf"{label}: no glossary & " + " & ".join(cells) + r" \\"
        for arm in ("oracle", "fused", "prep", "tfidf"):
            col = f"{key}_{arm}"
            if not any(col in A[c] for c in C3):
                continue
            if arm == "tfidf" and "base" not in key:
                continue
            cells = []
            for c in C3:
                x = A[c].get(col)
                if x is None:
                    cells.append("--")
                    continue
                s = pts(x["delta"]) + stars(x.get("mcnemar_p_holm"))
                if "delta_orth" in x:
                    s += " / " + pts(x["delta_orth"]) + stars(x.get("mcnemar_p_orth_holm"))
                cells.append(s)
            name = {"oracle": "oracle", "fused": "fused (selected)", "prep": "preparation", "tfidf": "TF-IDF (selected)"}[arm]
            lines.append(rf"\quad {name} & " + " & ".join(cells) + r" \\")
    return "\n".join(lines) + "\n"


def ladder_table() -> str:
    main = arms_by_corpus(latest("eval_main_eval_term_domain_*.json"))
    night = {}
    for f in sorted(R61.glob("eval_night_*_eval_term_domain_*.json"), key=lambda f: f.stat().st_mtime):
        for c, a in arms_by_corpus(f).items():
            night.setdefault(c, {}).update(a)
    lines = []
    for label, sysn, src in [("base (74M)", "whisperbaseprompt", main), ("small (244M)", "whispersmallprompt", night),
                             ("medium (769M)", "whispermediumprompt", night),
                             ("large-v3-turbo (809M)", "whisperlarge-v3-turboprompt", night),
                             ("large-v3 (1.55B)", "whisperprompt", main)]:
        cells = []
        for c in ("epic", "europarlst_full"):
            a = src.get(c, {})
            x = a.get(f"{sysn}:asr_oracle")
            if not x:
                cells += ["--"] * 3
                continue
            cells += [f"{100 * x['loss_base']:.1f} ({100 * x['loss_orth_base']:.1f})",
                      pts(x["delta"]) + stars(x["mcnemar_p"]) + " / " + pts(x["delta_orth"]) + stars(x["mcnemar_p_orth"]),
                      f"{100 * a[x['baseline']]['wer']:.1f} $\\to$ {100 * x['wer']:.1f}" if x["baseline"] in a else "--"]
        lines.append(f"Whisper {label} & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    lines.append(r" & \multicolumn{2}{c}{EPIC} & \multicolumn{2}{c}{Europarl-ST} & \multicolumn{2}{c}{CoVoST~2} \\")
    lines.append(r"Qwen2.5 prompting & none & oracle / prep & none & oracle / prep & none & oracle / prep \\")
    lines.append(r"\midrule")
    for size, sysn in [("1.5B", "llm1.5b"), ("3B", "llm3b"), ("7B", "llm7b"), ("14B", "llm")]:
        cells = []
        for c in C3:
            a = (main if sysn == "llm" else night).get(c, {})
            n, o, p = (a.get(f"{sysn}:llm_{k}") for k in ("none", "oracle", "prep"))
            if not (n and o):
                cells += ["--", "--"]
                continue
            cells += [f"{100 * n['loss']:.1f}", pts(o["delta"]) + stars(o["mcnemar_p"]) + " / " +
                      (pts(p["delta"]) + stars(p["mcnemar_p"]) if p else "--")]
        lines.append(f"{size} & " + " & ".join(cells) + r" \\")
    return "\n".join(lines) + "\n"


def audit_table() -> str:
    a = json.loads(latest("audit_*.json", R62).read_text())["corpora"]
    im = json.loads(latest("impact_*.json", R62).read_text())["corpora"]
    lis = json.loads((REPO / "experiments/exp62_reference_audit/listening/listening_app_scores.json").read_text())
    fin = lis["majority"]
    L = []
    def row(name, vals):
        L.append(name + " & " + " & ".join(vals) + r" \\")
    row("Domain-term units", [f"{a[c]['n_units']:,}".replace(",", "{,}") for c in C3])
    row("Lost, exact form (\\%)", [f"{100 * a[c]['loss_exact']:.1f}" for c in C3])
    row("\\quad of which spelling variant (\\%)", [f"{100 * (a[c]['loss_exact'] - a[c]['loss_orth']):.1f}" for c in C3])
    row("\\quad of which unheard by all 7 witnesses (\\%)", [f"{100 * a[c]['share_of_units'].get('unheard_local', 0) + 100 * a[c]['share_of_units'].get('unheard_seg', 0):.1f}" for c in C3])
    row("\\quad of which recoverable: said, lost (\\%)", [f"{100 * a[c]['loss_audited']:.1f}" for c in C3])
    row("Unheard share of spelling-tolerant loss", [f"{a[c]['unheard_share_of_orth_loss_w7']:.2f}" for c in C3])
    row("\\quad with extra witnesses (Whisper small, medium, turbo; XLSR-53 CTC on EPIC)", [f"{a[c]['unheard_share_of_orth_loss_ext']:.2f}" for c in C3])
    row("\\quad without SeamlessM4T v2 as witness", [f"{a[c]['unheard_share_of_orth_loss_noseamless']:.2f}" for c in C3])
    row("Written by SeamlessM4T v2 only (share of loss)", [f"{a[c]['seamless_only_share_of_orth_loss']:.2f}" for c in C3])
    L.append(r"\midrule")
    def lrow(name, cat):
        v = []
        for c in C3:
            x = fin.get(f"{c}:{cat}")
            v.append(f"{x['not_said']}/{x['n']}" if x else "--")
        row(name, v)
    L.append(r"\multicolumn{4}{@{}l}{\emph{Listening check: not said as written / clear answers}} \\")
    lrow("\\quad unheard terms", "unheard_local")
    lrow("\\quad recoverable terms", "recoverable")
    lrow("\\quad kept proper nouns (control)", "kept")
    L.append(r"\midrule")
    L.append(r"\multicolumn{4}{@{}l}{\emph{Oracle-glossary rescue of spelling-tolerant losses: all / audible only}} \\")
    for name, arm in [("Whisper large-v3, prompt", "whisperprompt:asr_oracle"), ("Whisper base, prompt", "whisperbaseprompt:asr_oracle"),
                      ("Whisper large-v3, logit bias", "whisper:asr_oracle"), ("SeamlessM4T v2, logit bias", "seamless:asr_oracle")]:
        v = []
        for c in C3:
            x = im[c]["rescue"].get(arm)
            v.append(f"{100 * x['rescue_raw']:.0f}\\% / {100 * x['rescue_audible']:.0f}\\%" if x else "--")
        row("\\quad " + name, v)
    sh = a["europarlst_full"]["speaker_heterogeneity_unheard_local"]
    return "\n".join(L) + "\n", sh


def delivery_table() -> str:
    im = json.loads(latest("impact_*.json", R62).read_text())["corpora"]
    feats = [("z_chars_per_s", "Articulation rate (z)"), ("z_dur_s", "Word duration (z)"), ("gap_before_s", "Gap before term"),
             ("gap_after_s", "Gap after term"), ("z_local_rate_wps", "Local speaking rate (z)"), ("f0_range_st", "F0 range")]
    L = []
    for f, name in feats:
        cells = []
        for c in ("epic", "europarlst_full"):
            for y in ("lost_orth", "y_aud", "y_unheard"):
                rows = {r["feature"]: r for r in im[c]["e1"][y]}
                r = rows.get(f)
                cells.append(f"{r['or_per_sd']:.2f}{stars(r['p_holm'])}" if r else "--")
        L.append(name + " & " + " & ".join(cells) + r" \\")
    return "\n".join(L) + "\n"


def main() -> int:
    OUT.mkdir(exist_ok=True)
    (OUT / "bias.tex").write_text(bias_table())
    (OUT / "ladder.tex").write_text(ladder_table())
    t, sh = audit_table()
    (OUT / "audit.tex").write_text(t)
    (OUT / "delivery.tex").write_text(delivery_table())
    print("speaker heterogeneity (Europarl unheard_local):", sh)
    for f in sorted(OUT.glob("*.tex")):
        print(f"== {f.name}\n{f.read_text()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
