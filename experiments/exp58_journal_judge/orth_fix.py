"""exp58 -- orthographic correction of the Qwen2.5-32B recognition judge (v2 prompt, kind asr2).

Blind validation (2026-11-25, 120 fresh items, Claude Opus 5.5 blind to the
verdicts) showed the judge still labels phonetic / orthographic renderings of
the same word or name as misrecognised (E) against its own rubric ("Aston" for
Ashton, "Luling" for Lulling, "capella" for cappella): kappa 0.23 on lost/kept.
The correction is deterministic: an E verdict becomes A when the transcript
contains a near-identical rendering of the term, i.e. a token (or two adjacent
tokens written together) with rapidfuzz ratio >= TAU to the term on
accent-folded forms or on the light Spanish spelling fold of prep_terms.py.
TAU is chosen on the EARLIER blind set (asr_validation, 120 items) and
reported on the fresh one (asr2_validation, 120 items).

    from orth_fix import near_match       # used by run.py --part labels (y_asr_sem)
    venv/bin/python experiments/exp58_journal_judge/orth_fix.py   # validation
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from rapidfuzz import fuzz

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/exp60_journal_terms"))
from prep_terms import fold  # noqa: E402
from terms import norm  # noqa: E402

TAU = 80
WORD = re.compile(r"[^\W\d_]+")


def near_match(term: str, transcript: str, tau: float = TAU) -> bool:
    t = WORD.findall(transcript or "")
    cands = t + [a + b for a, b in zip(t, t[1:])]
    nt, ft = norm(term), fold(term)
    return any(max(fuzz.ratio(nt, norm(c)), fuzz.ratio(ft, fold(c))) >= tau for c in cands if c)


def corrected(label: str, term: str, transcript: str, tau: float = TAU) -> str:
    return "A" if label == "E" and near_match(term, transcript, tau) else label


def _kappa(a, b):
    from sklearn.metrics import cohen_kappa_score
    return float(cohen_kappa_score(a, b))


def main() -> int:
    V = REPO / "experiments/exp58_journal_judge"
    R = V / "results"
    v2 = {}
    for f in ("full_any", "xc_europarlst_full", "xc_covost2_all"):
        for l in (R / f"{f}_qwen32.jsonl").open():
            r = json.loads(l)
            if r["kind"] == "asr2" and r.get("label"):
                v2[(r["session"], str(r["idx"]))] = r["label"]
    lost = lambda x: x in "CDE"  # noqa: E731
    # dev: earlier blind set (labels of 2026-11-24), v2 verdicts looked up by unit
    old = json.load((V / "asr_validation/key.json").open())
    me_old = json.load((V / "asr_validation/claude_blind.json").open())["labels"]
    dev = [(o["term"], o["transcript"], me_old[o["vid"]], v2.get((o["session"], str(o["idx"]))))
           for o in old]
    dev = [x for x in dev if x[3]]
    # test: fresh blind set
    B = json.load((V / "asr2_validation/blind.json").open())
    K = {(k["session"], k["idx"]): k["qwen32"] for k in json.load((V / "asr2_validation/key_DO_NOT_READ_BEFORE_LABELLING.json").open())}
    me = dict(l.split() for l in (V / "asr2_validation/claude_blind.txt").open())
    test = [(b["term"], b["asr"], me[str(b["vid"])], K[(b["session"], b["idx"])]) for b in B]
    rep = {"dev_n": len(dev), "test_n": len(test), "grid": {}}
    for tau in (70, 75, 80, 85, 90):
        row = {}
        for name, S in (("dev", dev), ("test", test)):
            a = [lost(x[2]) for x in S]
            q = [lost(x[3]) for x in S]
            c = [lost(corrected(x[3], x[0], x[1], tau)) for x in S]
            row[name] = {"kappa_raw": round(_kappa(a, q), 3), "kappa_corrected": round(_kappa(a, c), 3),
                         "lost_claude": round(sum(a) / len(a), 3), "lost_raw": round(sum(q) / len(q), 3),
                         "lost_corrected": round(sum(c) / len(c), 3)}
        rep["grid"][tau] = row
        print(tau, row, flush=True)
    best = max(rep["grid"], key=lambda t: (rep["grid"][t]["dev"]["kappa_corrected"], -abs(t - 80)))
    rep["tau_chosen_on_dev"] = best
    rep["test_at_tau"] = rep["grid"][best]["test"]
    print("tau chosen on dev:", best, "-> test", rep["test_at_tau"])
    (V / "asr2_validation/orth_fix_validation.json").write_text(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
