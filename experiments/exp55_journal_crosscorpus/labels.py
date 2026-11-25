"""exp55 -- loss labels for the cross-corpus sets (no interpreter audio).

Same unit and feature definitions as exp53. English-side labels use the
reference TRANSLATION instead of the interpreter:
  y_asr  gold Spanish word not recovered by Whisper
  y_st   cascade output lacks the term's English form, on units whose
         English form occurs in the reference translation of the segment
  y_mt   NLLB(gold segment) lacks it, same units

    python experiments/exp55_journal_crosscorpus/labels.py --corpus europarlst --model large-v3
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/exp53_journal_labels"))
from run import SKIP, contains, core, europarl_freq, norm, stems, toks  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--model", default="large-v3")
    a = ap.parse_args()
    J = REPO / "data/journal" / a.corpus

    units = pd.read_parquet(J / "units.parquet")
    words = defaultdict(list)
    for l in (J / "epic_words.jsonl").open():
        r = json.loads(l)
        if r["pos"] in SKIP:
            continue
        words[(r["session"], r["sent"])].append(r)
    refs = {(s["session"], s["sent"]): s["ref_en"] for s in map(json.loads, (J / "epic_sentences.jsonl").open())}
    casc = {(r["session"], r["sent"]): r for r in map(json.loads, (J / f"cascade_{a.model}.jsonl").open())}
    term_en = json.loads((REPO / "data/journal/term_en.json").read_text())
    freq = europarl_freq()
    total = sum(freq.values())

    asr_info = {}
    for key, gold in words.items():
        c = casc.get(key)
        if c is None:
            continue
        g = [norm(t["token"]) for t in gold]
        hw = c["asr_words"]
        h = [norm(w["w"]) for w in hw]
        for tag, i1, i2, j1, j2 in SequenceMatcher(a=g, b=h, autojunk=False).get_opcodes():
            for k in range(i1, i2):
                j = j1 + (k - i1) if tag == "equal" else (j1 + min(k - i1, j2 - j1 - 1) if tag == "replace" else None)
                info = {"asr_ok": tag == "equal"}
                if j is not None:
                    w = hw[j]
                    info.update({"unc_H": w["H"], "unc_minlogp": w["minlogp"], "unc_D": w["D"], "unc_ntok": w["ntok"]})
                asr_info[(gold[k]["session"], gold[k]["idx"])] = info

    rows, missing = [], set()
    for u in units.itertuples(index=False):
        info = asr_info.get((u.session, u.idx))
        if info is None:
            continue
        c = casc[(u.session, u.sent)]
        n = norm(u.token)
        r = {"session": u.session, "idx": u.idx, "y_asr": int(not info["asr_ok"]),
             **{k: info.get(k, np.nan) for k in ("unc_H", "unc_minlogp", "unc_D", "unc_ntok")},
             "lex_logfreq": math.log((freq[n] + 1) / total), "lex_len": len(u.token),
             "lex_propn": int(u.pos == "PROPN"), "lex_noun": int(u.pos == "NOUN"),
             "lex_adj": int(u.pos == "ADJ"), "lex_verb": int(u.pos == "VERB"),
             "lex_df": u.df, "lex_cap": int(u.token[:1].isupper())}
        if u.token not in term_en:
            missing.add(u.token)
        en = toks(term_en.get(u.token, ""))
        ec = stems(core(en)) if en else []  # stemmed content core, as for EPIC (exp53)
        if 0 < len(en) <= 4 and contains(stems(toks(refs[(u.session, u.sent)])), ec):
            r["y_st"] = int(not contains(stems(toks(c["mt_asr"])), ec))
            r["y_mt"] = int(not contains(stems(toks(c["mt_gold"])), ec))
        rows.append(r)
    if missing:
        print(f"WARNING: {len(missing)} unit tokens lack an isolated translation (run exp51 --terms)")
    df = units.merge(pd.DataFrame(rows), on=["session", "idx"])
    df = df.merge(pd.read_parquet(J / "feat_prosody.parquet"), on=["session", "idx"], how="left")
    df.to_parquet(J / f"table_{a.model}.parquet")
    print(f"{a.corpus} {a.model}: {len(df)} units, {df.speaker_id.nunique()} speakers")
    for y in ("y_asr", "y_st", "y_mt"):
        if y in df:
            v = df[y].dropna()
            print(f"  {y}: n={len(v)} loss rate={v.mean():.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
