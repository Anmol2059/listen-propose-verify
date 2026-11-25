"""exp53 -- journal stage D: term-occurrence loss labels + feature table.

One row per speaker-side content-word unit (exp52 units.parquet), for one
Whisper size. Labels (1 = lost):

  y_asr        gold Spanish word not recovered in the aligned Whisper hypothesis
  -- English-side labels use the word's isolated NLLB translation (term_en.json),
     scored symmetrically so that no system is judged against its own output:
  y_st         cascade (ASR->NLLB) output of the sentence lacks the English form,
               on units whose English form the INTERPRETER produced
  y_mt         NLLB translation of the GOLD sentence lacks it, same units
               (pure translation loss: the recognizer is taken out)
  y_int        interpreter speech in [t-0.5, t+10] s lacks it, on units whose
               English form NLLB(gold) produced (interpreter omission/paraphrase)

Uncertainty features (UNC) come from the aligned hypothesis word.
Lexical features (LEX) use Europarl Spanish frequencies (exp35 train split).

    python experiments/exp53_journal_labels/run.py --model large-v3
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
J = REPO / "data/journal"
SKIP = {"SPAUSE", "PUNCT", "FPAUSE", "CONTEXT"}
INT_WIN = (-0.5, 10.0)


def norm(w: str) -> str:
    w = unicodedata.normalize("NFKD", w.lower())
    w = "".join(c for c in w if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9' ]", " ", w).strip()


def toks(text: str) -> list[str]:
    return norm(text).split()


def contains(hay: list[str], needle: list[str]) -> bool:
    n = len(needle)
    if not n:
        return False
    return any(hay[i:i + n] == needle for i in range(len(hay) - n + 1))


import snowballstemmer  # noqa: E402

_STEM = snowballstemmer.stemmer("english")
_LEAD = {"to", "the", "a", "an"}
_TAIL = {"of", "to", "for", "in", "on", "with", "the", "a", "an"}


def core(en: list[str]) -> list[str]:
    """Content core of an isolated NLLB term translation ('to promote' -> 'promote',
    'reduction of' -> 'reduction'), so the match is not lost on function words."""
    while len(en) > 1 and en[0] in _LEAD:
        en = en[1:]
    while len(en) > 1 and en[-1] in _TAIL:
        en = en[:-1]
    return en


def stems(ws: list[str]) -> list[str]:
    return _STEM.stemWords(ws)


def europarl_freq() -> Counter:
    c = Counter()
    for l in (REPO / "data/processed/exp35_europarl/train.jsonl").open():
        d = json.loads(l)
        es = d.get("es") or d.get("source") or d.get("src") or ""
        c.update(toks(es))
    return c


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="large-v3")
    a = ap.parse_args()

    units = pd.read_parquet(J / "units.parquet")
    words = defaultdict(list)       # (session, sent) -> speaker lexical tokens in order
    interp = defaultdict(list)      # session -> (start, norm token) of interpreter words
    interp_events = defaultdict(list)  # session -> (time, kind, value): interpreter paralinguistic markup
    last_t = 0.0
    for l in (J / "epic_words.jsonl").open():
        r = json.loads(l)
        if r["side"] == "interpreter":
            if "end" in r:
                last_t = r["end"]
            kind = {"FPAUSE": "fpause", "TRUNCATION": "trunc", "CORRECTION": "corr"}.get(r["pos"])
            if r.get("pause_s") is not None:
                interp_events[r["session"]].append((last_t, "pause", r["pause_s"]))
            elif kind:
                interp_events[r["session"]].append((last_t, kind, 1.0))
        if r["pos"] in SKIP or r.get("pause_s") is not None:
            continue
        if r["side"] == "speaker":
            words[(r["session"], r["sent"])].append(r)
        elif "start" in r:
            interp[r["session"]].append((r["start"], norm(r["token"].rstrip("="))))
    casc = {(r["session"], r["sent"]): r for r in map(json.loads, (J / f"cascade_{a.model}.jsonl").open())}
    tf = J / "term_en.json"
    term_en = json.loads(tf.read_text()) if tf.exists() else {}
    if not term_en:
        print("WARNING: term_en.json missing -- English-side labels skipped", flush=True)
    freq = europarl_freq()
    total = sum(freq.values()) or 1
    print(f"europarl tokens {total}, cascade sentences {len(casc)}", flush=True)

    # --- align gold tokens to hypothesis words, per sentence ---
    asr_info = {}  # (session, idx) -> dict
    for key, gold in words.items():
        c = casc.get(key)
        if c is None:
            continue
        g = [norm(t["token"].rstrip("=")) for t in gold]
        hw = c["asr_words"]
        h = [norm(w["w"]) for w in hw]
        sm = SequenceMatcher(a=g, b=h, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            for k in range(i1, i2):
                if tag == "equal":
                    j = j1 + (k - i1)
                elif tag == "replace":
                    j = j1 + min(k - i1, j2 - j1 - 1)
                else:
                    j = None
                info = {"asr_ok": tag == "equal", "asr_deleted": j is None}
                if j is not None:
                    w = hw[j]
                    info.update({"unc_H": w["H"], "unc_minlogp": w["minlogp"], "unc_D": w["D"],
                                 "unc_ntok": w["ntok"]})
                asr_info[(gold[k]["session"], gold[k]["idx"])] = info

    rows = []
    for u in units.itertuples(index=False):
        info = asr_info.get((u.session, u.idx))
        if info is None:
            continue
        c = casc[(u.session, u.sent)]
        r = {"session": u.session, "idx": u.idx, "y_asr": int(not info["asr_ok"]),
             "asr_deleted": int(info["asr_deleted"]),
             **{k: info.get(k, np.nan) for k in ("unc_H", "unc_minlogp", "unc_D", "unc_ntok")}}
        n = norm(u.token)
        r.update({"lex_logfreq": math.log((freq[n] + 1) / total), "lex_len": len(u.token),
                  "lex_propn": int(u.pos == "PROPN"), "lex_noun": int(u.pos == "NOUN"),
                  "lex_adj": int(u.pos == "ADJ"), "lex_verb": int(u.pos == "VERB"),
                  "lex_df": u.df, "lex_cap": int(u.token[:1].isupper())})
        en = toks(term_en.get(u.token, ""))
        if 0 < len(en) <= 4:
            lo, hi = u.start + INT_WIN[0], u.end + INT_WIN[1]
            iw = [w for t, w in interp[u.session] if lo <= t <= hi]
            # strict: exact token sequence (first version, kept for robustness)
            s_st = contains(toks(c["mt_asr"]), en)
            s_mt = contains(toks(c["mt_gold"]), en)
            s_int = contains(" ".join(iw).split(), en)
            # main: stemmed content core, so inflection and function words do not count as loss
            ec = stems(core(en))
            in_st = contains(stems(toks(c["mt_asr"])), ec)
            in_mt = contains(stems(toks(c["mt_gold"])), ec)
            in_int = contains(stems(" ".join(iw).split()), ec)
            r.update({"y_st_strict": int(not s_st) if s_int else np.nan,
                      "y_mt_strict": int(not s_mt) if s_int else np.nan,
                      "y_int_strict": int(not s_int) if s_mt else np.nan})
            # interpreter delivery right after the term (descriptive only: concurrent with the outcome)
            ev = [(k, v) for t, k, v in interp_events[u.session] if u.start <= t <= u.end + 6]
            for k in ("fpause", "trunc", "corr"):
                r[f"int_{k}"] = sum(v for kk, v in ev if kk == k)
            r["int_pause_s"] = sum(v for kk, v in ev if kk == "pause")
            if in_int:  # ear-voice span: first interpreter word matching the term's first token
                hits = [t for t, w in interp[u.session] if lo <= t <= hi and stems([w])[0] == ec[0]]
                r["int_evs_s"] = hits[0] - u.start if hits else np.nan
            r.update({"en_form": " ".join(en), "has_en": 1,
                      "y_st": int(not in_st) if in_int else np.nan,
                      "y_mt": int(not in_mt) if in_int else np.nan,
                      "y_int": int(not in_int) if in_mt else np.nan,
                      "int_rate_wps": len(iw) / (hi - lo)})
        else:
            r["has_en"] = 0
        rows.append(r)

    lab = pd.DataFrame(rows)
    df = units.merge(lab, on=["session", "idx"])
    pros = pd.read_parquet(J / "feat_prosody.parquet")
    df = df.merge(pros, on=["session", "idx"], how="left")
    out = J / f"table_{a.model}.parquet"
    df.to_parquet(out)
    print(f"wrote {out}: {len(df)} units")
    for y in ("y_asr", "y_st", "y_mt", "y_int"):
        if y not in df:
            continue
        for sub, m in [("all", df.index == df.index), ("rare", df.rare_term)]:
            v = df.loc[m, y].dropna()
            print(f"  {y:6s} {sub:4s} n={len(v):6d}  loss rate={v.mean():.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
