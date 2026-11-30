"""exp63 Listen-Propose-Verify, step 0a: can a training-free proposer even REACH the terms a small recogniser loses?

Targets: MAIN domain-term units (term_domain) that Whisper base (or large-v3) loses even spelling-tolerantly
(orth), split by the exp62 audit witnesses into SAID (some witness produces the term) and UNHEARD (no witness).
EPIC: evaluation speeches only. A proposer can only fix a target if the term is in its candidate set:
  M1 key memory   the keyness list of the OTHER sitting days' gold records (prep_terms.prepare, no top-20 cap)
  M2 term memory  every verified domain-term type (term_domain) occurring in the other days' gold records
and a recognition-side locator must point at it:
  near            some hypothesis word of the sentence is a near miss of the term (rapidfuzz on folded forms >= 70)
Reported: share of SAID targets in M1 / M2, and in M1 / M2 with a near hypothesis word.

    venv/bin/python experiments/exp63_lpv/ceiling.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

REPO = Path(__file__).resolve().parents[2]
for p in ("exp61_bias_matrix", "exp58_journal_judge", "exp59_journal_scale", "exp60_journal_terms", "exp62_reference_audit"):
    sys.path.insert(0, str(REPO / "experiments" / p))
from audit import missed, witnesses  # noqa: E402
from common import LAB, load_corpus, select_docs  # noqa: E402
from prep_terms import day_of, fold, prepare, ref_counts  # noqa: E402
from replicate import load  # noqa: E402
from terms import norm  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
CORPORA = ["epic", "europarlst_full", "covost2_all"]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    ref = ref_counts("es")
    rep = {}
    for corpus in CORPORA:
        sents, words, doc_of = load_corpus(corpus)
        keep = select_docs(sents, doc_of, "eval")
        hyp, w7, _ = witnesses(corpus)
        S = prepare(corpus, ref)
        types = np.array(S["types"])
        m1 = {g: set(types[mask]) for g, (mask, _) in S["lists"].items()}
        # M2: verified domain-term types per day, then the union of all OTHER days
        t = pd.read_parquet(S["d"] / "terms.parquet")
        sent_of = {s["session"]: s for s in sents}
        day = {s: day_of(corpus, s, sent_of[s], doc_of) for s in sent_of}
        per_day = defaultdict(set)
        for s, tok, td in zip(t.session, t.token, t.term_domain):
            if td and s in day:
                per_day[day[s]].add(norm(tok))
        allt = defaultdict(int)
        for g, v in per_day.items():
            for w in v:
                allt[w] += 1
        df = load(corpus, "large-v3", "term_domain")
        df = df[[(doc_of.get(s) in keep) and ((s, n) in hyp) for s, n in zip(df.session, df.sent)]]
        rows = []
        for tok, s, n in zip(df.token, df.session, df.sent):
            h = hyp[(s, n)]
            g = day[s]
            nt = norm(tok)
            in_m1 = nt in m1.get(g, set())
            # in M2 if the type occurs as a domain term on ANOTHER day
            in_m2 = allt.get(nt, 0) - (1 if nt in per_day.get(g, set()) else 0) > 0
            said = not all(missed(tok, v) for v in h.values())
            for asr, col in (("base", "whisperbase:asr_none"), ("large-v3", "whisper:asr_none")):
                text = h[col]
                if not missed(tok, text):
                    continue
                fw = [fold(w) for w in LAB.toks(text) if len(w) >= 3]
                near = any(fuzz.ratio(fold(tok), w) >= 70 for w in fw)
                rows.append({"asr": asr, "said": said, "m1": in_m1, "m2": in_m2, "near": near})
        r = pd.DataFrame(rows)
        rep[corpus] = {}
        for asr in ("base", "large-v3"):
            x = r[(r.asr == asr)]
            s = x[x.said]
            rep[corpus][asr] = {"n_lost_orth": int(len(x)), "n_said": int(len(s)), "said_share": float(x.said.mean()),
                                "said_in_m1": float(s.m1.mean()), "said_in_m2": float(s.m2.mean()),
                                "said_near": float(s.near.mean()), "said_in_m1_near": float((s.m1 & s.near).mean()),
                                "said_in_m2_near": float((s.m2 & s.near).mean()),
                                "unheard_in_m2": float(x[~x.said].m2.mean()) if (~x.said).any() else None}
            e = rep[corpus][asr]
            print(f"{corpus:16s} {asr:8s} lost(orth)={e['n_lost_orth']:5d} said={e['n_said']:5d} ({e['said_share']:.2f}) | "
                  f"said in M1 {e['said_in_m1']:.2f}  M2 {e['said_in_m2']:.2f} | near hyp word {e['said_near']:.2f} | "
                  f"M1&near {e['said_in_m1_near']:.2f}  M2&near {e['said_in_m2_near']:.2f} | unheard in M2 {e['unheard_in_m2']}",
                  flush=True)
    (OUT / "ceiling.json").write_text(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
