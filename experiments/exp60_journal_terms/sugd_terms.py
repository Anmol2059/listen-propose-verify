"""exp60 -- SUGD term lists per document, from the cascade's own decoding signals.

SUGD (methods/discovery/sugd/sugd.py) scores every greedy hypothesis word by
0.5 * minmax(token entropy) + 0.5 * minmax(disagreement over 5 samples at T=0.7),
normalised over the whole document, drops stopwords and words < 3 chars, and
keeps the top_n=20 occurrences. exp51's cascade already stores exactly these
two signals per hypothesis word (asr_words[].H, .D; 5 samples, T=0.7, Whisper
large-v3), so we apply the SUGD scoring to them instead of decoding again.
Only the chunking differs (exp51 decodes sentence chunks <= 28 s instead of
fixed 30 s windows).

Document = speech (EPIC, Europarl-ST) or a block of 16 consecutive utterances
(CoVoST 2), the same documents as the oracle glossary in seamless_bias.py.

Writes data/journal/<corpus>/glossary_sugd.json  {doc: [term, ...]}  and adds
term_sugd to terms.parquet (unit's form is in its document's SUGD list).
NOTE: SUGD selects words the recognizer is unsure of, so term_sugd is selected
on the UNC features -- use it for delivery effects (E1), not for UNC-based AUC.

    venv/bin/python experiments/exp60_journal_terms/sugd_terms.py epic europarlst_full covost2_all
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from methods.discovery.sugd.sugd import _STOPWORDS, _min_max_normalize  # noqa: E402

sys.path.insert(0, str(REPO / "experiments/exp60_journal_terms"))
from terms import doc_map, norm  # noqa: E402

J = REPO / "data/journal"
# ASR=base (env): discovery on Whisper base's own first pass -> glossary_<m>_base.json; terms.parquet untouched
import os  # noqa: E402
ASR = os.environ.get("ASR", "large-v3")
GSFX = "" if ASR == "large-v3" else f"_{ASR}"
BLOCK, TOP_N = 16, 20


def main() -> int:
    for corpus in sys.argv[1:] or ["epic", "europarlst_full", "covost2_all"]:
        d = J if corpus == "epic" else J / corpus
        doc_of = doc_map(d, corpus)
        words = defaultdict(list)  # doc -> [(word, H, D)] in order
        for c in sorted(map(json.loads, (d / f"cascade_{ASR}.jsonl").open()),
                        key=lambda c: (c["session"], c["sent"])):
            for w in c.get("asr_words") or []:
                words[doc_of[c["session"]]].append((w["w"], w["H"], w["D"]))
        gl = {}
        for doc, ws in words.items():
            ne = _min_max_normalize([h for _, h, _ in ws])
            nd = _min_max_normalize([x for _, _, x in ws])
            cand = []
            for (w, _, _), a, b in zip(ws, ne, nd):
                clean = re.sub(r"[^\wáéíóúñÁÉÍÓÚÑüÜ]", "", w).lower()
                if len(clean) < 3 or clean in _STOPWORDS:
                    continue
                cand.append((0.5 * a + 0.5 * b, clean))
            cand.sort(key=lambda x: -x[0])
            gl[doc] = list(dict.fromkeys(c for _, c in cand[:TOP_N]))
        (d / f"glossary_sugd{GSFX}.json").write_text(json.dumps(gl, ensure_ascii=False))
        if GSFX:
            print(f"{corpus} [{ASR}]: {len(gl)} documents, {sum(map(len, gl.values())) / max(1, len(gl)):.1f} SUGD terms/doc", flush=True)
            continue
        t = pd.read_parquet(d / "terms.parquet")
        u = pd.read_parquet(d / "units.parquet")[["session", "idx"]]
        gset = {doc: {norm(x) for x in v} for doc, v in gl.items()}
        t["term_sugd"] = [norm(tok) in gset.get(doc_of.get(s), set()) and not f
                          for s, tok, f in zip(t.session, t.token, t.foreign)]
        assert len(t) == len(u)
        t.to_parquet(d / "terms.parquet")
        n = sum(map(len, gl.values()))
        print(f"{corpus}: {len(gl)} documents, {n / max(1, len(gl)):.1f} SUGD terms/doc, "
              f"units matched {int(t.term_sugd.sum())} ({t.term_sugd.mean():.3f}); "
              f"overlap with rare_main {int((t.term_sugd & t.rare_main).sum())}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
