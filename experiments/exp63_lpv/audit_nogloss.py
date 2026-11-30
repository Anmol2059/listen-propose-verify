"""exp63 reviewer check: the said/unheard audit with unprompted witnesses only.

Five of the seven witnesses of exp62 are not glossary-free (four were handed the term). Here a unit counts as
unheard when every witness WITHOUT the glossary (Whisper large-v3, Whisper base, SeamlessM4T v2, all plain) misses
it (exp62 column cons_nogloss). Reports how many units move from recoverable to unheard, and the said loss of the
plain listener and of LPV under both definitions. Also: CoVoST 2 sentence texts read in more than one block.

    venv/bin/python experiments/exp63_lpv/audit_nogloss.py
Writes results/audit_nogloss_<ts>.json and .md.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analysis import C3, LS, lost, units  # noqa: E402
from common import CAS, LAB, corpus_dir, load_corpus, resume  # noqa: E402


def main() -> int:
    out, md = {}, ["| corpus | listener | system | said loss (7 witnesses) | said loss (unprompted witnesses) |",
                   "|---|---|---|---|---|"]
    for c in C3:
        df, words, keys = units(c)
        d = corpus_dir(c)
        unheard7 = df.category.isin(["unheard_local", "unheard_seg"]).values
        unheard_ng = ((df.lost_orth == 1) & (df.cons_nogloss == 1)).values
        said7, said_ng = ~unheard7, ~unheard_ng
        o = {"n": int(len(df)), "unheard_7": int(unheard7.sum()), "unheard_nogloss": int(unheard_ng.sum()),
             "moved_to_unheard": int((said7 & unheard_ng).sum()), "systems": {}}
        for L in LS:
            r = resume(d / f"bias_lpv{L}_lpv.jsonl")
            if not r or not set(keys) <= set(r):
                continue
            for arm in ("none", "memllm"):
                y = lost(df, {k: r[k][f"asr_{arm}"] for k in keys})
                o["systems"][f"{L}|{arm}"] = {"said7": float(y[said7].mean()), "said_ng": float(y[said_ng].mean())}
                md.append(f"| {c} | {L} | {arm} | {100*y[said7].mean():.1f} | {100*y[said_ng].mean():.1f} |")
        out[c] = o
        print(c, {k: v for k, v in o.items() if k != "systems"}, flush=True)
    # CoVoST 2: the same sentence text read in several blocks (memory leakage through repeated prompts)
    sents, words, doc_of = load_corpus("covost2_all")
    blocks = defaultdict(set)
    for s in sents:
        t = " ".join(LAB.toks(CAS.gold_text(words[(s["session"], s["sent"])])))
        blocks[t].add(doc_of.get(s["session"]))
    multi = {t for t, b in blocks.items() if len(b) > 1}
    n_sent_multi = sum(1 for s in sents if " ".join(LAB.toks(CAS.gold_text(words[(s["session"], s["sent"])]))) in multi)
    out["covost_repeats"] = {"texts": len(blocks), "texts_in_several_blocks": len(multi), "sentences_affected": n_sent_multi,
                             "sentences": len(sents)}
    print(out["covost_repeats"], flush=True)
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    (HERE / f"results/audit_nogloss_{ts}.json").write_text(json.dumps(out, indent=1))
    hdr = [f"- {c}: units {o['n']}, unheard (7 witnesses) {o['unheard_7']}, unheard (unprompted) {o['unheard_nogloss']}, "
           f"moved {o['moved_to_unheard']}" for c, o in out.items() if c in C3]
    (HERE / f"results/audit_nogloss_{ts}.md").write_text("\n".join(hdr + [f"- CoVoST repeats: {out['covost_repeats']}", ""] + md) + "\n")
    print("\n".join(hdr))
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
