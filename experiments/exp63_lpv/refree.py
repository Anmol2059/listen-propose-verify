"""exp63 reviewer checks, scored: (1) a term memory built without any reference text, (2) spot-then-prompt.

(1) lpv_atrace_<L>.jsonl (trace_asrmem.py): memory = key words of earlier days' recognizer transcripts, either the
    listener's own (asrself) or Whisper large-v3's (asrlarge). Accepted with the listener's calibrated (delta, cmin)
    of the full-memory arm; "+ LLM" adds the LLM proposals of the main trace with the memllm setting. Nothing re-tuned.
(2) bias_spotprompt<L>_main.jsonl (spot_prompt.py): the spotted memory terms go into the Whisper prompt, no
    verification; full memory and earlier days only.
Paired against the listener's plain output on the same units (domain terms of the evaluation documents):
exact loss, delta, harm, McNemar p. LPV rows (full memory + LLM; earlier days + LLM) on the same units for reference.

    venv/bin/python experiments/exp63_lpv/refree.py
Writes results/refree_<ts>.json and .md, and <corpus dir>/bias_lpv<L>_refree.jsonl.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analysis import AUDIT, C3, LS, lost  # noqa: E402
from decode import accept, apply  # noqa: E402
from evaluate import mcnemar  # noqa: E402
from lpv_core import corpus_dir, load_corpus, resume, write_jsonl  # noqa: E402
from common import select_docs  # noqa: E402
import pandas as pd  # noqa: E402

LLM = {"llm", "llmpair"}


def main() -> int:
    out = {"generated": datetime.now().isoformat(timespec="seconds"), "corpora": {}}
    md = ["# exp63 reference-free memory and spot-then-prompt\n"]
    for c in C3:
        d = corpus_dir(c)
        sents, words, doc_of = load_corpus(c)
        keep = select_docs(sents, doc_of, "eval")
        au = pd.read_parquet(AUDIT / f"audit_{c}.parquet")
        out["corpora"][c] = {}
        for L in LS:
            fa, fs = d / f"lpv_atrace_{L}.jsonl", d / f"bias_spotprompt{L}_main.jsonl"
            if not fa.exists() and not fs.exists():
                continue
            lpv = resume(d / f"bias_lpv{L}_lpv.jsonl")
            real = resume(d / f"bias_lpv{L}_real.jsonl")
            at = resume(fa) if fa.exists() else {}
            sp = resume(fs) if fs.exists() else {}
            keys = {k for k in lpv if doc_of.get(k[0]) in keep and k in real}
            if at:
                keys &= set(at)
            if sp:
                keys &= set(sp)
            if not keys:
                continue
            ch = json.loads((HERE / f"results/chosen_{L}.json").read_text())["arms"]
            dm, cm = ch["mem"]
            d2, c2 = ch["memllm"]
            sys_ = {"plain": {k: lpv[k]["asr_none"] for k in keys},
                    "LPV full memory + LLM": {k: lpv[k]["asr_memllm"] for k in keys},
                    "LPV earlier days + LLM": {k: real[k]["asr_causalllm"] for k in keys}}
            rows = {k: {"session": k[0], "sent": k[1], "doc": doc_of.get(k[0]), "asr_none": lpv[k]["asr_none"]}
                    for k in sorted(keys)}
            if at:
                tr = {}
                for g in sorted(d.glob(f"lpv_trace_{L}*.jsonl")):
                    tr.update(resume(g))
                for v in ("asrself", "asrlarge"):
                    sys_[v] = {k: apply(at[k]["H"], at[k]["cands"], lambda x, v=v: accept(x, {v}, dm, cm))[0]
                               for k in keys}
                    sys_[v + "llm"] = {}
                    for k in keys:
                        cands = [x for x in tr[k]["cands"] if set(x["src"]) & LLM] + at[k]["cands"]
                        sys_[v + "llm"][k] = apply(at[k]["H"], cands, lambda x, v=v: accept(x, {v} | LLM, d2, c2))[0]
            if sp:
                sys_["spotprompt full memory"] = {k: sp[k]["asr_full"] for k in keys}
                sys_["spotprompt earlier days"] = {k: sp[k]["asr_causal"] for k in keys}
            col = {"asrself": "asrself", "asrselfllm": "asrselfllm", "asrlarge": "asrlarge",
                   "asrlargellm": "asrlargellm", "spotprompt full memory": "spotfull",
                   "spotprompt earlier days": "spotcausal"}
            for n, cn in col.items():
                if n in sys_:
                    for k in keys:
                        rows[k][f"asr_{cn}"] = sys_[n][k]
            write_jsonl(d / f"bias_lpv{L}_refree.jsonl", list(rows.values()))
            df = au[au.term_domain.astype(bool).values & np.array([(s, n) in keys for s, n in
                                                                   zip(au.session, au.sent)])]
            y = {n: lost(df, h).astype(int) for n, h in sys_.items()}
            a = y["plain"]
            r = {"n_sent": len(keys), "n_units": int(len(df)), "systems": {}}
            for n, b in y.items():
                r["systems"][n] = {"loss": float(b.mean()), "delta": float(b.mean() - a.mean()),
                                   "harm": float(((a == 0) & (b == 1)).sum() / max(1, (a == 0).sum())),
                                   "p": mcnemar(a, b) if n != "plain" else 1.0}
            out["corpora"][c][L] = r
            md.append(f"\n## {c} / {L}  ({r['n_units']} units, {r['n_sent']} sentences)\n\n"
                      "| system | loss | delta | harm | p |\n|---|---|---|---|---|")
            for n, s in r["systems"].items():
                md.append(f"| {n} | {100*s['loss']:.1f} | {100*s['delta']:+.1f} | {100*s['harm']:.2f} | {s['p']:.2g} |")
        print("done", c, flush=True)
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    (HERE / f"results/refree_{ts}.json").write_text(json.dumps(out, indent=1))
    (HERE / f"results/refree_{ts}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
