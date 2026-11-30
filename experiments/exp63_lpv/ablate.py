"""exp63 memory ablations: score the restricted memories traced by trace_mem.py against the full memory.

Each variant uses the listener's calibrated (delta, cmin) of the full-memory arm (results/chosen_<L>.json, "mem");
nothing is re-tuned. Units: domain terms of the evaluation documents whose sentences are in the ablation trace
(all of them once trace_mem.py has finished). Paired against the listener's plain output: exact loss, delta, harm,
McNemar p, and the share of the full-memory gain each variant keeps.

    venv/bin/python experiments/exp63_lpv/ablate.py
Writes results/ablate_<ts>.json and .md.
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

VARS = {"key": "keyness only (no labels)", "causal": "causal (earlier days only)", "spk": "same speaker, other days",
        "causalllm": "causal + LLM (realistic full system)"}


def main() -> int:
    out = {"generated": datetime.now().isoformat(timespec="seconds"), "corpora": {}}
    md = ["# exp63 memory ablations (mem arm, calibrated setting of the full memory)\n"]
    for c in C3:
        d = corpus_dir(c)
        sents, words, doc_of = load_corpus(c)
        keep = select_docs(sents, doc_of, "eval")
        au = pd.read_parquet(AUDIT / f"audit_{c}.parquet")
        out["corpora"][c] = {}
        for L in LS:
            f = d / f"lpv_mtrace_{L}.jsonl"
            if not f.exists():
                continue
            mt = resume(f)
            lpv = resume(d / f"bias_lpv{L}_lpv.jsonl")
            keys = {k for k in mt if doc_of.get(k[0]) in keep and k in lpv}
            df = au[au.term_domain.astype(bool).values & np.array([(s, n) in keys for s, n in
                                                                   zip(au.session, au.sent)])]
            dlt, cm = json.loads((HERE / f"results/chosen_{L}.json").read_text())["arms"]["mem"]
            sys_ = {"plain": {k: lpv[k]["asr_none"] for k in keys}, "full memory": {k: lpv[k]["asr_mem"] for k in keys}}
            for v in ("key", "causal", "spk"):
                sys_[v] = {k: apply(mt[k]["H"], mt[k]["cands"], lambda x, v=v: accept(x, {v}, dlt, cm))[0]
                           for k in keys}
            # realistic system: causal memory + the LLM's proposals (from the main trace), memllm setting
            tr = {}
            for g in sorted(d.glob(f"lpv_trace_{L}*.jsonl")):
                tr.update(resume(g))
            d2, c2 = json.loads((HERE / f"results/chosen_{L}.json").read_text())["arms"]["memllm"]
            sys_["causalllm"] = {}
            for k in keys:
                cands = [x for x in tr[k]["cands"] if set(x["src"]) & {"llm", "llmpair"}] + mt[k]["cands"]
                sys_["causalllm"][k] = apply(mt[k]["H"], cands,
                                             lambda x: accept(x, {"causal", "llm", "llmpair"}, d2, c2))[0]
            sys_["full memory + LLM"] = {k: lpv[k]["asr_memllm"] for k in keys}
            rows = [{"session": k[0], "sent": k[1], "doc": doc_of.get(k[0]),
                     **{f"asr_{n}": sys_[src][k] for n, src in (("none", "plain"), ("causalllm", "causalllm"),
                                                                ("causal", "causal"), ("key", "key"), ("spk", "spk"))}}
                    for k in sorted(keys)]
            write_jsonl(d / f"bias_lpv{L}_real.jsonl", rows)
            y = {n: lost(df, h).astype(int) for n, h in sys_.items()}
            a = y["plain"]
            g_full = a.mean() - y["full memory"].mean()
            r = {"n_sent": len(keys), "n_units": int(len(df)), "of_sentences": len(lpv), "systems": {}}
            for n, b in y.items():
                r["systems"][n] = {"loss": float(b.mean()), "delta": float(b.mean() - a.mean()),
                                   "harm": float(((a == 0) & (b == 1)).sum() / max(1, (a == 0).sum())),
                                   "p": mcnemar(a, b) if n != "plain" else 1.0,
                                   "share_of_full_gain": float((a.mean() - b.mean()) / g_full) if g_full > 0 else None}
            out["corpora"][c][L] = r
            md.append(f"\n## {c} / {L}  ({r['n_units']} units, {r['n_sent']} of {r['of_sentences']} sentences)\n\n"
                      "| memory | loss | delta | harm | p | share of full gain |\n|---|---|---|---|---|---|")
            for n, s in r["systems"].items():
                sh = "" if s["share_of_full_gain"] is None else f"{100 * s['share_of_full_gain']:.0f}%"
                md.append(f"| {VARS.get(n, n)} | {100*s['loss']:.1f} | {100*s['delta']:+.1f} | {100*s['harm']:.2f} | "
                          f"{s['p']:.2g} | {sh} |")
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    (HERE / f"results/ablate_{ts}.json").write_text(json.dumps(out, indent=1))
    (HERE / f"results/ablate_{ts}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
