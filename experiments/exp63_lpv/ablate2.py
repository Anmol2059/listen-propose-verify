"""exp63 reviewer pass: score the junk-memory and label-free causal controls traced by trace_mem2.py.

rand       a memory of rare OpenSubtitles words that never occur in the corpus, matched to the earlier-days memory in
           size and frequency: every accepted edit writes a word that was not said (an upper bound on what the verifier
           lets through from an irrelevant memory)
causalkey  the keyness list of earlier days, without the labelled terms of earlier days (label-free and causal)
Each variant uses the listener's calibrated (delta, cmin) of the full-memory arm (results/chosen_<L>.json, "mem");
nothing is re-tuned. "+ LLM" variants add the language model's proposals of the main trace with the memllm setting,
as ablate.py does for the realistic system. Units, losses and McNemar as in ablate.py.

    venv/bin/python experiments/exp63_lpv/ablate2.py
Writes results/ablate2_<ts>.json and .md.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analysis import AUDIT, C3, LS, lost  # noqa: E402
from decode import accept, apply  # noqa: E402
from evaluate import mcnemar  # noqa: E402
from lpv_core import corpus_dir, load_corpus, resume  # noqa: E402
from common import select_docs  # noqa: E402


def main() -> int:
    out = {"generated": datetime.now().isoformat(timespec="seconds"), "corpora": {}}
    md = ["# exp63 junk-memory and label-free causal controls (calibrated settings of the full memory)\n"]
    for c in C3:
        d = corpus_dir(c)
        sents, words, doc_of = load_corpus(c)
        keep = select_docs(sents, doc_of, "eval")
        au = pd.read_parquet(AUDIT / f"audit_{c}.parquet")
        out["corpora"][c] = {}
        for L in LS:
            f = d / f"lpv_m2trace_{L}.jsonl"
            if not f.exists():
                continue
            m2 = resume(f)
            mt = resume(d / f"lpv_mtrace_{L}.jsonl")
            lpv = resume(d / f"bias_lpv{L}_lpv.jsonl")
            keys = {k for k in m2 if doc_of.get(k[0]) in keep and k in lpv and k in mt}
            if len(keys) < 0.98 * sum(1 for k in lpv if doc_of.get(k[0]) in keep):
                print(c, L, "trace incomplete", len(keys), flush=True)
                continue
            df = au[au.term_domain.astype(bool).values & np.array([(s, n) in keys for s, n in zip(au.session, au.sent)])]
            ch = json.loads((HERE / f"results/chosen_{L}.json").read_text())["arms"]
            dlt, cm = ch["mem"]
            d2, c2 = ch["memllm"]
            tr = {}
            for g in sorted(d.glob(f"lpv_trace_{L}*.jsonl")):
                tr.update(resume(g))
            sys_, n_edit = {"plain": {k: lpv[k]["asr_none"] for k in keys}}, {}
            for v, src in (("causal", mt), ("rand", m2), ("causalkey", m2)):
                sys_[v], n_edit[v] = {}, 0
                for k in keys:
                    h, used = apply(src[k]["H"], src[k]["cands"], lambda x, v=v: accept(x, {v}, dlt, cm))
                    sys_[v][k] = h
                    n_edit[v] += len(used)
            for v, src in (("causal", mt), ("rand", m2), ("causalkey", m2)):
                name = v + "+llm"
                sys_[name], n_edit[name] = {}, 0
                for k in keys:
                    cands = [x for x in tr[k]["cands"] if set(x["src"]) & {"llm", "llmpair"}] + src[k]["cands"]
                    h, used = apply(src[k]["H"], cands, lambda x, v=v: accept(x, {v, "llm", "llmpair"}, d2, c2))
                    sys_[name][k] = h
                    n_edit[name] += sum(1 for x in used if v in x["src"])
            y = {n: lost(df, h).astype(int) for n, h in sys_.items()}
            a = y["plain"]
            g_c = a.mean() - y["causal"].mean()
            r = {"n_sent": len(keys), "n_units": int(len(df)), "systems": {}}
            for n, b in y.items():
                r["systems"][n] = {"loss": float(b.mean()), "delta": float(b.mean() - a.mean()),
                                   "harm": float(((a == 0) & (b == 1)).sum() / max(1, (a == 0).sum())),
                                   "rescue": float(((a == 1) & (b == 0)).sum() / max(1, (a == 1).sum())),
                                   "p": mcnemar(a, b) if n != "plain" else 1.0, "memory_edits": n_edit.get(n),
                                   "share_of_causal_gain": float((a.mean() - b.mean()) / g_c) if g_c > 0 else None}
            out["corpora"][c][L] = r
            md.append(f"\n## {c} / {L}  ({r['n_units']} units, {r['n_sent']} sentences)\n\n"
                      "| memory | loss | delta | harm | rescue | p | memory edits | share of earlier-days gain |\n"
                      "|---|---|---|---|---|---|---|---|")
            for n, s in r["systems"].items():
                sh = "" if s["share_of_causal_gain"] is None else f"{100 * s['share_of_causal_gain']:.0f}%"
                md.append(f"| {n} | {100*s['loss']:.1f} | {100*s['delta']:+.1f} | {100*s['harm']:.2f} | "
                          f"{100*s['rescue']:.1f} | {s['p']:.2g} | {s['memory_edits'] if s['memory_edits'] is not None else ''} | {sh} |")
            print("\n".join(md[-(len(r['systems']) + 3):]), flush=True)
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    (HERE / f"results/ablate2_{ts}.json").write_text(json.dumps(out, indent=1))
    (HERE / f"results/ablate2_{ts}.md").write_text("\n".join(md) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
