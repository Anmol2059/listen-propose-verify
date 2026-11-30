"""exp63 reviewer checks on the main result (no new GPU runs; everything from the stored traces and outputs).

A  speaker-cluster bootstrap (B=2000) of the change in exact loss, LPV memory+LLM and the realistic system
   (earlier days + LLM) against plain, per corpus and listener; two-sided bootstrap p; Holm over the 27 cells of
   each system. Also Holm over every speaker-group gap test of the latest analysis_*.json (part C).
B  calibration: (i) one global setting (delta 0, c_min -3) for every listener instead of the calibrated ones;
   (ii) EPIC evaluation restricted to speakers who give no calibration speech.
C  LLM direct substitutions (no spotting score, so no floor): share of accepted edits, and the system without them.
D  rescue by term length (characters) among the units the listener lost.
E  sensitivity of the fixed constants: K = 4 instead of 8/10 candidates per source; spotting prefilter -8 instead
   of -12 (only stricter values can be replayed from the traces).

    venv/bin/python experiments/exp63_lpv/robust.py
Writes results/robust_<ts>.json and .md.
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
from analysis import C3, LS, holm, lost, units  # noqa: E402
from decode import ARMS, accept, apply  # noqa: E402
from lpv_core import corpus_dir, load_corpus, resume  # noqa: E402
from common import select_docs  # noqa: E402

RNG = np.random.default_rng(7)
B = 2000
SRC = ARMS["memllm"]


def boot(spk, y0, y1):
    us = np.unique(spk)
    idx = [np.where(spk == u)[0] for u in us]
    d = y1.mean() - y0.mean()
    bs = np.empty(B)
    for b in range(B):
        ix = np.concatenate([idx[i] for i in RNG.integers(0, len(us), len(us))])
        bs[b] = y1[ix].mean() - y0[ix].mean()
    p = float(min(1.0, 2 * min((bs >= 0).mean(), (bs <= 0).mean())))
    return {"delta": float(d), "ci": np.percentile(bs, [2.5, 97.5]).tolist(), "p": max(p, 1.0 / B)}


def traces(c, L):
    tr = {}
    for g in sorted(corpus_dir(c).glob(f"lpv_trace_{L}*.jsonl")):
        tr.update(resume(g))
    return tr


def restrict(cands, K=None, pre=None):
    """keep the K best-spotted candidates per source and/or drop spotted ones below the prefilter"""
    out = [x for x in cands if x["cost"] is None or pre is None or x["cost"] >= pre]
    if K is None:
        return out
    keep = set()
    for s in ("mem", "llm"):
        sp = sorted([x for x in out if s in x["src"] and x["cost"] is not None], key=lambda x: -x["cost"])
        keep |= {id(x) for x in sp[:K]}
    return [x for x in out if x["cost"] is None or id(x) in keep or not set(x["src"]) & {"mem", "llm"}]


def harm(y0, y1):
    return float(((y0 == 0) & (y1 == 1)).sum() / max(1, (y0 == 0).sum()))


def main() -> int:
    out = {"A": {}, "A_holm": {}, "gaps_holm": {}, "B": {}, "C": {}, "D": {}, "E": {}}
    md = ["# exp63 robustness checks\n"]
    pa = {"memllm": {}, "real": {}}
    for c in C3:
        df, words, keys = units(c)
        d = corpus_dir(c)
        spk = df.speaker_id.astype(str).values
        sents, _, doc_of = load_corpus(c)
        cal_spk = set()
        if c == "epic":
            cal = select_docs(sents, doc_of, "cal")
            cal_spk = {s.get("speaker_id") for s in sents if doc_of.get(s["session"]) in cal}
            eval_spk = set(df.speaker_id)
            out["B"]["epic_speakers"] = {"eval": len(eval_spk), "cal": len(cal_spk),
                                         "shared": len(eval_spk & cal_spk)}
        for L in LS:
            r = resume(d / f"bias_lpv{L}_lpv.jsonl")
            rr = resume(d / f"bias_lpv{L}_real.jsonl")
            if not r or not set(keys) <= set(r):
                continue
            y0 = lost(df, {k: r[k]["asr_none"] for k in keys})
            y1 = lost(df, {k: r[k]["asr_memllm"] for k in keys})
            out["A"].setdefault(c, {})[L] = {"memllm": boot(spk, y0, y1)}
            pa["memllm"][f"{c}|{L}"] = out["A"][c][L]["memllm"]["p"]
            if rr and set(keys) <= set(rr):
                y2 = lost(df, {k: rr[k]["asr_causalllm"] for k in keys})
                out["A"][c][L]["real"] = boot(spk, y0, y2)
                pa["real"][f"{c}|{L}"] = out["A"][c][L]["real"]["p"]
            tr = traces(c, L)
            if not set(keys) <= set(tr):
                continue
            dl, cm = json.loads((HERE / f"results/chosen_{L}.json").read_text())["arms"]["memllm"]

            def dec(fn=lambda x: True, cands=lambda k: tr[k]["cands"], dd=dl, cc=cm):
                return {k: apply(tr[k]["H"], [x for x in cands(k) if fn(x)],
                                 lambda x: accept(x, SRC, dd, cc))[0] for k in keys}
            base_h = dec()
            yb = lost(df, base_h)
            res = {"calibrated": {"loss": float(yb.mean()), "harm": harm(y0, yb)}}
            # B (i) global setting
            yg = lost(df, dec(dd=0, cc=-3))
            res["global_0_-3"] = {"loss": float(yg.mean()), "harm": harm(y0, yg)}
            # B (ii) EPIC speakers without a calibration speech
            if c == "epic":
                m = ~df.speaker_id.isin(cal_spk).values
                res["epic_unseen_speakers"] = {"n_units": int(m.sum()), "plain": float(y0[m].mean()),
                                               "lpv": float(yb[m].mean()), "harm": harm(y0[m], yb[m])}
            out["B"].setdefault(c, {})[L] = res
            # C direct substitutions
            n_acc = n_sub = 0
            for k in keys:
                _, used = apply(tr[k]["H"], tr[k]["cands"], lambda x: accept(x, SRC, dl, cm))
                n_acc += len(used)
                n_sub += sum(1 for x in used if x["cost"] is None)
            yns = lost(df, dec(fn=lambda x: x["cost"] is not None))
            out["C"].setdefault(c, {})[L] = {"accepted": n_acc, "direct_sub": n_sub,
                                             "share": n_sub / max(1, n_acc),
                                             "without": {"loss": float(yns.mean()), "harm": harm(y0, yns)},
                                             "with": res["calibrated"]}
            # D rescue by term length
            m = y0 == 1
            ln = df.token.str.len().values
            bins = {"<=6": ln <= 6, "7-9": (ln >= 7) & (ln <= 9), ">=10": ln >= 10}
            out["D"].setdefault(c, {})[L] = {b: {"n": int((m & v).sum()),
                                                 "rescue": float((yb[m & v] == 0).mean()) if (m & v).any() else None}
                                             for b, v in bins.items()}
            # E sensitivity
            e = {}
            for name, kw in (("K4", {"K": 4}), ("pre-8", {"pre": -8.0})):
                ye = lost(df, dec(cands=lambda k, kw=kw: restrict(tr[k]["cands"], **kw)))
                e[name] = {"loss": float(ye.mean()), "harm": harm(y0, ye)}
            out["E"].setdefault(c, {})[L] = e
            print(c, L, flush=True)
    for arm, p in pa.items():
        out["A_holm"][arm] = holm(p)
    an = json.loads(sorted((HERE / "results").glob("analysis_*.json"))[-1].read_text())
    pg = {f"{c}|{L}|{g}": v["p_change"] for c, x in an["C"].items() for L, y in x.items() for g, v in y.items()}
    out["gaps_holm"] = {"n_tests": len(pg), "holm": holm(pg), "raw": pg}
    # markdown
    md.append("## A. Speaker-cluster bootstrap, change in exact loss (pp) [95% CI], p, p_Holm (27 cells)\n")
    md.append("| corpus | listener | LPV mem+LLM | p | p_Holm | earlier days + LLM | p | p_Holm |\n|---|---|---|---|---|---|---|---|")
    for c, x in out["A"].items():
        for L, y in x.items():
            row = f"| {c} | {L} |"
            for arm in ("memllm", "real"):
                if arm in y:
                    v = y[arm]
                    row += (f" {100*v['delta']:+.1f} [{100*v['ci'][0]:+.1f}, {100*v['ci'][1]:+.1f}] | {v['p']:.3g} |"
                            f" {out['A_holm'][arm][f'{c}|{L}']:.3g} |")
                else:
                    row += " | | |"
            md.append(row)
    sig = {k: v for k, v in out["gaps_holm"]["holm"].items() if v < 0.05}
    md.append(f"\n## Group gaps: {len(pg)} tests; Holm-significant: {sig or 'none'}")
    md.append("raw p < 0.05: " + ", ".join(f"{k} {v:.3g} (Holm {out['gaps_holm']['holm'][k]:.2g})"
                                          for k, v in pg.items() if v < 0.05))
    md.append(f"\n## B. Calibration. EPIC speakers: {out['B'].get('epic_speakers')}\n")
    md.append("| corpus | listener | calibrated loss (harm) | global (0,-3) loss (harm) | EPIC unseen speakers: n, plain -> LPV |\n|---|---|---|---|---|")
    for c in C3:
        for L, v in out["B"].get(c, {}).items():
            u = v.get("epic_unseen_speakers")
            us = f"{u['n_units']}, {100*u['plain']:.1f} -> {100*u['lpv']:.1f}" if u else ""
            md.append(f"| {c} | {L} | {100*v['calibrated']['loss']:.1f} ({100*v['calibrated']['harm']:.2f}) | "
                      f"{100*v['global_0_-3']['loss']:.1f} ({100*v['global_0_-3']['harm']:.2f}) | {us} |")
    md.append("\n## C. LLM direct substitutions\n\n| corpus | listener | accepted | direct | share | loss (harm) with | without |\n|---|---|---|---|---|---|---|")
    for c in C3:
        for L, v in out["C"].get(c, {}).items():
            md.append(f"| {c} | {L} | {v['accepted']} | {v['direct_sub']} | {100*v['share']:.0f}% | "
                      f"{100*v['with']['loss']:.1f} ({100*v['with']['harm']:.2f}) | "
                      f"{100*v['without']['loss']:.1f} ({100*v['without']['harm']:.2f}) |")
    md.append("\n## D. Rescue rate by term length (lost units)\n\n| corpus | listener | <=6 | 7-9 | >=10 |\n|---|---|---|---|---|")
    for c in C3:
        for L, v in out["D"].get(c, {}).items():
            md.append(f"| {c} | {L} | " + " | ".join(
                f"{100*v[b]['rescue']:.0f}% (n={v[b]['n']})" if v[b]["rescue"] is not None else "--"
                for b in ("<=6", "7-9", ">=10")) + " |")
    md.append("\n## E. Sensitivity (loss, harm)\n\n| corpus | listener | calibrated | K=4 | prefilter -8 |\n|---|---|---|---|---|")
    for c in C3:
        for L, v in out["E"].get(c, {}).items():
            b = out["B"][c][L]["calibrated"]
            md.append(f"| {c} | {L} | {100*b['loss']:.1f} ({100*b['harm']:.2f}) | {100*v['K4']['loss']:.1f} "
                      f"({100*v['K4']['harm']:.2f}) | {100*v['pre-8']['loss']:.1f} ({100*v['pre-8']['harm']:.2f}) |")
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    (HERE / f"results/robust_{ts}.json").write_text(json.dumps(out, indent=1, default=float))
    (HERE / f"results/robust_{ts}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
