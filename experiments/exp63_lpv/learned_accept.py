"""exp63: a learned, speaker-aware acceptance rule for LPV edits (replaces the two calibrated thresholds).

Every candidate edit of the memory + LLM arm becomes one example. Label: the edit adds the term and the term is in
the reference sentence while the listener's transcript lacked it (a true repair). Features, all available at run
time without any reference:
  ACOUSTIC  verifier scores: Delta, Delta_del, spotting score (0 + flag for LLM substitutions), words replaced,
            insertion flag, proposal source (memory / LLM / LLM substitution), term length
  DELIVERY  how the candidate was spoken, normalised by the speaker: articulation rate of the spotted span
            (characters per second), relative to the speaker's mean speaking rate in the transcripts; the
            sentence's speaking rate relative to the speaker's; position of the term in the sentence
Logistic regression, trained on the 20 EPIC calibration speeches of all listeners together (listener one-hot);
the acceptance threshold is chosen there by the same rule as the calibrated thresholds (largest reduction of
exact loss, ties to the stricter threshold). Applied unchanged to the evaluation speeches and the other corpora.
Arms: rule (calibrated thresholds, Table main), learned ACOUSTIC, learned ACOUSTIC + DELIVERY.

    venv/bin/python experiments/exp63_lpv/learned_accept.py
Writes results/learned_<ts>.json and .md.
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
from lpv_core import LAB, corpus_dir, load_corpus, resume  # noqa: E402
from common import CAS, select_docs  # noqa: E402
from decode import ARMS, accept, apply  # noqa: E402
from evaluate import mcnemar  # noqa: E402
from analysis import AUDIT, C3, lost  # noqa: E402
import pandas as pd  # noqa: E402

LS = ["base", "small", "ctc300", "granite", "medium", "mms", "tiny", "large", "seamless"]
FR = 0.02  # verifier frame shift (s)
SRCS = ARMS["memllm"]


def traces(c, L):
    d = corpus_dir(c)
    tr = {}
    for g in sorted(d.glob(f"lpv_trace_{L}*.jsonl")):
        tr.update(resume(g))
    return tr


def speaker_rate(tr, spk_of):
    """speaker mean speaking rate (characters of the transcript per second), from the listener's own transcripts"""
    acc = defaultdict(list)
    for k, r in tr.items():
        if r.get("T"):
            acc[spk_of.get(k[0])].append(len(r["H"].replace(" ", "")) / (r["T"] * FR))
    return {s: float(np.mean(v)) for s, v in acc.items() if v}


def feats(c_, r, L, srate):
    T = max(1, r.get("T") or 1)
    spot = c_["cost"] is not None
    n_rep = c_["j2"] - c_["j1"]
    art = len(c_["t"]) / (max(1, (c_["b"] - c_["a"] + 1)) * FR) if spot else np.nan
    srate_s = len(r["H"].replace(" ", "")) / (T * FR)
    acoustic = [c_["delta"], c_["ddel"], c_["cost"] if spot else 0.0, float(not spot), float(n_rep), float(n_rep == 0),
                float("mem" in c_["src"]), float("llm" in c_["src"]), float("llmpair" in c_["src"]), float(len(c_["t"])),
                *[float(L == x) for x in LS]]
    lg = lambda x: float(np.log(min(max(x, 1e-2), 1e2)))  # noqa: E731
    delivery = [lg(art / srate) if spot and srate else 0.0, lg(srate_s / srate) if srate else 0.0,
                (c_["a"] / T) if spot else 0.5, float(spot)]
    return acoustic, delivery


def build(c, L, keys, words, spk_of):
    tr = traces(c, L)
    if not tr:
        return None
    srate = speaker_rate(tr, spk_of)
    rows = []
    for k in keys:
        r = tr.get(k)
        if not r:
            continue
        gold = set(LAB.toks(CAS.gold_text(words[k])))
        hn = set(LAB.toks(r["H"]))
        for c_ in r["cands"]:
            if not set(c_["src"]) & SRCS:
                continue
            a_, d_ = feats(c_, r, L, srate.get(spk_of.get(k[0])))
            y = float(LAB.norm(c_["t"]) in gold and LAB.norm(c_["t"]) not in hn)
            rows.append((k, c_, a_, d_, y))
    return tr, rows


def decode_with(tr, keys, prob, thr):
    return {k: apply(tr[k]["H"], tr[k]["cands"], lambda c_: prob.get(id(c_), 0) > thr)[0] for k in keys if k in tr}


def main() -> int:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    data = {}
    for c in C3:
        sents, words, doc_of = load_corpus(c)
        spk_of = {s["session"]: s.get("speaker_id") for s in sents}
        au = pd.read_parquet(AUDIT / f"audit_{c}.parquet")
        for part in (["cal", "eval"] if c == "epic" else ["eval"]):
            keep = select_docs(sents, doc_of, part)
            ks = [(s["session"], s["sent"]) for s in sents if doc_of.get(s["session"]) in keep]
            for L in LS:
                b = build(c, L, ks, words, spk_of)
                if b:
                    data[(c, part, L)] = (b, ks)
        print("features", c, flush=True)
    # training set: EPIC calibration speeches, all listeners
    tr_rows = [x for (c, p, L), ((tr, rows), ks) in data.items() if p == "cal" for x in rows]
    Ya = np.array([x[4] for x in tr_rows])
    out, md = {}, []
    models = {}
    for name, use_d in (("learned_acoustic", False), ("learned_delivery", True)):
        X = np.array([x[2] + (x[3] if use_d else []) for x in tr_rows], float)
        sc = StandardScaler().fit(X)
        m = LogisticRegression(C=1.0, max_iter=2000, class_weight=None).fit(sc.transform(X), Ya)
        models[name] = (sc, m, use_d)
        print(name, "train n", len(Ya), "pos", int(Ya.sum()), flush=True)
    # choose each model's threshold on the calibration speeches (EPIC cal units, all listeners pooled)
    sents, words, doc_of = load_corpus("epic")
    au_e = pd.read_parquet(AUDIT / "audit_epic.parquet")
    cal_docs = select_docs(sents, doc_of, "cal")

    def probs(rows, name):
        sc, m, use_d = models[name]
        X = np.array([x[2] + (x[3] if use_d else []) for x in rows], float)
        p = m.predict_proba(sc.transform(X))[:, 1] if len(rows) else []
        return {id(x[1]): float(v) for x, v in zip(rows, p)}

    from replicate import load as load_units
    cal_units = load_units("epic", "large-v3", "term_domain")
    cal_units = cal_units[cal_units.session.map(doc_of).isin(cal_docs)]
    thr = {}
    for name in models:
        best = None
        for t in np.arange(0.05, 0.96, 0.05):
            tot0 = tot1 = 0
            for L in LS:
                key = ("epic", "cal", L)
                if key not in data:
                    continue
                (tr, rows), ks = data[key]
                ks_ = [k for k in ks if k in tr]
                df = cal_units[[(s, n) in set(ks_) for s, n in zip(cal_units.session, cal_units.sent)]]
                h0 = {k: tr[k]["H"] for k in ks_}
                h1 = decode_with(tr, ks_, probs(rows, name), t)
                tot0 += lost(df, h0).sum()
                tot1 += lost(df, h1).sum()
            score = (tot1 - tot0, -t)
            if best is None or score < best[0]:
                best = (score, t)
        thr[name] = float(best[1])
        print(name, "threshold", thr[name], flush=True)
    # evaluate
    for c in C3:
        sents, words, doc_of = load_corpus(c)
        au = pd.read_parquet(AUDIT / f"audit_{c}.parquet")
        out[c] = {}
        for L in LS:
            key = (c, "eval", L)
            if key not in data:
                continue
            (tr, rows), ks = data[key]
            lpvf = resume(corpus_dir(c) / f"bias_lpv{L}_lpv.jsonl")
            ks_ = [k for k in ks if k in tr and k in lpvf]
            df = au[au.term_domain.astype(bool).values & np.array([(s, n) in set(ks_) for s, n in zip(au.session, au.sent)])]
            y0 = lost(df, {k: lpvf[k]["asr_none"] for k in ks_}).astype(int)
            sys_ = {"rule": {k: lpvf[k]["asr_memllm"] for k in ks_}}
            for name in models:
                sys_[name] = decode_with(tr, ks_, probs(rows, name), thr[name])
            out[c][L] = {}
            line = f"| {c} | {L} | {100 * y0.mean():.1f} |"
            for name, h in sys_.items():
                y = lost(df, h).astype(int)
                r = {"loss": float(y.mean()), "harm": float(((y0 == 0) & (y == 1)).sum() / max(1, (y0 == 0).sum())),
                     "p": mcnemar(y0, y)}
                out[c][L][name] = r
                line += f" {100 * r['loss']:.1f} ({100 * r['harm']:.2f}) |"
            md.append(line)
        print("eval", c, flush=True)
    # odds ratios of the delivery features (standardised)
    sc, m, _ = models["learned_delivery"]
    names = ["Delta", "Delta_del", "spot score", "LLM substitution", "words replaced", "insertion", "src memory",
             "src LLM", "src LLM pair", "term length"] + [f"L={x}" for x in LS] + \
            ["articulation rate of the span / speaker rate (log)", "sentence rate / speaker rate (log)",
             "position in sentence", "spotted"]
    ors = {n: float(np.exp(w)) for n, w in zip(names, m.coef_[0])}
    res = {"thresholds": thr, "train_n": int(len(Ya)), "train_pos": int(Ya.sum()), "eval": out, "odds_ratios": ors}
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    (HERE / f"results/learned_{ts}.json").write_text(json.dumps(res, indent=1))
    hdr = ["| corpus | listener | plain | rule (harm) | learned acoustic (harm) | learned + delivery (harm) |",
           "|---|---|---|---|---|---|"]
    txt = "\n".join(hdr + md) + "\n\nodds ratios per SD (learned + delivery):\n" + \
          "\n".join(f"- {n}: {v:.2f}" for n, v in ors.items() if not n.startswith("L="))
    (HERE / f"results/learned_{ts}.md").write_text(txt + "\n")
    print(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
