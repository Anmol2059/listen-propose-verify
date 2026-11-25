"""exp60 -- statistical PREPARATION glossary, per document (no LLM, no training).

A conference interpreter prepares a session from the records of other
sittings. The preparation glossary does the same with statistics only:

  list     the KEY words of the other sitting days of the corpus: the keyness
           rule of the oracle's candidates (terms.py key_corpus: Dunning G2 vs
           OpenSubtitles-2018 Spanish, Bonferroni p < 0.05 over the eligible
           types, log2 ratio >= 2; content word >= 5 chars, not a parliamentary
           formula, not foreign), counted on their GOLD transcripts (the
           published verbatim records). One leave-out unit on every corpus: the
           document's whole sitting DAY (EPIC 17 days, Europarl-ST 209 days;
           CoVoST 2 has no days: its 16-utterance block), so nothing of the
           document's own text, nor of any speech of the same day, enters.
  retrieve the list has hundreds to thousands of entries, so each document
           keeps the entries close to a word of its FIRST-PASS transcript (the
           recogniser named by ASR): rapidfuzz ratio >= tau on accent-folded
           forms or on a light Spanish spelling fold (silent h, b/v, s/z/ce/ci,
           k/qu/c, y/i, double letters); same-stem pairs (proceder/procederá)
           are word forms, not misrecognitions, and are ignored. Ranking: near
           misses first (a similar but different word in the transcript: the
           signature of a misrecognised term) or rarity only; within, Zipf
           ascending; top 20, the size of the other discovery lists.
  rule     ONE rule for both recognisers, chosen on the 20 EPIC calibration
           speeches (those that set w and the realistic source), pooling the lost
           domain terms of large-v3 and base: the largest coverage of lost terms
           among the rules at least as precise as the fused discovery list.
  causal   sensitivity (EPIC, Europarl-ST): the list from EARLIER days only
           (results/prep_rule.json "causal"); coverage only.

Unlike SUGD / TF-IDF / LLM proposal, which can only propose what the
recogniser wrote, a preparation entry can be a term the recogniser got wrong.
Writes glossary_prep{_ASR}.json (forms), glossary_prep_detail{_ASR}.json
(kind, similarity, matched transcript word, Zipf), results/prep_rule.json.
terms.parquet is untouched.

    venv/bin/python experiments/exp60_journal_terms/prep_terms.py epic europarlst_full covost2_all
    (builds the lists for large-v3 AND base)
"""
from __future__ import annotations

import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process
from scipy.stats import chi2

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/exp60_journal_terms"))
from terms import KEY_LR, KEY_P, STOP_TERMS, doc_map, norm, ref_counts  # noqa: E402

J = REPO / "data/journal"
RES = REPO / "experiments/exp60_journal_terms/results"
ASRS = ("large-v3", "base")
TOP_N = 20
WORD = re.compile(r"[^\W\d_]+")
RULES = [{"sim": m, "rank": r} for m in (80, 85, 90, 95) for r in ("near", "zipf")]


def sfx(asr: str) -> str:
    return "" if asr == "large-v3" else f"_{asr}"


def fold(w: str) -> str:
    w = norm(w).replace("h", "").replace("v", "b").replace("z", "s").replace("w", "u").replace("y", "i")
    w = re.sub(r"qu(?=[ei])", "k", w)
    w = re.sub(r"c(?=[ei])", "s", w).replace("c", "k")
    return re.sub(r"(.)\1+", r"\1", w)


def inflection(a: str, b: str) -> bool:
    """same stem, different ending: a common prefix of all but the last <= 3 letters of the shorter word"""
    k = len(os.path.commonprefix([a, b]))
    return k >= 4 and k >= min(len(a), len(b)) - 3


def day_of(corpus: str, sess: str, sent: dict, doc_of: dict) -> str:
    """leave-out unit: the sitting day, as a sortable key (YYYYMMDD); CoVoST: the block"""
    if corpus == "epic":
        d, m, y = sent["event_id"][5:13].split("-")  # epic_dd-mm-yy-{m,p}
        return f"20{y}{m}{d}"
    if corpus.startswith("europarl"):
        return sess[3:11]  # en.YYYYMMDD....
    return doc_of[sess]


def key_lists(C, n_g, b, nref, rows_for):
    """KEY words of the pooled rows rows_for(gi) (leave-out or earlier-only), per group"""
    out = []
    for gi in range(len(C)):
        r = rows_for(gi)
        if not len(r):
            out.append((np.zeros(C.shape[1], bool), np.zeros(C.shape[1])))
            continue
        a, n = C[r].sum(0), n_g[r].sum()
        e1, e2 = n * (a + b) / (n + nref), nref * (a + b) / (n + nref)
        with np.errstate(divide="ignore", invalid="ignore"):
            g2 = 2 * (np.where(a > 0, a * np.log(a / e1), 0) + np.where(b > 0, b * np.log(b / e2), 0))
            lr = np.log2((a / n) / ((b + 0.5) / nref))
        p = np.where(a / n > b / nref, chi2.sf(g2, 1), 1.0)
        m = int((a > 0).sum())
        out.append(((a > 0) & (np.minimum(1, p * m) < KEY_P) & (lr >= KEY_LR), g2))
    return out


def prepare(corpus: str, ref: Counter, causal: bool = False) -> dict:
    """recogniser-independent part: per-day statistics and the key lists"""
    d = J if corpus == "epic" else J / corpus
    doc_of = doc_map(d, corpus)
    sents = {s["session"]: s for s in map(json.loads, (d / "epic_sentences.jsonl").open()) if s["side"] == "speaker"}
    grp = {sess: day_of(corpus, sess, s, doc_of) for sess, s in sents.items()}
    cnt, ng = defaultdict(Counter), Counter()
    for l in (d / "epic_words.jsonl").open():
        r = json.loads(l)
        if r["side"] == "speaker" and r["token"].isalpha() and r["session"] in grp:
            g = grp[r["session"]]
            cnt[g][norm(r["token"])] += 1
            ng[g] += 1
    t = pd.read_parquet(d / "terms.parquet")
    stop = {norm(s) for s in STOP_TERMS}
    ok = (t.token.str.len() >= 5) & ~t.foreign & ~t.token.map(norm).isin(stop)
    t = t[ok & t.session.isin(grp)]
    types = sorted(set(t.token.map(norm)))
    ix = {w: i for i, w in enumerate(types)}
    zipf = t.assign(n=t.token.map(norm)).groupby("n").zipf_es.first().reindex(types).values
    surf = defaultdict(Counter)  # (day, type) -> surface counts
    for s, tok in zip(t.session, t.token):
        surf[(grp[s], norm(tok))][tok.lower()] += 1
    surf_all = defaultdict(Counter)
    for (g, w), c in surf.items():
        surf_all[w].update(c)
    groups = sorted(cnt)
    gix = {g: i for i, g in enumerate(groups)}
    C = np.zeros((len(groups), len(types)))
    for gi, g in enumerate(groups):
        for w, n in cnt[g].items():
            if w in ix:
                C[gi, ix[w]] = n
    n_g = np.array([ng[g] for g in groups], float)
    b = np.array([ref.get(w, 0) for w in types], float)
    nref = float(sum(ref.values()))
    allr = np.arange(len(groups))
    if causal:  # groups are sorted YYYYMMDD: earlier days only
        L = key_lists(C, n_g, b, nref, lambda gi: allr[:gi])
    else:
        L = key_lists(C, n_g, b, nref, lambda gi: allr[allr != gi])
    doc_grp = {}
    for sess, doc in doc_of.items():
        doc_grp.setdefault(doc, grp[sess])
    return {"d": d, "corpus": corpus, "types": types, "zipf": zipf, "surf": surf, "surf_all": surf_all,
            "lists": {g: L[gix[g]] for g in groups}, "doc_grp": doc_grp, "doc_of": doc_of,
            "fold": [fold(w) for w in types], "n_groups": len(groups)}


def transcripts(S: dict, asr: str) -> dict:
    out = defaultdict(list)
    for c in map(json.loads, (S["d"] / f"cascade_{asr}.jsonl").open()):
        if c["session"] in S["doc_of"]:
            out[S["doc_of"][c["session"]]] += [w for w in WORD.findall(c["asr"].lower()) if len(w) >= 4]
    return out


def retrieve(S: dict, asr_words: dict, rule: dict, docs=None) -> tuple[dict, dict, list]:
    types, zipf = S["types"], S["zipf"]
    gl, det, sizes = {}, {}, []
    for doc, ws in asr_words.items():
        if docs is not None and doc not in docs:
            continue
        g = S["doc_grp"][doc]
        mem, g2 = S["lists"][g]
        cand = np.flatnonzero(mem)
        sizes.append(len(cand))
        if not len(cand) or not ws:
            gl[doc], det[doc] = [], []
            continue
        aw = sorted(set(ws))
        an = [norm(w) for w in aw]
        aset = set(an)
        kw = dict(scorer=fuzz.ratio, score_cutoff=rule["sim"], workers=-1, dtype=np.uint8)
        s = np.maximum(process.cdist(an, [types[i] for i in cand], **kw),
                       process.cdist([fold(w) for w in aw], [S["fold"][i] for i in cand], **kw))
        best, arg = {}, {}
        for ai, j in zip(*np.nonzero(s)):
            w = types[cand[j]]
            if an[ai] != w and inflection(an[ai], w):
                continue
            if s[ai, j] > best.get(j, 0):
                best[j], arg[j] = s[ai, j], ai
        rows = []
        for j in best:
            i = cand[j]
            w = types[i]
            exact = w in aset
            rows.append(((exact if rule["rank"] == "near" else 0), float(zipf[i]), -float(g2[i]), w, exact,
                         int(best[j]), aw[arg[j]]))
        rows.sort()
        rows = rows[:TOP_N]
        forms = []
        for r in rows:
            sc = S["surf_all"][r[3]].copy()
            sc.subtract(S["surf"].get((g, r[3]), Counter()))  # surface form from the other days
            forms.append(max((k for k in sc if sc[k] > 0), key=lambda k: sc[k], default=r[3]))
        gl[doc] = forms
        det[doc] = [{"form": f, "kind": "present" if r[4] else "near", "sim": r[5], "asr_word": r[6],
                     "zipf": round(r[1], 2)} for f, r in zip(forms, rows)]
    return gl, det, sizes


def score_lists(S: dict, gl: dict, docs: set, asr: str) -> dict:
    """lost domain-term units of this recogniser (y_asr) covered; precision of the proposals in the gold text"""
    d = S["d"]
    t = pd.read_parquet(d / "terms.parquet")
    tab = pd.read_parquet(d / f"table_{asr}.parquet")[["session", "idx", "y_asr"]]
    tab["idx"] = tab["idx"].astype(t["idx"].dtype)
    t = t.merge(tab, on=["session", "idx"], how="left")
    t["doc"], t["n"] = t.session.map(S["doc_of"]), t.token.map(norm)
    t = t[t.doc.isin(docs)]
    dom = t[t.term_domain & ~t.foreign]
    dt = dom.groupby("doc").n.agg(set).to_dict()
    words = t.groupby("doc").n.agg(set).to_dict()
    prop = {k: {norm(w) for x in gl.get(k, []) for w in str(x).split()} for k in words}
    P = [len(prop[k] & words[k] & dt.get(k, set())) / len(prop[k] & words[k]) for k in words if prop[k] & words[k]]
    lost = dom[dom.y_asr == 1]
    cov = int(sum(n in prop.get(k, set()) for k, n in zip(lost.doc, lost.n)))
    return {"covered": cov, "lost": int(len(lost)), "coverage": cov / max(1, len(lost)),
            "precision": float(np.mean(P)) if P else float("nan")}


def calibration_docs() -> set:
    sents = [s for s in map(json.loads, (J / "epic_sentences.jsonl").open()) if s["side"] == "speaker"]
    return set(sorted(random.Random(2026).sample(sorted({s["session"] for s in sents}), 20)))  # = exp61 common


def pooled(scores: list[dict]) -> dict:
    c, n = sum(x["covered"] for x in scores), sum(x["lost"] for x in scores)
    return {"coverage": c / max(1, n), "lost": n, "precision": float(np.mean([x["precision"] for x in scores]))}


def calibrate(S: dict) -> dict:
    cal = calibration_docs()
    tw = {a: transcripts(S, a) for a in ASRS}
    fused = {a: json.loads((J / f"glossary_fused{sfx(a)}.json").read_text()) for a in ASRS}
    floor = pooled([score_lists(S, fused[a], cal, a) for a in ASRS])
    print("calibration floor (fused, pooled large-v3 + base):", floor, flush=True)
    tab = []
    for r in RULES:
        sc = pooled([score_lists(S, retrieve(S, tw[a], r, cal)[0], cal, a) for a in ASRS])
        tab.append({**r, **sc})
        print("  ", r, {k: round(v, 3) for k, v in sc.items()}, flush=True)
    ok = [x for x in tab if x["precision"] >= floor["precision"]] or tab
    best = max(ok, key=lambda x: (round(x["coverage"], 6), x["sim"], x["rank"] == "near"))
    return {"rule": {k: best[k] for k in ("sim", "rank")}, "table": tab, "floor_fused": floor}


def main() -> int:
    ref = ref_counts("es")
    corpora = sys.argv[1:] or ["epic", "europarlst_full", "covost2_all"]
    rep = calibrate(prepare("epic", ref))
    rule = rep["rule"]
    print("-> rule (both recognisers)", rule, flush=True)
    rep["corpora"] = {}
    for corpus in corpora:
        S = prepare(corpus, ref)
        Sc = prepare(corpus, ref, causal=True) if corpus != "covost2_all" else None
        rep["corpora"][corpus] = {"n_days": S["n_groups"]}
        for a in ASRS:
            tw = transcripts(S, a)
            gl, det, sizes = retrieve(S, tw, rule)
            (S["d"] / f"glossary_prep{sfx(a)}.json").write_text(json.dumps(gl, ensure_ascii=False))
            (S["d"] / f"glossary_prep_detail{sfx(a)}.json").write_text(json.dumps(det, ensure_ascii=False))
            near = [x for v in det.values() for x in v if x["kind"] == "near"]
            res = {"list_per_doc": float(np.mean(sizes)), "retrieved_per_doc": float(np.mean([len(v) for v in gl.values()])),
                   "near_share": len(near) / max(1, sum(map(len, det.values()))),
                   "prep": score_lists(S, gl, set(gl), a)}
            for m in ("tfidf", "fused"):
                f = S["d"] / f"glossary_{m}{sfx(a)}.json"
                if f.exists():
                    res[m] = score_lists(S, json.loads(f.read_text()), set(gl), a)
            if Sc is not None:
                res["prep_causal"] = score_lists(Sc, retrieve(Sc, tw, rule)[0], set(gl), a)
            rep["corpora"][corpus][a] = res
            print(f"{corpus} [{a}]: {S['n_groups']} days, list {res['list_per_doc']:.0f}/doc, retrieved "
                  f"{res['retrieved_per_doc']:.1f}/doc, near {res['near_share']:.2f} | "
                  + " | ".join(f"{k} cov {v['coverage']:.3f} P {v['precision']:.3f}" for k, v in res.items()
                               if isinstance(v, dict)), flush=True)
            print("   near-miss examples:", [(x["asr_word"], x["form"]) for x in near[:: max(1, len(near) // 12)]][:12],
                  flush=True)
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "prep_rule.json").write_text(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
