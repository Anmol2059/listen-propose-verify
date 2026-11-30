"""exp63 memory controls (reviewer pass): is the gain owed to session knowledge, and does the verifier stay faithful
when the memory is junk?

Two further restricted memories, traced like trace_mem.py (one acoustic pass on their union, evaluation documents):
  rand       per group (day; CoVoST: block) as many entries as the causal memory of that group, drawn without
             replacement from OpenSubtitles-2018 Spanish types of similar frequency (for each causal entry with count
             c, a type with count in [c/2, 2c]; c = 0 -> counts 1-2), alphabetic, >= 4 letters, and absent from every
             word of the corpus (so no rand candidate can ever be a correct term): a junk memory of matched size
  causalkey  the keyness list of earlier days only, without the labelled terms of earlier days (label-free causal)
Fixed seed per group. Writes <corpus dir>/lpv_m2trace_<listener>.jsonl (resumable).

--- original description of trace_mem.py follows ---

One acoustic pass per listener traces three restricted memories at once (evaluation documents only):
  key     keyness list of the OTHER days' records only (prep_terms.prepare): no term labels at all
  causal  keyness list of EARLIER days + verified domain terms of EARLIER days: a term base that grows session by
          session, as an interpreter's would (the first day has an empty memory)
  spk     verified domain terms of the SAME SPEAKER's speeches on other days (CoVoST: other blocks): a speaker
          profile; a subset of the full memory, so it tests precision of a focused list, not new recall
Spotting runs once on the union; for each variant the K best-spotted candidates are verified exactly as in trace.py,
so decode.py's acceptance rule applies unchanged (src tags key / causal / spk).

    CUDA_VISIBLE_DEVICES=0 venv/bin/python experiments/exp63_lpv/trace_mem.py --corpus epic --listener base
Writes <corpus dir>/lpv_mtrace_<listener>.jsonl (resumable). Name chosen so trace.py / decode.py globs skip it.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trace import K, S_MIN, hypotheses  # noqa: E402
from lpv_core import V1B, V300, LAB, Verifier, corpus_dir, edits_for, load_audio_cache, load_corpus, resume  # noqa
from common import select_docs  # noqa: E402
from prep_terms import day_of, prepare, ref_counts  # noqa: E402
from terms import norm  # noqa: E402

REPO = Path(__file__).resolve().parents[2]

VARIANTS = ("rand", "causalkey")


def memories(corpus: str, sents: list, doc_of: dict) -> tuple[dict, dict, dict]:
    """{variant: {group: surfaces}} with group = day (key, causal) or (speaker, day) (spk); day and speaker maps"""
    ref = ref_counts("es")
    S_lo, S_ca = prepare(corpus, ref), prepare(corpus, ref, causal=True)
    types = np.array(S_lo["types"])
    sent_of = {s["session"]: s for s in sents}
    day = {s: day_of(corpus, s, sent_of[s], doc_of) for s in sent_of}
    spk = {s: sent_of[s].get("speaker_id") for s in sent_of}
    t = pd.read_parquet(S_lo["d"] / "terms.parquet")
    surf = defaultdict(lambda: defaultdict(int))
    per_day = defaultdict(set)
    per_spk_day = defaultdict(lambda: defaultdict(set))
    for s, tok, td, fr in zip(t.session, t.token, t.term_domain, t.foreign):
        if s in day and len(tok) >= 4 and tok.isalpha() and not fr:
            surf[norm(tok)][tok] += 1
            if td:
                per_day[day[s]].add(norm(tok))
                per_spk_day[spk[s]][day[s]].add(norm(tok))
    best = {w: max(c, key=lambda x: (c[x], x[:1].isupper())) for w, c in surf.items()}
    days = sorted(set(day.values()))

    def forms(ws):
        return sorted(best.get(w, w) for w in ws if len(w) >= 4)
    key = {g: forms(set(types[S_lo["lists"][g][0]])) if g in S_lo["lists"] else [] for g in days}
    causal = {}
    for g in days:
        earlier = set().union(*[per_day[h] for h in days if h < g]) if g != days[0] else set()
        kl = set(types[S_ca["lists"][g][0]]) if g in S_ca["lists"] else set()
        causal[g] = forms(kl | earlier)
    sp = {}
    for s in sent_of:
        g = (spk[s], day[s])
        if g not in sp:
            sp[g] = forms(set().union(*[v for h, v in per_spk_day[spk[s]].items() if h != day[s]] or [set()]))
    # label-free causal memory
    causalkey = {g: forms(set(types[S_ca["lists"][g][0]])) if g in S_ca["lists"] else [] for g in days}
    # junk memory of matched size and frequency
    d0 = S_lo["d"]
    vocab = set()
    for l in (d0 / "epic_words.jsonl").open():
        tok = json.loads(l)["token"]
        if tok.isalpha():
            vocab.add(norm(tok))
    vocab |= {norm(x) for x in t.token}
    surf_os, cnt_os = {}, defaultdict(int)
    for l in (REPO / "datasets/freq_opensubs/es_full.txt").open(encoding="utf-8"):
        w, n = l.rsplit(" ", 1)
        w, n = w.strip(), int(n)
        if len(w) < 4 or not w.isalpha() or not w.islower():
            continue
        k = norm(w)
        if k in vocab or len(k) < 4:
            continue
        cnt_os[k] += n
        if k not in surf_os:
            surf_os[k] = w
    pool = sorted(cnt_os, key=lambda k: (cnt_os[k], k))
    pc = np.array([cnt_os[k] for k in pool])
    rand = {}
    for gi, g in enumerate(days):
        rng = np.random.default_rng(1000 + gi)
        used = set()
        out = []
        for e in causal[g]:
            c = ref.get(norm(e), 0)
            lo, hi = (1, 2) if c == 0 else (max(1, c // 2), 2 * c)
            i0, i1 = np.searchsorted(pc, lo, "left"), np.searchsorted(pc, hi, "right")
            for _ in range(20):
                k = pool[int(rng.integers(i0, max(i0 + 1, i1)))]
                if k not in used:
                    used.add(k)
                    out.append(surf_os[k])
                    break
        rand[g] = sorted(out)
    return {"rand": rand, "causalkey": causalkey, "causal": causal}, day, spk


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--listener", required=True)
    ap.add_argument("--docs", default="eval")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    d = corpus_dir(a.corpus)
    sents, words, doc_of = load_corpus(a.corpus)
    keep = select_docs(sents, doc_of, a.docs)
    hyp = hypotheses(a.corpus, a.listener)
    mem, day, spk = memories(a.corpus, sents, doc_of)
    for v, m in mem.items():  # causal is listed only to show the matched size
        sz = [len(x) for x in m.values()]
        print(f"memory {v}: groups {len(sz)}, median {np.median(sz):.0f}, empty {sum(1 for x in sz if not x)}",
              flush=True)
    V = Verifier(V1B if a.listener == "ctc300" else V300)
    out = d / f"lpv_m2trace_{a.listener}.jsonl"
    done = set(resume(out)) if out.exists() else set()
    todo = [s for s in sents if (s["session"], s["sent"]) in hyp and doc_of.get(s["session"]) in keep
            and (s["session"], s["sent"]) not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{a.corpus} {a.listener}: {len(todo)} sentences", flush=True)
    audio = load_audio_cache()
    t0 = time.time()
    with out.open("a") as f:
        for n, s in enumerate(todo):
            k = (s["session"], s["sent"])
            H = hyp[k] or ""
            ws = H.split()
            hn = set(LAB.toks(H))
            lp = V.emis(audio(a.corpus, s))
            g = day[s["session"]]
            pools = {v: mem[v].get(g, []) for v in VARIANTS}
            uniq = sorted({c for v in pools.values() for c in v if LAB.norm(c) and LAB.norm(c) not in hn})
            cost = dict(zip(uniq, V.spot(lp, uniq))) if uniq else {}
            sel = defaultdict(set)
            for src, v in pools.items():
                cs = sorted({c for c in v if c in cost and cost[c][0] > S_MIN}, key=lambda c: -cost[c][0])
                for c in cs[:K["mem"]]:
                    sel[c].add(src)
            spans = V.word_spans(lp, ws) if sel else None
            base = V.logp(lp, H)
            cands = []
            for c, srcs in sel.items():
                sc, a0, b0 = cost[c]
                best = None
                for j1, j2, txt in edits_for(ws, spans, a0, b0, c):
                    dl = V.logp(lp, txt) - base
                    if best is None or dl > best[2]:
                        best = (j1, j2, dl)
                ddel = best[2] + base - V.logp(lp, " ".join(ws[:best[0]] + ws[best[1]:])) if best[1] > best[0] \
                    else best[2]
                cands.append({"t": c, "src": sorted(srcs), "cost": round(sc, 3), "a": a0, "b": b0,
                              "j1": best[0], "j2": best[1], "delta": round(best[2], 3), "ddel": round(ddel, 3)})
            f.write(json.dumps({"session": k[0], "sent": k[1], "H": H, "cands": cands,
                                "n": {v: len(p) for v, p in pools.items()}}, ensure_ascii=False) + "\n")
            if n % 50 == 0:
                f.flush()
                print(f"  {n + 1}/{len(todo)}  {(time.time() - t0) / (n + 1):.2f}s/sent  cands {len(uniq)}", flush=True)
    print("done", out, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
