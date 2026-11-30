"""exp63 reviewer check: a term memory built WITHOUT any reference text.

The memory of a sentence on day g holds the KEY words of the recognizer transcripts of the days before g (the
keyness rule of prep_terms: Dunning G2 against OpenSubtitles-2018 Spanish, Bonferroni p < 0.05, log2 ratio >= 2,
content words of >= 5 characters, not a parliamentary formula), each in its most frequent transcribed form. No
reference transcript and no term label enters. Two sources of transcripts:
  asrself   the listener's own transcripts of earlier days (a deployment with one small model)
  asrlarge  Whisper large-v3 transcripts of earlier days (a nightly pass with a large model)
CoVoST 2 has no days: its blocks of 16 utterances are ordered by id, as in prep_terms. The spotting / verification is
that of trace.py (K best-spotted candidates per variant), so decode.accept applies with src "asrself" / "asrlarge".

    CUDA_VISIBLE_DEVICES=0 venv/bin/python experiments/exp63_lpv/trace_asrmem.py --corpus epic --listener base
Writes <corpus dir>/lpv_atrace_<listener>.jsonl (resumable; outside the trace.py / decode.py globs).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trace import K, S_MIN, hypotheses  # noqa: E402
from lpv_core import V1B, V300, LAB, Verifier, corpus_dir, edits_for, load_audio_cache, load_corpus, resume  # noqa
from common import select_docs  # noqa: E402
from prep_terms import day_of, key_lists  # noqa: E402
from terms import STOP_TERMS, norm, ref_counts  # noqa: E402

WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
VARIANTS = ("asrself", "asrlarge")


def asr_memory(corpus: str, sents: list, doc_of: dict, hyp: dict, ref, nref, b_of) -> dict:
    """{day: sorted surface forms}: key words of the transcripts of EARLIER days"""
    sent_of = {s["session"]: s for s in sents}
    day = {s: day_of(corpus, s, sent_of[s], doc_of) for s in sent_of}
    stop = {norm(w) for w in STOP_TERMS}
    cnt, ng, surf = defaultdict(Counter), Counter(), defaultdict(Counter)
    for (sess, _), h in hyp.items():
        if sess not in day or not h:
            continue
        g = day[sess]
        for w in WORD.findall(h):
            n = norm(w)
            ng[g] += 1
            if len(n) >= 5 and n not in stop:
                cnt[g][n] += 1
                surf[n][w.lower()] += 1
    groups = sorted(set(day.values()))
    types = sorted({w for c in cnt.values() for w in c})
    ix = {w: i for i, w in enumerate(types)}
    C = np.zeros((len(groups), len(types)))
    for gi, g in enumerate(groups):
        for w, n in cnt[g].items():
            C[gi, ix[w]] = n
    n_g = np.array([ng[g] for g in groups], float)
    b = np.array([ref.get(w, 0) for w in types], float)
    allr = np.arange(len(groups))
    L = key_lists(C, n_g, b, nref, lambda gi: allr[:gi])
    best = {w: max(c, key=c.get) for w, c in surf.items()}
    return {g: sorted(best[types[i]] for i in np.where(L[gi][0])[0]) for gi, g in enumerate(groups)}, day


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
    ref = ref_counts("es")
    nref = float(sum(ref.values()))
    mem, day = {}, None
    for v, src in (("asrself", a.listener), ("asrlarge", "large")):
        h = hyp if src == a.listener else hypotheses(a.corpus, src)
        mem[v], day = asr_memory(a.corpus, sents, doc_of, h, ref, nref, None)
        sz = [len(x) for x in mem[v].values()]
        print(f"memory {v} (transcripts of {src}): groups {len(sz)}, median {np.median(sz):.0f}, "
              f"empty {sum(1 for x in sz if not x)}", flush=True)
    V = Verifier(V1B if a.listener == "ctc300" else V300)
    out = d / f"lpv_atrace_{a.listener}.jsonl"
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
