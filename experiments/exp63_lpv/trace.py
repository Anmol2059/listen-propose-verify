"""exp63 LPV step 1: for every sentence, spot / locate / verify all candidates once and keep the trace.

Candidate sources (single-word terms, as the evaluation units):
  mem     term memory of the OTHER sitting days (CoVoST: other blocks): keyness list of their records
          (prep_terms.prepare, no cap) + their verified domain terms (exp60 term_domain); realistic
  llm     Qwen2.5-7B proposals from the listener's own transcript (llm_propose.py), if present
  oracle  the document's verified domain terms (upper bound for the proposer)
Per sentence the K best-spotted candidates of each source are located and verified (lpv_core). Applying edits
for a margin delta is done afterwards (decode.py), so the margin can be chosen on the calibration speeches
without re-running the acoustic models.

    CUDA_VISIBLE_DEVICES=1 venv/bin/python experiments/exp63_lpv/trace.py --corpus epic --listener base [--docs cal]
Listeners: base | small (Whisper, existing asr_none) | ctc300 (XLS-R 300M greedy; verifier XLS-R 1B) |
           granite (granite-speech-3.3-2b, lpv_hyp_granite.jsonl from listen.py)
Writes <corpus dir>/lpv_trace_<listener>.jsonl (resumable, appends).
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
from lpv_core import V1B, V300, LAB, Verifier, corpus_dir, edits_for, load_audio_cache, load_corpus, resume  # noqa

from common import glossaries, select_docs  # noqa: E402
from prep_terms import day_of, prepare, ref_counts  # noqa: E402
from terms import norm  # noqa: E402

K = {"mem": 8, "llm": 10, "oracle": 8}
S_MIN = -12.0  # spotting cost floor (nats over the span); only a pre-filter, verification decides


def hypotheses(corpus: str, listener: str) -> dict:
    """the listener's plain transcript; EPIC calibration speeches (absent from the bias files) from the cascade
    pass of the same model (identical decoding: 98 % of the shared sentences are identical strings)"""
    d = corpus_dir(corpus)
    files = {"base": ("bias_whisperbase_main.jsonl", "cascade_base.jsonl"),
             "small": ("bias_whispersmallprompt_night.jsonl", "cascade_small.jsonl"),
             "large": ("bias_whisper_main.jsonl", "cascade_large-v3.jsonl"),
             "seamless": ("bias_seamless_main.jsonl", "bias_seamless_cal.jsonl")}
    if listener in files:
        out = {k: r.get("asr", r.get("asr_none")) for k, r in resume(d / files[listener][1]).items()}
        out.update({k: r["asr_none"] for k, r in resume(d / files[listener][0]).items()})
        return out
    return {k: r["asr"] for k, r in resume(d / f"lpv_hyp_{listener}.jsonl").items()}


def memory(corpus: str, sents: list, doc_of: dict) -> tuple[dict, dict]:
    """{day: [surface forms]} of the OTHER days' key lists + verified domain terms, and the day of each session"""
    S = prepare(corpus, ref_counts("es"))
    types = np.array(S["types"])
    sent_of = {s["session"]: s for s in sents}
    day = {s: day_of(corpus, s, sent_of[s], doc_of) for s in sent_of}
    t = pd.read_parquet(S["d"] / "terms.parquet")
    surf = defaultdict(lambda: defaultdict(int))
    per_day = defaultdict(set)
    for s, tok, td, fr in zip(t.session, t.token, t.term_domain, t.foreign):
        if s in day and len(tok) >= 4 and tok.isalpha() and not fr:
            surf[norm(tok)][tok] += 1
            if td:
                per_day[day[s]].add(norm(tok))
    best = {w: max(c, key=lambda x: (c[x], x[:1].isupper())) for w, c in surf.items()}
    days = sorted(set(day.values()))
    m1 = {g: set(types[mask]) for g, (mask, _) in S["lists"].items()}
    cnt2 = defaultdict(int)
    for g, v in per_day.items():
        for w in v:
            cnt2[w] += 1
    mem = {}
    for g in days:
        other2 = {w for w, n in cnt2.items() if n - (1 if w in per_day.get(g, ()) else 0) > 0}
        ws = (m1.get(g, set()) | other2)
        mem[g] = sorted(best.get(w, w) for w in ws if len(w) >= 4)
    return mem, day


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--listener", required=True)
    ap.add_argument("--docs", default="all")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--reverse", action="store_true", help="helper: work from the end (both skip each other's work)")
    a = ap.parse_args()
    si, sn = map(int, a.shard.split("/"))
    d = corpus_dir(a.corpus)
    sents, words, doc_of = load_corpus(a.corpus)
    keep = select_docs(sents, doc_of, a.docs)
    hyp = hypotheses(a.corpus, a.listener)
    mem, day = memory(a.corpus, sents, doc_of)
    print(f"memory sizes: median {np.median([len(v) for v in mem.values()]):.0f} max {max(len(v) for v in mem.values())}",
          flush=True)
    gl, _ = glossaries(a.corpus, doc_of)
    orac = gl["oracle"]
    llm = resume(d / f"lpv_llm_{a.listener}.jsonl")
    vname = V1B if a.listener == "ctc300" else V300
    V = Verifier(vname)
    out = d / f"lpv_trace_{a.listener}{'' if sn == 1 else f'.s{si}'}{'.r' if a.reverse else ''}.jsonl"

    def others() -> set:
        """sentences already traced by any process (helpers write their own files)"""
        ks = set()
        for g in d.glob(f"lpv_trace_{a.listener}*.jsonl"):
            ks |= set(resume(g))
        return ks
    done = others()
    todo = [s for s in sents if (s["session"], s["sent"]) in hyp and doc_of.get(s["session"]) in keep
            and (s["session"], s["sent"]) not in done]
    todo = [s for i, s in enumerate(todo) if i % sn == si]
    if a.reverse:
        todo = todo[::-1]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{a.corpus} {a.listener}: {len(todo)} sentences to trace (verifier {vname})", flush=True)
    audio = load_audio_cache()
    t0 = time.time()
    with out.open("a") as f:
        for n, s in enumerate(todo):
            k = (s["session"], s["sent"])
            if n and n % 25 == 0:
                f.flush()
                done = others()
            if k in done:
                continue
            H = hyp[k] or ""
            ws = H.split()
            hn = set(LAB.toks(H))
            lp = V.emis(audio(a.corpus, s))
            pools = {"mem": mem.get(day[s["session"]], []), "oracle": orac.get(doc_of[s["session"]], []),
                     "llm": [c for c in (llm.get(k, {}).get("cands") or [])]}
            uniq = sorted({c for v in pools.values() for c in v if LAB.norm(c) and LAB.norm(c) not in hn})
            cost = dict(zip(uniq, V.spot(lp, uniq))) if uniq else {}
            sel = defaultdict(set)
            for src, v in pools.items():
                cs = sorted({c for c in v if c in cost and cost[c][0] > S_MIN}, key=lambda c: -cost[c][0])
                for c in cs[:K[src]]:
                    sel[c].add(src)
            spans = V.word_spans(lp, ws)
            base = V.logp(lp, H)
            cands = []
            for c, srcs in sel.items():
                sc, a0, b0 = cost[c]
                best = None
                for j1, j2, txt in edits_for(ws, spans, a0, b0, c):
                    dl = V.logp(lp, txt) - base
                    if best is None or dl > best[2]:
                        best = (j1, j2, dl)
                # the term must explain the frames, not merely replace words the audio does not hold:
                # also score it against the hypothesis with the span deleted
                ddel = best[2] + base - V.logp(lp, " ".join(ws[:best[0]] + ws[best[1]:])) if best[1] > best[0] \
                    else best[2]
                cands.append({"t": c, "src": sorted(srcs), "cost": round(sc, 3), "a": a0, "b": b0,
                              "j1": best[0], "j2": best[1], "delta": round(best[2], 3), "ddel": round(ddel, 3)})
            # LLM direct substitutions (wrong => correct) that the spotter did not reach
            for wrong, right in (llm.get(k, {}).get("pairs") or []):
                wl = wrong.split()
                hl = [LAB.norm(w) for w in ws]
                tl = [LAB.norm(w) for w in wl]
                for j in range(len(ws) - len(wl) + 1):
                    if tl and hl[j:j + len(wl)] == tl and right not in sel:
                        txt = " ".join(ws[:j] + [right] + ws[j + len(wl):])
                        lt = V.logp(lp, txt)
                        cands.append({"t": right, "src": ["llmpair"], "cost": None, "a": None, "b": None, "j1": j,
                                      "j2": j + len(wl), "delta": round(lt - base, 3),
                                      "ddel": round(lt - V.logp(lp, " ".join(ws[:j] + ws[j + len(wl):])), 3)})
                        break
            f.write(json.dumps({"session": k[0], "sent": k[1], "H": H, "base": round(base, 3),
                                "greedy": V.greedy(lp), "T": int(lp.shape[0]), "n_uniq": len(uniq),
                                "cands": cands}, ensure_ascii=False) + "\n")
            if n % 50 == 0:
                f.flush()
                el = time.time() - t0
                print(f"  {n + 1}/{len(todo)}  {el / (n + 1):.2f}s/sent  cands/sent {len(uniq)}", flush=True)
    print("done", out, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
