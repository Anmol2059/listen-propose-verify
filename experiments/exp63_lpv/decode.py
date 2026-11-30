"""exp63 LPV step 2: apply verified edits from the traces.

For an arm (allowed candidate sources) and a margin delta: candidates with verification score > delta are applied
best-first, keeping only edits whose hypothesis word spans do not overlap. Ablations:
  spot<c>   no verification: every candidate whose spotting cost > c is applied at its located span
  llmblind  the LLM's own substitutions applied without any acoustic check (generative error correction): every
            (span, correct form) pair of lpv_llm_<listener>.jsonl, text only, at the first match of the span in the
            transcript, left to right without overlaps (reviewer pass: earlier versions took the pairs from the trace,
            which drops a pair whose correct form was already a spotted candidate)
Writes <corpus dir>/bias_lpv<listener>_<tag>.jsonl with asr_none (the listener) and one asr_<arm> column per arm,
in the format of the exp61 bias files, so exp61 evaluate.score scores it unchanged.

    venv/bin/python experiments/exp63_lpv/decode.py --corpus epic --listener base --tag calgrid --grid
    venv/bin/python experiments/exp63_lpv/decode.py --corpus epic --listener base --tag lpv --delta 2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lpv_core import LAB, corpus_dir, load_corpus, resume, write_jsonl  # noqa: E402


def blind(H: str, pairs) -> tuple[str, int]:
    """the LLM's substitutions applied to the transcript text, no acoustic check"""
    ws = H.split()
    hl = [LAB.norm(w) for w in ws]
    taken = []
    for wrong, right in pairs or []:
        tl = [LAB.norm(w) for w in wrong.split()]
        if not tl or not right.strip():
            continue
        for j in range(len(ws) - len(tl) + 1):
            if hl[j:j + len(tl)] == tl:
                if not any(j < b and a < j + len(tl) for a, b, _ in taken):
                    taken.append((j, j + len(tl), right))
                break
    for a, b, r in sorted(taken, key=lambda x: -x[0]):
        ws = ws[:a] + [r] + ws[b:]
    return " ".join(ws), len(taken)

ARMS = {"mem": {"mem"}, "llm": {"llm", "llmpair"}, "memllm": {"mem", "llm", "llmpair"}, "oracle": {"oracle"}}
GRID = [(d, c) for d in (0, 2, 4) for c in (-1, -2, -3, -4, -6, -99)]  # (margin delta, spotting cost floor)


def clash(x: tuple, y: tuple) -> bool:
    """edits as word intervals [j1, j2); j1 == j2 is an insertion before word j1"""
    (a1, a2), (b1, b2) = x, y
    if a1 == a2 and b1 == b2:
        return a1 == b1
    if a1 == a2:
        return b1 < a1 < b2
    if b1 == b2:
        return a1 < b1 < a2
    return a1 < b2 and b1 < a2


def apply(H: str, cands: list, ok) -> tuple[str, list]:
    ws = H.split()
    taken, used = [], []
    for c in sorted([c for c in cands if ok(c)], key=lambda c: -(c["delta"] if c["delta"] is not None else -1e9)):
        j1, j2 = c["j1"], c["j2"]
        if any(clash((j1, j2), t) for t in taken):
            continue
        if any(x["t"].lower() == c["t"].lower() for x in used):
            continue
        taken.append((j1, j2))
        used.append(c)
    for c in sorted(used, key=lambda c: (-c["j1"], -c["j2"])):
        ws = ws[:c["j1"]] + [c["t"]] + ws[c["j2"]:]
    return " ".join(ws), used


def accept(c: dict, srcs: set, delta: float, cmin: float) -> bool:
    """verified edit: allowed source, beats the hypothesis by > delta, beats deleting the span, and (spotted
    candidates) the frames read the term with cost above cmin"""
    return (bool(set(c["src"]) & srcs) and c["delta"] > delta and c.get("ddel", c["delta"]) > 0
            and (c["cost"] is None or c["cost"] > cmin))


def arms_for(args) -> dict:
    out = {}
    grid = GRID if args.grid else [(args.delta, args.cmin)]
    chosen = json.loads(Path(args.chosen).read_text())["arms"] if args.chosen else {}
    for name, srcs in ARMS.items():
        for d, cm in ([tuple(chosen[name])] if name in chosen else grid):
            col = f"asr_{name}" + (f"_d{d}c{abs(cm)}" if args.grid else "")
            out[col] = (lambda c, srcs=srcs, d=d, cm=cm: accept(c, srcs, d, cm))
    if args.grid or args.ablations:
        for cmin in (-1, -3):  # spotting alone, no verification
            out[f"asr_spot{abs(cmin)}"] = (lambda c, cmin=cmin: "mem" in c["src"] and c["cost"] is not None
                                           and c["cost"] > cmin)
        out["asr_nover"] = lambda c: "mem" in c["src"] and c["delta"] > 0  # sentence score only, no contrast
        out["asr_llmblind"] = lambda c: "llmpair" in c["src"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--listener", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--delta", type=float, default=0.0)
    ap.add_argument("--cmin", type=float, default=-3.0)
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--ablations", action="store_true")
    ap.add_argument("--chosen", default="", help="results/chosen_<listener>.json: (delta, cmin) per arm")
    a = ap.parse_args()
    d = corpus_dir(a.corpus)
    _, _, doc_of = load_corpus(a.corpus)
    tr = {}
    for f in sorted(d.glob(f"lpv_trace_{a.listener}*.jsonl")):
        tr.update(resume(f))
    arms = arms_for(a)
    llm = resume(d / f"lpv_llm_{a.listener}.jsonl") if "asr_llmblind" in arms else {}
    rows, n_edit = [], {c: 0 for c in arms}
    for k, r in tr.items():
        out = {"session": k[0], "sent": k[1], "doc": doc_of.get(k[0]), "asr_none": r["H"]}
        for col, ok in arms.items():
            if col == "asr_llmblind":
                out[col], n = blind(r["H"], llm.get(k, {}).get("pairs"))
                n_edit[col] += n
                continue
            out[col], used = apply(r["H"], r["cands"], ok)
            n_edit[col] += len(used)
        rows.append(out)
    f = d / f"bias_lpv{a.listener}_{a.tag}.jsonl"
    write_jsonl(f, rows)
    print(f"wrote {f} ({len(rows)} sentences)")
    print({c: n for c, n in n_edit.items() if not a.grid or c.endswith("c3") or "_d" not in c})
    return 0


if __name__ == "__main__":
    sys.exit(main())
