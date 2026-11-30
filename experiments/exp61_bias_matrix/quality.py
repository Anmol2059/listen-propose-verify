"""exp61 -- does glossary injection cost overall translation quality? (reviewer check)

Term-level loss says whether the glossary term survives; this says whether the rest of the sentence pays for
it. For every translation-side arm of the bias matrix (NLLB, Qwen prompting, Seamless direct ST, and the
Whisper-base versions) on a fixed random sample of evaluation sentences per corpus (same sentences for every
arm, seed 0):
  COMET-Kiwi (wmt22-cometkiwi-da, reference-free; source = gold Spanish transcript) on every corpus
  COMET-DA (wmt22-comet-da, reference translation) on Europarl-ST and CoVoST (EPIC has no written reference)
Each biased arm vs its own no-glossary arm (evaluate.baseline): mean delta with a paired bootstrap 95% CI.

    CUDA_VISIBLE_DEVICES=1 venv/bin/python experiments/exp61_bias_matrix/quality.py --tag main --n 1500
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CAS, REPO, corpus_dir, load_corpus, resume, select_docs  # noqa: E402
from evaluate import baseline  # noqa: E402

SYS = ("nllb", "llm", "seamless", "nllbbase", "llmbase")
OUT = REPO / "experiments/exp61_bias_matrix/results"


def comet(name: str):
    from comet import download_model, load_from_checkpoint
    return load_from_checkpoint(download_model(name))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--corpora", default="epic,europarlst_full,covost2_all")
    ap.add_argument("--bs", type=int, default=64)
    a = ap.parse_args()
    kiwi, da = comet("Unbabel/wmt22-cometkiwi-da"), None
    rep = {"generated": datetime.now().isoformat(timespec="seconds"), "tag": a.tag, "n": a.n, "results": {}}
    for corpus in a.corpora.split(","):
        d = corpus_dir(corpus)
        sents, words, doc_of = load_corpus(corpus)
        keep = select_docs(sents, doc_of, "eval")
        out = {}
        for s in SYS:
            f = d / f"bias_{s}_{a.tag}.jsonl"
            if f.exists():
                for k, r in resume(f).items():
                    out.setdefault(k, {}).update({f"{s}:{c}": v for c, v in r.items()
                                                  if c.split("_")[0] in ("st", "mt", "mtg", "llm") and isinstance(v, str)})
        if not out:
            continue
        cols = sorted({c for r in out.values() for c in r})
        keys = sorted(k for k in out if doc_of.get(k[0]) in keep and all(c in out[k] for c in cols))
        keys = [keys[i] for i in sorted(np.random.default_rng(0).choice(len(keys), min(a.n, len(keys)), replace=False))]
        ref = {(s["session"], s["sent"]): s.get("ref_en") for s in sents}
        src = {k: CAS.gold_text(words[k]) for k in keys}
        use_da = all(ref.get(k) for k in keys)
        if use_da and da is None:
            da = comet("Unbabel/wmt22-comet-da")
        sc = {}
        for c in cols:
            data = [{"src": src[k], "mt": out[k][c] or "", **({"ref": ref[k]} if use_da else {})} for k in keys]
            sc[c] = {"kiwi": np.array(kiwi.predict(data, batch_size=a.bs, gpus=1, progress_bar=False).scores)}
            if use_da:
                sc[c]["da"] = np.array(da.predict(data, batch_size=a.bs, gpus=1, progress_bar=False).scores)
            print(f"{corpus} {c}: kiwi={sc[c]['kiwi'].mean():.4f}" + (f" da={sc[c]['da'].mean():.4f}" if use_da else ""),
                  flush=True)
        res = {"n": len(keys), "arms": {}}
        rng = np.random.default_rng(1)
        boot = [rng.integers(0, len(keys), len(keys)) for _ in range(2000)]
        for c in cols:
            r = {m: float(v.mean()) for m, v in sc[c].items()}
            b = baseline(c)
            if b in sc:
                r["baseline"] = b
                for m in sc[c]:
                    dlt = sc[c][m] - sc[b][m]
                    bs = [dlt[i].mean() for i in boot]
                    r[f"delta_{m}"] = float(dlt.mean())
                    r[f"ci_{m}"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            res["arms"][c] = r
        rep["results"][corpus] = res
        for c, r in res["arms"].items():
            if "baseline" in r:
                print(f"  {corpus:16s} {c:24s} " + " ".join(
                    f"d{m}={r[f'delta_{m}']:+.4f} [{r[f'ci_{m}'][0]:+.4f},{r[f'ci_{m}'][1]:+.4f}]" for m in sc[c]))
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"quality_{a.tag}_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    f.write_text(json.dumps(rep, indent=1))
    print("wrote", f.relative_to(REPO))
    return 0


if __name__ == "__main__":
    sys.exit(main())
