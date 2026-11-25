"""exp60 -- English forms for every glossary entry (oracle / SUGD / LLM lists).

The ST-side bias needs an English form per glossary entry. As for the units,
it is the isolated NLLB-200-3.3B translation (beam 5), added to the shared
cache data/journal/term_en.json (same function as exp51 --terms, file lock).

    CUDA_VISIBLE_DEVICES=0 venv/bin/python experiments/exp60_journal_terms/gloss_en.py epic europarlst_full covost2_all
"""
from __future__ import annotations

import fcntl
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
J = REPO / "data/journal"


def main() -> int:
    spec = importlib.util.spec_from_file_location("cas51", REPO / "experiments/exp51_journal_cascade/run.py")
    cas = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cas)
    want = set()
    for corpus in sys.argv[1:] or ["epic", "europarlst_full", "covost2_all"]:
        d = J if corpus == "epic" else J / corpus
        for src in ("sugd", "llm", "sugd_base", "llm_base", "prep", "prep_base"):  # *_base: Whisper-base (ASR=base)
            f = d / f"glossary_{src}.json"
            if f.exists():
                want |= {t for v in json.loads(f.read_text()).values() for t in v}
    with open("/tmp/term_en.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        tf = J / "term_en.json"
        cache = json.loads(tf.read_text())
        todo = sorted(want - set(cache))
        print(f"glossary entries {len(want)}, to translate {len(todo)}", flush=True)
        if todo:
            mt = cas.NLLB("cuda")
            for i in range(0, len(todo), 64):
                b = todo[i:i + 64]
                cache.update(dict(zip(b, mt(b, bs=64))))
                if i % 1280 == 0:
                    tf.write_text(json.dumps(cache, ensure_ascii=False))
                    print(f"  {i}/{len(todo)}", flush=True)
            tf.write_text(json.dumps(cache, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
