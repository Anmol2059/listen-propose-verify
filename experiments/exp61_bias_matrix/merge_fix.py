"""exp61 -- merge a partial rerun (tag mainfix) into the main bias files.

Fix of 2026-11-25: the LLM-proposal glossary was rebuilt (snake_case read as
spaces), so every column built from the llm or fused glossaries is stale.
For one system and corpus this
  1. backs the main file up once as bias_<sys>_<tag>.prefix.jsonl (.pre<fix> for another rerun),
  2. drops every stale column (name ending in _llm or _fused, incl. nglos_*),
  3. adds every column of bias_<sys>_<fix>.jsonl (all of them are recomputed),
     filling a null (document with an empty glossary, no none arm in the rerun)
     from the run's own no-bias column (asr_none / st_none),
and refuses if the rerun does not cover every sentence of the main file.
Also used to ADD an arm (the preparation glossary: --fix prep --stale '_prep$').

    venv/bin/python experiments/exp61_bias_matrix/merge_fix.py --corpus epic --system whisper
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import corpus_dir, resume  # noqa: E402



def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--system", required=True, choices=["whisper", "seamless", "nllb", "llm", "whisperbase", "nllbbase", "llmbase"])
    ap.add_argument("--tag", default="main")
    ap.add_argument("--fix", default="mainfix")
    ap.add_argument("--stale", default=r"_(llm|fused)$",
                    help="columns of the main file to drop first (prep run: _prep$, an added arm)")
    a = ap.parse_args()
    STALE = re.compile(a.stale)
    d = corpus_dir(a.corpus)
    main_f = d / f"bias_{a.system}_{a.tag}.jsonl"
    fix = resume(d / f"bias_{a.system}_{a.fix}.jsonl")
    rows = [json.loads(l) for l in main_f.open()]
    keys = [(r["session"], r["sent"]) for r in rows]
    miss = [k for k in keys if k not in fix]
    if miss:
        print(f"REFUSE {a.system} {a.corpus}: rerun lacks {len(miss)} of {len(keys)} sentences", flush=True)
        return 1
    bak = d / f"bias_{a.system}_{a.tag}.{'prefix' if a.fix == 'mainfix' else 'pre' + a.fix}.jsonl"
    if not bak.exists():
        shutil.copy(main_f, bak)
    cols = [c for c in next(iter(fix.values())) if c not in ("session", "sent", "doc")]
    dropped, filled = set(), 0
    out = []
    for r, k in zip(rows, keys):
        for c in [c for c in r if STALE.search(c)]:
            dropped.add(c)
            del r[c]
        for c in cols:
            v = fix[k][c]
            if v is None:
                side = c.split("_")[0]
                v = r[f"{side}_none"]
                filled += 1
            r[c] = v
        out.append(json.dumps(r, ensure_ascii=False))
    tmp = main_f.with_suffix(".tmp")
    tmp.write_text("\n".join(out) + "\n")
    tmp.replace(main_f)
    print(f"{a.system} {a.corpus}: {len(rows)} rows; dropped {sorted(dropped)}; set {cols}; "
          f"nulls filled from none {filled}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
