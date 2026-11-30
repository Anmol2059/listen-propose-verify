"""exp63: score a bias_lpv<listener>_<tag> file with exp61 evaluate.score (term_domain units; asr arms only).

    venv/bin/python experiments/exp63_lpv/quick_eval.py --corpus epic --listener base --tag calgrid --docs cal
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lpv_core  # noqa: E402,F401
from evaluate import score  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--corpus", required=True)
ap.add_argument("--listener", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--docs", default="eval")
ap.add_argument("--json", default="")
a = ap.parse_args()
r = score(a.corpus, a.tag, a.docs, effects=False, systems=(f"lpv{a.listener}",))
print(f"{a.corpus} {a.listener} {a.tag} docs={a.docs} units={r['n_units']} sents={r['n_sent']}")
print(f"{'arm':28s} {'loss':>6s} {'orth':>6s} {'d_ex':>6s} {'d_or':>6s} {'resc':>6s} {'harm':>6s} {'p':>8s} {'WER':>6s}")
for c, x in r["arms"].items():
    print(f"{c.split(':')[1]:28s} {100*x['loss']:6.2f} {100*x.get('loss_orth', float('nan')):6.2f} "
          f"{100*x.get('delta', 0):6.2f} {100*x.get('delta_orth', 0):6.2f} {100*x.get('rescue', 0):6.1f} "
          f"{100*x.get('harm', 0):6.2f} {x.get('mcnemar_p', 1):8.2g} {100*x['wer']:6.2f}")
if a.json:
    Path(a.json).write_text(json.dumps(r, indent=1))
