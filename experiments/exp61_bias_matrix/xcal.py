"""exp61 -- calibration-transfer check (reviewer: "why calibrate only on 20 EPIC speeches?").

The bias weight was chosen once on 20 EPIC speeches and transferred to Europarl-ST and CoVoST. Here the SAME
rule (choose_w.py: largest drop in domain-term loss none -> oracle; Spanish side WER rise <= 1 pt; English side
no degeneration) is applied on 20 random documents of each other corpus (common.select_docs 'xcal', seed 2026;
tags xcal_w<w>, Whisper large-v3 and NLLB on asr_none). If the weight it picks equals the EPIC choice
(whisper:asr 2, nllb:mt 1), or the term-loss drop at the EPIC weight is within the CI of the best one, the
transfer is supported. Writes results/xcal_<corpus>.json.

    venv/bin/python experiments/exp61_bias_matrix/xcal.py europarlst_full covost2_all
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from choose_w import WS, degenerate  # noqa: E402
from common import REPO, corpus_dir, resume  # noqa: E402
from evaluate import score  # noqa: E402

SIDES = {"whisper:asr": ("whisper:asr_none", "whisper:asr_oracle"),
         "nllb:mt": ("nllb:mt_none", "nllb:mt_mt_oracle")}


def main() -> int:
    epic = json.loads((REPO / "experiments/exp61_bias_matrix/results/chosen_w.json").read_text())["chosen"]
    for corpus in sys.argv[1:]:
        d = corpus_dir(corpus)
        table = {}
        for w in WS:
            r = score(corpus, f"xcal_w{w}", "xcal", effects=False)
            if not r:
                continue
            rows = {}
            for sname in ("whisper", "nllb"):
                f = d / f"bias_{sname}_xcal_w{w}.jsonl"
                if f.exists():
                    for k, x in resume(f).items():
                        rows.setdefault(k, {}).update({f"{sname}:{c}": v for c, v in x.items()})
            for side, (b, c) in SIDES.items():
                if c not in r["arms"] or b not in r["arms"]:
                    continue
                x, y = r["arms"][b], r["arms"][c]
                e = {"gain": x["loss"] - y["loss"], "loss_none": x["loss"], "loss_bias": y["loss"], "n": y["n"],
                     "harm": y.get("harm"), "rescue": y.get("rescue"), "p": y.get("mcnemar_p"),
                     "delta_ci": y.get("delta_ci"), "gain_orth": -y.get("delta_orth", 0.0) if "delta_orth" in y else None}
                if "wer" in y:
                    e["dwer"] = y["wer"] - x["wer"]
                    e["ok"] = e["dwer"] <= 0.01
                else:
                    rb, lb = degenerate([v[b] for v in rows.values() if v.get(b)])
                    rc, lc = degenerate([v[c] for v in rows.values() if v.get(c)])
                    e.update({"len_ratio": lc / max(1, lb), "rep_none": rb, "rep_bias": rc})
                    e["ok"] = 0.9 <= e["len_ratio"] <= 1.15 and rc - rb <= 0.01
                table.setdefault(side, {})[w] = e
        chosen = {}
        for side, ws in table.items():
            ok = [(e["gain"], -w, w) for w, e in ws.items() if e["ok"]]
            chosen[side] = max(ok)[2] if ok else min(ws)
            print(corpus, side, {w: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items()
                                     if k in ("gain", "dwer", "len_ratio", "rep_bias", "harm", "ok", "n")}
                                 for w, e in ws.items()},
                  f"-> w = {chosen[side]} (EPIC: {epic.get(side)})", flush=True)
        out = REPO / f"experiments/exp61_bias_matrix/results/xcal_{corpus}.json"
        out.write_text(json.dumps({"rule": "choose_w.py, same constraints", "docs": "select_docs xcal (20, seed 2026)",
                                   "table": table, "chosen": chosen, "epic_chosen": epic}, indent=1))
        print("wrote", out.relative_to(REPO))
    return 0


if __name__ == "__main__":
    sys.exit(main())
