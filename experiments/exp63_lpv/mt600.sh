#!/bin/bash
# small-MT check: NLLB-600M on the LPV outputs (main arms and the realistic arm) of every finished listener
cd /autofs/thau08a/aguragain/TFM 2>/dev/null || cd /mnt/thau08a/aguragain/TFM
export HF_HUB_OFFLINE=1
if [ -d /mnt/thau08a/aguragain/hf_cache/hub ]; then export HF_HUB_CACHE=/mnt/thau08a/aguragain/hf_cache/hub; else export HF_HUB_CACHE=/autofs/thau08a/aguragain/hf_cache/hub; fi
for L in ${LISTENERS:-base small ctc300 granite}; do for T in lpv real; do for C in epic europarlst_full covost2_all; do
  [ -f data/journal/$([ $C = epic ] || echo $C/)bias_lpv${L}_$T.jsonl ] || continue
  echo "== $(date) $L $T $C"; venv/bin/python experiments/exp63_lpv/lpv_mt.py --corpus $C --listener $L --tag $T --small --bs 48 || exit 1
done; done; done
touch experiments/exp63_lpv/logs/done_mt600${DONE_SFX}
