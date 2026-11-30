#!/bin/bash
cd /mnt/thau08a/aguragain/TFM
export HF_HUB_OFFLINE=1 HF_HUB_CACHE=/mnt/thau08a/aguragain/hf_cache/hub
for L in base small ctc300 granite; do for C in epic europarlst_full covost2_all; do
  echo "== $(date) $L $C"; venv/bin/python experiments/exp63_lpv/lpv_mt.py --corpus $C --listener $L --tag real || exit 1
done; done
touch experiments/exp63_lpv/logs/done_mt_real
