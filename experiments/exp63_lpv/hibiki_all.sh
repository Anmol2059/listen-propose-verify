#!/bin/bash
# Hibiki-Zero English text on the three corpora (its own venv), then a done flag
cd /autofs/thau08a/aguragain/TFM 2>/dev/null || cd /mnt/thau08a/aguragain/TFM
V=/autofs/thau08a/aguragain/hibiki_venv; [ -d $V ] || V=/mnt/thau08a/aguragain/hibiki_venv
export HF_HUB_OFFLINE=1 HF_HUB_CACHE=$(dirname $V)/hf_cache/hub TORCHDYNAMO_DISABLE=1 NO_TORCH_COMPILE=1
for C in epic europarlst_full covost2_all; do
  echo "== $(date) $C"; $V/bin/python experiments/exp63_lpv/hibiki_run.py --corpus $C --bs 16 || exit 1
done
touch experiments/exp63_lpv/logs/done_hibiki
