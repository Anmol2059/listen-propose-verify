#!/bin/bash
# exp63 reviewer baseline: spot-then-prompt for one Whisper listener on the three corpora
cd /autofs/thau08a/aguragain/TFM 2>/dev/null || cd /mnt/thau08a/aguragain/TFM
L=$1
export HF_HUB_OFFLINE=1
if [ -d /mnt/thau08a/aguragain/hf_cache/hub ]; then export HF_HUB_CACHE=/mnt/thau08a/aguragain/hf_cache/hub; else export HF_HUB_CACHE=/autofs/thau08a/aguragain/hf_cache/hub; fi
for C in epic europarlst_full covost2_all; do
  echo "== $(date) $L $C"
  venv/bin/python experiments/exp63_lpv/spot_prompt.py --corpus $C --listener $L || exit 1
done
echo "== $(date) spot-prompt $L finished"
touch experiments/exp63_lpv/logs/done_spotprompt_$L
