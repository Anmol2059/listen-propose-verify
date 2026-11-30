#!/bin/bash
# exp63 reviewer check: reference-free memory (recognizer transcripts of earlier days) for one listener, 3 corpora
cd /autofs/thau08a/aguragain/TFM 2>/dev/null || cd /mnt/thau08a/aguragain/TFM
L=$1
export HF_HUB_OFFLINE=1
if [ -d /mnt/thau08a/aguragain/hf_cache/hub ]; then export HF_HUB_CACHE=/mnt/thau08a/aguragain/hf_cache/hub; else export HF_HUB_CACHE=/autofs/thau08a/aguragain/hf_cache/hub; fi
for C in epic europarlst_full covost2_all; do
  echo "== $(date) $L $C"
  venv/bin/python experiments/exp63_lpv/trace_asrmem.py --corpus $C --listener $L || exit 1
done
echo "== $(date) asr memory $L finished"
touch experiments/exp63_lpv/logs/done_asrmem_$L
