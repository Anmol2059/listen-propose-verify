#!/bin/bash
# exp63 memory ablations for one listener on all three corpora (evaluation documents).
#   CUDA_VISIBLE_DEVICES=0 nohup experiments/exp63_lpv/mem_chain.sh base > experiments/exp63_lpv/logs/mem_base.log 2>&1 &
cd /autofs/thau08a/aguragain/TFM 2>/dev/null || cd /mnt/thau08a/aguragain/TFM
L=$1
export HF_HUB_OFFLINE=1
if [ -d /mnt/thau08a/aguragain/hf_cache/hub ]; then export HF_HUB_CACHE=/mnt/thau08a/aguragain/hf_cache/hub; else export HF_HUB_CACHE=/autofs/thau08a/aguragain/hf_cache/hub; fi
for C in ${CORPORA:-epic europarlst_full covost2_all}; do
  echo "== $(date) $L $C"
  venv/bin/python experiments/exp63_lpv/trace_mem.py --corpus $C --listener $L || exit 1
done
echo "== $(date) mem $L finished"
touch experiments/exp63_lpv/logs/done_mem_$L
