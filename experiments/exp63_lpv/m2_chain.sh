#!/bin/bash
# exp63 reviewer pass: junk-memory and label-free causal controls (trace_mem2.py), one GPU per chain
# usage: m2_chain.sh <gpu> <corpus:listener> ...
cd /mnt/thau08a/aguragain/TFM
export HF_HUB_CACHE=/mnt/thau08a/aguragain/hf_cache/hub HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$1
shift
for job in "$@"; do
  c=${job%%:*}; l=${job##*:}
  venv/bin/python experiments/exp63_lpv/trace_mem2.py --corpus $c --listener $l > experiments/exp63_lpv/logs/m2_${c}_${l}.log 2>&1
done
