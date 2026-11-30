#!/bin/sh
# Overnight (2026-11-25): translation-quality cost of glossary injection (exp61 quality.py, COMET-Kiwi/DA),
# on the FINAL merged main files -> waits for the main evaluation, then for a GPU with 12 GB free for 10 min.
cd /mnt/thau08a/aguragain/TFM
PY=venv/bin/python
export HF_HUB_CACHE=/mnt/thau08a/aguragain/hf_cache/hub HF_HUB_OFFLINE=1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=experiments/exp59_journal_scale/logs; B=experiments/exp61_bias_matrix
step() { echo "$(date '+%F %T') $*" >> $L/night_master.log; }
waitf() { while [ ! -f "$1" ]; do sleep 60; done; }
free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $1 | tr -d ' '; }
waitf $L/done_prep_bias; waitf $L/done_small_bias
g=""; ok0=0; ok1=0
while [ -z "$g" ]; do
  [ "$(free 0)" -ge 12000 ] && ok0=$((ok0 + 1)) || ok0=0
  [ "$(free 1)" -ge 12000 ] && ok1=$((ok1 + 1)) || ok1=0
  [ $ok1 -ge 10 ] && g=1
  [ -z "$g" ] && [ $ok0 -ge 10 ] && g=0
  sleep 60
done
step "quality (COMET) start on gpu $g"
CUDA_VISIBLE_DEVICES=$g $PY $B/quality.py --tag main --n 1500 > $L/night_quality.log 2>&1 &&
  touch $L/done_night_quality && step "quality (COMET) done" || step "FAILED quality"
