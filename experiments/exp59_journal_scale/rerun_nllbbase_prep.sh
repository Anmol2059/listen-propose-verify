#!/bin/sh
# 2026-11-26: NLLB-on-base prep Europarl-ST crashed OOM at 02:33 (GPU shared); rerun exactly as master_prep.sh lane.
cd /mnt/thau08a/aguragain/TFM
PY=venv/bin/python
export HF_HUB_CACHE=/mnt/thau08a/aguragain/hf_cache/hub HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=experiments/exp59_journal_scale/logs; B=experiments/exp61_bias_matrix
step() { echo "$(date '+%F %T') $*" >> $L/prep_master.log; }
W() { $PY -c "import json;print(json.load(open('$B/results/chosen_w$2.json'))['chosen']['$1'])"; }
c=europarlst_full
ASR=base CUDA_VISIBLE_DEVICES=0 $PY $B/nllb_bias.py --corpus $c --w $(W nllb:mt) --no-gold --mt-arms prep \
    --asr-tag main --asr-arms prep --base-tag main --tag prep > $L/prep_nllbbase_$c.log 2>&1 &&
  $PY $B/merge_fix.py --corpus $c --system nllbbase --fix prep --stale '_prep$' >> $L/prep_merge.log 2>&1 &&
  touch $L/done_prep_nllbbase_$c && step "nllb-on-base prep $c merged (rerun after OOM)" || step "FAILED rerun nllbbase prep $c"
