#!/bin/sh
# thau06 part of master_small.sh: Qwen2.5-14B glossary-prompted MT on the Whisper-base transcripts
# (arms none, oracle, base's realistic source), after thau06's large-v3 jobs (fix chain + CoVoST Qwen) are done.
cd /autofs/thau08a/aguragain/TFM
PY=/autofs/thau08a/aguragain/TFM/venv/bin/python
export HF_HUB_CACHE=/autofs/thau08a/aguragain/hf_cache/hub HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 ASR=base
L=experiments/exp59_journal_scale/logs; B=experiments/exp61_bias_matrix
step() { echo "$(date '+%F %T') thau06 $*" >> $L/small_master.log; }
waitf() { while [ ! -f "$1" ]; do sleep 60; done; }
waitf $L/done_v4_llm_all; waitf $L/done_fix_llm_europarlst_full; waitf $L/done_fix_seamless_covost2_all
( for c in epic covost2_all; do
    waitf $L/done_small_whisper_$c
    CUDA_VISIBLE_DEVICES=0 $PY $B/llm_mt.py --corpus $c --tag main > $L/small_llm_$c.log 2>&1 && touch $L/done_small_llm_$c &&
    step "qwen on base $c done"
  done ) &
( waitf $L/done_small_whisper_europarlst_full
  CUDA_VISIBLE_DEVICES=1 $PY $B/llm_mt.py --corpus europarlst_full --tag main > $L/small_llm_europarlst_full.log 2>&1 &&
  touch $L/done_small_llm_europarlst_full && step "qwen on base europarlst_full done" ) &
wait
[ -f $L/done_small_llm_epic ] && [ -f $L/done_small_llm_covost2_all ] && [ -f $L/done_small_llm_europarlst_full ] &&
  touch $L/done_small_llm_all
step "ALL DONE"
