#!/bin/sh
# Fix chain of 2026-11-25 (thau06), companion of master_fix.sh: SeamlessM4T and Qwen14B columns built
# from the realistic source (chosen again after the LLM-glossary fix) are redone under tag mainfix and
# merged into tag main. GPU0: Seamless (small; shares the GPU with the running Qwen14B main loop of
# thau06_v4.sh). GPU1: Qwen14B for EPIC and Europarl-ST (CoVoST Qwen runs in thau06_v4.sh with tag main).
cd /autofs/thau08a/aguragain/TFM
PY=/autofs/thau08a/aguragain/TFM/venv/bin/python
export HF_HUB_CACHE=/autofs/thau08a/aguragain/hf_cache/hub HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
L=experiments/exp59_journal_scale/logs; B=experiments/exp61_bias_matrix
step() { echo "$(date '+%F %T') thau06 $*" >> $L/fix_master.log; }
waitf() { while [ ! -f "$1" ]; do sleep 60; done; }
SRC() { $PY -c "import json;print(json.load(open('$B/results/chosen_w.json'))['source'])"; }
W() { $PY -c "import json;print(json.load(open('$B/results/chosen_w.json'))['chosen']['$1'])"; }
waitf $L/done_fix_src
S=$(SRC)
( for c in epic europarlst_full covost2_all; do
    CUDA_VISIBLE_DEVICES=0 $PY $B/seamless_bias.py --corpus $c --docs eval --w $(W seamless:asr) --w-st $(W seamless:st) \
        --arms $S --st-arms $S --tag mainfix > $L/fix_seamless_$c.log 2>&1 &&
    $PY $B/merge_fix.py --corpus $c --system seamless >> $L/fix_merge.log 2>&1 && touch $L/done_fix_seamless_$c &&
    step "seamless $c fixed"
  done ) &
( CUDA_VISIBLE_DEVICES=1 $PY $B/llm_mt.py --corpus epic --arms $S --asr-tag main --tag mainfix > $L/fix_llm_epic.log 2>&1 &&
  $PY $B/merge_fix.py --corpus epic --system llm >> $L/fix_merge.log 2>&1 && touch $L/done_fix_llm_epic && step "llm epic fixed"
  CUDA_VISIBLE_DEVICES=1 $PY $B/llm_mt.py --corpus europarlst_full --arms $S --asr-tag main --tag mainfix > $L/fix_llm_europarlst_full.log 2>&1 &&
  waitf $L/v4_llm_covost2_all.log &&   # thau06_v4.sh has finished the Europarl-ST main Qwen run
  $PY $B/merge_fix.py --corpus europarlst_full --system llm >> $L/fix_merge.log 2>&1 && touch $L/done_fix_llm_europarlst_full &&
  step "llm europarlst_full fixed" ) &
wait
step "ALL DONE"
