#!/bin/sh
# thau06 part of the preparation-glossary chain (master_prep.sh); REPLACES thau06_small.sh (killed while it
# was still waiting): Qwen2.5-14B on the Whisper-base transcripts now also gets the prep arm in the same pass.
#   GPU1 (after the Qwen fix run on Europarl-ST, PID 1557116, exits):
#        Qwen prep on large-v3 transcripts EPIC, Europarl-ST; Qwen on base Europarl-ST (none,oracle,<base src>,prep);
#        Qwen prep on large-v3 CoVoST.  In parallel: SeamlessM4T prep (ASR + ST side), every corpus.
#   GPU0 (after thau06_v4.sh's CoVoST Qwen main run, done_v4_llm_all): Qwen on base EPIC, CoVoST.
# Merges into tag main only after the fix chain is done with the same file.
cd /autofs/thau08a/aguragain/TFM
PY=/autofs/thau08a/aguragain/TFM/venv/bin/python
export HF_HUB_CACHE=/autofs/thau08a/aguragain/hf_cache/hub HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
L=experiments/exp59_journal_scale/logs; B=experiments/exp61_bias_matrix
step() { echo "$(date '+%F %T') thau06 $*" >> $L/prep_master.log; }
waitf() { while [ ! -f "$1" ]; do sleep 60; done; }
W() { $PY -c "import json;print(json.load(open('$B/results/chosen_w.json'))['chosen']['$1'])"; }
SB=$($PY -c "import json;print(json.load(open('$B/results/chosen_w_base.json'))['source'])")
merge() { $PY $B/merge_fix.py --corpus $1 --system $2 --fix prep --stale '_prep$' >> $L/prep_merge.log 2>&1; }
fixmark() { case $1 in covost2_all) echo $L/done_v4_llm_all;; *) echo $L/done_fix_llm_$1;; esac; }
qprep() {  # $1 corpus, $2 gpu: Qwen prep arm on the large-v3 transcripts, merge later
  CUDA_VISIBLE_DEVICES=$2 $PY $B/llm_mt.py --corpus $1 --arms prep --asr-tag main --tag prep > $L/prep_llm_$1.log 2>&1 ||
    { step "FAILED qwen prep $1"; return 1; }
  ( waitf $(fixmark $1); merge $1 llm && touch $L/done_prep_llm_$1 && step "qwen prep $1 merged" ) &   # merge only
}
qbase() {  # $1 corpus, $2 gpu: Qwen on the Whisper-base transcripts, all its arms + prep (tag main)
  waitf $L/done_small_whisper_$1
  ASR=base CUDA_VISIBLE_DEVICES=$2 $PY $B/llm_mt.py --corpus $1 --arms none,oracle,$SB,prep --tag main \
      > $L/small_llm_$1.log 2>&1 && touch $L/done_small_llm_$1 && step "qwen on base $1 done"
}
step "start (base source $SB)"
waitf $L/done_prep_terms
while kill -0 1557116 2>/dev/null; do sleep 60; done
( qprep epic 1; qprep europarlst_full 1
  qbase europarlst_full 1
  waitf $L/done_v4_whisper_covost2_all; qprep covost2_all 1
  wait ) &
( for c in epic europarlst_full covost2_all; do
    CUDA_VISIBLE_DEVICES=1 $PY $B/seamless_bias.py --corpus $c --docs eval --w $(W seamless:asr) --w-st $(W seamless:st) \
        --arms prep --st-arms prep --tag prep > $L/prep_seamless_$c.log 2>&1 || { step "FAILED seamless prep $c"; continue; }
    ( waitf $L/done_fix_seamless_$c; merge $c seamless && touch $L/done_prep_seamless_$c && step "seamless prep $c merged" ) &
  done; wait ) &
( waitf $L/done_v4_llm_all
  qbase epic 0; qbase covost2_all 0 ) &
wait
[ -f $L/done_small_llm_epic ] && [ -f $L/done_small_llm_covost2_all ] && [ -f $L/done_small_llm_europarlst_full ] &&
  touch $L/done_small_llm_all
step "ALL DONE"
