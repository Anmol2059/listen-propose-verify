#!/bin/sh
# Overnight queue on thau06 (2026-11-25 night) -- LLM translation size ladder.
# Qwen2.5 1.5B / 3B / 7B (+ the existing 14B) translate the Whisper large-v3 transcript (asr_none, tag main)
# with no glossary, the oracle glossary, the selected realistic source and the prep glossary
# (llm_mt.py LLM=<size>, files bias_llm<size>_night.jsonl). Question: does glossary prompting help small
# LLMs as much as the 14B (oracle rescue 63%)? Never competes with thau06_prep.sh: each job waits until its
# GPU has enough free memory for 10 consecutive minutes. Markers logs/done_night_llm_<size>_<corpus>.
cd /autofs/thau08a/aguragain/TFM
PY=/autofs/thau08a/aguragain/TFM/venv/bin/python
export HF_HUB_CACHE=/autofs/thau08a/aguragain/hf_cache/hub HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=experiments/exp59_journal_scale/logs; B=experiments/exp61_bias_matrix
step() { echo "$(date '+%F %T') thau06 $*" >> $L/night_master.log; }
waitf() { while [ ! -f "$1" ]; do sleep 60; done; }
gate() {
  ok=0
  while [ $ok -lt 10 ]; do
    f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $1 | tr -d ' ')
    if [ "${f:-0}" -ge "$2" ]; then ok=$((ok + 1)); else ok=0; fi
    sleep 60
  done
}
SRC=$($PY -c "import json;print(json.load(open('$B/results/chosen_w.json'))['source'])")
q() {  # $1 size, $2 corpus, $3 gpu, $4 MB free needed
  [ -f $L/done_night_llm_$1_$2 ] && return 0
  [ $1 = 1.5b ] || waitf $L/done_night_download
  gate $3 $4
  step "qwen $1 $2 start (gpu $3)"
  LLM=$1 CUDA_VISIBLE_DEVICES=$3 $PY $B/llm_mt.py --corpus $2 --arms none,oracle,$SRC,prep --asr-tag main \
      --tag night --bs 8 > $L/night_llm_$1_$2.log 2>&1 &&
    touch $L/done_night_llm_$1_$2 && step "qwen $1 $2 done" || step "FAILED qwen $1 $2"
}
step "start (source $SRC)"
# GPU0 has ~15 GB headroom next to the Qwen-14B-on-base runs: the two small models fit now
( q 1.5b epic 0 12000; q 3b epic 0 12000; q 1.5b europarlst_full 0 12000; q 3b europarlst_full 0 12000 ) &
# 7B needs ~20 GB: waits until a GPU's main-chain work is over
( q 7b epic 0 26000; q 7b europarlst_full 0 26000; q 7b covost2_all 0 26000 ) &
( q 1.5b covost2_all 1 14000; q 3b covost2_all 1 14000 ) &
wait
step "ALL DONE"
