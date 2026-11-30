#!/bin/sh
# Overnight queue on thau08 (2026-11-25 night) -- model-size ladder + reviewer checks.
# Never competes with the main chains (master_fix / master_small / master_prep): every GPU job first waits
# until its GPU has enough FREE memory for 10 consecutive minutes, and only small models run here.
#   W  Whisper small / medium / large-v3-turbo, decoder prompt with the ORACLE glossary vs no prompt
#      (same file carries its own asr_none) -> how much of each size's gap to large-v3 the glossary closes
#   E3 cross-corpus prediction (exp55 predict.py) on the WHOLE sets, term_domain, exact + judged labels
#   EV evaluate.py --tag night per (system, corpus) as soon as its run is done (incl. Qwen ladder from thau06)
# Log logs/night_master.log; summary logs/night_summary.txt; markers logs/done_night_*.
cd /mnt/thau08a/aguragain/TFM
PY=venv/bin/python
export HF_HUB_CACHE=/mnt/thau08a/aguragain/hf_cache/hub HF_HUB_OFFLINE=1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=experiments/exp59_journal_scale/logs; B=experiments/exp61_bias_matrix
step() { echo "$(date '+%F %T') $*" >> $L/night_master.log; }
waitf() { while [ ! -f "$1" ]; do sleep 60; done; }
gate() {  # $1 gpu index, $2 MB free needed for 10 consecutive minutes
  ok=0
  while [ $ok -lt 10 ]; do
    f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $1 | tr -d ' ')
    if [ "${f:-0}" -ge "$2" ]; then ok=$((ok + 1)); else ok=0; fi
    sleep 60
  done
}
wl() {  # $1 whisper size, $2 corpus, $3 gpu
  gate $3 14000
  step "whisper $1 prompt $2 start (gpu $3)"
  ASR=$1 CUDA_VISIBLE_DEVICES=$3 $PY $B/whisper_bias.py --corpus $2 --docs eval --w 0 --mode prompt \
      --arms none,oracle --tag night --bs 8 > $L/night_whisper_$1_$2.log 2>&1 &&
    touch $L/done_night_whisper_$1_$2 && step "whisper $1 prompt $2 done" || step "FAILED whisper $1 $2"
}
ev() {  # $1 system, $2 corpus, $3 marker
  waitf $3
  $PY $B/evaluate.py --tag night --systems $1 --corpora $2 > $L/night_eval_$1_$2.log 2>&1 &&
    { step "eval $1 $2 done"
      { echo "== $1 $2 ($(date '+%F %T'))"; grep -E "^   $1:" $L/night_eval_$1_$2.log | grep -E "_(none|oracle|fused|prep) "; } >> $L/night_summary.txt; } ||
    step "FAILED eval $1 $2"
}
step "start"
( waitf $L/done_orth
  for k in gbm lr; do
    TERMDEF=term_domain $PY experiments/exp55_journal_crosscorpus/predict.py --model large-v3 --kind $k \
        > $L/night_e3_$k.log 2>&1 && step "E3 cross-corpus $k done" || step "FAILED E3 $k"
  done; touch $L/done_night_e3 ) &
( wl small epic 1; wl medium epic 1; wl large-v3-turbo epic 1; wl medium europarlst_full 1 ) &
( wl small europarlst_full 0; wl small covost2_all 0 ) &
for s in small medium large-v3-turbo; do ( ev whisper${s}prompt epic $L/done_night_whisper_${s}_epic ) & done
( ev whispersmallprompt europarlst_full $L/done_night_whisper_small_europarlst_full ) &
( ev whispermediumprompt europarlst_full $L/done_night_whisper_medium_europarlst_full ) &
( ev whispersmallprompt covost2_all $L/done_night_whisper_small_covost2_all ) &
for s in 1.5b 3b 7b; do
  for c in epic europarlst_full covost2_all; do ( ev llm$s $c $L/done_night_llm_${s}_$c ) & done
done
wait
step "ALL DONE"
