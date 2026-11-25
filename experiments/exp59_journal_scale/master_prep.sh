#!/bin/sh
# Preparation-glossary chain (2026-11-25, thau08): the statistical preparation glossary (exp60 prep_terms.py:
# keyness candidates of the OTHER sittings' records, retrieved by fuzzy match to the first pass; retrieval rule
# chosen on the 20 calibration speeches, pooled over both recognisers; leave-out unit = sitting day) as one
# more realistic arm, for both recognisers and every system.
# Runs go to tag prep and are merged into tag main (merge_fix.py --fix prep --stale '_prep$', backup
# *.preprep.jsonl), each merge only AFTER the fix chain has finished writing the same file.
#   lane A (GPU1): Whisper large-v3 prep -> NLLB prep (MT side + ASR-prep transcripts)
#   lane B (GPU0): Whisper base prep -> NLLB-on-base prep
#   lane P (GPU1) / P0 (GPU0): Whisper decoder-PROMPT arms (oracle, selected source, prep), large-v3 / base
#   lane Z       : evaluation once everything (also thau06_prep.sh: Seamless prep, Qwen prep, Qwen on base) is in
# Log logs/prep_master.log, markers logs/done_prep_*.
cd /mnt/thau08a/aguragain/TFM
PY=venv/bin/python
export HF_HUB_CACHE=/mnt/thau08a/aguragain/hf_cache/hub HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
L=experiments/exp59_journal_scale/logs; B=experiments/exp61_bias_matrix; T=experiments/exp60_journal_terms
step() { echo "$(date '+%F %T') $*" >> $L/prep_master.log; }
waitf() { while [ ! -f "$1" ]; do sleep 60; done; }
W() { $PY -c "import json;print(json.load(open('$B/results/chosen_w$2.json'))['chosen']['$1'])"; }
merge() { $PY $B/merge_fix.py --corpus $1 --system $2 --fix prep --stale '_prep$' >> $L/prep_merge.log 2>&1; }
step "start"
# 0. English forms of the new entries (NLLB, shared cache) + discovery evaluation with prep, both recognisers
CUDA_VISIBLE_DEVICES=1 $PY $T/gloss_en.py epic europarlst_full covost2_all > $L/prep_gloss_en.log 2>&1 &&
  touch $L/done_prep_terms && step "prep English forms done" || { step "FAILED gloss_en"; exit 1; }
( for td in term_domain rare_main; do
    $PY $T/disc_eval.py --termdef $td > $L/prep_disc_eval_$td.log 2>&1
    ASR=base $PY $T/disc_eval.py --termdef $td > $L/prep_disc_eval_base_$td.log 2>&1
  done; step "disc_eval with prep done (large-v3 + base; term_domain + rare_main)" ) &
SRC() { $PY -c "import json;print(json.load(open('$B/results/chosen_w$1.json'))['source'])"; }
# lanes P / P0: Whisper decoder prompt (no w); baseline = asr_none of the plain run
( for c in epic europarlst_full covost2_all; do
    CUDA_VISIBLE_DEVICES=1 $PY $B/whisper_bias.py --corpus $c --docs eval --w 0 --mode prompt --arms oracle,$(SRC),prep \
        --tag main > $L/prompt_whisper_$c.log 2>&1 && touch $L/done_prompt_whisper_$c && step "whisper prompt $c done"
  done ) &
( for c in epic europarlst_full covost2_all; do
    ASR=base CUDA_VISIBLE_DEVICES=0 $PY $B/whisper_bias.py --corpus $c --docs eval --w 0 --mode prompt --arms oracle,$(SRC _base),prep \
        --tag main > $L/prompt_whisperbase_$c.log 2>&1 && touch $L/done_prompt_whisperbase_$c && step "whisper-base prompt $c done"
  done ) &

# lane A (GPU1)
( for c in epic europarlst_full covost2_all; do
    CUDA_VISIBLE_DEVICES=1 $PY $B/whisper_bias.py --corpus $c --docs eval --w $(W whisper:asr) --arms prep \
        --tag prep > $L/prep_whisper_$c.log 2>&1 || { step "FAILED whisper prep $c"; continue; }
    if [ $c = covost2_all ]; then waitf $L/done_v4_whisper_covost2_all; else waitf $L/done_fix_whisper_$c; fi
    merge $c whisper && touch $L/done_prep_whisper_$c && step "whisper prep $c merged"
  done
  for c in epic europarlst_full covost2_all; do
    [ -f $L/done_prep_whisper_$c ] || continue
    if [ $c = covost2_all ]; then waitf $L/done_v4_nllb_covost2_all; fi   # mt_none/mtg_none come from tag main
    CUDA_VISIBLE_DEVICES=1 $PY $B/nllb_bias.py --corpus $c --w $(W nllb:mt) --mt-arms prep --asr-tag main \
        --asr-arms prep --base-tag main --tag prep > $L/prep_nllb_$c.log 2>&1 || { step "FAILED nllb prep $c"; continue; }
    if [ $c != covost2_all ]; then waitf $L/done_fix_nllb_$c; fi
    merge $c nllb && touch $L/done_prep_nllb_$c && step "nllb prep $c merged"
  done ) &

# lane B (GPU0): Whisper base (master_small.sh writes bias_whisperbase_main / bias_nllbbase_main)
( for c in epic europarlst_full covost2_all; do
    waitf $L/done_small_whisper_$c
    ASR=base CUDA_VISIBLE_DEVICES=0 $PY $B/whisper_bias.py --corpus $c --docs eval --w $(W whisper:asr _base) --arms prep \
        --tag prep > $L/prep_whisperbase_$c.log 2>&1 &&
    merge $c whisperbase && touch $L/done_prep_whisperbase_$c && step "whisper-base prep $c merged"
  done
  for c in epic europarlst_full covost2_all; do
    [ -f $L/done_prep_whisperbase_$c ] || continue
    waitf $L/done_small_nllb_$c
    ASR=base CUDA_VISIBLE_DEVICES=0 $PY $B/nllb_bias.py --corpus $c --w $(W nllb:mt) --no-gold --mt-arms prep \
        --asr-tag main --asr-arms prep --base-tag main --tag prep > $L/prep_nllbbase_$c.log 2>&1 &&
    merge $c nllbbase && touch $L/done_prep_nllbbase_$c && step "nllb-on-base prep $c merged"
  done ) &

# lane Z
( for c in epic europarlst_full covost2_all; do
    for s in prep_whisper prep_nllb prep_whisperbase prep_nllbbase prep_seamless prep_llm prompt_whisper prompt_whisperbase; do
      waitf $L/done_${s}_$c; done
  done
  waitf $L/done_small_llm_all; waitf $L/done_v4_bias; waitf $L/done_small_bias
  $PY $B/evaluate.py --tag main > $L/prep_bias_eval.log 2>&1 && touch $L/done_prep_bias && step "evaluation with prep + prompt done"
  for td in term_key rare_main; do   # sensitivity: unverified candidates; corpus-independent rare words
    $PY $B/evaluate.py --tag main --termdef $td > $L/prep_bias_eval_$td.log 2>&1
  done; touch $L/done_prep_bias_sens && step "sensitivity evaluations (term_key, rare_main) done" ) &
wait
step "ALL DONE"
