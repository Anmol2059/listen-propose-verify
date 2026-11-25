#!/bin/sh
# Fix chain of 2026-11-25 (thau08): the LLM-proposal glossary was rebuilt (snake_case -> spaces,
# exp60 llm_terms.clean), so the llm and fused glossaries, the realistic-source choice and every
# bias column built from them are redone. Unchanged arms (none, oracle, sugd, tfidf) are kept.
# Reruns go to tag mainfix and are merged into tag main by exp61 merge_fix.py (backs up *.prefix.jsonl).
# Companion: thau06_fix.sh (SeamlessM4T + Qwen14B). Progress: logs/fix_master.log. Markers: logs/done_fix_*.
# Every marker is set only if its step succeeded (&&).
cd /mnt/thau08a/aguragain/TFM
PY=venv/bin/python
export HF_HUB_CACHE=/mnt/thau08a/aguragain/hf_cache/hub HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
L=experiments/exp59_journal_scale/logs; B=experiments/exp61_bias_matrix; T=experiments/exp60_journal_terms
step() { echo "$(date '+%F %T') $*" >> $L/fix_master.log; }
waitf() { while [ ! -f "$1" ]; do sleep 60; done; }
SRC() { $PY -c "import json;print(json.load(open('$B/results/chosen_w.json'))['source'])"; }
W() { $PY -c "import json;print(json.load(open('$B/results/chosen_w.json'))['chosen']['$1'])"; }
fixw() {  # $1 corpus, $2 gpu: Whisper llm+fused arms, merge
  CUDA_VISIBLE_DEVICES=$2 $PY $B/whisper_bias.py --corpus $1 --docs eval --w $(W whisper:asr) --arms llm,fused \
      --tag mainfix > $L/fix_whisper_$1.log 2>&1 &&
  $PY $B/merge_fix.py --corpus $1 --system whisper >> $L/fix_merge.log 2>&1 && touch $L/done_fix_whisper_$1 &&
  step "whisper $1 fixed"
}
fixn() {  # $1 corpus, $2 gpu: NLLB on the merged Whisper llm/fused transcripts + translation-side SRC
  S=$(SRC)
  CUDA_VISIBLE_DEVICES=$2 $PY $B/nllb_bias.py --corpus $1 --w $(W nllb:mt) --mt-arms $S --asr-tag main \
      --asr-arms llm,fused,$S --base-tag main --tag mainfix > $L/fix_nllb_$1.log 2>&1 &&
  $PY $B/merge_fix.py --corpus $1 --system nllb >> $L/fix_merge.log 2>&1 && touch $L/done_fix_nllb_$1 &&
  step "nllb $1 fixed"
}
step "start"

# lane S: terms-side reruns (CPU) + source re-selection (GPU1)
( waitf $L/done_fix_terms
  [ -f data/journal/bias_whisper_cal_src.jsonl ] && mv data/journal/bias_whisper_cal_src.jsonl $L/stale/bias_whisper_cal_src.prefix.jsonl
  cp $B/results/chosen_w.json $L/stale/chosen_w.prefix.json
  CUDA_VISIBLE_DEVICES=1 $PY $B/choose_w.py > $L/fix_choose_w.log 2>&1 && touch $L/done_fix_src && step "source = $(SRC)"
  $PY $T/disc_eval.py epic europarlst_full covost2_all > $L/fix_disc_eval.log 2>&1
  for td in term_llm term_fused; do
    $PY experiments/exp59_journal_scale/replicate.py --kind gbm --termdef $td --models large-v3 --nboot 300 > $L/fix_replicate_$td.log 2>&1
  done; step "disc_eval + llm/fused sensitivity redone" ) &

# lane F1 (GPU1): Whisper fix EPIC, Europarl; then NLLB fix EPIC, Europarl
( waitf $L/done_fix_src
  fixw epic 1; fixw europarlst_full 1
  fixn epic 1; fixn europarlst_full 1 ) &

# lane F0 (GPU0): CoVoST -- Whisper 4 arms (running) + llm/fused, merge, then the full NLLB CoVoST run
( waitf $L/done_v4_whisper4_covost2_all; waitf $L/done_fix_src
  fixw covost2_all 0 && touch $L/done_v4_whisper_covost2_all &&   # releases thau06 Qwen CoVoST (tag main)
  CUDA_VISIBLE_DEVICES=0 $PY $B/nllb_bias.py --corpus covost2_all --w $(W nllb:mt) --tag main > $L/v4_nllb_covost2_all.log 2>&1 &&
  touch $L/done_v4_nllb_covost2_all && step "nllb covost2_all done" ) &

# lane Z: bias evaluation once everything is merged
( for m in fix_whisper_epic fix_whisper_europarlst_full fix_whisper_covost2_all fix_nllb_epic fix_nllb_europarlst_full \
           v4_nllb_covost2_all fix_seamless_epic fix_seamless_europarlst_full fix_seamless_covost2_all \
           fix_llm_epic fix_llm_europarlst_full v4_llm_all; do waitf $L/done_$m; done
  $PY $B/evaluate.py --tag main > $L/v4_bias_eval.log 2>&1 && touch $L/done_v4_bias && step "bias evaluation done" ) &
wait
step "ALL DONE"
