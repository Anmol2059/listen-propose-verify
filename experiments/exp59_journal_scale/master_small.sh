#!/bin/sh
# Small-recogniser arm (2026-11-25): the SAME training-free chain with Whisper base as the cascade front end
# (smallest Whisper run through the full cascade on every corpus; recognition loss ~2-3x large-v3).
#   discovery on base's OWN first pass (SUGD from base's entropy/disagreement, TF-IDF, LLM proposal, fusion)
#   -> w and realistic source chosen for base on the same 20 EPIC calibration speeches by the same rule
#   -> Whisper-base bias (none, oracle, sugd, tfidf, llm, fused) on every corpus
#   -> NLLB-3.3B on the base transcripts (same arms as large-v3; gold-text passes are ASR-independent: reused)
#   -> Qwen2.5-14B glossary prompting on the base transcripts (thau06_small.sh)
#   -> evaluate.py (all systems, incl. *base)
# ASR=base switches every script (exp60/exp61 common.ASR). Log logs/small_master.log, markers logs/done_small_*.
cd /mnt/thau08a/aguragain/TFM
PY=venv/bin/python
export HF_HUB_CACHE=/mnt/thau08a/aguragain/hf_cache/hub HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
L=experiments/exp59_journal_scale/logs; B=experiments/exp61_bias_matrix; T=experiments/exp60_journal_terms
step() { echo "$(date '+%F %T') $*" >> $L/small_master.log; }
waitf() { while [ ! -f "$1" ]; do sleep 60; done; }
Wb() { $PY -c "import json;print(json.load(open('$B/results/chosen_w_base.json'))['chosen']['whisper:asr'])"; }
Wn() { $PY -c "import json;print(json.load(open('$B/results/chosen_w.json'))['chosen']['nllb:mt'])"; }
G=0
step "start"
# 1. discovery on base's own first pass (terms.parquet untouched)
ASR=base $PY $T/sugd_terms.py epic europarlst_full covost2_all > $L/small_terms.log 2>&1 &&
ASR=base CUDA_VISIBLE_DEVICES=$G $PY $T/llm_terms.py epic europarlst_full covost2_all >> $L/small_terms.log 2>&1 &&
ASR=base $PY $T/discovery_terms.py epic europarlst_full covost2_all >> $L/small_terms.log 2>&1 &&
CUDA_VISIBLE_DEVICES=$G $PY $T/gloss_en.py epic europarlst_full covost2_all >> $L/small_terms.log 2>&1 &&
touch $L/done_small_terms && step "base discovery lists built" || { step "FAILED discovery"; exit 1; }
# 2. calibration of w for the base recogniser + its realistic source (same rule, same speeches)
for w in 1 2 3 5 8; do
  ASR=base CUDA_VISIBLE_DEVICES=$G $PY $B/whisper_bias.py --corpus epic --docs cal --w $w --arms none,oracle --tag cal_w$w >> $L/small_cal.log 2>&1 || { step "FAILED cal w=$w"; exit 1; }
done
ASR=base CUDA_VISIBLE_DEVICES=$G $PY $B/choose_w.py > $L/small_choose_w.log 2>&1 && touch $L/done_small_w &&
step "base: w=$(Wb), source=$($PY -c "import json;print(json.load(open('$B/results/chosen_w_base.json'))['source'])")" || { step "FAILED choose_w"; exit 1; }
# 3. Whisper-base bias, every corpus
for c in epic europarlst_full covost2_all; do
  ASR=base CUDA_VISIBLE_DEVICES=$G $PY $B/whisper_bias.py --corpus $c --docs eval --w $(Wb) --arms none,oracle,sugd,tfidf,llm,fused \
      --tag main > $L/small_whisper_$c.log 2>&1 && touch $L/done_small_whisper_$c && step "whisper-base $c done"
done
# 4. NLLB on the base transcripts, after the fix chain has released GPU0
waitf $L/done_v4_nllb_covost2_all
for c in epic europarlst_full covost2_all; do
  [ -f $L/done_small_whisper_$c ] || continue
  ASR=base CUDA_VISIBLE_DEVICES=$G $PY $B/nllb_bias.py --corpus $c --w $(Wn) --no-gold --tag main > $L/small_nllb_$c.log 2>&1 &&
  touch $L/done_small_nllb_$c && step "nllb on base $c done"
done
# 5. evaluation once Qwen on base (thau06_small.sh) and the large-v3 fix chain are in
waitf $L/done_small_llm_all; waitf $L/done_v4_bias
$PY $B/evaluate.py --tag main > $L/small_bias_eval.log 2>&1 && touch $L/done_small_bias && step "evaluation with base done"
step "ALL DONE"
