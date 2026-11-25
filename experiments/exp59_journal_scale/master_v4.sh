#!/bin/sh
# exp59/60/61 v4 master on thau08 -- whole datasets, one pipeline:
#   terms (statistical + LLM-verified domain terms; SUGD / TF-IDF / LLM / fusion)
#   judge (Qwen32 on thau06), replication analyses,
#   training-free bias matrix: Whisper (ASR side), NLLB (MT side, both sides, gold),
#   SeamlessM4T (ASR + direct ST), Qwen2.5-14B glossary-prompted MT; w calibrated once.
# GATE: verification/judge/bias wait for logs/verifier_ok, created by hand only after the
# verifier passes a fresh blind validation (exp60 verify_validation/). Progress: logs/v4_master.log. Markers: logs/done_v4_*. See JOURNAL_CHECKLIST.md.
cd /mnt/thau08a/aguragain/TFM
PY=venv/bin/python
export HF_HUB_CACHE=/mnt/thau08a/aguragain/hf_cache/hub OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
L=experiments/exp59_journal_scale/logs; R=experiments/exp58_journal_judge/results
T=experiments/exp60_journal_terms; B=experiments/exp61_bias_matrix
step() { echo "$(date '+%F %T') $*" >> $L/v4_master.log; }
waitf() { while [ ! -f "$1" ]; do sleep 60; done; }
terms() {  # one corpus, fixed order (terms.py rewrites terms.parquet); skip if already built
  [ -f $L/done_v4_terms_$1 ] && return 0
  $PY $T/terms.py $1 > $L/v4_terms_$1.log 2>&1 && $PY $T/sugd_terms.py $1 >> $L/v4_terms_$1.log 2>&1 &&
  CUDA_VISIBLE_DEVICES=$2 $PY $T/llm_terms.py $1 >> $L/v4_terms_$1.log 2>&1 &&
  $PY $T/discovery_terms.py $1 >> $L/v4_terms_$1.log 2>&1 &&
  CUDA_VISIBLE_DEVICES=$2 $PY $T/gloss_en.py $1 >> $L/v4_terms_$1.log 2>&1 && touch $L/done_v4_terms_$1
}
step "start"
ssh -o BatchMode=yes aguragain@thau06.local 'nohup /autofs/thau08a/aguragain/TFM/experiments/exp59_journal_scale/thau06_v4.sh > /dev/null 2>&1 &'

# lane T: terms per corpus (EPIC LLM terms already redone with agenda titles; resumable)
( terms epic 1; terms europarlst_full 1; waitf $L/done_covost2_all; terms covost2_all 0; step "terms done" ) &

# lane E: Europarl-ST base cascade (every corpus gets large-v3 + base)
( CUDA_VISIBLE_DEVICES=1 $PY experiments/exp51_journal_cascade/run.py --corpus europarlst_full --model base >> $L/cascade_europarlst_full_base.log 2>&1
  $PY experiments/exp55_journal_crosscorpus/labels.py --corpus europarlst_full --model base > $L/labels_europarlst_full_base.log 2>&1
  touch $L/done_v4_ep_base; step "europarl base done" ) &

# lane I: judge items (union of term definitions + v2 recognition prompt)
( waitf $L/done_v4_terms_covost2_all; waitf $L/done_judge32_europarlst_full
  $PY experiments/exp58_journal_judge/run.py --part epic_any > $L/v4_items.log 2>&1
  $PY experiments/exp58_journal_judge/run.py --part xc --corpus covost2_all >> $L/v4_items.log 2>&1
  $PY experiments/exp58_journal_judge/run.py --part xc --corpus europarlst_full >> $L/v4_items.log 2>&1
  [ -f $R/full_any_qwen32.jsonl ] || cat $R/full_int_a_qwen32.jsonl $R/full_int_b_qwen32.jsonl > $R/full_any_qwen32.jsonl
  [ -f $R/xc_covost2_all_qwen32.jsonl ] || grep -v '"kind": "asr"' $R/xc_covost2_full_qwen32.jsonl > $R/xc_covost2_all_qwen32.jsonl
  touch $L/done_v4_items; step "judge items ready" ) &

# lane C: calibration of w (20 EPIC speeches), GPU1
( waitf $L/done_v4_verify_epic
  $PY $T/verify_terms.py epic --mark >> $L/v4_cal.log 2>&1
  for w in 1 2 3 5 8; do
    CUDA_VISIBLE_DEVICES=1 $PY $B/whisper_bias.py --corpus epic --docs cal --w $w --arms none,oracle --tag cal_w$w >> $L/v4_cal.log 2>&1
    CUDA_VISIBLE_DEVICES=1 $PY $B/nllb_bias.py --corpus epic --w $w --mt-arms oracle --no-gold --tag cal_w$w >> $L/v4_cal.log 2>&1
    CUDA_VISIBLE_DEVICES=1 $PY $B/seamless_bias.py --corpus epic --docs cal --w $w --w-st $w --arms none,oracle --st-arms none,oracle --tag cal_w$w >> $L/v4_cal.log 2>&1
  done
  $PY $B/choose_w.py > $L/v4_choose_w.log 2>&1 && touch $L/done_v4_w; step "w chosen" ) &

W() { $PY -c "import json;print(json.load(open('$B/results/chosen_w.json'))['chosen']['$1'])"; }

# lane B1 (GPU1): Whisper all glossary arms, then NLLB, per corpus
( waitf $L/done_v4_w
  for c in epic europarlst_full covost2_all; do
    waitf $L/done_v4_verify_$c
    $PY $T/verify_terms.py $c --mark >> $L/v4_whisper_$c.log 2>&1
    CUDA_VISIBLE_DEVICES=1 $PY $B/whisper_bias.py --corpus $c --docs eval --w $(W whisper:asr) --arms none,oracle,sugd,tfidf,llm,fused --tag main > $L/v4_whisper_$c.log 2>&1
    touch $L/done_v4_whisper_$c; step "whisper $c done"
  done
  for c in epic europarlst_full; do
    CUDA_VISIBLE_DEVICES=1 $PY $B/nllb_bias.py --corpus $c --w $(W nllb:mt) --tag main > $L/v4_nllb_$c.log 2>&1
    touch $L/done_v4_nllb_$c; step "nllb $c done"
  done ) &

# lane B0 (GPU0, after the CoVoST cascade): SeamlessM4T per corpus
( waitf $L/done_v4_w; waitf $L/done_covost2_all
  for c in epic europarlst_full covost2_all; do
    waitf $L/done_v4_verify_$c
    CUDA_VISIBLE_DEVICES=0 $PY $B/seamless_bias.py --corpus $c --docs eval --w $(W seamless:asr) --w-st $(W seamless:st) --tag main > $L/v4_seamless_$c.log 2>&1
    touch $L/done_v4_seamless_$c; step "seamless $c done"
  done ) &

# lane A: analyses after the judge
( waitf $L/done_v4_judge; waitf $L/done_v4_verify_covost2_all
  step "labels + analyses"
  $PY experiments/exp60_journal_terms/verify_terms.py epic europarlst_full covost2_all --mark > $L/v4_verify_mark.log 2>&1
  $PY experiments/exp58_journal_judge/run.py --part labels --judge qwen32 > $L/v4_labels.log 2>&1
  cp data/journal/sem_labels_large-v3.parquet data/journal/sem_labels.parquet
  $PY $T/disc_eval.py epic europarlst_full covost2_all > $L/v4_disc_eval.log 2>&1
  $PY experiments/exp59_journal_scale/replicate.py --kind gbm --termdef term_domain --models large-v3,base > $L/v4_replicate_term_domain.log 2>&1
  $PY experiments/exp54_journal_predict/run.py --model large-v3 --subset term_domain > $L/v4_predict_epic_term_domain.log 2>&1
  TERMDEF=term_domain $PY experiments/exp56_journal_groups/run.py > $L/v4_groups_term_domain.log 2>&1
  touch $L/done_v4_main; step "main analyses done"
  for td in term_key rare_main rare_doc term_sugd term_tfidf term_llm term_fused; do
    $PY experiments/exp59_journal_scale/replicate.py --kind gbm --termdef $td --models large-v3 --nboot 300 > $L/v4_replicate_$td.log 2>&1
  done
  touch $L/done_v4_sens; step "sensitivity done" ) &

# lane Z: bias evaluation when every bias run is in
( for m in whisper_epic whisper_europarlst_full whisper_covost2_all nllb_epic nllb_europarlst_full \
           seamless_epic seamless_europarlst_full seamless_covost2_all nllb_covost2_all llm_all; do waitf $L/done_v4_$m; done
  $PY $B/evaluate.py --tag main > $L/v4_bias_eval.log 2>&1
  touch $L/done_v4_bias; step "bias evaluation done" ) &
wait
step "ALL DONE"
