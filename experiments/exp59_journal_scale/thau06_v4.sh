#!/bin/sh
# thau06 (2 GPUs): Qwen32 verification of term candidates (per corpus as terms arrive),
# Qwen32 judge, then the bias jobs that thau08 does not run (NLLB CoVoST, Qwen14B MT)
cd /autofs/thau08a/aguragain/TFM
PY=/autofs/thau08a/aguragain/TFM/venv/bin/python
export HF_HUB_CACHE=/autofs/thau08a/aguragain/hf_cache/hub HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
L=experiments/exp59_journal_scale/logs; B=experiments/exp61_bias_matrix
waitf() { while [ ! -f "$1" ]; do sleep 60; done; }
while pgrep -f "run.py --part qwen" >/dev/null; do sleep 60; done
waitf $L/verifier_ok   # set by hand after the fresh blind validation of the verifier
for c in epic europarlst_full covost2_all; do
  waitf $L/done_v4_terms_$c
  $PY experiments/exp60_journal_terms/verify_terms.py $c >> $L/v4_verify.log 2>&1 && touch $L/done_v4_verify_$c
done
waitf $L/done_v4_items
for f in full_any xc_covost2_all xc_europarlst_full; do
  $PY experiments/exp58_journal_judge/run.py --part qwen --model qwen32 --file $f >> $L/v4_judge_$f.log 2>&1
done
touch $L/done_v4_judge
W() { $PY -c "import json;print(json.load(open('$B/results/chosen_w.json'))['chosen']['$1'])"; }
waitf $L/done_v4_whisper_covost2_all
( CUDA_VISIBLE_DEVICES=1 $PY $B/nllb_bias.py --corpus covost2_all --w $(W nllb:mt) --tag main > $L/v4_nllb_covost2_all.log 2>&1
  touch $L/done_v4_nllb_covost2_all ) &
for c in epic europarlst_full covost2_all; do
  waitf $L/done_v4_whisper_$c
  CUDA_VISIBLE_DEVICES=0 $PY $B/llm_mt.py --corpus $c --tag main > $L/v4_llm_$c.log 2>&1
done
touch $L/done_v4_llm_all
wait
