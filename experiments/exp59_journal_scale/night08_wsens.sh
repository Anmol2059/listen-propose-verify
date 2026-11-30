#!/bin/sh
# Calibration checks (user: "Yes, queue both", 2026-11-25 night). Memory-gated like night08.sh.
#  T  calibration TRANSFER: the choose_w rule re-applied on 20 random documents of Europarl-ST and CoVoST
#     (select_docs xcal) -> does it pick the EPIC weights (whisper:asr 2, nllb:mt 1)?   xcal.py
#  S  weight SENSITIVITY on evaluation data: oracle + selected source at the neighbouring weights
#     (Whisper w 1, 3 around 2; NLLB w 2, 3 around 1) on EPIC eval + a seeded 10% document sample of
#     Europarl-ST / CoVoST (select_docs evalsub); no-glossary arms from tag main (identical decoding).
#     Compared with tag main (chosen w) on the same documents.
cd /mnt/thau08a/aguragain/TFM
PY=venv/bin/python
export HF_HUB_CACHE=/mnt/thau08a/aguragain/hf_cache/hub HF_HUB_OFFLINE=1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=experiments/exp59_journal_scale/logs; B=experiments/exp61_bias_matrix
step() { echo "$(date '+%F %T') wsens $*" >> $L/night_master.log; }
waitf() { while [ ! -f "$1" ]; do sleep 60; done; }
free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $1 | tr -d ' '; }
G=""
gate_any() {  # sets G to the first GPU with >= $1 MB free for 10 consecutive minutes
  G=""; ok0=0; ok1=0
  while [ -z "$G" ]; do
    [ "$(free 0)" -ge "$1" ] && ok0=$((ok0 + 1)) || ok0=0
    [ "$(free 1)" -ge "$1" ] && ok1=$((ok1 + 1)) || ok1=0
    if [ $ok1 -ge 10 ]; then G=1; elif [ $ok0 -ge 10 ]; then G=0; else sleep 60; fi
  done
}
SRC=$($PY -c "import json;print(json.load(open('$B/results/chosen_w.json'))['source'])")
step "start (source $SRC)"
# T: transfer check
for c in europarlst_full covost2_all; do
  for w in 1 2 3 5 8; do
    [ -f $L/done_xcal_whisper_${c}_$w ] && continue
    gate_any 16000
    CUDA_VISIBLE_DEVICES=$G $PY $B/whisper_bias.py --corpus $c --docs xcal --w $w --arms none,oracle --tag xcal_w$w \
        --bs 8 > $L/xcal_whisper_${c}_$w.log 2>&1 && touch $L/done_xcal_whisper_${c}_$w || step "FAILED xcal whisper $c $w"
  done
  for w in 1 2 3 5 8; do
    [ -f $L/done_xcal_nllb_${c}_$w ] && continue
    gate_any 30000
    CUDA_VISIBLE_DEVICES=$G $PY $B/nllb_bias.py --corpus $c --docs xcal --w $w --mt-arms oracle --asr-tag xcal_w1 \
        --asr-arms none --no-gold --tag xcal_w$w --bs 8 > $L/xcal_nllb_${c}_$w.log 2>&1 &&
      touch $L/done_xcal_nllb_${c}_$w || step "FAILED xcal nllb $c $w"
  done
  step "transfer runs $c done"
done
$PY $B/xcal.py europarlst_full covost2_all > $L/xcal.log 2>&1 && touch $L/done_xcal && step "transfer check done (xcal.log)" ||
  step "FAILED xcal.py"
# S: weight sensitivity, Whisper (needs only the stable Whisper main files)
for c in epic europarlst_full covost2_all; do
  for w in 1 3; do
    [ -f $L/done_wsens_whisper_${c}_$w ] && continue
    gate_any 16000
    CUDA_VISIBLE_DEVICES=$G $PY $B/whisper_bias.py --corpus $c --docs evalsub --w $w --arms oracle,$SRC \
        --tag wsens_w$w --bs 8 > $L/wsens_whisper_${c}_$w.log 2>&1 && touch $L/done_wsens_whisper_${c}_$w ||
      step "FAILED wsens whisper $c $w"
  done
done
step "sensitivity whisper runs done"
# S: NLLB reads mt_none / mtg_none from the main NLLB files -> only once they are final
waitf $L/done_prep_bias
for c in epic europarlst_full covost2_all; do
  for w in 2 3; do
    [ -f $L/done_wsens_nllb_${c}_$w ] && continue
    gate_any 30000
    CUDA_VISIBLE_DEVICES=$G $PY $B/nllb_bias.py --corpus $c --docs evalsub --w $w --mt-arms oracle,$SRC --asr-tag main \
        --asr-arms none --base-tag main --tag wsens_w$w --bs 8 > $L/wsens_nllb_${c}_$w.log 2>&1 &&
      touch $L/done_wsens_nllb_${c}_$w || step "FAILED wsens nllb $c $w"
  done
done
for t in main wsens_w1 wsens_w2 wsens_w3; do
  bt=""; [ $t = main ] || bt="--base-tag main"
  $PY $B/evaluate.py --tag $t --docs evalsub --systems whisper,nllb $bt > $L/wsens_eval_$t.log 2>&1 ||
    step "FAILED wsens eval $t"
done
touch $L/done_wsens && step "weight sensitivity done (wsens_eval_*.log)"
