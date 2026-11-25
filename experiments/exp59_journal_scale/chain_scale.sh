#!/bin/sh
# usage: chain_scale.sh <corpus> <gpu> -- scaled cross-corpus replication (exp59)
# europarlst_full: build first; covost2_full: files copied from the 6,612-utterance build
C=$1; GPU=$2
cd /mnt/thau08a/aguragain/TFM
PY=venv/bin/python
export HF_HUB_CACHE=/mnt/thau08a/aguragain/hf_cache/hub CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
L=experiments/exp59_journal_scale/logs
[ "$C" = europarlst_full ] && $PY experiments/exp55_journal_crosscorpus/build.py --corpus $C > $L/build_$C.log 2>&1
$PY experiments/exp52_journal_features/run.py --corpus $C --part units > $L/units_$C.log 2>&1
$PY experiments/exp52_journal_features/run.py --corpus $C --part prosody > $L/prosody_$C.log 2>&1 &
for m in large-v3 base; do
  $PY experiments/exp51_journal_cascade/run.py --corpus $C --model $m >> $L/cascade_${C}_$m.log 2>&1
done
flock /tmp/term_en.lock $PY experiments/exp51_journal_cascade/run.py --corpus $C --model base --terms >> $L/terms_$C.log 2>&1
wait
for m in large-v3 base; do
  $PY experiments/exp55_journal_crosscorpus/labels.py --corpus $C --model $m > $L/labels_${C}_$m.log 2>&1
done
echo DONE > $L/done_$C
