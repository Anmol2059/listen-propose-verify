#!/bin/sh
# usage: chain.sh <corpus> <gpu>  -- waits for the build, then cascade/features/labels
C=$1; GPU=$2
cd /mnt/thau08a/aguragain/TFM
. venv/bin/activate
export HF_HUB_CACHE=/mnt/thau08a/aguragain/hf_cache/hub CUDA_VISIBLE_DEVICES=$GPU
R=experiments/exp55_journal_crosscorpus/results
while pgrep -f "build.py --corpus $C" > /dev/null; do sleep 30; done
python experiments/exp52_journal_features/run.py --corpus $C --part units > $R/units_$C.log 2>&1
python experiments/exp52_journal_features/run.py --corpus $C --part prosody > $R/prosody_$C.log 2>&1 &
for m in large-v3 base; do
  python experiments/exp51_journal_cascade/run.py --corpus $C --model $m --terms > $R/cascade_${C}_$m.log 2>&1
done
wait
for m in large-v3 base; do
  python experiments/exp55_journal_crosscorpus/labels.py --corpus $C --model $m > $R/labels_${C}_$m.log 2>&1
done
