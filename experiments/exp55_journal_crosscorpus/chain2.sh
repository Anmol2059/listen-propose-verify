#!/bin/sh
# usage: chain2.sh <corpus> <gpu> -- cascades (resume) then labels; units/prosody already built
C=$1; GPU=$2
cd /mnt/thau08a/aguragain/TFM
. venv/bin/activate
export HF_HUB_CACHE=/mnt/thau08a/aguragain/hf_cache/hub CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
R=experiments/exp55_journal_crosscorpus/results
for m in large-v3 base; do
  python experiments/exp51_journal_cascade/run.py --corpus $C --model $m --terms >> $R/cascade_${C}_$m.log 2>&1
  python experiments/exp55_journal_crosscorpus/labels.py --corpus $C --model $m > $R/labels_${C}_$m.log 2>&1
done
