#!/bin/sh
cd /mnt/thau08a/aguragain/TFM
. venv/bin/activate
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
R=experiments/exp55_journal_crosscorpus/results
for c in covost2 europarlst; do for m in large-v3 base; do
  python experiments/exp55_journal_crosscorpus/labels.py --corpus $c --model $m > $R/labels_${c}_$m.log 2>&1
done; done
for m in large-v3 base; do
  python experiments/exp55_journal_crosscorpus/predict.py --model $m --kind gbm > $R/e3_${m}_gbm.log 2>&1 &
  python experiments/exp55_journal_crosscorpus/predict.py --model $m --kind lr > $R/e3_${m}_lr.log 2>&1 &
done
wait
