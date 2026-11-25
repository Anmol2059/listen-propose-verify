#!/bin/sh
# after the qwen32 EPIC + small cross-corpus judging: labels, swap in, rerun analyses
cd /mnt/thau08a/aguragain/TFM
PY=venv/bin/python
export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12
L=experiments/exp59_journal_scale/logs
while [ ! -f $L/done_judge32 ]; do sleep 60; done
$PY experiments/exp58_journal_judge/run.py --part labels --judge qwen32 > $L/labels_qwen32.log 2>&1
[ -f data/journal/sem_labels_qwen14.parquet ] || cp data/journal/sem_labels.parquet data/journal/sem_labels_qwen14.parquet
cp data/journal/sem_labels_large-v3.parquet data/journal/sem_labels.parquet
$PY experiments/exp54_journal_predict/run.py --model large-v3 --subset rare > experiments/exp54_journal_predict/results/v6_sem32_predict_large-v3_rare.log 2>&1 &
$PY experiments/exp56_journal_groups/run.py > experiments/exp56_journal_groups/results/groups_sem32.log 2>&1
OMP_NUM_THREADS=8 $PY experiments/exp59_journal_scale/replicate.py --kind gbm --corpora epic,europarlst,covost2 --models large-v3 > $L/replicate_gbm_sem32.log 2>&1
wait
echo DONE > $L/done_after_judge
