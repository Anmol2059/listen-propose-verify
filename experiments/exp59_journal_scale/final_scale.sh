#!/bin/sh
# judged labels for the scaled corpora + replication with *_sem targets
cd /mnt/thau08a/aguragain/TFM
PY=venv/bin/python
L=experiments/exp59_journal_scale/logs
export OMP_NUM_THREADS=8
$PY experiments/exp58_journal_judge/run.py --part labels --judge qwen32 > $L/labels_qwen32_b.log 2>&1
$PY experiments/exp59_journal_scale/replicate.py --kind gbm --corpora covost2_full --models large-v3 > $L/replicate_gbm_covost2_full_sem.log 2>&1
while [ ! -f $L/done_judge32_europarlst_full ]; do sleep 60; done
$PY experiments/exp58_journal_judge/run.py --part labels --judge qwen32 > $L/labels_qwen32_c.log 2>&1
cp data/journal/sem_labels_large-v3.parquet data/journal/sem_labels.parquet
while [ ! -f $L/done_after_europarl ]; do sleep 60; done
$PY experiments/exp59_journal_scale/replicate.py --kind gbm --corpora europarlst_full --models large-v3 > $L/replicate_gbm_europarlst_full_sem.log 2>&1
echo DONE > $L/done_final_scale
