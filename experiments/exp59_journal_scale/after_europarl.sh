#!/bin/sh
# after the scaled Europarl-ST labels: judge items -> thau06 queue; replication ladder
cd /mnt/thau08a/aguragain/TFM
PY=venv/bin/python
L=experiments/exp59_journal_scale/logs
while [ ! -f $L/done_europarlst_full ]; do sleep 60; done
$PY experiments/exp58_journal_judge/run.py --part xc --corpus europarlst_full > $L/xc_items_europarlst_full.log 2>&1
ssh -o BatchMode=yes aguragain@thau06.local 'nohup /autofs/thau08a/aguragain/TFM/experiments/exp59_journal_scale/thau06_judge32_more.sh europarlst_full > /dev/null 2>&1 &'
OMP_NUM_THREADS=8 $PY experiments/exp59_journal_scale/replicate.py --kind gbm --corpora europarlst_full --models large-v3 > $L/replicate_gbm_europarlst_full.log 2>&1
echo DONE > $L/done_after_europarl
