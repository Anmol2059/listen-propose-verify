#!/bin/sh
cd /mnt/thau08a/aguragain/TFM
. venv/bin/activate
export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12
R=experiments/exp54_journal_predict/results
python experiments/exp54_journal_predict/run.py --model large-v3 --subset rare > $R/v5_sem_predict_large-v3_rare.log 2>&1 &
python experiments/exp56_journal_groups/run.py > experiments/exp56_journal_groups/results/groups_sem.log 2>&1
wait
