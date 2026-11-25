#!/bin/sh
cd /mnt/thau08a/aguragain/TFM
. venv/bin/activate
R=experiments/exp54_journal_predict/results
for m in small base medium large-v3-turbo; do python experiments/exp53_journal_labels/run.py --model $m > $R/labels_$m.log 2>&1; done
