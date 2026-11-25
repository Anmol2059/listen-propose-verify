#!/bin/sh
cd /mnt/thau08a/aguragain/TFM
. venv/bin/activate
R=experiments/exp54_journal_predict/results
for m in large-v3 small base; do python experiments/exp53_journal_labels/run.py --model $m > $R/labels_$m.log 2>&1; done
for m in large-v3 small base; do python experiments/exp54_journal_predict/run.py --model $m --subset rare --ssl > $R/v2_predict_${m}_rare.log 2>&1 & done
wait
