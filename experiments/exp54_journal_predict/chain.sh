#!/bin/sh
# waits for each cascade to finish, then builds labels and runs E1/E2
cd /mnt/thau08a/aguragain/TFM
. venv/bin/activate
for m in large-v3 small base; do
  until [ -f data/journal/term_en.json ] && [ "$(wc -l < data/journal/cascade_$m.jsonl 2>/dev/null)" -ge 2310 ]; do sleep 60; done
  sleep 30
  python experiments/exp53_journal_labels/run.py --model $m > experiments/exp54_journal_predict/results/labels_$m.log 2>&1
  python experiments/exp54_journal_predict/run.py --model $m --subset rare --ssl > experiments/exp54_journal_predict/results/predict_${m}_rare.log 2>&1
  python experiments/exp54_journal_predict/run.py --model $m --subset all > experiments/exp54_journal_predict/results/predict_${m}_all.log 2>&1
done
