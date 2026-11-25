#!/bin/sh
# label each cross-corpus cascade when complete, then run E3 for large-v3 and base
cd /mnt/thau08a/aguragain/TFM
. venv/bin/activate
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
R=experiments/exp55_journal_crosscorpus/results
need() { wc -l < data/journal/$1/epic_sentences.jsonl; }
have() { [ -f data/journal/$1/cascade_$2.jsonl ] && wc -l < data/journal/$1/cascade_$2.jsonl || echo 0; }
done_list=""
while :; do
  all=1
  for c in covost2 europarlst; do for m in large-v3 base; do
    case " $done_list " in *" $c/$m "*) continue;; esac
    # covost2 sentences file is speaker-only; europarl too (one side) -- compare counts
    if [ "$(have $c $m)" -ge "$(need $c)" ] && ! pgrep -f "corpus $c --model $m" > /dev/null; then
      sleep 30  # let a --terms pass finish writing
      while pgrep -f "corpus $c --model $m" > /dev/null; do sleep 60; done
      python experiments/exp55_journal_crosscorpus/labels.py --corpus $c --model $m > $R/labels_${c}_$m.log 2>&1
      done_list="$done_list $c/$m"
    else all=0; fi
  done; done
  [ $all = 1 ] && break
  sleep 120
done
for m in large-v3 base; do
  python experiments/exp55_journal_crosscorpus/predict.py --model $m --kind gbm > $R/e3_${m}_gbm.log 2>&1
  python experiments/exp55_journal_crosscorpus/predict.py --model $m --kind lr > $R/e3_${m}_lr.log 2>&1
done
