#!/bin/sh
# run on thau06 after thau06_judge32.sh: scaled cross-corpus sets (seeded with the judged sample units)
cd /autofs/thau08a/aguragain/TFM
PY=/autofs/thau08a/aguragain/TFM/venv/bin/python
export HF_HUB_CACHE=/autofs/thau08a/aguragain/hf_cache/hub HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
L=experiments/exp59_journal_scale/logs; R=experiments/exp58_journal_judge/results
while [ ! -f $L/done_judge32 ]; do sleep 60; done
for c in "$@"; do
  small=${c%_full}
  [ -f $R/xc_${c}_qwen32.jsonl ] || cp $R/xc_${small}_qwen32.jsonl $R/xc_${c}_qwen32.jsonl
  $PY experiments/exp58_journal_judge/run.py --part qwen --model qwen32 --file xc_$c >> $L/judge32_xc_$c.log 2>&1
done
echo DONE > $L/done_judge32_$(echo "$@" | tr ' ' _)
