#!/bin/sh
# run on thau06 (both GPUs, model split): Qwen2.5-32B judge over every judged file
cd /autofs/thau08a/aguragain/TFM
PY=/autofs/thau08a/aguragain/TFM/venv/bin/python
export HF_HUB_CACHE=/autofs/thau08a/aguragain/hf_cache/hub HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
L=experiments/exp59_journal_scale/logs
for f in sample full_asr xc_covost2 xc_europarlst full_int_a full_int_b; do
  $PY experiments/exp58_journal_judge/run.py --part qwen --model qwen32 --file $f >> $L/judge32_$f.log 2>&1
done
echo DONE > $L/done_judge32
