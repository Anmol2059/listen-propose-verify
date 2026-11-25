#!/bin/sh
# usage: chain_scale2.sh <corpus> <gpu> [pid-to-wait-for] -- large-v3 only: cascade (resume), terms, labels
C=$1; GPU=$2; W=$3
cd /mnt/thau08a/aguragain/TFM
PY=venv/bin/python
export HF_HUB_CACHE=/mnt/thau08a/aguragain/hf_cache/hub CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
L=experiments/exp59_journal_scale/logs
if [ -n "$W" ]; then while kill -0 $W 2>/dev/null; do sleep 60; done
else $PY experiments/exp51_journal_cascade/run.py --corpus $C --model large-v3 >> $L/cascade_${C}_large-v3.log 2>&1; fi
flock /tmp/term_en.lock $PY experiments/exp51_journal_cascade/run.py --corpus $C --model large-v3 --terms >> $L/terms_$C.log 2>&1
$PY experiments/exp55_journal_crosscorpus/labels.py --corpus $C --model large-v3 > $L/labels_${C}_large-v3.log 2>&1
echo DONE > $L/done_$C
