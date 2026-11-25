#!/bin/sh
# run on thau06: Whisper base cascades for the cross-corpus sets (no --terms: large-v3 run on thau08 builds term_en)
cd /autofs/thau08a/aguragain/TFM
PY=/autofs/thau08a/aguragain/TFM/venv/bin/python
export HF_HUB_CACHE=/autofs/thau08a/aguragain/hf_cache/hub OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
R=experiments/exp55_journal_crosscorpus/results
CUDA_VISIBLE_DEVICES=1 $PY experiments/exp51_journal_cascade/run.py --corpus europarlst --model base >> $R/cascade_europarlst_base.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 $PY experiments/exp51_journal_cascade/run.py --corpus covost2 --model base >> $R/cascade_covost2_base.log 2>&1 &
wait
