#!/bin/sh
# run on thau06: Seamless glossary-biasing decodes (exp59), two GPUs
cd /autofs/thau08a/aguragain/TFM
PY=/autofs/thau08a/aguragain/TFM/venv/bin/python
export HF_HUB_CACHE=/autofs/thau08a/aguragain/hf_cache/hub HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
L=experiments/exp59_journal_scale/logs
S=experiments/exp59_journal_scale/seamless_bias.py
(CUDA_VISIBLE_DEVICES=0 $PY $S --corpus epic > $L/seamless_epic.log 2>&1;
 CUDA_VISIBLE_DEVICES=0 $PY $S --corpus covost2 > $L/seamless_covost2.log 2>&1) &
CUDA_VISIBLE_DEVICES=1 $PY $S --corpus europarlst > $L/seamless_europarlst.log 2>&1 &
wait
