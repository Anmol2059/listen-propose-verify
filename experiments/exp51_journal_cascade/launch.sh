#!/bin/sh
cd /mnt/thau08a/aguragain/TFM
. venv/bin/activate
export HF_HUB_CACHE=/mnt/thau08a/aguragain/hf_cache/hub
L=experiments/exp51_journal_cascade/results
CUDA_VISIBLE_DEVICES=0 nohup python experiments/exp51_journal_cascade/run.py --model large-v3 --terms > $L/large-v3.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 nohup sh -c "python experiments/exp51_journal_cascade/run.py --model small && python experiments/exp51_journal_cascade/run.py --model base" > $L/small_base.log 2>&1 &
