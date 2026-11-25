#!/bin/sh
cd /autofs/thau08a/aguragain/TFM
export HF_HUB_CACHE=/autofs/thau08a/aguragain/hf_cache/hub HF_HUB_OFFLINE=1
R=experiments/exp58_journal_judge/results
CUDA_VISIBLE_DEVICES=0 venv/bin/python experiments/exp58_journal_judge/run.py --part qwen --file full_int_a > $R/qwen_full_a.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 venv/bin/python experiments/exp58_journal_judge/run.py --part qwen --file full_int_b > $R/qwen_full_b.log 2>&1 &
wait
