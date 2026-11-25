#!/bin/sh
# run on thau06 once Qwen2.5-14B-Instruct is in the shared cache
cd /autofs/thau08a/aguragain/TFM
export HF_HUB_CACHE=/autofs/thau08a/aguragain/hf_cache/hub HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
R=experiments/exp58_journal_judge/results
venv/bin/python experiments/exp58_journal_judge/run.py --part qwen --file sample > $R/qwen_sample.log 2>&1
venv/bin/python experiments/exp58_journal_judge/run.py --part qwen --file full_int > $R/qwen_full.log 2>&1
