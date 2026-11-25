#!/bin/sh
# usage: sizes.sh <model> <gpu> -- extra Whisper size on EPIC, then labels
M=$1; GPU=$2
cd /mnt/thau08a/aguragain/TFM
. venv/bin/activate
export HF_HUB_CACHE=/mnt/thau08a/aguragain/hf_cache/hub CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python experiments/exp51_journal_cascade/run.py --model $M >> experiments/exp51_journal_cascade/results/$M.log 2>&1
python experiments/exp53_journal_labels/run.py --model $M > experiments/exp54_journal_predict/results/labels_$M.log 2>&1
