#!/bin/bash
cd /mnt/thau08a/aguragain/TFM
until [ -e experiments/exp63_lpv/logs/done_mem_base ]; do sleep 60; done
export HF_HUB_OFFLINE=1 HF_HUB_CACHE=/mnt/thau08a/aguragain/hf_cache/hub
CUDA_VISIBLE_DEVICES=0 venv/bin/python experiments/exp63_lpv/rtf.py && touch experiments/exp63_lpv/logs/done_rtf
