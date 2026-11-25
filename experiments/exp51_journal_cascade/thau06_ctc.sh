#!/bin/sh
# run on thau06: second ASR family (wav2vec2 XLS-R CTC, Spanish) on EPIC, then labels
cd /autofs/thau08a/aguragain/TFM
PY=/autofs/thau08a/aguragain/TFM/venv/bin/python
export HF_HUB_CACHE=/autofs/thau08a/aguragain/hf_cache/hub OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=1
$PY experiments/exp51_journal_cascade/run.py --model w2v-xlsr-es >> experiments/exp51_journal_cascade/cascade_w2v-xlsr-es.log 2>&1
$PY experiments/exp53_journal_labels/run.py --model w2v-xlsr-es > experiments/exp54_journal_predict/results/labels_w2v-xlsr-es.log 2>&1
