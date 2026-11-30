#!/bin/bash
# after final_watch.sh: regenerate the paper's LPV tables and number macros from the newest results
cd /mnt/thau08a/aguragain/TFM
until [ -e experiments/exp63_lpv/logs/done_final ]; do sleep 300; done
venv/bin/python experiments/exp63_lpv/paper_tables_lpv.py && touch experiments/exp63_lpv/logs/done_tables
