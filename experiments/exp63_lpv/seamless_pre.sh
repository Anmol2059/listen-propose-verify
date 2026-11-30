#!/bin/bash
# Seamless listener: transcribe the 20 EPIC calibration speeches (absent from the bias files), then the LPV chain
cd /autofs/thau08a/aguragain/TFM 2>/dev/null || cd /mnt/thau08a/aguragain/TFM
export HF_HUB_OFFLINE=1
if [ -d /mnt/thau08a/aguragain/hf_cache/hub ]; then export HF_HUB_CACHE=/mnt/thau08a/aguragain/hf_cache/hub; else export HF_HUB_CACHE=/autofs/thau08a/aguragain/hf_cache/hub; fi
venv/bin/python experiments/exp61_bias_matrix/seamless_bias.py --corpus epic --docs cal --w 0 --w-st 0 --arms none --st-arms none --tag cal || exit 1
exec experiments/exp63_lpv/chain.sh seamless
