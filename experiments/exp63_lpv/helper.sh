#!/bin/bash
# helper on a spare GPU: Qwen proposals + reverse-order trace for one listener x corpus (the chain skips what is done)
cd /autofs/thau08a/aguragain/TFM 2>/dev/null || cd /mnt/thau08a/aguragain/TFM
L=$1; C=$2; PY=venv/bin/python
export HF_HUB_OFFLINE=1
if [ -d /mnt/thau08a/aguragain/hf_cache/hub ]; then export HF_HUB_CACHE=/mnt/thau08a/aguragain/hf_cache/hub; else export HF_HUB_CACHE=/autofs/thau08a/aguragain/hf_cache/hub; fi
if [ "$L" = granite ] || [ "$L" = ctc300 ]; then $PY experiments/exp63_lpv/listen.py --corpus $C --listener $L || exit 1; fi
[ "$3" = listen ] && exit 0
$PY experiments/exp63_lpv/llm_propose.py --corpus $C --listener $L || exit 1
$PY experiments/exp63_lpv/trace.py --corpus $C --listener $L --reverse || exit 1
echo "helper $L $C done $(date)"
