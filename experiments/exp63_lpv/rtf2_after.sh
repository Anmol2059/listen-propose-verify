#!/bin/bash
# rerun the cost measurement (now with medium and large-v3-turbo) once the GPUs are quiet
cd /mnt/thau08a/aguragain/TFM
D=experiments/exp63_lpv/logs
for f in done_final $(for L in base small ctc300 granite large seamless; do echo done_asrmem_$L; done) \
         done_spotprompt_base done_spotprompt_small done_spotprompt_large; do
  until [ -e $D/$f ]; do sleep 300; done; done
export HF_HUB_OFFLINE=1 HF_HUB_CACHE=/mnt/thau08a/aguragain/hf_cache/hub
CUDA_VISIBLE_DEVICES=0 venv/bin/python experiments/exp63_lpv/rtf.py && touch $D/done_rtf2
