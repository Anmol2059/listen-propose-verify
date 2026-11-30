#!/bin/bash
# exp63 overnight chain for one listener: [plain transcripts] -> Qwen proposals -> trace, on all three corpora.
#   CUDA_VISIBLE_DEVICES=1 nohup experiments/exp63_lpv/chain.sh base > experiments/exp63_lpv/logs/chain_base.log 2>&1 &
cd /autofs/thau08a/aguragain/TFM 2>/dev/null || cd /mnt/thau08a/aguragain/TFM
L=$1
export HF_HUB_OFFLINE=1
if [ -d /mnt/thau08a/aguragain/hf_cache/hub ]; then export HF_HUB_CACHE=/mnt/thau08a/aguragain/hf_cache/hub; else export HF_HUB_CACHE=/autofs/thau08a/aguragain/hf_cache/hub; fi
PY=venv/bin/python
for C in ${CORPORA:-epic europarlst_full covost2_all}; do
  echo "== $(date) $L $C"
  if [ "$L" != base ] && [ "$L" != small ] && [ "$L" != large ] && [ "$L" != seamless ]; then $PY experiments/exp63_lpv/listen.py --corpus $C --listener $L || exit 1; fi
  $PY experiments/exp63_lpv/llm_propose.py --corpus $C --listener $L || exit 1
  $PY experiments/exp63_lpv/trace.py --corpus $C --listener $L || exit 1
done
echo "== $(date) chain $L finished"
touch experiments/exp63_lpv/logs/done_chain_$L${PART:+_$PART}
