#!/bin/bash
# after chain <L>: calibrate on EPIC calibration speeches, decode all corpora with the chosen settings, translate
cd /autofs/thau08a/aguragain/TFM 2>/dev/null || cd /mnt/thau08a/aguragain/TFM
L=$1; PY=venv/bin/python
export HF_HUB_OFFLINE=1
if [ -d /mnt/thau08a/aguragain/hf_cache/hub ]; then export HF_HUB_CACHE=/mnt/thau08a/aguragain/hf_cache/hub; else export HF_HUB_CACHE=/autofs/thau08a/aguragain/hf_cache/hub; fi
until [ $(ls experiments/exp63_lpv/logs/done_chain_$L* 2>/dev/null | wc -l) -ge ${NEED:-1} ]; do sleep 120; done
echo "== $(date) calibrate $L"; $PY experiments/exp63_lpv/calibrate.py --listener $L || exit 1
for C in epic europarlst_full covost2_all; do
  $PY experiments/exp63_lpv/decode.py --corpus $C --listener $L --tag lpv --chosen experiments/exp63_lpv/results/chosen_$L.json --ablations || exit 1
done
for C in epic europarlst_full covost2_all; do
  echo "== $(date) mt $L $C"; $PY experiments/exp63_lpv/lpv_mt.py --corpus $C --listener $L --tag lpv || exit 1
done
echo "== $(date) finish $L done"; touch experiments/exp63_lpv/logs/done_finish_$L
[ -n "$MEMABL" ] && experiments/exp63_lpv/mem_chain.sh $L
