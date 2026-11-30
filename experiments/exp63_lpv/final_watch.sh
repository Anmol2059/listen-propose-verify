#!/bin/bash
# exp63: once every listener is finished, translate the new listeners with NLLB-600M, then rerun all reports
cd /mnt/thau08a/aguragain/TFM
D=experiments/exp63_lpv/logs; NEW="tiny medium mms large seamless"
export HF_HUB_OFFLINE=1 HF_HUB_CACHE=/mnt/thau08a/aguragain/hf_cache/hub
for L in $NEW; do until [ -e $D/done_finish_$L ]; do sleep 300; done; done
echo "== $(date) all finishers done; NLLB-600M for $NEW"
CUDA_VISIBLE_DEVICES=0 LISTENERS="$NEW" DONE_SFX=_new experiments/exp63_lpv/mt600.sh || exit 1
for f in $(for L in $NEW; do echo done_mem_$L; done) done_mt600 done_mt_real; do until [ -e $D/$f ]; do sleep 300; done; done
echo "== $(date) reports"
venv/bin/python experiments/exp63_lpv/ablate.py > $D/final_ablate.out 2>&1
venv/bin/python experiments/exp63_lpv/report.py > $D/final_report.out 2>&1
venv/bin/python experiments/exp63_lpv/analysis.py > $D/final_analysis.out 2>&1
echo "== $(date) final done"; touch $D/done_final
