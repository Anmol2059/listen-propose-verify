#!/bin/sh
# WHOLE CoVoST 2 es->en test (13,221 utt): build, units, prosody, cascade large-v3 + base
# (resumes from the 6,612-utterance covost2_full cascades: same ids, same alignment), terms, labels
cd /mnt/thau08a/aguragain/TFM
PY=venv/bin/python
export HF_HUB_CACHE=/mnt/thau08a/aguragain/hf_cache/hub OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
L=experiments/exp59_journal_scale/logs; C=covost2_all; D=data/journal/$C
CUDA_VISIBLE_DEVICES=0 $PY experiments/exp55_journal_crosscorpus/build.py --corpus $C > $L/build_$C.log 2>&1 || exit 1
for m in large-v3 base; do [ -f $D/cascade_$m.jsonl ] || cp data/journal/covost2_full/cascade_$m.jsonl $D/cascade_$m.jsonl; done
$PY experiments/exp52_journal_features/run.py --corpus $C --part units > $L/units_$C.log 2>&1
$PY experiments/exp52_journal_features/run.py --corpus $C --part prosody > $L/prosody_$C.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 $PY experiments/exp51_journal_cascade/run.py --corpus $C --model large-v3 >> $L/cascade_${C}_large-v3.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY experiments/exp51_journal_cascade/run.py --corpus $C --model base >> $L/cascade_${C}_base.log 2>&1
wait
flock /tmp/term_en.lock $PY experiments/exp51_journal_cascade/run.py --corpus $C --model large-v3 --terms >> $L/terms_$C.log 2>&1
for m in large-v3 base; do
  $PY experiments/exp55_journal_crosscorpus/labels.py --corpus $C --model $m > $L/labels_${C}_$m.log 2>&1
done
echo DONE > $L/done_$C
