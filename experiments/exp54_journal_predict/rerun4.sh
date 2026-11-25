#!/bin/sh
# v4: stem-matched English labels (exp53 fix), six recognizers
cd /mnt/thau08a/aguragain/TFM
. venv/bin/activate
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
R=experiments/exp54_journal_predict/results
python experiments/exp54_journal_predict/run.py --model large-v3 --subset rare --ssl > $R/v4_predict_large-v3_rare.log 2>&1 &
for m in large-v3-turbo medium small base w2v-xlsr-es; do
  python experiments/exp54_journal_predict/run.py --model $m --subset rare > $R/v4_predict_${m}_rare.log 2>&1 &
done
python experiments/exp56_journal_groups/run.py > experiments/exp56_journal_groups/results/groups_v4.log 2>&1
python experiments/exp57_journal_speaker_state/run.py --part icc > experiments/exp57_journal_speaker_state/results/icc_v4.log 2>&1
wait
