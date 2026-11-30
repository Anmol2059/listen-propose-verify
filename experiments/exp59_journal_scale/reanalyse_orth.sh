#!/bin/sh
# Re-analysis after the orthographic correction of the judge (exp58 orth_fix.py, 2026-11-25; since 17:45 on
# every judged stage: recognition, cascade, MT, interpreter):
# y_asr_sem changed (term_domain: 8.5/8.7/13.2% -> 2.8/4.8/4.2%), so every analysis that reads it is redone.
# Same commands as master_v4.sh lane A. Log logs/orth_master.log, marker logs/done_orth.
cd /mnt/thau08a/aguragain/TFM
PY=venv/bin/python
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
L=experiments/exp59_journal_scale/logs; T=experiments/exp60_journal_terms
step() { echo "$(date '+%F %T') $*" >> $L/orth_master.log; }
step "start"
cp data/journal/sem_labels_large-v3.parquet data/journal/sem_labels.parquet
for td in term_domain rare_main; do
  $PY $T/disc_eval.py --termdef $td > $L/orth_disc_eval_$td.log 2>&1
done
$PY experiments/exp59_journal_scale/replicate.py --kind gbm --termdef term_domain --models large-v3,base > $L/orth_replicate_term_domain.log 2>&1 && step "replicate term_domain"
$PY experiments/exp54_journal_predict/run.py --model large-v3 --subset term_domain > $L/orth_predict_epic_term_domain.log 2>&1 && step "exp54 term_domain"
TERMDEF=term_domain $PY experiments/exp56_journal_groups/run.py > $L/orth_groups_term_domain.log 2>&1 && step "exp56 groups"
N_PERM=1000 TERMDEF=term_domain $PY experiments/exp56_journal_groups/robust.py > $L/orth_groups_robust.log 2>&1 && step "exp56 Holm + permutation"
touch $L/done_orth_main
for td in term_key rare_main rare_doc term_sugd term_tfidf term_llm term_fused; do
  $PY experiments/exp59_journal_scale/replicate.py --kind gbm --termdef $td --models large-v3 --nboot 300 > $L/orth_replicate_$td.log 2>&1
done
touch $L/done_orth; step "ALL DONE"
