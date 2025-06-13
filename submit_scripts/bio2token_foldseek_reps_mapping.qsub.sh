#!/bin/bash

#$ -l tmem=7.9G
#$ -l h_vmem=7.9G
#$ -l h_rt=23:55:30
#$ -S /bin/bash
#$ -N reps_bio2
#$ -o /SAN/orengolab/cath_plm/ProFam/qsub_logs/
#$ -wd /SAN/orengolab/cath_plm/ProFam/profam
#$ -t 1-200
#$ -j y

date
hostname
echo "#################### QSUB SCRIPT START ####################"
cat "$0" # print the contents of this file to the log
echo "#################### QSUB SCRIPT END  ####################"
conda activate venvPF
export ROOT_DIR='/SAN/orengolab/cath_plm/ProFam/profam'
export PYTHONPATH=$ROOT_DIR:$PYTHONPATH
python scripts/bio2token_foldseek_reps_mapping.py \
--task_index $(($SGE_TASK_ID - 1)) \
--num_tasks $SGE_TASK_LAST

date