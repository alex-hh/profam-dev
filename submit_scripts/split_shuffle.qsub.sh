#!/bin/bash

#$ -l tmem=32G
#$ -l h_vmem=32G
#$ -l h_rt=23:55:30
#$ -S /bin/bash
#$ -N shuffReps
#$ -o /SAN/orengolab/cath_plm/ProFam/qsub_logs/
#$ -wd /SAN/orengolab/cath_plm/ProFam/profam
#$ -t 1-13
#$ -j y

date
hostname
echo "#################### QSUB SCRIPT START ####################"
cat "$0" # print the contents of this file to the log
echo "#################### QSUB SCRIPT END  ####################"
conda activate venvPF
ROOT_DIR='/SAN/orengolab/cath_plm/ProFam/profam'
cd $ROOT_DIR

# Add ROOT_DIR to PYTHONPATH
export PYTHONPATH=$ROOT_DIR:$PYTHONPATH
python data_creation_scripts/shuffling/split_shuffle.py \
--input_dir /SAN/orengolab/cath_plm/ProFam/data/foldseek/foldseek_reps_single/train_test_split_v2/train  \
--output_dir /SAN/orengolab/cath_plm/ProFam/data/foldseek/foldseek_reps_single/train_test_split_v2/train_shuffled \
--task_index $((SGE_TASK_ID-1)) \
--num_tasks $SGE_TASK_LAST \
--chunks_per_file 20
