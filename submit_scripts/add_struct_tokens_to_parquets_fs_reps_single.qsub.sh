#!/bin/bash

#$ -l tmem=31.9G
#$ -l h_vmem=31.9G
#$ -l h_rt=23:55:30
#$ -S /bin/bash
#$ -N bio2pq
#$ -l tscratch=10G
#$ -o /SAN/orengolab/cath_plm/ProFam/qsub_logs/
#$ -wd /SAN/orengolab/cath_plm/ProFam/profam
#$ -t 1-20
#$ -j y

date
hostname
echo "#################### QSUB SCRIPT START ####################"
cat "$0" # print the contents of this file to the log
echo "#################### QSUB SCRIPT END  ####################"
conda activate venvPF
export ROOT_DIR='/SAN/orengolab/cath_plm/ProFam/profam'
export PYTHONPATH=$ROOT_DIR:$PYTHONPATH
python data_creation_scripts/add_struct_tokens_to_compressed_parquets.py \
--task_index $(($SGE_TASK_ID - 1)) \
--num_tasks $SGE_TASK_LAST \
--parquet_pattern "../data/foldseek/foldseek_reps_single/train_test_split_v2/*/*.parquet" \
--scratch_dir $SCRATCH_DIR

date
