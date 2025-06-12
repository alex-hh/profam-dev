#!/bin/bash

#$ -l tmem=7.9G
#$ -l h_vmem=7.9G
#$ -l h_rt=23:55:30
#$ -S /bin/bash
#$ -N idx
#$ -o /SAN/orengolab/cath_plm/ProFam/qsub_logs/
#$ -wd /SAN/orengolab/cath_plm/ProFam/profam
#$ -j y

date
hostname
echo "#################### QSUB SCRIPT START ####################"
cat "$0" # print the contents of this file to the log
echo "#################### QSUB SCRIPT END  ####################"
conda activate venvPF
export ROOT_DIR='/SAN/orengolab/cath_plm/ProFam/profam'
export PYTHONPATH=$ROOT_DIR:$PYTHONPATH
python scripts/adhoc_analysis/create_index_file.py \
--parquet_pattern "../data/foldseek/foldseek_reps_single/train_test_split_v2/*/*.parquet" \
--index_file "../data/foldseek/foldseek_reps_single/train_test_split_v2/index.csv"

date