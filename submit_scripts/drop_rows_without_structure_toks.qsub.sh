#!/bin/bash

#$ -l tmem=31.9G
#$ -l h_vmem=31.9G
#$ -l h_rt=23:55:30
#$ -S /bin/bash
#$ -N dropRows
#$ -o /SAN/orengolab/cath_plm/ProFam/qsub_logs/
#$ -wd /SAN/orengolab/cath_plm/ProFam/profam
#$ -t 1
#$ -j y

date
hostname
echo "#################### QSUB SCRIPT START ####################"
cat "$0" # print the contents of this file to the log
echo "#################### QSUB SCRIPT END  ####################"
conda activate venvPF
export ROOT_DIR='/SAN/orengolab/cath_plm/ProFam/profam'
export PYTHONPATH=$ROOT_DIR:$PYTHONPATH
python scripts/adhoc_analysis/drop_rows_without_structure_toks.py 

date