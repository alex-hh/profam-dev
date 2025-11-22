#!/bin/bash

#$ -l tmem=127G
#$ -l gpu=true
#$ -l gpu_type=(a40|a10|a100|a100_80)
#$ -l h_rt=47:55:30
#$ -S /bin/bash
#$ -N FS128Ens8
#$ -P cath
#$ -o /SAN/orengolab/cath_plm/ProFam/qsub_logs/
#$ -wd /SAN/orengolab/cath_plm/ProFam/profam
#$ -t 1-9
#$ -j y

date
hostname
echo "#################### QSUB SCRIPT START ####################"
cat "$0" # print the contents of this file to the log
echo "####################  QSUB SCRIPT END  ####################"
conda activate venvPF
ROOT_DIR='/SAN/orengolab/cath_plm/ProFam/profam'
cd $ROOT_DIR
export PYTHONPATH=$PYTHONPATH:$ROOT_DIR
python ${ROOT_DIR}/scripts/sample_sequences_from_checkpoint_model.py \
--glob "/SAN/orengolab/cath_plm/ProFam/data/val_test_v2_fastas/foldseek/combined_val_test/*.fasta" \
--save_dir /SAN/orengolab/cath_plm/ProFam/sampling_results/profam_foldseek128_ensemble8_25_11_22 \
--sampler ensemble \
--num_prompts_in_ensemble 8 \
--num_samples 20 \
--task_index $(($SGE_TASK_ID - 1)) \
--num_tasks 9

date