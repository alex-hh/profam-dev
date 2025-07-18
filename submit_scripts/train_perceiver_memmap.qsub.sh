#!/bin/bash

# Train ProFam

#$ -l tmem=127G
#$ -l gpu=1
#$ -l gpu_type=(a40|a10|a100|a100_80)
#$ -l h_rt=119:55:30
#$ -S /bin/bash
#$ -N pMemmap
#$ -P cath
#$ -o /SAN/orengolab/cath_plm/ProFam/qsub_logs/
#$ -wd /SAN/orengolab/cath_plm/ProFam/profam
#$ -j y
date
hostname
echo "#################### QSUB SCRIPT START ####################"
cat "$0" # print the contents of this file to the log
echo "####################  QSUB SCRIPT END  ####################"
conda activate venvPF
ROOT_DIR='/SAN/orengolab/cath_plm/ProFam/profam'
cd $ROOT_DIR
export WANDB__SERVICE_WAIT=900
export PYTHONPATH=$PYTHONPATH:$ROOT_DIR
export CUDA_LAUNCH_BLOCKING=1
ulimit -Sn 4096
ulimit -Hn 4096
python ${ROOT_DIR}/src/train.py \
experiment=train_perceiver_memmap \
trainer.accumulate_grad_batches=16 \
data.batch_size=16 \
ckpt_path=/SAN/orengolab/cath_plm/ProFam/profam/logs/train_perceiver_fs100/runs/2025-06-22_13-33-02-816125/checkpoints/last.ckpt
date
