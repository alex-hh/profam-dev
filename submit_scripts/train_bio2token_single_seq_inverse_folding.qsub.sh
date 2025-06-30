#!/bin/bash

# Train ProFam

#$ -l tmem=127G
#$ -l gpu=true
#$ -l gpu_type=(a40|a100|a100_80)
#$ -l h_rt=119:55:30
#$ -S /bin/bash
#$ -N bio2tIF
#$ -o /SAN/orengolab/cath_plm/ProFam/qsub_logs/
#$ -wd /SAN/orengolab/cath_plm/ProFam/profam
#$ -P cath
#$ -j y

date
hostname
echo "#################### QSUB SCRIPT START ####################"
cat "$0" # print the contents of this file to the log
echo "####################  QSUB SCRIPT END  ####################"
conda activate venvPF
ROOT_DIR='/SAN/orengolab/cath_plm/ProFam/profam'
cd $ROOT_DIR
export WANDB__SERVICE_WAIT=300
export PYTHONPATH=$PYTHONPATH:$ROOT_DIR

# ---------------------------------------------------------------------------
# Clean up any stray processes occupying the GPU(s) that have been assigned to
# this job. This makes sure the training job starts with free GPUs even when
# previous jobs have crashed and left processes behind.
# ---------------------------------------------------------------------------
nvidia-smi
echo "Checking for existing processes on assigned GPU(s)..."
# If CUDA_VISIBLE_DEVICES is set by the scheduler we only look at those IDs,
# otherwise fall back to all GPUs on the node.
if [ -z "$CUDA_VISIBLE_DEVICES" ]; then
  VISIBLE_GPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader)
else
  VISIBLE_GPUS=$CUDA_VISIBLE_DEVICES
fi

for GPU in $(echo $VISIBLE_GPUS | tr ',' ' '); do
  echo "GPU $GPU:"
  # Query any compute processes running on this GPU
  PIDS=$(nvidia-smi -i $GPU --query-compute-apps=pid --format=csv,noheader,nounits | xargs)
  if [ -z "$PIDS" ]; then
    echo "  No running processes found."
  else
    echo "  Killing processes: $PIDS"
    for PID in $PIDS; do
      # We might not have permission to kill processes owned by other users;
      # ignore failures so the script continues.
      kill -9 $PID 2>/dev/null || true
    done
  fi
done

python ${ROOT_DIR}/src/train.py \
experiment=inverse_folding/foldseek_reps_bio2token_inverse_folding
date