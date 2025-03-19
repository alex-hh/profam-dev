#$ -l tmem=127G
#$ -l h_vmem=127G
#$ -l h_rt=72:55:30
#$ -l gpu=true
#$ -l gpu_type=(a100_80)
#$ -S /bin/bash
#$ -N small_llama
#$ -cwd
#$ -P cath
#$ -j y
#$ -R y
#$ -o /SAN/orengolab/cath_plm/ProFam/qsub_logs/
#$ -v TRUNCATION  # 这里说明 TRUNCATION 环境变量将通过 qsub -v 传入

date
hostname

umask 002

echo "#################### QSUB SCRIPT START ####################"
cat "$0"  # 打印脚本内容到日志
echo "#################### QSUB SCRIPT END ####################"

source /SAN/orengolab/plm_embeds/cache/miniconda3/miniconda3/bin/activate profam
export TOKENIZERS_PARALLELISM=false

# 输出传入的 TRUNCATION 参数（例如 True 或 False）
echo "TRUNCATION parameter: ${TRUNCATION}"

# 将 TRUNCATION 参数传递给 Python 脚本
python3 main.py --truncate ${TRUNCATION}

# usage:
# qsub -v TRUNCATION=False -N small_llama_no_trunc run_small_llama.sh
# qsub -v TRUNCATION=True -N small_llama_trunc run_small_llama.sh
