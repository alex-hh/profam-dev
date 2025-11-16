date
python /mnt/disk2/cath_plm/profam/scripts/sample_sequences_from_checkpoint_model.py \
--save_dir "debug_sample_gen_time" \
--glob "/mnt/disk2/cath_plm/profam/data/example_data/expasy_ec/1_1_1_2.fasta" \
--sampler single \
--num_samples 200 \
--max_tokens 8192 \
--task_index 0 \
--seed 42 \
--num_tasks 1

date