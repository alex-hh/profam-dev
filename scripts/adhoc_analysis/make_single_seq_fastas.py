import glob
import os
from Bio import SeqIO

input_dir = "../data/ec/ec_validation_dataset_clustered_c70_pid_30/alignments/min_count_200_max_percent_gaps_70"
output_dir = "../data/ec/ec_validation_dataset_clustered_c70_pid_30/alignments/min_count_200_max_percent_gaps_70/single_seq_fastas"
fasta_paths = glob.glob(os.path.join(input_dir, "*.fasta"))
for fasta_path in fasta_paths:
    output_fasta_path = os.path.join(output_dir, os.path.basename(fasta_path))
    if not os.path.exists(output_fasta_path):
        record = list(SeqIO.parse(fasta_path, "fasta"))[0]
        with open(output_fasta_path, "w") as f:
            seq = str(record.seq).replace('-', '').replace('\n', '')
            f.write(f">{record.id}\n{seq}\n")