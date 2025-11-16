import glob
import os
from Bio import SeqIO


pattern = "../data/ec/ec_validation_dataset_clustered_c70_pid_30/alignments/min_count_200_max_percent_gaps_70/*_cluster_aln.filtered.fasta"
fasta_paths = glob.glob(pattern)
for fasta_path in fasta_paths:
    output_fasta_path = os.path.join(os.path.dirname(fasta_path),"single_seq_fastas", f"{os.path.basename(fasta_path).replace('.fasta', '')}_one_seq.fasta")
    if not os.path.exists(output_fasta_path):
        records = list(SeqIO.parse(fasta_path, "fasta"))
        SeqIO.write(records[:1], output_fasta_path, "fasta")