import glob
import os
from Bio import SeqIO

input_dir = "../data/val_test_v2_fastas/foldseek/combined_val_test/"
output_dir = "/mnt/disk2/cath_plm/data/val_test_v2_fastas/foldseek/combined_val_test/single_seq_fastas"
fasta_paths = glob.glob(os.path.join(input_dir, "*.fasta"))
for fasta_path in fasta_paths:
    output_fasta_path = os.path.join(output_dir, os.path.basename(fasta_path))
    if not os.path.exists(output_fasta_path):
        record = list(SeqIO.parse(fasta_path, "fasta"))[0]
        with open(output_fasta_path, "w") as f:
            seq = str(record.seq).replace('-', '').replace('\n', '')
            f.write(f">{record.id}\n{seq}\n")