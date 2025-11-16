import glob
import os
from typing import List, Tuple, Optional

from Bio.PDB import PDBParser, PPBuilder


def wrap_fasta_sequence(sequence: str, line_length: int = 60) -> str:
	"""
	Wrap a sequence string to fixed line length for FASTA formatting.
	"""
	return "\n".join(sequence[i : i + line_length] for i in range(0, len(sequence), line_length))


def extract_polypeptide_sequences(pdb_path: str) -> List[Tuple[str, str]]:
	"""
	Extract sequences from a PDB file using Biopython's PPBuilder.
	Returns a list of tuples: (header, sequence).
	One entry is produced per continuous polypeptide segment.
	"""
	structure_id = os.path.splitext(os.path.basename(pdb_path))[0]
	parser = PDBParser(QUIET=True)
	structure = parser.get_structure(structure_id, pdb_path)

	ppb = PPBuilder()
	polypeptides = ppb.build_peptides(structure, aa_only=False)

	records: List[Tuple[str, str]] = []
	segment_counts_by_chain: dict[str, int] = {}

	for polypeptide in polypeptides:
		# Determine chain id from the first residue in this polypeptide
		chain_id: Optional[str] = None
		if len(polypeptide) > 0:
			first_residue = polypeptide[0]
			chain = first_residue.get_parent()  # Chain
			chain_id = getattr(chain, "id", None)

		# Fallback if chain id not found
		if chain_id is None:
			chain_id = "NA"

		segment_counts_by_chain[chain_id] = segment_counts_by_chain.get(chain_id, 0) + 1
		segment_idx = segment_counts_by_chain[chain_id]

		seq = str(polypeptide.get_sequence())
		if not seq:
			continue

		header = f"{structure_id}|chain:{chain_id}|segment:{segment_idx}|length:{len(seq)}"
		records.append((header, seq))

	return records


def write_fasta(records: List[Tuple[str, str]], output_path: str) -> None:
	"""
	Write multiple FASTA records to output_path.
	"""
	os.makedirs(os.path.dirname(output_path), exist_ok=True)
	with open(output_path, "w") as f:
		for header, sequence in records:
			f.write(f">{header}\n")
			f.write(wrap_fasta_sequence(sequence) + "\n")


pdbs = glob.glob("../CASP15/casp15.targets.TS-domains.public_12.20.2022/*.pdb")

for pdb_path in pdbs:
	try:
		records = extract_polypeptide_sequences(pdb_path)
		# Skip writing an empty FASTA if no sequences were found
		if not records:
			continue
		out_path = os.path.splitext(pdb_path)[0] + ".fasta"
		write_fasta(records, out_path)
	except Exception as e:
		# Best-effort processing; continue with next file
		# If needed, replace with proper logging
		print(f"Failed to process {pdb_path}: {e}")