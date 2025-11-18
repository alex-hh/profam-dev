tsv_path = "/Users/judewells/Documents/dataScienceProgramming/cath_plm/data/afdb_disordered/non_domain_regions_annotated_v2.tsv"
fasta_path = "/Users/judewells/Documents/dataScienceProgramming/cath_plm/data/afdb_disordered/non_domain_regions_annotated_v2.fasta"
stride_path = "/Users/judewells/Documents/dataScienceProgramming/chainsaw/stride"

import requests

uniprot_id = "Q5VSL9"

# 1. Query AFDB prediction API
resp = requests.get(f"https://alphafold.ebi.ac.uk/api/prediction/{uniprot_id}")
resp.raise_for_status()
pred = resp.json()[0]

# 2. Get URLs from the JSON
pdb_url = pred["pdbUrl"]       # PDB
cif_url = pred["cifUrl"]       # mmCIF
msa_url = pred["msaUrl"]       # A3M MSA (field name as of current API)

# 3. Download files
open(f"{uniprot_id}.pdb", "wb").write(requests.get(pdb_url).content)
open(f"{uniprot_id}.a3m", "wb").write(requests.get(msa_url).content)