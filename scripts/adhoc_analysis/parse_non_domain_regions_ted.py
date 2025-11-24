import os
import requests
import pandas as pd
import subprocess
import numpy as np
from Bio import SeqIO
from Bio.PDB import PDBParser, PDBIO, Select
from Bio.SeqUtils import seq1

# Constants
DATA_DIR = "/Users/judewells/Documents/dataScienceProgramming/cath_plm/data/afdb_disordered_debug_to_delete"
TSV_PATH = os.path.join(DATA_DIR, "non_domain_regions_annotated_v2.tsv")
FASTA_PATH = os.path.join(DATA_DIR, "non_domain_regions_annotated_v2.fasta")
OUTPUT_DIR = os.path.join(DATA_DIR, "cropped_regions")
STRIDE_EXE = "/Users/judewells/Documents/dataScienceProgramming/chainsaw/stride/stride"

os.makedirs(OUTPUT_DIR, exist_ok=True)

class ResSelect(Select):
    def __init__(self, start, end):
        self.start = start
        self.end = end

    def accept_residue(self, residue):
        return self.start <= residue.id[1] <= self.end

def get_afdb_prediction_files(uniprot_id, output_dir):
    """Downloads PDB and A3M if not already present."""
    pdb_path = os.path.join(output_dir, f"{uniprot_id}.pdb")
    a3m_path = os.path.join(output_dir, f"{uniprot_id}.a3m")
    
    if os.path.exists(pdb_path) and os.path.exists(a3m_path):
        return pdb_path, a3m_path

    print(f"Downloading {uniprot_id}...")
    try:
        resp = requests.get(f"https://alphafold.ebi.ac.uk/api/prediction/{uniprot_id}")
        resp.raise_for_status()
        data = resp.json()
        if not data:
            print(f"No data found for {uniprot_id}")
            return None, None
        pred = data[0]
        
        pdb_url = pred["pdbUrl"]
        msa_url = pred["msaUrl"] # Note: field name might depend on API version, user provided msaUrl
        
        with open(pdb_path, "wb") as f:
            f.write(requests.get(pdb_url).content)
            
        with open(a3m_path, "wb") as f:
            f.write(requests.get(msa_url).content)
            
        return pdb_path, a3m_path
    except Exception as e:
        print(f"Error downloading {uniprot_id}: {e}")
        return None, None

def crop_pdb(input_path, output_path, start, end):
    """Crops PDB to the specified residue range (inclusive)."""
    parser = PDBParser(QUIET=True)
    try:
        structure = parser.get_structure("temp", input_path)
    except Exception as e:
        print(f"Error parsing PDB {input_path}: {e}")
        return ""
        
    io = PDBIO()
    io.set_structure(structure)
    io.save(output_path, ResSelect(start, end))
    
    # Extract sequence from cropped PDB for verification
    # Re-parse cropped structure
    try:
        structure = parser.get_structure("cropped", output_path)
    except Exception as e:
        print(f"Error parsing cropped PDB {output_path}: {e}")
        return ""
        
    seq_chars = []
    for model in structure:
        for chain in model:
            for residue in chain:
                if residue.id[0] == ' ': # Skip heteroatoms
                    seq_chars.append(seq1(residue.get_resname()))
    return "".join(seq_chars)

def crop_a3m(input_path, output_path, start, end):
    """
    Crops A3M MSA to the columns corresponding to the query sequence residues start to end.
    Assumes the first sequence is the query and has no gaps in match columns.
    """
    if not os.path.exists(input_path):
        return False
        
    with open(input_path, "r") as f:
        lines = f.readlines()
    
    if not lines:
        return False

    # Process first sequence (query) to find string indices
    # We assume standard A3M where 1st seq is query
    # Find index of start-th match state and end-th match state
    
    query_header = lines[0]
    query_seq = lines[1].strip()
    
    # Map residue index to string index in query
    # Query in A3M from AFDB shouldn't have gaps usually, but let's be safe
    match_count = 0
    start_idx = -1
    end_idx = -1
    
    for i, char in enumerate(query_seq):
        if char.isupper() or char == '-': 
            match_count += 1
            if match_count == start:
                start_idx = i
            if match_count == end:
                end_idx = i
                break # We found the end match column
    
    if start_idx == -1 or end_idx == -1:
        print(f"Could not find range {start}-{end} in query sequence of length {match_count}")
        return False

    # Function to slice a sequence based on match states
    def slice_seq(seq):
        # We need to keep match columns start to end
        # And inserts in between
        # Strategy: count match states. 
        # Keep everything from (start-th match state) to (end-th match state + trailing inserts)
        
        curr_match = 0
        s_idx = -1
        e_idx = -1
        
        for i, c in enumerate(seq):
            if c.isupper() or c == '-':
                curr_match += 1
                if curr_match == start:
                    s_idx = i
                if curr_match == end:
                    e_idx = i
                    break
        
        if s_idx != -1 and e_idx != -1:
            # Include trailing inserts after the last match state
            temp_e = e_idx + 1
            while temp_e < len(seq) and seq[temp_e].islower():
                temp_e += 1
            return seq[s_idx:temp_e]
        return ""

    with open(output_path, "w") as out:
        for i in range(0, len(lines), 2):
            header = lines[i]
            seq = lines[i+1].strip()
            cropped_seq = slice_seq(seq)
            if cropped_seq:
                out.write(header)
                out.write(cropped_seq + "\n")
    return True

def run_stride_and_parse(pdb_path):
    """Runs Stride and returns proportions of SS types."""
    if not os.path.exists(pdb_path):
        return None
        
    try:
        # Run stride
        result = subprocess.run([STRIDE_EXE, pdb_path], capture_output=True, text=True)
        if result.returncode != 0:
            print(f"Stride failed for {pdb_path}: {result.stderr}")
            return None

        # Parse output
        # ASG lines
        ss_counts = {'H': 0, 'E': 0, 'C': 0, 'Total': 0}
        
        for line in result.stdout.splitlines():
            if line.startswith("ASG"):
                # Format: ASG  RES C  NUM  ORD   SS
                # SS code is at index 24
                if len(line) > 24:
                    ss_code = line[24]
                    # Grouping
                    # Helix: H, G, I
                    # Sheet: E, B
                    # Coil: T, C, S, " " (Turn, Coil, Bend)
                    if ss_code in ['H', 'G', 'I']:
                        ss_counts['H'] += 1
                    elif ss_code in ['E', 'B']:
                        ss_counts['E'] += 1
                    else:
                        ss_counts['C'] += 1
                    ss_counts['Total'] += 1
        
        if ss_counts['Total'] == 0:
            return None
            
        return {
            'helix': ss_counts['H'] / ss_counts['Total'],
            'sheet': ss_counts['E'] / ss_counts['Total'],
            'coil': ss_counts['C'] / ss_counts['Total']
        }

    except Exception as e:
        print(f"Error running stride: {e}")
        return None

def process_spans(row, span_type, pdb_full, a3m_full, fasta_dict):
    """
    Process a list of spans (ordered_spans or gap_intervals) for a given row.
    Returns a list of dictionaries containing the results for each span.
    """
    chain_id = row['chain_id']
    spans_str = str(row.get(span_type, ''))
    
    if spans_str == 'nan' or not spans_str.strip():
        return []

    results = []
    spans = spans_str.split(',')
    
    for span in spans:
        try:
            start, end = map(int, span.split('-'))
        except ValueError:
            print(f"Invalid span format {span} for {chain_id} in {span_type}")
            continue
        
        span_id = f"{chain_id}_{start}_{end}"
        cropped_pdb = os.path.join(OUTPUT_DIR, f"{span_id}.pdb")
        cropped_a3m = os.path.join(OUTPUT_DIR, f"{span_id}.a3m")
        
        # Crop PDB
        pdb_seq = crop_pdb(pdb_full, cropped_pdb, start, end)
        
        # Crop MSA
        crop_a3m(a3m_full, cropped_a3m, start, end)
        
        # Verify sequence with FASTA
        # Note: Only doing this if the fasta header matches chain_id/span
        fasta_header = f"{chain_id}/{span}"
        if fasta_header in fasta_dict:
            fasta_seq = str(fasta_dict[fasta_header].seq)
            if pdb_seq != fasta_seq:
                print(f"Sequence mismatch for {fasta_header}")
                # print(f"PDB: {pdb_seq}")
                # print(f"FAS: {fasta_seq}")
        else:
            pass
            # For gap_intervals, it's expected they might not be in the FASTA
            # print(f"Fasta entry not found: {fasta_header}")
        
        # Run Stride
        stats = run_stride_and_parse(cropped_pdb)
        
        row_data = {
            'chain_id': chain_id,
            'uniprot_id': row.get('uniprot_id', chain_id.split('-')[1] if '-' in chain_id else chain_id),
            'span_start': start,
            'span_end': end,
            'span_type': span_type
        }
        
        if stats:
            row_data['stride_helix'] = stats['helix']
            row_data['stride_sheet'] = stats['sheet']
            row_data['stride_coil'] = stats['coil']
        else:
            row_data['stride_helix'] = None
            row_data['stride_sheet'] = None
            row_data['stride_coil'] = None
            
        results.append(row_data)
        
    return results

def main(df_gap_save_path, df_ordered_save_path, single_fasta_dir, max_prop_ss):
    if os.path.exists(df_gap_save_path):
        print(f"Loading existing data from {df_gap_save_path}")
        df_gap = pd.read_csv(df_gap_save_path, sep='\t')
        df_ordered = pd.read_csv(df_ordered_save_path, sep='\t')
    else:
        print("Loading data...")
        df = pd.read_csv(TSV_PATH, sep='\t')
        
        # Index FASTA
        print("Indexing FASTA...")
        if os.path.exists(FASTA_PATH):
            fasta_dict = SeqIO.index(FASTA_PATH, "fasta")
        else:
            print(f"Warning: FASTA file {FASTA_PATH} not found.")
            fasta_dict = {}
        
        all_ordered_data = []
        all_gap_data = []
        
        print(f"Processing {len(df)} rows...")
        
        for idx, row in df.iterrows():
            chain_id = row['chain_id']
            # Extract uniprot_id from chain_id if possible, else assume it's in the row or handle gracefully
            parts = chain_id.split('-')
            if len(parts) >= 2:
                uniprot_id = parts[1]
            else:
                # If chain_id doesn't have dash, assume it is the ID or check another column?
                # The original script assumed chain_id format 'AF-UNIPROT-F1-model_v4' implicitly or similar
                # Original script: uniprot_id = chain_id.split('-')[1]
                try:
                    uniprot_id = parts[1]
                except IndexError:
                    print(f"Skipping row {idx}: Unexpected chain_id format {chain_id}")
                    continue
            
            # Download full files once per chain
            pdb_full, a3m_full = get_afdb_prediction_files(uniprot_id, OUTPUT_DIR)
            
            if not pdb_full:
                continue

            # Process ordered spans
            ordered_results = process_spans(row, 'ordered_spans', pdb_full, a3m_full, fasta_dict)
            all_ordered_data.extend(ordered_results)
            
            # Process gap intervals
            if 'gap_intervals' in row:
                gap_results = process_spans(row, 'gap_intervals', pdb_full, a3m_full, fasta_dict)
                all_gap_data.extend(gap_results)
            
            if (idx + 1) % 10 == 0:
                print(f"Processed {idx + 1} rows")

        # Create DataFrames and save
        print("Saving results...")
        
        df_ordered = pd.DataFrame(all_ordered_data)
        output_ordered = os.path.join(DATA_DIR, "ordered_spans_stride.tsv")
        df_ordered.to_csv(output_ordered, sep='\t', index=False)
        print(f"Saved ordered spans results to {output_ordered}")
        
        if all_gap_data:
            df_gap = pd.DataFrame(all_gap_data)
            output_gap = os.path.join(DATA_DIR, "gap_intervals_stride.tsv")
            df_gap.to_csv(output_gap, sep='\t', index=False)
            print(f"Saved gap intervals results to {output_gap}")
        else:
            print("No gap intervals found or processed.")
    df_gap = df_gap[df_gap['stride_coil'] >= (1 - max_prop_ss)]
    records = list(SeqIO.parse("../data/afdb_disordered/non_domain_regions_annotated_v2.fasta", "fasta"))
    counter = 0
    for idx, row in df_gap.iterrows():
        chain_id = f"{row['chain_id']}/{row['span_start']}-{row['span_end']}"
        matched_record = [r for r in records if r.id == chain_id]
        if len(matched_record) == 0:
            ordered_row = df_ordered[df_ordered['chain_id'] == row['chain_id']].iloc[0]
            if ordered_row['stride_coil'] <= max_prop_ss:
                counter += 1
            chain_id = f"{ordered_row['chain_id']}/{ordered_row['span_start']}-{ordered_row['span_end']}"
            matched_record = [r for r in records if r.id == chain_id]
            if len(matched_record) == 0:
                print(f"No fasta found for {chain_id}")
                continue

            
        record = matched_record[0]
        with open(os.path.join(single_fasta_dir, f"{chain_id.replace('/', '_')}.fasta"), "w") as f:
            f.write(f">{chain_id}\n{record.seq}\n")
    print(f"counted rows where stride_coil <= {max_prop_ss}: {counter}")

if __name__ == "__main__":
    df_gap_save_path = "../data/afdb_disordered/gap_intervals_stride.tsv"
    df_ordered_save_path = os.path.join(DATA_DIR, "ordered_spans_stride.tsv")
    single_fasta_dir = "../data/afdb_disordered_debug_to_delete/single_seq_fastas"
    os.makedirs(single_fasta_dir, exist_ok=True)
    max_prop_ss = 0.25
    main(df_gap_save_path, df_ordered_save_path, single_fasta_dir, max_prop_ss)
