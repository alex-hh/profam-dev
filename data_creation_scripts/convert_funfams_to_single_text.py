import argparse
import glob
import os
from typing import List, Optional, Tuple, Dict
import pandas as pd
import numpy as np

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, desc=""):
        print(desc)
        return iterable

def _cluster_level_from_col(col: str) -> float:
    """Extract the clustering level as a float from a column name like 'cluster_ids_0_95'."""
    level_str = col.replace("cluster_ids_", "")
    return float(level_str.replace("_", "."))


def _col_from_cluster_level(level: float) -> str:
    """Return column name corresponding to clustering level."""
    s = ("%.3f" % level).rstrip("0").rstrip(".")  # ensure e.g. 0.2 not 0.200
    s = s.replace(".", "_")
    return f"cluster_ids_{s}"


def _generate_groups(row: pd.Series, seq_count: int, min_lvl: float, cluster_cols_map: Dict[float, str]):
    """Return list of lists of sequence indices that satisfy min_lvl criteria.

    A group must contain at least 2 sequences (non-singleton).
    We group by min_lvl column to ensure all sequences in a group have at least min_lvl sequence identity.
    """
    indices_all = list(range(seq_count))
    def _cluster_ids(level: float):
        col = cluster_cols_map[level]
        return row[col]

    groups: List[List[int]] = []
    cluster_ids = _cluster_ids(min_lvl)
    unique_ids = np.unique(cluster_ids)
    for cid in unique_ids:
        inds = [i for i, c in enumerate(cluster_ids) if c == cid]
        if len(inds) > 1:
            # Add safety check
            if max(inds) >= seq_count:
                print(f"Warning: Found invalid index {max(inds)} in cluster {cid} for level {min_lvl}. Max valid index is {seq_count-1}")
                continue
            groups.append(inds)
    return groups


def process_split(parquet_dir: str, output_dir: str, split_name: str):
    print(f"Processing split: {split_name}")
    print(f"  Input: {parquet_dir}")
    print(f"  Output: {output_dir}")
    
    parquet_files = sorted(glob.glob(os.path.join(parquet_dir, "*.parquet")))
    if not parquet_files:
        print(f"  No parquet files found in {parquet_dir}")
        return

    os.makedirs(output_dir, exist_ok=True)
    
    # Define output files
    # We create one .sequences file and one .mapping file per split.
    # E.g. split_name="train_filtered" -> "train_filtered.sequences", "train_filtered_min0.mapping"
    output_seq_path = os.path.join(output_dir, f"{split_name}.sequences")
    
    seq_fh = open(output_seq_path, "w")
    
    # Check first file for coords and clustering levels
    first_df = pd.read_parquet(parquet_files[0])
    
    has_coords = all(col in first_df.columns for col in ["N", "CA", "C", "O"]) and "plddts" in first_df.columns
    coords_fh = None
    if has_coords:
        output_coords_path = os.path.join(output_dir, f"{split_name}.coords")
        coords_fh = open(output_coords_path, "w")
        print(f"  Detected coordinates columns. Will write to {output_coords_path}")

    # Determine clustering levels
    cluster_cols = [c for c in first_df.columns if c.startswith("cluster_ids_")]
    levels = sorted([_cluster_level_from_col(c) for c in cluster_cols])
    cluster_cols_map = {l: _col_from_cluster_level(l) for l in levels}
    
    print(f"  Clustering levels found: {levels}")

    mapping_dict: Dict[str, List[Tuple[str, str]]] = {f"min{level}": [] for level in levels}
    mapping_dict["min0"] = []
    
    seq_global_index = 0
    seq_file_name = os.path.basename(output_seq_path)
    
    for parquet_file in tqdm(parquet_files, desc=f"Merging {split_name}"):
        df = pd.read_parquet(parquet_file)
        seq_col = "msta_seqs" if "msta_seqs" in df.columns else "sequences"
        
        for row_idx, row in df.iterrows():
            if seq_col not in row:
                print(f"Warning: '{seq_col}' column missing in row {row_idx} of {parquet_file}")
                continue
                
            sequences = row[seq_col]
            accessions = row["accessions"]
            
            if len(sequences) != len(accessions):
                print(f"Warning: length mismatch (seqs vs accessions) in {parquet_file} row {row_idx}")
                continue
            
            seq_count = len(sequences)
            
            # Build local cluster maps for this row (to re-index cluster IDs from 0..N locally)
            cluster_id_maps = {}
            for level in levels:
                col = cluster_cols_map[level]
                unique_ids = sorted(list(set(row[col])))
                cluster_id_maps[level] = {old_id: new_id for new_id, old_id in enumerate(unique_ids)}
            
            indices_for_row = []
            for i in range(seq_count):
                accession = accessions[i]
                seq = sequences[i]
                
                # Construct extended ID with cluster indices if applicable
                cluster_indices = []
                for level in levels:
                    old_cluster_id = row[cluster_cols_map[level]][i]
                    new_cluster_id = cluster_id_maps[level][old_cluster_id]
                    cluster_indices.append(str(new_cluster_id))
                
                if cluster_indices:
                    extended_id = f"{accession}/{'.'.join(cluster_indices)}"
                else:
                    extended_id = accession
                
                # Write sequence
                seq_fh.write(f">{extended_id}\n{seq}\n")
                
                # Write coords if applicable
                if has_coords:
                    coords_fh.write(f">{extended_id}\n")
                    for atom in ["N", "CA", "C", "O"]:
                        coords_fh.write(f"{atom}:\n")
                        # Ensure flat array
                        coords = np.asarray(row[atom][i]).ravel()
                        coords_str = ",".join([f"{x:.3f}" for x in coords])
                        coords_fh.write(f"{coords_str}\n")
                    coords_fh.write("plddts:\n")
                    plddts_arr = np.asarray(row["plddts"][i]).ravel()
                    plddt_str = ",".join([f"{x:.1f}" for x in plddts_arr])
                    coords_fh.write(f"{plddt_str}\n")
                
                indices_for_row.append(seq_global_index)
                seq_global_index += 1
            
            # --- Mapping Logic ---
            
            # 1. min0 (all sequences in the row belong to the family)
            if seq_count >= 1:
                inds_str = ",".join(map(str, indices_for_row))
                mapping_line = f"{seq_file_name}:{inds_str}"
                
                fam_id = row.get("fam_id")
                # Check if fam_id is valid (not NaN)
                if pd.notna(fam_id):
                    mapping_dict["min0"].append((str(fam_id), mapping_line))
                else:
                    # If no fam_id, map each sequence individually
                    for i, global_idx in enumerate(indices_for_row):
                        mapping_line = f"{seq_file_name}:{global_idx}"
                        mapping_dict["min0"].append((accessions[i], mapping_line))

            # 2. Other levels (clusters)
            for min_lvl in levels:
                groups = _generate_groups(row, seq_count, min_lvl, cluster_cols_map)
                for g_ix, inds in enumerate(groups):
                    global_inds = [indices_for_row[i] for i in inds]
                    inds_str = ",".join(map(str, global_inds))
                    mapping_line = f"{seq_file_name}:{inds_str}"
                    
                    # For cluster mappings, we append .g_ix to fam_id
                    fam_key = f'{row["fam_id"]}.{g_ix}' if pd.notna(row["fam_id"]) else f"cluster_{min_lvl}_{row_idx}.{g_ix}"
                    mapping_dict[f"min{min_lvl}"].append((fam_key, mapping_line))

    seq_fh.close()
    if coords_fh:
        coords_fh.close()
        
    print(f"  Writing mapping files for {split_name}...")
    for min_lvl, entries in mapping_dict.items():
        if not entries:
            continue
            
        mapping_file_path = os.path.join(output_dir, f"{split_name}_{min_lvl}.mapping")
        with open(mapping_file_path, "w") as mf:
            current_fam = None
            for i, (fam_id, mapping_line) in enumerate(entries):
                if fam_id != current_fam:
                    if i != 0:
                        mf.write("\n")
                    mf.write(f">{fam_id}\n")
                    current_fam = fam_id
                mf.write(f"{mapping_line}")
    
    print(f"  Finished processing {split_name}.")


def main():
    # Target input directory provided by user
    base_input_dir = "/mnt/disk2/cath_plm/data/funfams/s50_parquets_filtered_no_discontinuous_clustered/train_test_split_v2"
    
    # Infer output directory by replacing 'parquets' with 'text'
    # Assumption: "s50_parquets_..." -> "s50_text_..."
    base_output_dir = base_input_dir.replace("parquets", "text")
    
    print(f"Base Input Directory: {base_input_dir}")
    print(f"Base Output Directory: {base_output_dir}")
    
    # Splits to look for
    possible_splits = ["train_filtered", "val_filtered", "test_filtered", "train", "val", "test"]
    
    found_any = False
    for split in possible_splits:
        input_dir = os.path.join(base_input_dir, split)
        if os.path.exists(input_dir) and os.path.isdir(input_dir):
            found_any = True
            output_dir = os.path.join(base_output_dir, split)
            process_split(input_dir, output_dir, split)
    
    if not found_any:
        print("No split directories found (e.g. train_filtered, test_filtered, etc.)")

if __name__ == "__main__":
    main()

