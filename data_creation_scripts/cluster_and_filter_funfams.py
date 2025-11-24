#!/usr/bin/env python3

"""
Created based on cluster_within_families.py

This script filters sequences within families in a parquet file.
For each family (row):
1. Runs mmseqs clustering at 20% sequence identity and 70% coverage.
2. Identifies the largest cluster.
3. Keeps ONLY sequences in that largest cluster.
4. Discards the family if the largest cluster has < 2 sequences.

It supports processing a subset of rows (task partitioning) to allow parallel execution on a single large parquet file.
"""

import os
import sys
import argparse
import subprocess
import uuid
import numpy as np
import pandas as pd
import shutil
import time
from collections import Counter

ERROR_LOGS = []

def run_mmseqs_easy_cluster(fasta_file: str,
                            out_prefix: str,
                            min_seq_id: float,
                            coverage: float,
                            threads: int):
    """
    Runs mmseqs easy-cluster on the given FASTA file.
    """
    cmd = [
        "mmseqs", "easy-cluster",
        fasta_file,
        out_prefix,
        out_prefix,
        "--min-seq-id", str(min_seq_id),
        "-c", str(coverage),
        "--cov-mode", "0", # Bidirectional coverage
        "--threads", str(threads),
        "--remove-tmp-files", "1",
        "--cluster-mode", "1"
    ]
    # specific to this environment or user preferences, usually silent or explicit logging
    # subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(cmd, check=True, capture_output=True)

    cluster_tsv = f"{out_prefix}_cluster.tsv"
    return cluster_tsv


def parse_mmseqs_cluster_results(cluster_tsv: str, sequence_ids: list) -> np.ndarray:
    """
    Parses mmseqs cluster output.
    Returns an array of cluster IDs corresponding to sequence_ids.
    """
    if not os.path.isfile(cluster_tsv):
        # Return array of unique IDs (singletons) if something failed, or empty
        # But ideally we want robust handling. 
        # If file missing, assume all singletons? Or fail?
        # Let's assume all singletons if output missing (clustering failed to produce output for some reason?)
        return np.array(sequence_ids, dtype=str)
    
    # Check if file is empty
    if os.path.getsize(cluster_tsv) == 0:
        # If empty, it usually means all sequences are singletons in some versions, 
        # or input was empty. But input check happens before.
        # We will assume singletons (cluster_id = accession).
        return np.array(sequence_ids, dtype=str)

    # mmseqs output: cluster_rep <tab> member
    # We need to map member -> cluster_rep
    cluster_df = pd.read_csv(cluster_tsv, sep="\t", header=None, names=['cluster_rep', 'member'])
    
    # Create a map
    member_to_rep = dict(zip(cluster_df['member'], cluster_df['cluster_rep']))
    
    # Assign cluster IDs. If not in map, it's a singleton (itself is rep)
    # Note: mmseqs easy-cluster usually outputs all members. 
    # If a seq is not in output, treat as singleton.
    cluster_ids = []
    for seq_id in sequence_ids:
        cluster_ids.append(member_to_rep.get(seq_id, seq_id))
        
    return np.array(cluster_ids, dtype=str)


def filter_family_sequences(sequences: np.ndarray,
                            accessions: np.ndarray,
                            min_seq_id: float,
                            coverage: float,
                            threads: int,
                            temp_root: str):
    """
    Clusters sequences and returns the filtered (reduced) sequences and accessions
    corresponding to the largest cluster.
    Returns (None, None) if the largest cluster has < 2 sequences.
    """
    if len(sequences) < 2:
        return None, None

    # Generate a unique directory for this clustering job
    unique_dir = os.path.join(temp_root, uuid.uuid4().hex)
    os.makedirs(unique_dir, exist_ok=True)
    out_prefix = os.path.join(unique_dir, "cluster")
    fasta_file = os.path.join(unique_dir, "input.fasta")

    try:
        # Write sequences to FASTA
        with open(fasta_file, 'w') as f:
            for i, seq in enumerate(sequences):
                f.write(f">{accessions[i]}\n{seq}\n")

        # Run mmseqs
        try:
            cluster_tsv = run_mmseqs_easy_cluster(
                fasta_file, out_prefix, min_seq_id, coverage, threads
            )
        except subprocess.CalledProcessError as e:
            print(f"Error running mmseqs: {e}", file=sys.stderr)
            return None, None
        except Exception as e:
            print(f"Unexpected error: {e}", file=sys.stderr)
            return None, None

        cluster_ids = parse_mmseqs_cluster_results(cluster_tsv, accessions)
        
        # Find largest cluster
        counts = Counter(cluster_ids)
        if not counts:
             return None, None
             
        largest_cluster_id, size = counts.most_common(1)[0]
        
        if size < 2:
            return None, None
            
        # Filter indices
        indices_to_keep = [i for i, cid in enumerate(cluster_ids) if cid == largest_cluster_id]
        
        filtered_sequences = sequences[indices_to_keep]
        filtered_accessions = accessions[indices_to_keep]
        
        return filtered_sequences, filtered_accessions

    finally:
        if os.path.exists(unique_dir):
            shutil.rmtree(unique_dir)


def process_parquet_chunk(parquet_path: str,
                          output_path: str,
                          task_index: int,
                          num_tasks: int,
                          min_seq_id: float,
                          coverage: float,
                          threads: int):
    
    print(f"Reading {parquet_path}...")
    df = pd.read_parquet(parquet_path)
    total_rows = len(df)
    
    # Calculate chunk
    chunk_size = (total_rows + num_tasks - 1) // num_tasks
    start_idx = task_index * chunk_size
    end_idx = min(start_idx + chunk_size, total_rows)
    
    if start_idx >= total_rows:
        print(f"Task {task_index}: Start index {start_idx} >= total rows {total_rows}. Nothing to do.")
        return

    print(f"Task {task_index}/{num_tasks}: Processing rows {start_idx} to {end_idx} ({end_idx - start_idx} rows)")
    
    # Slice the dataframe
    df_chunk = df.iloc[start_idx:end_idx].copy()
    
    filtered_rows = []
    temp_root = os.path.join(os.path.dirname(output_path), f"temp_mmseqs_{task_index}")
    os.makedirs(temp_root, exist_ok=True)
    
    families_kept = 0
    families_dropped = 0
    
    start_time = time.time()
    
    for idx, row in df_chunk.iterrows():
        sequences = row['sequences']
        accessions = row['accessions']
        
        # Ensure numpy arrays of strings
        if not isinstance(sequences, np.ndarray):
            sequences = np.array(list(sequences), dtype=str)
        else:
            sequences = sequences.astype(str)
            
        if not isinstance(accessions, np.ndarray):
            accessions = np.array(list(accessions), dtype=str)
        else:
            accessions = accessions.astype(str)
            
        new_seqs, new_accs = filter_family_sequences(
            sequences, accessions, min_seq_id, coverage, threads, temp_root
        )
        
        if new_seqs is not None:
            new_row = row.copy()
            new_row['sequences'] = new_seqs
            new_row['accessions'] = new_accs
            filtered_rows.append(new_row)
            families_kept += 1
        else:
            families_dropped += 1
            
        if (families_kept + families_dropped) % 100 == 0:
            print(f"Task {task_index}: Processed {families_kept + families_dropped} families. Kept: {families_kept}, Dropped: {families_dropped}")

    # Cleanup temp root
    if os.path.exists(temp_root):
        shutil.rmtree(temp_root)
        
    print(f"Task {task_index} finished. Kept {families_kept}, Dropped {families_dropped}. Time: {time.time() - start_time:.2f}s")
    
    if not filtered_rows:
        print(f"No families kept for task {task_index}. No output file will be created.")
        return

    # Create result DataFrame
    result_df = pd.DataFrame(filtered_rows)
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    print(f"Writing {len(result_df)} rows to {output_path}")
    result_df.to_parquet(output_path)


def main():
    parser = argparse.ArgumentParser(description="Filter FunFams by clustering (20% ID, 70% cov). Keep largest cluster only.")
    parser.add_argument("--input_parquet", default="../data/funfams/s50_parquets_filtered_no_discontinuous/train_test_split_v2/train_filtered/train_filtered_filtered.parquet", help="Path to input parquet file.")
    parser.add_argument("--output_dir", default="../data/funfams/s50_parquets_filtered_no_discontinuous_clustered/train_test_split_v2/train_filtered/", help="Directory to save output chunks.")
    parser.add_argument("--task_index", type=int, default=0, help="Task index (0-based).")
    parser.add_argument("--num_tasks", type=int, default=1, help="Total number of tasks.")
    parser.add_argument("--threads", type=int, default=12, help="Threads for mmseqs.")
    
    args = parser.parse_args()
    
    min_seq_id = 0.3
    coverage = 0.8
    
    # Determine output filename
    # e.g. input_basename_part_00.parquet
    base_name = os.path.splitext(os.path.basename(args.input_parquet))[0]
    out_filename = f"{base_name}_part_{args.task_index:03d}.parquet"
    output_path = os.path.join(args.output_dir, out_filename)
    
    process_parquet_chunk(
        args.input_parquet,
        output_path,
        args.task_index,
        args.num_tasks,
        min_seq_id,
        coverage,
        args.threads
    )

if __name__ == "__main__":
    main()

