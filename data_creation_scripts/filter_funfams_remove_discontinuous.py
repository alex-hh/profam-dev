import argparse
import glob
import os
import pandas as pd
from tqdm import tqdm

def load_exclusion_list(path):
    print(f"Loading exclusion list from {path}")
    with open(path, "r") as f:
        return set(line.strip() for line in f if line.strip())

def filter_and_process_row(row, exclusion_set, stats):
    """
    Filter a single family row.
    Returns the modified row, or None if the family should be dropped.
    Updates stats dictionary in place.
    """
    accessions = row['accessions']
    sequences = row['sequences']
    
    # Ensure we have lists (parquet might load as numpy array or other)
    if not isinstance(accessions, list): accessions = list(accessions)
    if not isinstance(sequences, list): sequences = list(sequences)
    
    indices_to_keep = []
    dropped_seqs = 0
    
    for i, acc in enumerate(accessions):
        if acc not in exclusion_set:
            indices_to_keep.append(i)
        else:
            dropped_seqs += 1
            
    stats['sequences_dropped'] += dropped_seqs
    
    if len(indices_to_keep) < 2:
        stats['families_dropped'] += 1
        return None
        
    new_accessions = [accessions[i] for i in indices_to_keep]
    # Remove gap characters from sequences
    new_sequences = [sequences[i].replace("-", "") for i in indices_to_keep]
    
    # Create new row with updated fields
    new_row = row.copy()
    new_row['accessions'] = new_accessions
    new_row['sequences'] = new_sequences
    
    stats['families_kept'] += 1
    return new_row

def process_split(split_name, input_pattern, output_root, exclusion_set):
    files = sorted(glob.glob(input_pattern))
    if not files:
        print(f"No files found for {split_name} with pattern {input_pattern}")
        return

    print(f"Processing {split_name}: {len(files)} files found.")
    
    all_filtered_rows = []
    stats = {'families_dropped': 0, 'families_kept': 0, 'sequences_dropped': 0}
    
    for f in tqdm(files, desc=f"Reading {split_name}"):
        df = pd.read_parquet(f)
        for _, row in df.iterrows():
            processed = filter_and_process_row(row, exclusion_set, stats)
            if processed is not None:
                all_filtered_rows.append(processed)
                
    print(f"Stats for {split_name}:")
    print(f"  Families kept: {stats['families_kept']}")
    print(f"  Families dropped (<2 seqs): {stats['families_dropped']}")
    print(f"  Sequences dropped (excluded): {stats['sequences_dropped']}")
    
    if not all_filtered_rows:
        print(f"No families remained for {split_name}. Skipping output.")
        return
        
    combined_df = pd.DataFrame(all_filtered_rows)
    
    # Construct output path: output_root/{split_name}/combined.parquet
    split_out_dir = os.path.join(output_root, split_name)
    os.makedirs(split_out_dir, exist_ok=True)
    
    # Use a single output filename to ensure a single mapping file is generated later
    out_path = os.path.join(split_out_dir, f"{split_name}_filtered.parquet")
    
    print(f"Writing {len(combined_df)} rows to {out_path}")
    combined_df.to_parquet(out_path)

def main():
    parser = argparse.ArgumentParser(description="Filter FunFams parquets to remove discontinuous domains and gaps.")
    parser.add_argument("--exclusion_list", default="../data/ted/ted_discontinuous_domains.list", 
                        help="Path to the file containing accessions to exclude.")
    parser.add_argument("--input_root", default="../data/funfams/s50_parquets/train_test_split_v2",
                        help="Root directory containing the split subdirectories (e.g. train_filtered).")
    parser.add_argument("--output_root", default="../data/funfams/s50_parquets_filtered_no_discontinuous/train_test_split_v2",
                        help="Root directory for the filtered output.")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.exclusion_list):
        print(f"Error: Exclusion list not found at {args.exclusion_list}")
        return
        
    exclusion_set = load_exclusion_list(args.exclusion_list)
    print(f"Loaded {len(exclusion_set)} excluded accessions.")
    
    # Process each split category
    # Assumes directories are named train_filtered, val_filtered, test_filtered based on user glob
    splits = ["train_filtered", "val_filtered", "test_filtered"]
    
    for split in splits:
        pattern = os.path.join(args.input_root, split, "*.parquet")
        process_split(split, pattern, args.output_root, exclusion_set)
        print("-" * 50)

if __name__ == "__main__":
    main()

