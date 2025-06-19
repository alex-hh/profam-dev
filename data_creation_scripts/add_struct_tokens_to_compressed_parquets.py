"""
Assuming you have created a json file
which maps uniprot accessios to list of struct tokens
this script will add these tokens to the parquet files
"""
import argparse
import os
import json
import pandas as pd
import glob
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import tarfile
from collections import defaultdict

def get_all_token_files(bio2token_dir):
    json_nested_paths = glob.glob(os.path.join(bio2token_dir, "**", "*.json"), recursive=True)
    compressed_json_nested_paths = glob.glob(os.path.join(bio2token_dir, "**", "*.tar.gz"), recursive=True)
    print(f"Found {len(json_nested_paths)} json files and {len(compressed_json_nested_paths)} compressed json files")
    return json_nested_paths + compressed_json_nested_paths

def create_struct_token_idx(json_paths, index_path):
    with open(index_path, "w") as f:
        f.write("accession,filename\n")
        for i, jpath in enumerate(json_paths):
            try:
                if jpath.endswith(".tar.gz"):
                    # decompress the file
                    with tarfile.open(jpath, "r:gz") as tar:
                        tar.extractall(path=os.path.dirname(jpath))
                    jpath_decompressed = jpath.replace(".tar.gz", ".json")
                else:
                    jpath_decompressed = jpath
                if i % 10 == 0:
                    print(f"processed {i} jsons")
                acc2tok = json.load(open(jpath_decompressed, "r"))
                accessions = acc2tok.keys()
                fname = os.path.basename(jpath_decompressed).split(".")[0].strip()
                for acc in accessions:
                    f.write(f"{acc.strip()},{fname}\n")
                if jpath.endswith(".tar.gz"):
                    # delete the decompressed file
                    os.remove(jpath_decompressed)
            except Exception as e:
                print(f"Error processing {jpath}: {e}")
                continue

def get_accession2json(json_dir):
    index_path = f"{json_dir}/bio2token_index.csv"
    if not os.path.exists(index_path):
        json_paths = get_all_token_files(json_dir)
        create_struct_token_idx(json_paths, index_path)
    accession2json = pd.read_csv(index_path)
    accession2json = dict(zip(
        accession2json.accession,
        accession2json.filename
    ))
    return accession2json

def find_json_path(json_base_name: str, token_json_dir: str):
    """Locate a .json or .tar.gz file that matches *json_base_name* under *token_json_dir* (searches
    recursively). Returns a tuple (path, is_compressed). If nothing is found returns (None, None).
    The function raises ValueError when multiple candidate files are found to avoid ambiguity.
    """
    # First, try to find an uncompressed json file
    json_matches = glob.glob(os.path.join(token_json_dir, "**", f"{json_base_name}.json"), recursive=True)
    if len(json_matches) == 1:
        return json_matches[0], False
    if len(json_matches) > 1:
        raise ValueError(f"Multiple .json files found for {json_base_name}: {json_matches[:5]}")

    # Otherwise look for a compressed archive
    tgz_matches = glob.glob(os.path.join(token_json_dir, "**", f"{json_base_name}.tar.gz"), recursive=True)
    if len(tgz_matches) == 1:
        return tgz_matches[0], True
    if len(tgz_matches) > 1:
        raise ValueError(f"Multiple .tar.gz files found for {json_base_name}: {tgz_matches[:5]}")

    return None, None

def main(args):
    token_files = get_all_token_files(args.token_json_dir)
    parquets = sorted(glob.glob(args.parquet_pattern))
    print(f"Found {len(token_files)} token (json or archives) files and {len(parquets)} parquet files")
    acc2json = get_accession2json(args.token_json_dir)
    if args.scratch_dir is not None:
        decompression_dir = os.path.join(args.scratch_dir, "decompressed_task_{args.task_index}")
        os.makedirs(decompression_dir, exist_ok=True)
    else:
        decompression_dir = os.path.join(args.token_json_dir, "..", f"decompressed_task_{args.task_index}")
        os.makedirs(decompression_dir, exist_ok=True)

    assert len(token_files) > 0, "No token files found (.json or .tar.gz)"
    assert len(parquets) > 0, "No parquet files found"
    
    if args.task_index != -1:
        batch_size = len(parquets) // args.num_tasks
        assert batch_size > 0, f"Batch size is 0. Reduce num_tasks or increase parquet files count"
        start = batch_size * args.task_index
        if args.task_index != args.num_tasks - 1:
            end = start + batch_size
        else:
            end = len(parquets) 
        parquets = parquets[start:end]
        print(f"Processing parquets {start} to {end-1} (task {args.task_index}/{args.num_tasks})")
    
    for p_idx, p in enumerate(parquets):
        print(f"Processing parquet {p_idx+1}/{len(parquets)}: {p}")
        df = pd.read_parquet(p)
        
        # Initialize the new columns with empty lists
        df['N_bio2t'] = [None] * len(df)
        df['CA_bio2t'] = [None] * len(df)
        df['C_bio2t'] = [None] * len(df)
        df['O_bio2t'] = [None] * len(df)
        
        # Track which rows have been processed for each sequence
        processed_rows = set()
        
        # Collect all unique accessions needed from this parquet and group by JSON file
        json_to_row_accession_pairs = defaultdict(list)
        missing_accessions = set()
        accession_counter = 0
        matched_accession_counter = 0
        for row_idx, row in df.iterrows():
            sequences = row['sequences']
            accessions = row['accessions']
            accession_counter += len(accessions)
            for seq_idx, (seq, acc) in enumerate(zip(sequences, accessions)):
                if acc in acc2json:
                    matched_accession_counter += 1
                    json_file = acc2json[acc]
                    json_to_row_accession_pairs[json_file].append((row_idx, seq_idx, acc, len(seq)))
                else:
                    missing_accessions.add(acc)
        
        print(f"Found {matched_accession_counter} of {accession_counter} accessions")
        if missing_accessions:
            print(f"Warning: {len(missing_accessions)} accessions not found in JSON index")
            print(f"First few missing: {list(missing_accessions)[:10]}")
            print(f'example json keys: {list(acc2json.keys())[:10]}')
        
        # Process one JSON file at a time
        for json_file, row_acc_pairs in json_to_row_accession_pairs.items():

            json_src_path, is_compressed = find_json_path(json_file, args.token_json_dir)
            if json_src_path is None:
                print(f"Warning: JSON file {json_file} not found")
                continue

            # Extract if compressed
            if is_compressed:
                try:
                    with tarfile.open(json_src_path, "r:gz") as tar:
                        tar.extractall(decompression_dir)
                except (tarfile.TarError, FileNotFoundError) as e:
                    print(f"Error extracting {json_src_path}: {e}")
                    continue
                json_path = os.path.join(decompression_dir, f"{json_file}.json")
                # In some archives the json might be nested inside the tar structure. If the
                # expected path is missing, search for it recursively inside the decompression
                # directory.
                if not os.path.exists(json_path):
                    alt_matches = glob.glob(os.path.join(decompression_dir, "**", f"{json_file}.json"), recursive=True)
                    if len(alt_matches) == 1:
                        json_path = alt_matches[0]
                    elif len(alt_matches) > 1:
                        raise ValueError(f"Multiple extracted json files found for {json_file}: {alt_matches[:5]}")
            else:
                json_path = json_src_path

            if not os.path.exists(json_path):
                print(f"Warning: JSON file {json_path} missing after extraction/lookup")
                continue

            print(f"  Loading JSON: {json_file} (for {len(row_acc_pairs)} sequences)")
            with open(json_path, "r") as f:
                json_data = json.load(f)

            # Remove decompressed json to free space (keep original archive)
            if is_compressed and json_path.startswith(decompression_dir):
                try:
                    os.remove(json_path)
                except FileNotFoundError:
                    pass
            
            # Process all sequences that need data from this JSON
            for row_idx, seq_idx, acc, seq_len in row_acc_pairs:
                if row_idx not in processed_rows:
                    # Initialize token arrays for this row if not already done
                    sequences = df.iloc[row_idx]['sequences']
                    n_tokens = []
                    ca_tokens = []
                    c_tokens = []
                    o_tokens = []
                    
                    # Process all sequences in this row
                    for i, (seq, row_acc) in enumerate(zip(sequences, df.iloc[row_idx]['accessions'])):
                        current_seq_len = len(seq)
                        
                        # Check if we have tokens for this accession in current JSON or need to fill with zeros
                        if row_acc in json_data:
                            tokens = json_data[row_acc]
                            expected_tokens = current_seq_len * 4
                            
                            if len(tokens) == expected_tokens:
                                # Reshape tokens into groups of 4 (N, CA, C, O per residue)
                                tokens_array = np.array(tokens, dtype=np.uint16)
                                tokens_reshaped = tokens_array.reshape(current_seq_len, 4)
                                
                                n_tokens.append(tokens_reshaped[:, 0])
                                ca_tokens.append(tokens_reshaped[:, 1])
                                c_tokens.append(tokens_reshaped[:, 2])
                                o_tokens.append(tokens_reshaped[:, 3])
                            else:
                                print(f"Warning: Token length mismatch for {row_acc}. Expected {expected_tokens}, got {len(tokens)}")
                                n_tokens.append(np.zeros(current_seq_len, dtype=np.uint16))
                                ca_tokens.append(np.zeros(current_seq_len, dtype=np.uint16))
                                c_tokens.append(np.zeros(current_seq_len, dtype=np.uint16))
                                o_tokens.append(np.zeros(current_seq_len, dtype=np.uint16))
                        else:
                            # Check if this accession should be in a different JSON file
                            if row_acc in acc2json and acc2json[row_acc] != json_file:
                                # This will be processed when we get to the correct JSON file
                                n_tokens.append(None)  # Placeholder
                                ca_tokens.append(None)
                                c_tokens.append(None)
                                o_tokens.append(None)
                            else:
                                # No tokens available for this accession
                                if row_acc not in missing_accessions:
                                    print(f"Warning: No tokens found for accession {row_acc}")
                                n_tokens.append(np.zeros(current_seq_len, dtype=np.uint16))
                                ca_tokens.append(np.zeros(current_seq_len, dtype=np.uint16))
                                c_tokens.append(np.zeros(current_seq_len, dtype=np.uint16))
                                o_tokens.append(np.zeros(current_seq_len, dtype=np.uint16))
                    
                    # Update the dataframe row with tokens (only if all sequences have been processed)
                    if all(token is not None for token in n_tokens):
                        df.at[row_idx, 'N_bio2t'] = n_tokens
                        df.at[row_idx, 'CA_bio2t'] = ca_tokens
                        df.at[row_idx, 'C_bio2t'] = c_tokens
                        df.at[row_idx, 'O_bio2t'] = o_tokens
                        processed_rows.add(row_idx)
                
                else:
                    # Row already processed, just update the specific sequence if needed
                    if acc in json_data:
                        tokens = json_data[acc]
                        expected_tokens = seq_len * 4
                        
                        if len(tokens) == expected_tokens:
                            tokens_array = np.array(tokens, dtype=np.uint16)
                            tokens_reshaped = tokens_array.reshape(seq_len, 4)
                            
                            # Update the specific sequence in the existing arrays
                            current_n_tokens = list(df.at[row_idx, 'N_bio2t'])
                            current_ca_tokens = list(df.at[row_idx, 'CA_bio2t'])
                            current_c_tokens = list(df.at[row_idx, 'C_bio2t'])
                            current_o_tokens = list(df.at[row_idx, 'O_bio2t'])
                            
                            current_n_tokens[seq_idx] = tokens_reshaped[:, 0]
                            current_ca_tokens[seq_idx] = tokens_reshaped[:, 1]
                            current_c_tokens[seq_idx] = tokens_reshaped[:, 2]
                            current_o_tokens[seq_idx] = tokens_reshaped[:, 3]
                            
                            df.at[row_idx, 'N_bio2t'] = current_n_tokens
                            df.at[row_idx, 'CA_bio2t'] = current_ca_tokens
                            df.at[row_idx, 'C_bio2t'] = current_c_tokens
                            df.at[row_idx, 'O_bio2t'] = current_o_tokens
            del json_data
        # Fill any remaining unprocessed rows with zeros
        for row_idx in range(len(df)):
            if row_idx not in processed_rows:
                sequences = df.iloc[row_idx]['sequences']
                n_tokens = []
                ca_tokens = []
                c_tokens = []
                o_tokens = []
                
                for seq in sequences:
                    seq_len = len(seq)
                    n_tokens.append(np.zeros(seq_len, dtype=np.uint16))
                    ca_tokens.append(np.zeros(seq_len, dtype=np.uint16))
                    c_tokens.append(np.zeros(seq_len, dtype=np.uint16))
                    o_tokens.append(np.zeros(seq_len, dtype=np.uint16))
                
                df.at[row_idx, 'N_bio2t'] = n_tokens
                df.at[row_idx, 'CA_bio2t'] = ca_tokens
                df.at[row_idx, 'C_bio2t'] = c_tokens
                df.at[row_idx, 'O_bio2t'] = o_tokens
        
        # Save updated parquet file
        if not args.overwrite:
            output_dir = os.path.join(os.path.dirname(p), "bio2token_parquets_debug")
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, os.path.basename(p))
        else:
            output_path = p
        table = pa.Table.from_pandas(df)
        pq.write_table(table, output_path)
        print(f"Saved updated parquet to: {output_path}")

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task_index",
        type=int,
        default=-1
    )
    parser.add_argument(
        "--num_tasks",
        type=int,
        default=1
    )
    parser.add_argument(
        "--token_json_dir",
        default = "../data/foldseek/foldseek_s50_struct/bio2token_tokens"
    )

    parser.add_argument(
        "--parquet_pattern",
        default="../data/foldseek/foldseek_s50_struct/*.parquet"
    )

    
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite original parquet files instead of creating new ones with '_with_struct_tokens' suffix"
    )

    parser.add_argument(
        "--scratch_dir",
        default=None,
        help="Directory to save the debug parquets"
    )
    
    args = parser.parse_args()
    main(args)