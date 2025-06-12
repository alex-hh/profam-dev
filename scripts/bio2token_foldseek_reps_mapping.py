import pandas as pd
import json
import os
import argparse
import glob
import shutil
import tarfile
import numpy as np

"""
first we create a mapping which tells us which 
bio2token json file maps to which parquet files
then after creating the mapping we iterate over 
all of the json files which have at least 1 parquet
associated with them and then we
decompress the json file and for each parquet associated
with that json file add the structural tokens to the parquet
"""


def create_bio2token_mappings(bio2token_index_path):
    b2a_mapping = {}
    df = pd.read_csv(bio2token_index_path)
    a2b_mapping = dict(zip(df["accession"], df["filename"]))
    mapping_path = "../data/foldseek/foldseek_s50_struct/bio2token_to_accession_mapping.json"
    if not os.path.exists(mapping_path):
        for index, row in df.iterrows():
            accession = row["accession"]
            bio2token = row["filename"]
            if bio2token not in b2a_mapping:
                b2a_mapping[bio2token] = []
            b2a_mapping[bio2token].append(accession)
        with open(mapping_path, "w") as f:
            json.dump(b2a_mapping, f, indent=4)
    else:
        with open(mapping_path, "r") as f:
            b2a_mapping = json.load(f)
    return a2b_mapping, b2a_mapping


def create_bio2token_to_parquet_mappings(b2a_mapping):
    fs_reps_single_index_path = "../data/foldseek/foldseek_reps_single/train_test_split_v2/index.csv" = "../data/foldseek/foldseek_reps_single/train_test_split_v2/index.csv"
    fs_reps_df = pd.read_csv(fs_reps_single_index_path)
    fs_accession_to_parquet = dict(zip(fs_reps_df["identifier"], fs_reps_df["parquet_file"]))
    bio2parquet_mapping = {}
    for bio2token, accessions in b2a_mapping.items():
        for accession in accessions:
            if accession in fs_accession_to_parquet:
                parquet_file = fs_accession_to_parquet[accession]
                if bio2token not in bio2parquet_mapping:
                    bio2parquet_mapping[bio2token] = []
                bio2parquet_mapping[bio2token].append(parquet_file)
    return sorted(bio2parquet_mapping)


def get_all_token_files(bio2token_dir):
    json_nested_paths = glob.glob(os.path.join(bio2token_dir, "**", "*.json"), recursive=True)
    compressed_json_nested_paths = glob.glob(os.path.join(bio2token_dir, "**", "*.tar.gz"), recursive=True)
    return json_nested_paths + compressed_json_nested_paths

def main(args):
    bio2token_dir = "../data/foldseek/foldseek_s50_struct/bio2token_tokens"
    bio2token_index_path = "../data/foldseek/foldseek_s50_struct/bio2token_tokens/bio2token_index.csv"
    a2b_mapping, b2a_mapping = create_bio2token_mappings(bio2token_index_path)
    bio2parquet_mapping = create_bio2token_to_parquet_mappings(b2a_mapping)
    all_token_files = get_all_token_files(bio2token_dir)
    print(f"Found {len(all_token_files)} token files")
    batch_size = len(all_token_files) // args.num_tasks
    start_index = args.task_index * batch_size
    if args.task_index == args.num_tasks - 1:
        end_index = len(all_token_files)
    else:
        end_index = start_index + batch_size
    token_files = all_token_files[start_index:end_index]
    print(f"Processing {len(token_files)} token files")
    for token_file in token_files:
        if token_file.endswith(".tar.gz"):
            # decompress the file
            with tarfile.open(token_file, "r:gz") as tar:
                tar.extractall(path=os.path.dirname(token_file))
        token_file = token_file.replace(".tar.gz", "")
        parquet_files = list(set(bio2parquet_mapping[token_file]))
        parquet_files_to_process = []
        for pq_path in parquet_files:
            # Determine the split (train/val/test) from the parquet filename
            split = pq_path.split('_')[0]  # This will get 'train', 'val', or 'test'
            base_dir = os.path.dirname(pq_path)
            bio2token_dir = os.path.join(base_dir, 'bio2token_parquets')
            os.makedirs(bio2token_dir, exist_ok=True)
            
            # Create the new path in the bio2token_parquets directory
            new_pq_path = os.path.join(bio2token_dir, os.path.basename(pq_path))
            
            if os.path.exists(pq_path):
                os.rename(pq_path, new_pq_path + ".lock")
                parquet_files_to_process.append(new_pq_path + ".lock")
            else:
                print(f"Parquet file {pq_path} does not exist")
                continue
        token_file_id = os.path.basename(token_file).split(".")[0]
        accessions_in_token_file = b2a_mapping[token_file_id]
        # Load the JSON data for this token file
        json_path = token_file
        if not os.path.exists(json_path):
            print(f"JSON file {json_path} not found, skipping.")
            continue
        with open(json_path, "r") as f:
            json_data = json.load(f)
        # Process each parquet file
        for pq_path in parquet_files_to_process:
            print(f"Processing parquet: {pq_path}")
            df = pd.read_parquet(pq_path)
            # Initialize new columns if not present
            for col in ["N_bio2t", "CA_bio2t", "C_bio2t", "O_bio2t"]:
                if col not in df.columns:
                    df[col] = [None] * len(df)
            rows_with_tokens = 0
            total_rows = len(df)
            for row_idx, row in df.iterrows():
                n_tokens = []
                ca_tokens = []
                c_tokens = []
                o_tokens = []
                found_any = False
                for seq, acc in zip(row["sequences"], row["accessions"]):
                    seq_len = len(seq)
                    if acc in json_data:
                        tokens = json_data[acc]
                        expected_tokens = seq_len * 4
                        if len(tokens) == expected_tokens:
                            tokens_array = np.array(tokens, dtype=np.uint16)
                            tokens_reshaped = tokens_array.reshape(seq_len, 4)
                            n_tokens.append(tokens_reshaped[:, 0])
                            ca_tokens.append(tokens_reshaped[:, 1])
                            c_tokens.append(tokens_reshaped[:, 2])
                            o_tokens.append(tokens_reshaped[:, 3])
                            found_any = True
                        else:
                            print(f"Warning: Token length mismatch for {acc}. Expected {expected_tokens}, got {len(tokens)}")
                            n_tokens.append(np.zeros(seq_len, dtype=np.uint16))
                            ca_tokens.append(np.zeros(seq_len, dtype=np.uint16))
                            c_tokens.append(np.zeros(seq_len, dtype=np.uint16))
                            o_tokens.append(np.zeros(seq_len, dtype=np.uint16))
                    else:
                        n_tokens.append(np.zeros(seq_len, dtype=np.uint16))
                        ca_tokens.append(np.zeros(seq_len, dtype=np.uint16))
                        c_tokens.append(np.zeros(seq_len, dtype=np.uint16))
                        o_tokens.append(np.zeros(seq_len, dtype=np.uint16))
                df.at[row_idx, "N_bio2t"] = n_tokens
                df.at[row_idx, "CA_bio2t"] = ca_tokens
                df.at[row_idx, "C_bio2t"] = c_tokens
                df.at[row_idx, "O_bio2t"] = o_tokens
                if found_any:
                    rows_with_tokens += 1
            # Save and unlock parquet
            df.to_parquet(pq_path, index=False)
            os.rename(pq_path, pq_path.replace(".lock", ""))
            print(f"Saved and unlocked parquet: {pq_path.replace('.lock', '')}")
            print(f"Rows with tokens added: {rows_with_tokens}/{total_rows}")
        # Clean up decompressed JSON if compressed version exists
        compressed_json = token_file + ".tar.gz"
        if os.path.exists(compressed_json) and os.path.exists(token_file):
            os.remove(token_file)
            print(f"Removed decompressed JSON: {token_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task_index", type=int, default=0)
    parser.add_argument("--num_tasks", type=int, default=1)
    args = parser.parse_args()
    main(args)






