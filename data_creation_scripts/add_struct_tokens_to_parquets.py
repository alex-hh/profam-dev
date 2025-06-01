"""
ls
2656.parquet  4315.parquet  5976.parquet  7635.parquet  index.csv
2657.parquet  4316.parquet  5977.parquet  7636.parquet  train_val_test_split_v2
2658.parquet  4317.parquet  5978.parquet  7637.parquet
2659.parquet  4318.parquet  5979.parquet  7638.parquet
265.parquet   4319.parquet  597.parquet   7639.parquet
(venvPF) [jwells@pchuckle foldseek_s50_struct]$ pwd
/SAN/orengolab/cath_plm/ProFam/data/foldseek/foldseek_s50_struct
(venvPF) [jwells@pchuckle foldseek_s50_struct]$ head index.csv 
identifier,parquet_file,cluster_size,sequence_length
A0A2R3EX24,103.parquet,2,64
A0A411ZHH2,103.parquet,3,92
I3LHF9,103.parquet,2,452
A0A1R0H733,103.parquet,4,272
A0A3D0LTF7,103.parquet,3,222
A0A7S1ZB68,103.parquet,2,265
A0A7J2MHK1,103.parquet,2,233
A0A4S2T578,103.parquet,2,169
A0A7Y2B0Z2,103.parquet,2,578
(venvPF) [jwells@pchuckle foldseek_s50_struct]$ wc -l index.csv 
2302909 index.csv

structure token json data is like so:
our goal is to add this data which is in the json files into the parquet files:
(the parquet files do not yet contain structure tokens and we want to add them)
{"A0A3D4EI57": [989, 911, 399, 396, 1679, 2190, 1039, 2124, 2639, 1291,

note that the numbers are the token IDs for backbone atoms N,CA,C,O
repeated for each residue in the protein.

For each of the backbone atoms we add a new column, 
the structure tokenizer we are using is called bio2token
so we will call the columns:
'N_bio2t', 'CA_bio2t', 'C_bio2t', 'O_bio2t'
in the parquet files one row represents one protein family. 
As such there is a sequences column which contains an array of sequences.
and a accessions columns which contains an array of uniprot accession codes
(or other sequence identifier) that identifies each protein in the family.
The accession is the key in the token json and the index file.

Check that the number of structure tokens equals the sequence-length*4

for each sequence construct an array of structure tokens

Here is how data is currently structured in the parquet file:
>>> df.columns
Index(['sequences', 'fam_id', 'N', 'CA', 'C', 'O', 'plddts', 'accessions',
       'af50_cluster_id', 'msta_seqs', 'msta_3di'],
      dtype='object')
>>> type(df.iloc[0]["N"])
<class 'numpy.ndarray'>
>>> type(df.iloc[0]["N"][0])
<class 'numpy.ndarray'>
>>> type(df.iloc[0]["N"][0][0])
<class 'numpy.float16'>
>>> len(df.iloc[0].sequences)
15
>>> len(df.iloc[0]["N"])
15
>>> len(df.iloc[0]["N"][0])
504
>>> len(df.iloc[0]["N"][1])
474
>>> len(df.iloc[0]["N"][2])
522

# note that currently we store atom xyz coords consecutively for each AA 
# backbone atom. hence why we divide by 3 to recover the sequence length
# the new tokens encode one integer per atom.
# the maximum token identity is 2047 so use the most efficient memory
# data type for this
>>> len(df.iloc[0].sequences[0])
168
>>> len(df.iloc[0]['N'][0]) / 3
168.0

we want to be able to process the parquet files in parallel (by task index)
for each parquet file we iterate of the rows for each protein in each row
we look up which json file contains the structure tokens for that sequence 
and load the relevant json extract the structure tokens and add them to the parquet.

Actually to make things more efficient when we load the parquet file we will 
work out which accessions need to be loaded from which jsons and when we 
load the json we process all rows in the parquet file correspond to that
json.

"""
import argparse
import os
import json
import pandas as pd
import glob
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from collections import defaultdict

def create_struct_token_idx(json_dir):
    with open(os.path.join(json_dir, "../bio2token_index.csv"), "w") as f:
        f.write("accession,filename\n")
        for i, jpath in enumerate(glob.glob(f"{json_dir}/*.json")):
            if i % 10 == 0:
                print(f"processed {i} jsons")
            acc2tok = json.load(open(jpath, "r"))
            accessions = acc2tok.keys()
            fname = os.path.basename(jpath).split(".")[0].strip()
            for acc in accessions:
                f.write(f"{acc.strip()},{fname}\n")
                
def get_accession2json(json_dir):
    index_path = f"{json_dir}/../bio2token_index.csv"
    if not os.path.exists(f"{json_dir}/../bio2token_index.csv"):
        create_struct_token_idx(json_dir)
    accession2json = pd.read_csv(f"{json_dir}/../bio2token_index.csv")
    accession2json = dict(zip(
        accession2json.accession,
        accession2json.filename
    ))
    return accession2json


def main(args):
    token_jsons = sorted(glob.glob(f"{args.token_json_dir}/*.json"))
    parquets = sorted(glob.glob(args.parquet_pattern))
    acc2json = get_accession2json(args.token_json_dir)

    assert len(token_jsons) > 0, "No token JSON files found"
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
            json_path = os.path.join(args.token_json_dir, f"{json_file}.json")
            
            if not os.path.exists(json_path):
                print(f"Warning: JSON file {json_path} not found")
                continue
                
            print(f"  Loading JSON: {json_file} (for {len(row_acc_pairs)} sequences)")
            
            # Load this JSON file once
            with open(json_path, 'r') as f:
                json_data = json.load(f)
            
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
                        df.at[row_idx, 'N_bio2t'] = np.array(n_tokens, dtype=object)
                        df.at[row_idx, 'CA_bio2t'] = np.array(ca_tokens, dtype=object)
                        df.at[row_idx, 'C_bio2t'] = np.array(c_tokens, dtype=object)
                        df.at[row_idx, 'O_bio2t'] = np.array(o_tokens, dtype=object)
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
                            
                            df.at[row_idx, 'N_bio2t'] = np.array(current_n_tokens, dtype=object)
                            df.at[row_idx, 'CA_bio2t'] = np.array(current_ca_tokens, dtype=object)
                            df.at[row_idx, 'C_bio2t'] = np.array(current_c_tokens, dtype=object)
                            df.at[row_idx, 'O_bio2t'] = np.array(current_o_tokens, dtype=object)
        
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
                
                df.at[row_idx, 'N_bio2t'] = np.array(n_tokens, dtype=object)
                df.at[row_idx, 'CA_bio2t'] = np.array(ca_tokens, dtype=object)
                df.at[row_idx, 'C_bio2t'] = np.array(c_tokens, dtype=object)
                df.at[row_idx, 'O_bio2t'] = np.array(o_tokens, dtype=object)
        
        # Save updated parquet file
        if not args.overwrite:
            output_dir = os.path.join(os.path.dirname(p), "bio2token_parquets")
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
        "--index_path",
        default="../data/foldseek/foldseek_s50_struct/index.csv",
        help="path to csv file which maps accession to parquet filename"
    )
    
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite original parquet files instead of creating new ones with '_with_struct_tokens' suffix"
    )
    
    args = parser.parse_args()
    main(args)