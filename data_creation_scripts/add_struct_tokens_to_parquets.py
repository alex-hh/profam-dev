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

we want to be able to process the parquet files in parallel.

"""
import argparse
import os
import json
import pandas as pd
import glob

def create_struct_token_idx(json_dir):
    with open(os.path.join(json_dir, "index.csv"), "w") as f:
        f.write("accession,filename\n")
        for i, jpath in enumerate(glob.glob(f"{json_dir}/*.json")):
            if i % 10 == 0:
                print(f"processed {i} jsons")
            acc2tok = json.load(open(jpath, "r"))
            accessions = acc2tok.keys()
            fname = os.path.basename(jpath).split(".")[0]
            for acc in accessions:
                f.write(f"{acc}, {fname}\n")
                
def get_accession2json(json_dir):
    index_path = f"{json_dir}/index.csv"
    if not os.path.exists(f"{json_dir}/index.csv"):
        create_struct_token_idx(json_dir)
    accession2json = pd.read_csv(f"{json_dir}/index.csv")
    accession2json = dict(zip(
        accession2json.accession,
        accession2json.filename
    ))
    return accession2json


def main(args):
    token_jsons = sorted(glob.glob(f"{args.token_json_dir}/*.json"))
    parquets = glob.glob(args.parquet_pattern)
    acc2json = get_accession2json(args.token_json_dir)
    index = pd.read_csv(args.index_path)
    
    assert len(token_jsons)
    if args.task_index != -1:
        batch_size = len(token_jsons) // args.num_tasks
        assert batch_size >0
        start = batch_size * args.task_index
        if args.task_index != args.num_tasks:
            end = start + batch_size
        else:
            end = len(parquets) 
        parquets = parquets[start:end]
    for p in parquets:
        df = pd.read_parquet(p)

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
        default="data/foldseek/foldseek_s50_struct/*.parquet"
    )

    parser.add_argument(
        "--index_path",
        default="data/foldseek/foldseek_s50_struct/index.csv",
        help="path to csv file which maps accession to parquet filename"
    )
    
    args = parser.parse_args()
    main(args)