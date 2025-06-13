"""
Iterate over all the parquet files and take a maximum of 5 
structures to be considered representative of the family.
discard all the others.
"""

import pandas as pd
import glob
import shutil
import os
import json
import argparse
import random
import numpy as np

def main():
    json_pattern = "../data/foldseek/foldseek_s50_struct/bio2token_tokens/**/*.json"
    parquet_dir = "../data/foldseek/foldseek_s50_struct/"
    json_files = glob.glob(json_pattern)
    for json_file in json_files:
        print(json_file)
        with open(json_file, "r") as f:
            tokens = json.load(f)
        original_len = len(tokens)
        file_id = os.path.basename(json_file).split(".")[0]
        file_path = f"{parquet_dir}/{file_id}.parquet"
        if not os.path.exists(file_path):
            print(f"File {file_path} does not exist")
            continue
        df = pd.read_parquet(file_path)
        for i, row in df.iterrows():
            if len(row.accessions) <= 5:
                continue
            else:
                possible_accessions = set(row.accessions).intersection(set(tokens.keys()))
                if len(possible_accessions) <=5:
                    continue
                if row.fam_id in possible_accessions:
                    keepers = [row.fam_id] + random.sample(
                        list(possible_accessions - set([row.fam_id])), 
                        4
                        )
                else:
                    keepers = random.sample(
                        list(possible_accessions), 
                        5
                        )
                dropped_accessions = possible_accessions - set(keepers)
                for acc in dropped_accessions:
                    if acc in tokens:
                        del tokens[acc]
        # resave reduced json file
        with open(json_file, "w") as f:
            json.dump(tokens, f)

        print(df.shape)
        print(original_len,"->", len(tokens))


if __name__ == "__main__":
    main()
