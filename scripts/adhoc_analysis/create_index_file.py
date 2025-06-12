import json
import glob
import os
import argparse
import pandas as pd
# identifier,parquet_file,cluster_size,sequence_length
def main(args):
    parquets = sorted(glob.glob(args.parquet_pattern))
    print(f"Found {len(parquets)} parquet files")
    rows = []
    for pq in parquets:
        print(f"Processing {pq}")
        df = pd.read_parquet(pq)
        for i, row in df.iterrows():
            new_row = {
                "identifier": row["fam_id"],
                "parquet_file": os.path.basename(pq),
                "cluster_size": len(row["accessions"]),
                "sequence_length": len(row["sequences"][0])
            }
            rows.append(new_row)
    df = pd.DataFrame(rows)
    df.to_csv(args.index_file, index=False)
    print(f"Wrote {len(df)} rows to {args.index_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--index_file", 
        type=str, 
        default="../data/foldseek/foldseek_reps_single/index.csv"
    )
    parser.add_argument(
        "--parquet_pattern", 
        type=str, 
        default="../data/foldseek/foldseek_reps_single/train_test_split_v2/*/*.parquet"
    )
    args = parser.parse_args()
    main(args)