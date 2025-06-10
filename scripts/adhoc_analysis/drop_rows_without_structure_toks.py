import pandas as pd
import glob
import os
pq_paths = glob.glob("/SAN/orengolab/cath_plm/ProFam/data/foldseek/foldseek_reps_single/train_test_split_v2/*/bio2token_parquets/*.parquet")
print(f"Found {len(pq_paths)} parquet files")
for pq_path in pq_paths:
    df = pd.read_parquet(pq_path)
    drop_indices = []
    for i, row in df.iterrows():
        if row.N_bio2t[0].sum() == 0:
            drop_indices.append(i)
    if len(drop_indices) > 0:
        df = df.drop(drop_indices)
    print(f"Dropped {len(drop_indices)} rows from {pq_path} which had {len(df)} rows")
    if len(df) == 0:
        print(f"Removing {pq_path} because it has no structure tokens")
        os.remove(pq_path)
    else:
        df.to_parquet(pq_path, index=False)

