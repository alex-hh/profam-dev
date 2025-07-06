import pandas as pd
import glob
import os
means = []
rows_w_tokens = 0
pq_paths = glob.glob("../data/foldseek/foldseek_reps_single/train_test_split_v2/train/bio2token_parquets_debug2/*.parquet")
for p in pq_paths:
    df = pd.read_parquet(p)
    df['has_tokens'] = df.N_bio2t.apply(lambda x: x[0].sum() > 0)
    means.append(df.has_tokens.mean())
    rows_w_tokens += df.has_tokens.sum()
bp=1
print("proportion rows with tokens=", sum(means) / len(means))
print(f"Rows with tokens = {rows_w_tokens}")