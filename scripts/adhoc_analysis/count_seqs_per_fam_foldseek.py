import pandas as pd
import glob
import os

pqs = glob.glob("../data/foldseek/foldseek_s50_struct/**/*.parquet")

counts = []
for pq in pqs:
    df = pd.read_parquet(pq)
    for i, row in df.iterrows():
        counts.append(len(row.accessions))
        print(len(row.accessions))


    print("Average:", sum(counts)/ len(counts))
print("Average:", sum(counts)/ len(counts))
