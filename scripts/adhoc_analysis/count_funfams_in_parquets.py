import glob
import pandas as pd

pattern = "../data/funfams/s50_parquets/train_test_split_v2/train_filtered/*.parquet"
parquet_files = glob.glob(pattern)

sequence_counter = 0
family_counter = 0
family_sizes = []
family_ids = []
zero_length_family_counter = 0
single_sequence_family_counter = 0

for parquet_file in parquet_files:
    df = pd.read_parquet(parquet_file)
    family_ids.extend(df["fam_id"].unique())
    family_counter += len(df)
    sequence_counter += sum(len(sequences) for sequences in df["sequences"])
    zero_length_family_counter += sum(1 for sequences in df["sequences"] if len(sequences) == 0)    
    single_sequence_family_counter += sum(1 for sequences in df["sequences"] if len(sequences) == 1)

print(f"Total number of unique families by id: {len(set(family_ids))}")
print(f"Total number of sequences: {sequence_counter}")
print(f"Total number of families by len(df): {family_counter}")
print(f"Total number of zero length families: {zero_length_family_counter}")
print(f"Total number of single sequence families: {single_sequence_family_counter}")