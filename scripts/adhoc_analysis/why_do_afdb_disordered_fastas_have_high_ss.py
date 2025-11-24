import glob
import os
import pandas as pd
from Bio import SeqIO

fastas = glob.glob("../data/afdb_disordered_debug_to_delete/single_seq_fastas/*.fasta")
gap_tsv = pd.read_csv("../data/afdb_disordered_debug_to_delete/gap_intervals_stride.tsv", sep="\t")
ordered_tsv = pd.read_csv("../data/afdb_disordered_debug_to_delete/ordered_spans_stride.tsv", sep="\t")

gap_gt_25_counter = 0
ordered_gt_25_counter = 0
no_matching_counter = 0
for fasta in fastas:
    chain_id = os.path.basename(fasta).split("_v4_")[0] + "_v4"
    span = os.path.basename(fasta).split("_v4_")[1].split(".")[0]
    start, end = span.split("-")
    matching_gap = gap_tsv[(gap_tsv['chain_id'] == chain_id) & (gap_tsv['span_start'] == int(start)) & (gap_tsv['span_end'] == int(end))]
    matching_ordered = ordered_tsv[(ordered_tsv['chain_id'] == chain_id) & (ordered_tsv['span_start'] == int(start)) & (ordered_tsv['span_end'] == int(end))]
    if len(matching_gap) == 0:
        print(f"No gap found for {chain_id} {start} {end}")
        matching_gap = None
    else:
        gap_ss = 1 - matching_gap['stride_coil'].iloc[0]
    if len(matching_ordered) == 0:
        print(f"No ordered found for {chain_id} {start} {end}")
        matching_ordered = None
    else:
        ordered_ss = 1 - matching_ordered['stride_coil'].iloc[0]
    
    if matching_gap is not None and gap_ss > 0.25:
        print(f"Gap SS is {gap_ss} for {chain_id} {start} {end}")
        gap_gt_25_counter += 1
    if matching_ordered is not None and ordered_ss > 0.25:
        print(f"Ordered SS is {ordered_ss} for {chain_id} {start} {end}")
        ordered_gt_25_counter += 1
    if matching_gap is None and matching_ordered is None:
        print(f"No matching gap or ordered found for {chain_id} {start} {end}")
        no_matching_counter += 1
    print(f"Gap GT 25 counter: {gap_gt_25_counter}")
    print(f"Ordered GT 25 counter: {ordered_gt_25_counter}")
    print(f"No matching counter: {no_matching_counter}")