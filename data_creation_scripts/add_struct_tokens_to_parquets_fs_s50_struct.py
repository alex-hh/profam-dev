"""
Add structural residue-level tokens (N, CA, C, O) to each parquet in a dataset.

Assumptions
-----------
1. Structural token JSON files live *uncompressed* in a directory, one per parquet,
   and share the same basename.  For example, `999.parquet` ⇔ `999.json`.
2. Each JSON file maps UniProt accessions (strings) → a flat list of `uint16`
   tokens.  The list length must equal `sequence_length × 4` (N, CA, C, O for
   every residue).
3. A job can be sharded across *num_tasks*.  If *task_index* ≥ 0 the script only
   touches the corresponding slice of parquets.
4. For every task we write a CSV summary containing, for each processed parquet:
     • total_rows              – number of rows in the parquet
     • total_accessions        – sum(len(accessions)) over all rows
     • matched_rows            – rows where *all* accessions had tokens
     • matched_accessions      – count of accessions with tokens

Usage example
-------------
python add_struct_tokens_to_parquets.py \
    --parquet_pattern "../data/foldseek/foldseek_s50_struct/*.parquet" \
    --token_json_dir "../data/foldseek/foldseek_s50_struct/bio2token_tokens" \
    --task_index 0 --num_tasks 4
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

###############################################################################
# Core helpers
###############################################################################


def _add_tokens_to_dataframe(df: pd.DataFrame, json_data: Dict[str, List[int]]) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Populate *df* with structural tokens from *json_data*.

    Returns the modified dataframe and a statistics dict used for logging.
    """

    total_rows = len(df)
    total_accessions = 0
    matched_rows = 0
    matched_accessions = 0

    # Pre-allocate lists for the new columns
    n_all, ca_all, c_all, o_all = [], [], [], []

    # Iterate row-wise to preserve the list-of-lists structure expected by down-
    # stream code.  Row-wise Python loops are acceptable as typical parquet
    # shards are small (≈ few-hundred rows).
    for _, row in df.iterrows():
        sequences: List[str] = row["sequences"]
        accessions: List[str] = row["accessions"]

        row_n, row_ca, row_c, row_o = [], [], [], []
        row_fully_matched = True

        for seq, acc in zip(sequences, accessions):
            seq_len = len(seq)
            total_accessions += 1

            tokens = json_data.get(acc)
            if tokens is not None and len(tokens) == seq_len * 4:
                # Reshape into (L, 4)
                arr = np.array(tokens, dtype=np.uint16).reshape(seq_len, 4)
                row_n.append(arr[:, 0])
                row_ca.append(arr[:, 1])
                row_c.append(arr[:, 2])
                row_o.append(arr[:, 3])
                matched_accessions += 1
            else:
                row_fully_matched = False
                zeros = np.zeros(seq_len, dtype=np.uint16)
                row_n.append(zeros)
                row_ca.append(zeros)
                row_c.append(zeros)
                row_o.append(zeros)

        if row_fully_matched:
            matched_rows += 1

        n_all.append(row_n)
        ca_all.append(row_ca)
        c_all.append(row_c)
        o_all.append(row_o)

    df = df.copy()
    df["N_bio2t"] = n_all
    df["CA_bio2t"] = ca_all
    df["C_bio2t"] = c_all
    df["O_bio2t"] = o_all

    stats = {
        "total_rows": total_rows,
        "total_accessions": total_accessions,
        "matched_rows": matched_rows,
        "matched_accessions": matched_accessions,
    }
    return df, stats

###############################################################################
# Main driver
###############################################################################


def process_parquet(
    parquet_path: Path,
    json_dir: Path,
    overwrite: bool,
) -> Tuple[str, Dict[str, int]]:
    """Process a single parquet and return logging statistics."""

    basename = parquet_path.stem  # e.g. "999"
    json_path = json_dir / f"{basename}.json"

    if not json_path.exists():
        raise FileNotFoundError(f"Expected JSON file not found: {json_path}")

    # Load parquet and JSON
    df = pd.read_parquet(parquet_path)
    with json_path.open("r") as f:
        json_data = json.load(f)

    # Populate tokens
    df, stats = _add_tokens_to_dataframe(df, json_data)

    # Persist updated parquet
    if overwrite:
        output_path = parquet_path
    else:
        out_dir = parquet_path.parent / "bio2token_parquets_v3"
        out_dir.mkdir(parents=True, exist_ok=True)
        output_path = out_dir / parquet_path.name

    pq.write_table(pa.Table.from_pandas(df), output_path)
    try:
        rel = output_path.relative_to(Path.cwd())
    except ValueError:
        rel = output_path
    print(f"Saved updated parquet → {rel}")

    stats["parquet"] = parquet_path.name
    return str(output_path), stats

###############################################################################
# CLI
###############################################################################


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Add structural tokens to parquet files")

    p.add_argument(
        "--task_index",
        type=int,
        default=-1,
        help="Index of the current task (0-based).  -1 ⇒ process all parquets.",
    )
    p.add_argument(
        "--num_tasks",
        type=int,
        default=1,
        help="Total number of tasks used to shard the work.",
    )
    p.add_argument(
        "--token_json_dir",
        default="../data/foldseek/foldseek_s50_struct/bio2token_tokens",
        help="Directory that contains the *.json token files.",
    )
    p.add_argument(
        "--parquet_pattern",
        default="../data/foldseek/foldseek_s50_struct/*.parquet",
        help="Glob pattern pointing at the parquet files to process.",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the original parquet file instead of writing to a new directory.",
    )
    p.add_argument(
        "--log_dir",
        default="../qsub_logs/add_struct/fs50",
        help="Directory where CSV task logs will be stored.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    parquet_paths = sorted(Path(p).resolve() for p in glob.glob(args.parquet_pattern))
    if not parquet_paths:
        raise ValueError("No parquet files found with the provided pattern.")

    token_json_dir = Path(args.token_json_dir).resolve()
    if not token_json_dir.is_dir():
        raise NotADirectoryError(f"token_json_dir not found: {token_json_dir}")

    # Determine slice for the current task
    if args.task_index >= 0:
        if not (0 <= args.task_index < args.num_tasks):
            raise ValueError("task_index must be in the range [0, num_tasks)")
        batch = len(parquet_paths) // args.num_tasks
        start = batch * args.task_index
        end = len(parquet_paths) if args.task_index == args.num_tasks - 1 else start + batch
        parquet_paths = parquet_paths[start:end]
        print(f"Task {args.task_index}/{args.num_tasks} processing {len(parquet_paths)} parquets")
    else:
        print(f"Processing all {len(parquet_paths)} parquets in a single task…")

    # ---------------------------------------------------------------------
    logs = []
    for idx, parquet_path in enumerate(parquet_paths, 1):
        print(f"[{idx}/{len(parquet_paths)}] {parquet_path}")
        _, stats = process_parquet(parquet_path, token_json_dir, args.overwrite)
        logs.append(stats)

    # ---------------------------------------------------------------------
    # Write task-level CSV log
    log_dir = Path(args.log_dir).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    log_name = (
        f"add_struct_tokens_task_{args.task_index}.csv" if args.task_index >= 0 else "add_struct_tokens_log.csv"
    )
    log_path = log_dir / log_name
    pd.DataFrame(logs).to_csv(log_path, index=False)
    try:
        log_rel = log_path.relative_to(Path.cwd())
    except ValueError:
        log_rel = log_path
    print(f"Log written → {log_rel}")


if __name__ == "__main__":
    main()