import glob
import os
import shutil
import subprocess
import tempfile
from Bio import SeqIO
from Bio.Seq import Seq
import re
import numpy as np
import random
import pandas as pd
from typing import Dict, List, Optional, Tuple
from data_creation_scripts.ec_clustered_validation_dataset import align_with_mafft, run_hhfilter

# =========================
# SCA / covariance utilities
# =========================

# 20 standard amino acids; gaps are ignored for correlation purposes
ALPHABET_20 = "ACDEFGHIKLMNPQRSTVWY"

def _compute_non_gap_column_mask(
    aligned_fasta_path: str,
    max_gap_fraction: float = 0.75,
) -> np.ndarray:
    """
    Compute a boolean mask over columns to keep, removing columns where
    at least `max_gap_fraction` of sequences have a gap ('-' or '.').
    """
    records = list(SeqIO.parse(aligned_fasta_path, "fasta"))
    if len(records) == 0:
        raise ValueError(f"No sequences found in {aligned_fasta_path}")
    seqs = [str(r.seq) for r in records]
    L = len(seqs[0])
    num_sequences = len(seqs)
    keep = np.ones(L, dtype=bool)
    gap_chars = {"-", "."}
    for i in range(L):
        gap_count = sum(1 for s in seqs if s[i] in gap_chars)
        if num_sequences > 0 and (gap_count / num_sequences) >= max_gap_fraction:
            keep[i] = False
    return keep

def _write_fasta_with_column_mask(
    input_fasta_path: str,
    output_fasta_path: str,
    keep_mask: np.ndarray,
) -> None:
    """
    Write sequences from input FASTA with columns filtered by keep_mask.
    """
    records = list(SeqIO.parse(input_fasta_path, "fasta"))
    if len(records) == 0:
        raise ValueError(f"No sequences found in {input_fasta_path}")
    L = len(str(records[0].seq))
    if keep_mask.shape[0] != L:
        raise ValueError("keep_mask length must match alignment length")
    with open(output_fasta_path, "w") as f:
        for r in records:
            s = str(r.seq)
            filtered = "".join(ch for j, ch in enumerate(s) if keep_mask[j])
            f.write(f">{r.id}\n{filtered}\n")


def parse_aligned_fasta_to_indices(
    aligned_fasta_path: str,
    alphabet: str = ALPHABET_20,
) -> Tuple[np.ndarray, List[str]]:
    """
    Parse an aligned FASTA into an integer array of shape (num_sequences, L),
    using 0..19 for the 20 natural amino acids. Gaps ('-') and unknown tokens
    are encoded as -1 and excluded from correlation/counting.

    Returns (indices, sequence_ids).
    """
    records = list(SeqIO.parse(aligned_fasta_path, "fasta"))
    if len(records) == 0:
        raise ValueError(f"No sequences found in {aligned_fasta_path}")
    seq_ids = [r.id for r in records]
    seq_strs = [str(r.seq) for r in records]
    L = len(seq_strs[0])
    for s in seq_strs:
        if len(s) != L:
            raise ValueError("All sequences must be the same aligned length")

    aa_to_index = {aa: i for i, aa in enumerate(alphabet)}
    x = np.full((len(seq_strs), L), -1, dtype=np.int16)
    for n, s in enumerate(seq_strs):
        for i, ch in enumerate(s):
            x[n, i] = aa_to_index.get(ch, -1)
    return x, seq_ids


def compute_symbol_covariances(
    aligned_fasta_path: str,
    alphabet: str = ALPHABET_20,
    return_probabilities: bool = False,
    dtype: np.dtype = np.float32,
    alpha_single: float = 1.0,
    alpha_pair: float = 1.0,
) -> Dict[str, np.ndarray]:
    """
    Compute SCA-style covariances for an aligned MSA over a 20-state alphabet.

    For each position i, j and symbols a, b in the 20-state alphabet:
      covariance[i, j, a, b] = P_ij(a, b) - P_i(a) * P_j(b)

    where probabilities are estimated by relative frequencies across sequences that
      have valid non-gap symbols at both positions (gaps/unknown residues are excluded).

    Returns a dict with:
      - 'covariance': (L, L, S, S) float32 array
      - 'support_pair': (L, L) int32 array (# sequences contributing to each (i, j))
      - 'p_single': (L, S) float32 array of marginal probabilities
      - 'support_single': (L,) int32 array (# sequences contributing to each position)
      - 'counts_single': (L, S) int32 array (symbol-specific counts per position)
      - 'counts_pair': (L, L, S, S) int32 array (symbol-pair counts per position-pair)
      - optionally 'p_pair': (L, L, S, S) if return_probabilities=True
      - 'alphabet': str

    Notes:
      - S = len(alphabet) = 20 by default.
      - The support for each (i, j, a, b) entry is the same across (a, b) and equals support_pair[i, j].
    """
    x, _ = parse_aligned_fasta_to_indices(aligned_fasta_path, alphabet=alphabet)
    num_sequences, L = x.shape
    S = len(alphabet)

    # Known masks: unknown residues are encoded as -1
    known = (x >= 0)

    # One-hot encode known states only (unknown -> all zeros)
    one_hot = np.zeros((num_sequences, L, S), dtype=dtype)
    rows, cols = np.where(known)
    one_hot[rows, cols, x[rows, cols]] = 1.0

    # Single-position counts and probabilities (with pseudocount smoothing)
    counts_single = one_hot.sum(axis=0).astype(np.int32)  # (L, S)
    support_single = known.sum(axis=0).astype(np.int32)  # (L,)
    with np.errstate(divide="ignore", invalid="ignore"):
        denom_single = (support_single[:, None].astype(np.float64) + alpha_single * len(alphabet))
        p_single = (counts_single.astype(np.float64) + alpha_single) / np.maximum(denom_single, 1.0)
        p_single = np.where(np.isfinite(p_single), p_single, 0).astype(dtype)

    # Pairwise counts and support
    # counts_pair[i, j, a, b] = sum_n one_hot[n, i, a] * one_hot[n, j, b]
    counts_pair = np.einsum("nia,njb->ijab", one_hot, one_hot, optimize=True).astype(np.int32)
    support_pair = np.einsum("ni,nj->ij", known.astype(np.int32), known.astype(np.int32), optimize=True).astype(np.int32)

    with np.errstate(divide="ignore", invalid="ignore"):
        denom_pair = (support_pair[:, :, None, None].astype(np.float64) + alpha_pair * (len(alphabet) ** 2))
        p_pair = (counts_pair.astype(np.float64) + alpha_pair) / np.maximum(denom_pair, 1.0)
        p_pair = np.where(np.isfinite(p_pair), p_pair, 0).astype(np.float64)

    # Pair-conditioned marginals for expected term
    # p_i_pair[i,j,a] = sum_b p_pair[i,j,a,b], p_j_pair[i,j,b] = sum_a p_pair[i,j,a,b]
    p_i_pair = p_pair.sum(axis=3)  # (L, L, S)
    p_j_pair = p_pair.sum(axis=2)  # (L, L, S)

    # Covariance: P_ij(a,b) - P_i|pair(a) * P_j|pair(b)
    expected = p_i_pair[:, :, :, None] * p_j_pair[:, :, None, :]
    covariance = (p_pair - expected).astype(dtype)

    out: Dict[str, np.ndarray] = {
        "covariance": covariance,
        "support_pair": support_pair,
        "p_single": p_single,
        "support_single": support_single,
        "counts_single": counts_single,
        "counts_pair": counts_pair,
        "alphabet": np.array(list(alphabet)),
    }
    if return_probabilities:
        out["p_pair"] = p_pair
    return out


def assess_correlation_preservation(
    natural_aligned_fasta: str,
    synthetic_aligned_fastas: List[str],
    min_support: int = 10,
    include_diagonal: bool = False,
    min_symbol_counts: Optional[Tuple[int, int]] = (10,0),
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Compare SCA covariances between a natural MSA and one or more synthetic MSAs.

    For each synthetic MSA, returns metrics including:
      - 'global_r': Pearson correlation across all (i, j, a, b) entries passing support filters
      - 'mean_pair_r', 'median_pair_r': summary stats of pairwise r values (ignoring NaNs)
      - 'coverage': fraction of position pairs (i, j) passing the support filter

    Filtering:
      - Position-pair base filter: both natural and synthetic support_pair[i, j] >= min_support.
      - Non-symmetric row-wise filter: for each (i, j), keep only entries (a, b) where
        amino acid a at position i has count >= min_support in both natural and synthetic.
        No filter is applied on amino acid b at position j. If require_non_gap=True and
        the alphabet includes '-', gap rows/cols are excluded as well.
    """
    # Natural
    nat = compute_symbol_covariances(natural_aligned_fasta, return_probabilities=False)
    cov_nat = nat["covariance"].astype(np.float64)
    sup_nat = nat["support_pair"]
    cnt_single_nat = nat["counts_single"]  # (L, S)
    L = cov_nat.shape[0]
    S = cov_nat.shape[2]

    results: Dict[str, Dict[str, np.ndarray]] = {}

    for syn_path in synthetic_aligned_fastas:
        syn = compute_symbol_covariances(syn_path, return_probabilities=False)
        cov_syn = syn["covariance"].astype(np.float64)
        sup_syn = syn["support_pair"]
        cnt_single_syn = syn["counts_single"]

        if cov_syn.shape != cov_nat.shape:
            raise ValueError(
                f"Shape mismatch between natural {cov_nat.shape} and synthetic {syn_path} {cov_syn.shape}. Alignments must have same length and alphabet."
            )

        # Base mask by column-pair support and diagonal handling
        mask_pairs = (sup_nat >= min_support) & (sup_syn >= min_support)
        if not include_diagonal:
            diag = np.eye(L, dtype=bool)
            mask_pairs &= ~diag

        # Optional: symbol-aware constraints at each single column
        if min_symbol_counts is not None:
            min_i, min_j = int(min_symbol_counts[0]), int(min_symbol_counts[1])
            # Conservative filter: require that the maximum-residue count at i (and j)
            # is at least min_i (min_j) in both nat and syn.
            # def best_count(counts_per_pos: np.ndarray) -> np.ndarray:
            #     return counts_per_pos.max(axis=1)

            best_i_nat = cnt_single_nat.max(axis=1)
            best_j_nat = best_i_nat  # same array, re-index per column later
            best_i_syn = cnt_single_syn.max(axis=1)
            best_j_syn = best_i_syn

            # Build a (L, L) mask from per-column thresholds
            col_ok_nat_i = best_i_nat[:, None] >= min_i
            col_ok_nat_j = best_j_nat[None, :] >= min_j
            col_ok_syn_i = best_i_syn[:, None] >= min_i
            col_ok_syn_j = best_j_syn[None, :] >= min_j
            mask_pairs &= col_ok_nat_i & col_ok_nat_j & col_ok_syn_i & col_ok_syn_j

        # Build non-symmetric amino-acid specific row mask at position i
        # Only include rows (amino acid a) at position i if count >= min_support in BOTH nat and syn
        row_ok_nat = (cnt_single_nat >= min_support)  # (L, S)
        row_ok_syn = (cnt_single_syn >= min_support)  # (L, S)
        row_ok = row_ok_nat & row_ok_syn  # (L, S)

        # Entry-wise mask: (L, L, S, S). Depends on i via row_ok, not on j (non-symmetric)
        # Ensure mask has full (S, S) per-pair shape to match X_full[ii, jj, :, :]
        b_ok = np.ones(S, dtype=bool)  # keep all column symbols (20-state, no gap)
        mask_entries = mask_pairs[:, :, None, None] & row_ok[:, None, :, None] & b_ok[None, None, None, :]

        # We'll compute correlations directly from the full tensors using the entry-wise mask
        X_full = cov_nat
        Y_full = cov_syn

        # Initialize r matrix with NaNs
        pair_r = np.full((L, L), np.nan, dtype=np.float64)

        # Determine which (i, j) have at least one valid (a, b) entry after masking
        has_features = np.any(mask_entries, axis=(2, 3))  # (L, L)
        valid_i, valid_j = np.where(has_features)
        if valid_i.size > 0:
            for ii, jj in zip(valid_i, valid_j):
                mask_ab = mask_entries[ii, jj, :, :]
                x_vec = X_full[ii, jj, :, :][mask_ab]
                y_vec = Y_full[ii, jj, :, :][mask_ab]
                if x_vec.size == 0 or y_vec.size == 0:
                    continue
                r_val = np.corrcoef(x_vec, y_vec)[0, 1]
                pair_r[ii, jj] = r_val

        # Global r over all entries that pass the pair mask
        if np.any(mask_entries):
            x_all = X_full[mask_entries]
            y_all = Y_full[mask_entries]
            if x_all.size > 0 and y_all.size > 0:
                # Pearson correlation of flattened vectors
                x_all_center = x_all - x_all.mean()
                y_all_center = y_all - y_all.mean()
                denom = np.sqrt((x_all_center ** 2).sum() * (y_all_center ** 2).sum())
                global_r = float(x_all_center.dot(y_all_center) / denom) if denom > 0 else float("nan")
            else:
                global_r = float("nan")
        else:
            global_r = float("nan")

        # Coverage: fraction of (i, j) with at least one valid (a, b) entry
        cover_mask = has_features.copy()
        if not include_diagonal:
            # Ensure diagonal is excluded from the denominator and numerator
            diag = np.eye(L, dtype=bool)
            cover_mask &= ~diag
        denom_pairs = float((L * L) - (0 if include_diagonal else L)) if L > 0 else 0.0
        coverage = float(cover_mask.sum()) / denom_pairs if denom_pairs > 0 else 0.0

        results[syn_path] = {
            "global_r": np.array(global_r),
            "mean_pair_r": np.array(np.nanmean(pair_r)),
            "median_pair_r": np.array(np.nanmedian(pair_r)),
            "coverage": np.array(coverage),
        }

    return results

def make_aligned_filtered_fasta(fasta_path: str):
    alignment_dir = os.path.join(os.path.dirname(fasta_path), "alignments")
    os.makedirs(alignment_dir, exist_ok=True)
    aligned_fasta_path = os.path.join(alignment_dir, os.path.basename(fasta_path).replace(".fasta", "_aln.fasta"))
    if not os.path.exists(aligned_fasta_path):
        align_with_mafft(fasta_path, aligned_fasta_path)
    filtered_fasta_path = os.path.join(alignment_dir, os.path.basename(fasta_path).replace(".fasta", "_aln.filtered.fasta"))
    if not os.path.exists(filtered_fasta_path):
        run_hhfilter(aligned_fasta_path, filtered_fasta_path)
    return filtered_fasta_path

def make_combined_aligned_fastas_without_add(natural_fasta: str, synthetic_fasta: str) -> Tuple[str, str, str]:
    align_dir = os.path.join(os.path.dirname(synthetic_fasta), "alignments")
    os.makedirs(align_dir, exist_ok=True)
    concat_fasta_path = os.path.join(align_dir, f"{os.path.basename(synthetic_fasta).replace('.fasta', '')}_concat.fasta")
    if not os.path.exists(concat_fasta_path):
        records_natural = list(SeqIO.parse(natural_fasta, "fasta"))
        # remove the gaps from the natural sequences
        records_synthetic = list(SeqIO.parse(synthetic_fasta, "fasta"))
        # combine the natural and synthetic sequences
        records = records_natural + records_synthetic
        # write the combined sequences to a fasta file
        with open(concat_fasta_path, "w") as f:
            for r in records:
                f.write(f">{r.id}\n{r.seq.replace('-', '').replace('.', '')}\n")
    aligned_fasta_path = os.path.join(align_dir, f"{os.path.basename(synthetic_fasta).replace('.fasta', '')}_concat_aln.fasta")
    if not os.path.exists(aligned_fasta_path):
        align_with_mafft(concat_fasta_path, aligned_fasta_path)
    # Filter high-gap columns (>= 75% gaps) from the combined alignment

    mask = _compute_non_gap_column_mask(aligned_fasta_path, max_gap_fraction=0.75)
    if not np.all(mask):
        with tempfile.NamedTemporaryFile("w", delete=False, dir=align_dir, suffix=".fasta") as tmp_f:
            tmp_path = tmp_f.name
        _write_fasta_with_column_mask(aligned_fasta_path, tmp_path, mask)
        os.replace(tmp_path, aligned_fasta_path)

    return aligned_fasta_path, mask.mean()


def make_combined_aligned_fastas(natural_fasta: str, synthetic_fasta: str) -> Tuple[str, str, str]:
    """
    Keep the natural alignment fixed and add synthetic sequences using MAFFT --add,
    then split the resulting alignment into natural and synthetic parts.

    Returns (natural_aligned_path, synthetic_aligned_path, combined_aligned_path).
    """
    align_dir = os.path.join(os.path.dirname(synthetic_fasta), "alignments")
    os.makedirs(align_dir, exist_ok=True)

    base = os.path.basename(synthetic_fasta).split(".")[0]
    combined_aln_path = os.path.join(align_dir, f"{base}_combined_aln.fasta")
    nat_aln_path = os.path.join(align_dir, f"{base}_natural_aln.fasta")
    syn_aln_path = os.path.join(align_dir, f"{base}_synthetic_aln.fasta")

    # Count natural sequences for splitting
    nat_count = sum(1 for _ in SeqIO.parse(natural_fasta, "fasta"))
    if natural_fasta.endswith(".a3m"):
        records = list(SeqIO.parse(natural_fasta, "fasta"))
        with open(natural_fasta.replace(".a3m", ".fasta"), "w") as f:
            for r in records:
                f.write(f">{r.id}\n{r.seq.replace('-', '').replace('.', '').upper()}\n")
        
        combined_aln_path, prop_cols_kept = make_combined_aligned_fastas_without_add(natural_fasta.replace(".a3m", ".fasta"), synthetic_fasta)
    else:
        try:
            threads = int(os.environ.get("MAFFT_THREADS", "12"))
        except Exception:
            threads = 12
        cmd = f"mafft --thread {threads} --add {synthetic_fasta} {natural_fasta} > {combined_aln_path}"
        subprocess.run(cmd, shell=True, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    # Filter high-gap columns (>= 75% gaps) from the combined alignment before splitting
    try:
        mask = _compute_non_gap_column_mask(combined_aln_path, max_gap_fraction=0.75)
        if not np.all(mask):
            with tempfile.NamedTemporaryFile("w", delete=False, dir=align_dir, suffix=".fasta") as tmp_f:
                tmp_path = tmp_f.name
            _write_fasta_with_column_mask(combined_aln_path, tmp_path, mask)
            os.replace(tmp_path, combined_aln_path)
    except Exception:
        # If filtering fails for any reason, proceed with the unfiltered alignment
        pass

    # Split combined (possibly filtered) alignment into aligned natural/synthetic outputs (overwrite to ensure sync)
    aligned_records = list(SeqIO.parse(combined_aln_path, "fasta"))
    nat_aligned = aligned_records[:nat_count]
    syn_aligned = aligned_records[nat_count:]
    with open(nat_aln_path, "w") as f_nat:
        SeqIO.write(nat_aligned, f_nat, "fasta")
    with open(syn_aln_path, "w") as f_syn:
        SeqIO.write(syn_aligned, f_syn, "fasta")

    return nat_aln_path, syn_aln_path, combined_aln_path, prop_cols_kept

def lines_in_fasta(fasta_path: str) -> int:
    return sum(1 for _ in SeqIO.parse(fasta_path, "fasta"))

def prop_fasta_is_gaps(fasta_path: str) -> float:
    records = list(SeqIO.parse(fasta_path, "fasta"))
    seq_len = len(records[0].seq)
    props_gap = [seq.count("-") / seq_len for seq in records]
    return np.mean(props_gap)


if __name__ == "__main__":
    # synthetic_fasta_pattern = "../sampling_results/profam_ec_multi_seq_clustered_c70_pid_30_no_ensemble/*.fasta"
    # synthetic_fasta_pattern = "../sampling_results/profam_ec_multi_seq_clustered_c70_pid_30_no_ensemble_1200/*.fasta"
    # synthetic_fasta_pattern = "../sampling_results/poet/ec_multi_clustered_c70_pid_30_poet_1200_min_count_200_max_percent_gaps_70/*/*_samples1200_seed42.fasta"
    # synthetic_fasta_pattern = "../sampling_results/poet/poet_foldseek_single_seq_synthetic_msas/*/*samples600_seed42.fasta"
    synthetic_fasta_pattern = "../sampling_results/foldseek_combined_val_test_single_seq_synthetic_msa_2025_11_13/*.fasta"
    synthetic_fasta_paths = glob.glob(synthetic_fasta_pattern)
    natural_fasta_pattern = "../data/val_test_v2_fastas/foldseek/combined_val_test/single_seq_fastas/colabfold_outputs_msa_only/*/*.a3m"
    natural_fasta_paths = glob.glob(natural_fasta_pattern)
    # Normalize natural IDs as well (handles any dot-suffixed naming)
    natural_ids = [os.path.basename(os.path.dirname(f)) for f in natural_fasta_paths]
    set_nat = set(natural_ids)
    synthetic_ids = [os.path.basename(f).split(".")[0] for f in synthetic_fasta_paths]
    min_natural_seqs = 100
    max_prop_gaps = 0.8
    # Keep only ECs that have synthetic generations
    all_rows = []
    # Quick visibility into ID overlap (helps diagnose mismatches)
    set_syn = set(synthetic_ids)
    set_nat = set(natural_ids)
    print(f"Synthetic files: {len(synthetic_fasta_paths)} | unique synthetic IDs: {len(set_syn)}")
    print(f"Natural files:   {len(natural_fasta_paths)} | unique natural IDs:   {len(set_nat)}")
    overlap = set_syn & set_nat
    print(f"ID overlap: {len(overlap)} | only in synthetic: {len(set_syn - set_nat)} | only in natural: {len(set_nat - set_syn)}")

    for synthetic_fasta in synthetic_fasta_paths:
        # Extract the base ID, removing sampling suffixes if present
        id_base = os.path.basename(synthetic_fasta).split(".")[0]
        # Try matching on parent directory first if it exists in natural IDs
        matching_natural = [p for p in natural_fasta_paths if os.path.basename(os.path.dirname(p)) == id_base]
        if len(matching_natural) == 0:
            bp=1
            continue
        natural_eval_fasta = matching_natural[0]
        # if lines_in_fasta(natural_eval_fasta) < min_natural_seqs:
        #     continue
        # Build combined alignment and split into aligned natural and aligned synthetic
        # concat_aln_path = make_combined_aligned_fastas_without_add(natural_eval_fasta, synthetic_fasta)
        nat_aln_path, syn_aln_path, _combined_aln, prop_cols_kept = make_combined_aligned_fastas(natural_eval_fasta, synthetic_fasta)
        natural_prop_gaps = prop_fasta_is_gaps(natural_eval_fasta)
        # if natural_prop_gaps > max_prop_gaps:
        #     continue
        aligned_prop_gaps_no_add = 0 # prop_fasta_is_gaps(concat_aln_path)
        aligned_prop_gaps = prop_fasta_is_gaps(nat_aln_path)
        print(f"Natural prop gaps: {round(natural_prop_gaps, 2)}, Aligned prop gaps: {round(aligned_prop_gaps, 2)}, Aligned prop gaps no add: {round(aligned_prop_gaps_no_add, 2)}")
        # Compute covariance correlations on synchronized columns
        results = assess_correlation_preservation(nat_aln_path, [syn_aln_path])
        for k, v in results.items():
            new_row = {
                "id": id_base,
                "natural_fasta": natural_eval_fasta,
                "synthetic_fasta": k,
                "prop_cols_kept": prop_cols_kept
                }
            new_row.update(v)
        all_rows.append(new_row)
        df = pd.DataFrame(all_rows)
        if "poet" in synthetic_fasta:
            csv_save_dir = os.path.dirname(os.path.dirname(synthetic_fasta))
        else:
            csv_save_dir = os.path.dirname(synthetic_fasta)
        df.to_csv(f"{csv_save_dir}/covariance_analysis.csv", index=False)