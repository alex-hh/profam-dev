import pandas as pd
import glob
import os
from Bio import SeqIO
import matplotlib.pyplot as plt
import numpy as np


if __name__ == "__main__":
    profam_csv = "../sampling_results/colabfold_outputs/profam_structural_evaluation.csv"
    plot_save_dir = "plots_for_paper"
    plot_name = "profam_confidence_score_foldseek_val_test_128"
    df_all = pd.read_csv(profam_csv)
    df_single = df_all[df_all.generated_pdb.str.contains("single")]
    df_ensemble = df_all[df_all.generated_pdb.str.contains("ensemble")]
    print(f"df_single shape: {df_single.shape}")
    print(f"df_ensemble shape: {df_ensemble.shape}")
    
    os.makedirs(plot_save_dir, exist_ok=True)
    single_fasta_pattern = "../sampling_results/foldseek_combined_val_test_2025_09_17/foldseek_combined_val_test_ensemble8_single_colabfold_fastas/*.fasta"
    multi_fasta_pattern  = "../sampling_results/foldseek_combined_val_test_2025_09_17/*.fasta"
    single_fasta_paths = glob.glob(single_fasta_pattern)
    multi_fasta_paths = glob.glob(multi_fasta_pattern)
    perplexities = []
    max_seq_ids = []
    max_tm_scores = []
    seq_lengths = []
    for i, row in df_all.iterrows():
        prompt_fasta = row["prompt_fasta"]
        records = list(SeqIO.parse(prompt_fasta, "fasta"))
        # Optional debug: print(len(records), sum(len(r.seq) for r in records))
        single_matches = [s for s in single_fasta_paths if row.generated_id in s]
        if not single_matches:
            print(f"[warn] No single fasta found for id {row.generated_id}, skipping")
            continue
        single_fasta_path = single_matches[0]
        record_single = list(SeqIO.parse(single_fasta_path, "fasta"))[0]
        multi_matches = [m for m in multi_fasta_paths if row.generated_id in m]
        if not multi_matches:
            print(f"[warn] No multi fasta found for id {row.generated_id}, skipping")
            continue
        multi_fasta_path = multi_matches[0]
        multi_records = list(SeqIO.parse(multi_fasta_path, "fasta"))
        try:
            record_multi = next(r for r in multi_records if r.seq == record_single.seq)
        except StopIteration:
            print(f"[warn] No matching sequence in multi fasta for id {row.generated_id}, skipping")
            continue
        try:
            log_likelihood = float(record_multi.id.split("log_likelihood_")[1])
        except Exception as e:
            print(f"[warn] Failed to parse log_likelihood for id {row.generated_id}: {e}, skipping")
            continue
        seq_len = len(record_single.seq)
        # Convert average log-likelihood (natural log) to perplexity
        perplexity = float(np.exp(-log_likelihood))
        perplexities.append(perplexity)
        max_seq_ids.append(row["seq_identity_max"])
        max_tm_scores.append(row["tm_max"])
        seq_lengths.append(seq_len)

    # Convert to DataFrame for convenience and to ensure equal lengths
    out_df = pd.DataFrame(
        {
            "perplexity": perplexities,
            "seq_identity_max": max_seq_ids,
            "tm_max": max_tm_scores,
            "seq_length": seq_lengths,
        }
    )
    print(f"Using {len(out_df)} points for plotting")
    # Quick Pearson correlations for additional measurement
    try:
        ppl_seq_corr = out_df["perplexity"].corr(out_df["seq_length"])
        seq_tm_corr = out_df["seq_length"].corr(out_df["tm_max"])
        print(f"Pearson r (perplexity vs seq_length): {ppl_seq_corr:.3f}")
        print(f"Pearson r (seq_length vs tm_max): {seq_tm_corr:.3f}")
    except Exception as e:
        print(f"[warn] Failed to compute correlations: {e}")

    # Plot: perplexity vs max sequence identity
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    ax1.scatter(out_df["perplexity"], out_df["seq_identity_max"], s=12, alpha=0.6)
    ax1.set_xlabel("Perplexity")
    ax1.set_ylabel("Max sequence identity")
    ax1.set_title("Perplexity vs Max sequence identity")
    save_path_1 = os.path.join(plot_save_dir, f"{plot_name}_ppl_vs_seqid.png")
    fig1.savefig(save_path_1, dpi=300, bbox_inches="tight")
    plt.close(fig1)
    print(f"Saved {save_path_1}")

    # Plot: perplexity vs max TM-score
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    ax2.scatter(out_df["perplexity"], out_df["tm_max"], s=12, alpha=0.6)
    ax2.set_xlabel("Perplexity")
    ax2.set_ylabel("Max TM-score")
    ax2.set_title("Perplexity vs Max TM-score")
    save_path_2 = os.path.join(plot_save_dir, f"{plot_name}_ppl_vs_tm.png")
    fig2.savefig(save_path_2, dpi=300, bbox_inches="tight")
    plt.close(fig2)
    print(f"Saved {save_path_2}")

    # Plot: perplexity vs sequence length
    fig3, ax3 = plt.subplots(figsize=(6, 4))
    ax3.scatter(out_df["perplexity"], out_df["seq_length"], s=12, alpha=0.6)
    ax3.set_xlabel("Perplexity")
    ax3.set_ylabel("Sequence length")
    ax3.set_title("Perplexity vs Sequence length")
    save_path_3 = os.path.join(plot_save_dir, f"{plot_name}_ppl_vs_seqlen.png")
    fig3.savefig(save_path_3, dpi=300, bbox_inches="tight")
    plt.close(fig3)
    print(f"Saved {save_path_3}")

    # Plot: sequence length vs max TM-score
    fig4, ax4 = plt.subplots(figsize=(6, 4))
    ax4.scatter(out_df["seq_length"], out_df["tm_max"], s=12, alpha=0.6)
    ax4.set_xlabel("Sequence length")
    ax4.set_ylabel("Max TM-score")
    ax4.set_title("Sequence length vs Max TM-score")
    save_path_4 = os.path.join(plot_save_dir, f"{plot_name}_seqlen_vs_tm.png")
    fig4.savefig(save_path_4, dpi=300, bbox_inches="tight")
    plt.close(fig4)
    print(f"Saved {save_path_4}")


