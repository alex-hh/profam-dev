import pandas as pd
import glob
import os
from Bio import SeqIO
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
from statsmodels.nonparametric.smoothers_lowess import lowess

def get_seq_len_from_pdb_path(generated_pdb_path):
    a3m_path = generated_pdb_path.split("_unrelaxed_")[0] + ".a3m"
    records = list(SeqIO.parse(a3m_path, "fasta"))
    seq = records[0].seq.replace("-", "").replace(".", "")
    return len(seq)


if __name__ == "__main__":
    profam_csv = "../sampling_results/colabfold_outputs/profam_structural_evaluation.csv"
    poet_csv = "/mnt/disk2/cath_plm/sampling_results/colabfold_outputs/poet_structural_eval/poet_structural_evaluation.csv"
    plot_save_dir = "plots_for_paper"
    plot_name = "profam_confidence_score_foldseek_val_test_128"
    # Styling to match compare_profam_poet_structual_comparison.py
    mpl.rcParams['font.family'] = 'serif'
    mpl.rcParams['font.serif'] = ['Times New Roman', 'Times', 'DejaVu Serif', 'serif']
    mpl.rcParams['mathtext.fontset'] = 'stix'

    colors = {
        "profam_ensemble": "#1f77b4",  # blue
        "profam_single": "#ff7f0e",    # orange
        "poet": "#2ca02c",             # green
    }

    df_all = pd.read_csv(profam_csv)
    df_all = df_all.copy()
    # Ensure column exists
    if "generated_pdb" not in df_all.columns or "tm_max" not in df_all.columns:
        raise ValueError("Expected columns 'generated_pdb' and 'tm_max' in ProFam CSV")
    df_single = df_all[df_all.generated_pdb.astype(str).str.contains("single", na=False)]
    df_ensemble = df_all[df_all.generated_pdb.astype(str).str.contains("ensemble", na=False)]
    print(f"df_single shape: {df_single.shape}")
    print(f"df_ensemble shape: {df_ensemble.shape}")

    poet_df = pd.read_csv(poet_csv)
    poet_df = poet_df.copy()
    if "generated_pdb" not in poet_df.columns or "tm_max" not in poet_df.columns:
        raise ValueError("Expected columns 'generated_pdb' and 'tm_max' in PoET CSV")

    os.makedirs(plot_save_dir, exist_ok=True)

    def safe_seq_len(path: str):
        try:
            return get_seq_len_from_pdb_path(str(path))
        except Exception:
            return np.nan

    # Compute sequence lengths
    df_single = df_single.assign(seq_length=df_single["generated_pdb"].apply(safe_seq_len))
    df_ensemble = df_ensemble.assign(seq_length=df_ensemble["generated_pdb"].apply(safe_seq_len))
    poet_df = poet_df.assign(seq_length=poet_df["generated_pdb"].apply(safe_seq_len))

    # Filter valid points
    def valid_xy(df):
        x = pd.to_numeric(df["seq_length"], errors="coerce").to_numpy(dtype=float)
        y = pd.to_numeric(df["tm_max"], errors="coerce").to_numpy(dtype=float)
        mask = np.isfinite(x) & np.isfinite(y)
        return x[mask], y[mask]

    x_single, y_single = valid_xy(df_single)
    x_ensemble, y_ensemble = valid_xy(df_ensemble)
    x_poet, y_poet = valid_xy(poet_df)

    # Plot: sequence length vs max TM-score (combined)
    fig, ax = plt.subplots(figsize=(7, 5))
    if x_ensemble.size > 0:
        ax.scatter(x_ensemble, y_ensemble, s=12, alpha=0.5, label="ProFam ensemble", color=colors["profam_ensemble"], edgecolors="none")
        try:
            sm = lowess(y_ensemble, x_ensemble, frac=1.0, return_sorted=True)
            ax.plot(sm[:, 0], sm[:, 1], color=colors["profam_ensemble"], linewidth=2)
        except Exception:
            pass
    if x_single.size > 0:
        ax.scatter(x_single, y_single, s=12, alpha=0.5, label="ProFam single", color=colors["profam_single"], edgecolors="none")
        try:
            sm = lowess(y_single, x_single, frac=1.0, return_sorted=True)
            ax.plot(sm[:, 0], sm[:, 1], color=colors["profam_single"], linewidth=2)
        except Exception:
            pass
    if x_poet.size > 0:
        ax.scatter(x_poet, y_poet, s=12, alpha=0.5, label="PoET", color=colors["poet"], edgecolors="none")
        try:
            sm = lowess(y_poet, x_poet, frac=1.0, return_sorted=True)
            ax.plot(sm[:, 0], sm[:, 1], color=colors["poet"], linewidth=2)
        except Exception:
            pass

    ax.set_xlabel("Generated Sequence length")
    ax.set_ylabel("TM-score")
    ax.set_title("Generated Sequence length vs Max TM-score")
    ax.legend(frameon=False)
    plt.tight_layout()

    save_path = os.path.join(plot_save_dir, f"{plot_name}_seqlen_vs_tm.png")
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved {save_path}")

