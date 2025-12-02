import matplotlib as mpl
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['font.serif'] = ['Times New Roman', 'Times', 'DejaVu Serif', 'serif']
mpl.rcParams['mathtext.fontset'] = 'stix'

COLORS = {"ProFam": "#1f77b4", "PoET": "#2ca02c", "Random": "#808080"}


def load_numeric_series(csv_path: str, column: str) -> np.ndarray:
    df = pd.read_csv(csv_path)
    if column not in df.columns:
        raise KeyError(f"Column '{column}' not found in {csv_path}. Available: {list(df.columns)}")
    vals = pd.to_numeric(df[column], errors="coerce").to_numpy()
    vals = vals[np.isfinite(vals)]
    return vals


def mean_ci_95(x: np.ndarray, z: float = 1.96):
    n = int(x.size)
    if n == 0:
        return np.nan, np.nan, np.nan
    mean = float(np.mean(x))
    if n < 2:
        return mean, np.nan, np.nan
    se = float(np.std(x, ddof=1) / np.sqrt(n))
    low = mean - z * se
    high = mean + z * se
    return mean, low, high


def plot_histogram(profam_vals: np.ndarray, poet_vals: np.ndarray, target_column: str, save_dir: str):
    os.makedirs(save_dir, exist_ok=True)
    plt.figure(figsize=(8, 6))

    # Calculate common bins
    all_data = []
    if profam_vals.size > 0:
        all_data.append(profam_vals)
    if poet_vals is not None and poet_vals.size > 0:
        all_data.append(poet_vals)
    
    if all_data:
        combined_data = np.concatenate(all_data)
        min_val, max_val = combined_data.min(), combined_data.max()
        bins = np.linspace(min_val, max_val, 8) # 8 bins
    else:
        bins = 20

    if profam_vals.size > 0:
        sns.histplot(
            profam_vals,
            bins=bins,
            stat="count",
            color=COLORS["ProFam"],
            label="ProFam",
            alpha=0.35,
            edgecolor=None,
        )
    if poet_vals is not None and poet_vals.size > 0:
        sns.histplot(
            poet_vals,
            bins=bins,
            stat="count",
            color=COLORS["PoET"],
            label="PoET",
            alpha=0.35,
            edgecolor=None,
        )
    # Add dashed vertical lines for means and annotate with mean values (2 dp)
    ax = plt.gca()
    ymax = ax.get_ylim()[1]
    text_y = ymax * 0.99 
    if profam_vals.size > 0:
        profam_mean = float(np.mean(profam_vals))
        if np.isfinite(profam_mean):
            ax.axvline(profam_mean, color=COLORS["ProFam"], linestyle="--", linewidth=1.5, alpha=0.9)
            ax.text(
                profam_mean + 0.007,
                text_y,
                f"{profam_mean:.2f}",
                color=COLORS["ProFam"],
                ha="center",
                va="top",
                fontsize=16,
                fontfamily="serif",
            )
    if poet_vals is not None and poet_vals.size > 0:
        poet_mean = float(np.mean(poet_vals))
        if np.isfinite(poet_mean):
            ax.axvline(poet_mean, color=COLORS["PoET"], linestyle="--", linewidth=1.5, alpha=0.9)
            ax.text(
                poet_mean + 0.007,
                text_y,
                f"{poet_mean:.2f}",
                color=COLORS["PoET"],
                ha="center",
                va="top",
                fontsize=16,
                fontfamily="serif",
            )
    plt.xlabel("PCC of empirical covariance tensor natural vs. generated sequences", fontfamily='serif', fontsize=16)
    plt.ylabel("Count", fontfamily='serif', fontsize=16)
    plt.title(f"PCC of empirical covariance tensor natural vs. generated sequences", fontfamily='serif', fontsize=18, pad=16)
    legend = plt.legend(frameon=False)
    if legend is not None:
        for text in legend.get_texts():
            text.set_fontfamily('serif')
            text.set_fontsize(16)
    plt.xticks(fontfamily='serif', fontsize=14)
    plt.yticks(fontfamily='serif', fontsize=14)
    plt.xlim(0, 1)
    plt.tight_layout()
    out_path = os.path.join(save_dir, f"covariance_hist_{target_column}.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved histogram to {out_path}")


def plot_bar_with_mean_ci(profam_vals: np.ndarray, poet_vals: np.ndarray, target_column: str, save_dir: str):
    os.makedirs(save_dir, exist_ok=True)
    labels = ["ProFam", "PoET"]
    means, lows, highs = [], [], []
    for vals in (profam_vals, poet_vals):
        mean, low, high = mean_ci_95(vals)
        means.append(mean)
        lows.append(low)
        highs.append(high)
    # Build asymmetric error bars; fall back to 0.0 if CI is NaN
    lower_err = [
        (m - l) if (np.isfinite(m) and np.isfinite(l)) else 0.0
        for m, l in zip(means, lows)
    ]
    upper_err = [
        (h - m) if (np.isfinite(m) and np.isfinite(h)) else 0.0
        for m, h in zip(means, highs)
    ]
    yerr = np.array([lower_err, upper_err], dtype=float)
    bar_colors = [COLORS["ProFam"], COLORS["PoET"]]

    plt.figure(figsize=(7, 5))
    plt.bar(labels, means, color=bar_colors, yerr=yerr, capsize=4)
    plt.ylabel(f"PCC", fontfamily='serif', fontsize=16)
    plt.title(f"PCC of empirical covariance tensor natural vs. generated sequences", fontfamily='serif', fontsize=18, pad=12)
    plt.xticks(fontfamily='serif', fontsize=15)
    plt.yticks(fontfamily='serif', fontsize=14)
    plt.tight_layout()
    out_path = os.path.join(save_dir, f"covariance_bar_{target_column}.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved barplot to {out_path}")


if __name__ == "__main__":
    profam_csv_path = "../sampling_results/profam_ec_multi_seq_clustered_c70_pid_30_no_ensemble_1200/covariance_analysis.csv"
    poet_csv_path = "../sampling_results/poet/ec_multi_clustered_c70_pid_30_poet_1200_min_count_200_max_percent_gaps_70/covariance_analysis.csv"

    # profam_csv_path = "/mnt/disk2/cath_plm/sampling_results/foldseek_combined_val_test_single_seq_synthetic_msa_2025_11_13/covariance_analysis.csv"
    # profam_csv_path = "../sampling_results/profam_ec_single_seq_clustered_c70_pid_30_no_ensemble_1200/covariance_analysis.csv"
    # poet_csv_path = "../sampling_results/poet/ec24_deep_single_seq_fastas_1200_samples/covariance_analysis.csv"

    target_column = "global_r"
    save_dir = "plots_for_paper/ec_24_multi_seq_synthetic_msa/"

    profam_vals = load_numeric_series(profam_csv_path, target_column)
    poet_vals = None if poet_csv_path is None else load_numeric_series(poet_csv_path, target_column)
    if poet_vals is not None:
        print(f"Loaded {profam_vals.size} ProFam values and {poet_vals.size} PoET values for '{target_column}'.")
    else:
        print(f"Loaded {profam_vals.size} ProFam values for '{target_column}'.")
    plot_histogram(profam_vals, poet_vals, target_column, save_dir)
    # plot_bar_with_mean_ci(profam_vals, poet_vals, target_column, save_dir)