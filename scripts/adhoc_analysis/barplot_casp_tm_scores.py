import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

# Set Times New Roman as the default font
mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['font.serif'] = ['Times New Roman', 'Times', 'DejaVu Serif', 'serif']
mpl.rcParams['mathtext.fontset'] = 'stix'  # For math text compatibility with Times

# Centralized color palette used in plots
colors = {
    "No MSA": "#808080",  # grey
    "ProFam Synthetic MSA": "#1f77b4",  # blue
    "Natural sequences MSA": "#FFD700",  # yellow
}

def compute_mean_with_ci(series: pd.Series) -> tuple[float, float]:
    values = series.dropna().to_numpy()
    n = len(values)
    if n == 0:
        return np.nan, np.nan
    mean_val = float(np.mean(values))
    if n == 1:
        return mean_val, 0.0
    std_val = float(np.std(values, ddof=1))
    se = std_val / np.sqrt(n)
    half_width = 1.96 * se
    return mean_val, half_width


def compute_prop_over_threshold_with_ci(series: pd.Series, threshold: float = 0.5) -> tuple[float, float]:
    valid = series.dropna()
    n = valid.shape[0]
    if n == 0:
        return np.nan, np.nan
    k = (valid > threshold).sum()
    p = float(k) / float(n)
    # Normal approximation CI
    se = np.sqrt(max(p * (1.0 - p), 0.0) / n)
    half_width = 1.96 * se
    return p, half_width


def load_and_prepare_dataframe() -> pd.DataFrame:
    casp15_csv = "../CASP15/colabfold_outputs/metrics_vary_msas.csv"
    casp16_csv = "../CASP16/colabfold_outputs/metrics_vary_msas.csv"

    casp15_df = pd.read_csv(casp15_csv)
    # Normalize synthetic column name for CASP15
    if "tm_with_synthetic_600" in casp15_df.columns:
        casp15_df = casp15_df.rename(columns={"tm_with_synthetic_600": "tm_with_synthetic"})

    casp16_df = pd.read_csv(casp16_csv)
    # Normalize synthetic column name for CASP16
    casp16_df.drop(columns=["tm_with_synthetic"], inplace=True, errors="ignore")
    if "tm_with_synthetic_1200" in casp16_df.columns:
        casp16_df = casp16_df.rename(columns={"tm_with_synthetic_1200": "tm_with_synthetic"})
    # if "lddt_with_synthetic_1200" in casp16_df.columns:
    #     casp16_df = casp16_df.rename(columns={"lddt_with_synthetic_1200": "lddt_with_synthetic"})
    casp15_df.rename(columns={"lddt_with_synthetic_600": "lddt_with_synthetic"}, inplace=True)
    df = pd.concat([casp15_df, casp16_df], ignore_index=True)
    return df


def make_barplots(df: pd.DataFrame, output_dir: str) -> None:
    # Column mapping to display names and colors
    schemes = [
        ("tm_no_msa", "No MSA"),
        ("tm_with_synthetic", "ProFam Synthetic MSA"),
        ("tm_with_msa", "Natural sequences MSA"),
    ]

    # Compute mean and CI for each scheme
    mean_values = []
    mean_errs = []
    for col, _ in schemes:
        mean_val, half_width = compute_mean_with_ci(df[col])
        mean_values.append(mean_val)
        mean_errs.append(half_width)

    # Compute proportion > 0.5 and CI for each scheme
    prop_values = []
    prop_errs = []
    for col, _ in schemes:
        prop_val, half_width = compute_prop_over_threshold_with_ci(df[col], threshold=0.5)
        prop_values.append(prop_val)
        prop_errs.append(half_width)

    labels = [name for _, name in schemes]
    bar_colors = [colors[name] for _, name in schemes]
    y_pos = np.arange(len(labels))

    # Mean TM-score barplot (horizontal)
    fig, ax = plt.subplots(figsize=(8, 1.7))
    ax.barh(
        y_pos,
        mean_values,
        xerr=mean_errs,
        color=bar_colors,
        edgecolor="black",
        error_kw={"capsize": 4, "elinewidth": 1, "ecolor": "black"},
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("Mean TM-score")
    ax.set_title("Mean TM-score by MSA scheme (95% CI)")
    ax.xaxis.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    mean_plot_path = os.path.join(output_dir, "barplot_mean_tm_scores.png")
    fig.savefig(mean_plot_path, dpi=200)
    plt.close(fig)

    # Proportion TM > 0.5 barplot (horizontal)
    fig, ax = plt.subplots(figsize=(8, 1.7))
    ax.barh(
        y_pos,
        prop_values,
        xerr=prop_errs,
        color=bar_colors,
        edgecolor="black",
        error_kw={"capsize": 4, "elinewidth": 1, "ecolor": "black"},
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("Proportion with TM-score > 0.5")
    ax.set_title("TM-score > 0.5 by MSA scheme (95% CI)")
    ax.xaxis.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    prop_plot_path = os.path.join(output_dir, "barplot_prop_tm_over_0_5.png")
    fig.savefig(prop_plot_path, dpi=200)
    plt.close(fig)

    # lDDT plots
    schemes_lddt = [
        ("lddt_no_msa", "No MSA"),
        ("lddt_with_synthetic", "ProFam Synthetic MSA"),
        ("lddt_with_msa", "Natural sequences MSA"),
    ]

    # Mean and CI for lDDT
    lddt_mean_values = []
    lddt_mean_errs = []
    for col, _ in schemes_lddt:
        mean_val, half_width = compute_mean_with_ci(df[col])
        lddt_mean_values.append(mean_val)
        lddt_mean_errs.append(half_width)

    # Proportion lDDT > 0.7 and CI
    lddt_prop_values = []
    lddt_prop_errs = []
    for col, _ in schemes_lddt:
        prop_val, half_width = compute_prop_over_threshold_with_ci(df[col], threshold=0.7)
        lddt_prop_values.append(prop_val)
        lddt_prop_errs.append(half_width)

    lddt_labels = [name for _, name in schemes_lddt]
    lddt_bar_colors = [colors[name] for _, name in schemes_lddt]
    lddt_y_pos = np.arange(len(lddt_labels))

    # Mean lDDT barplot (horizontal)
    fig, ax = plt.subplots(figsize=(8, 1.7))
    ax.barh(
        lddt_y_pos,
        lddt_mean_values,
        xerr=lddt_mean_errs,
        color=lddt_bar_colors,
        edgecolor="black",
        error_kw={"capsize": 4, "elinewidth": 1, "ecolor": "black"},
    )
    ax.set_yticks(lddt_y_pos)
    ax.set_yticklabels(lddt_labels)
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("Mean lDDT")
    ax.set_title("Mean lDDT by MSA scheme (95% CI)")
    ax.xaxis.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    mean_lddt_plot_path = os.path.join(output_dir, "barplot_mean_lddt.png")
    fig.savefig(mean_lddt_plot_path, dpi=200)
    plt.close(fig)

    # Proportion lDDT > 0.7 barplot (horizontal)
    fig, ax = plt.subplots(figsize=(8, 1.7))
    ax.barh(
        lddt_y_pos,
        lddt_prop_values,
        xerr=lddt_prop_errs,
        color=lddt_bar_colors,
        edgecolor="black",
        error_kw={"capsize": 4, "elinewidth": 1, "ecolor": "black"},
    )
    ax.set_yticks(lddt_y_pos)
    ax.set_yticklabels(lddt_labels)
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("Proportion with lDDT > 0.7")
    ax.set_title("lDDT > 0.7 by MSA scheme (95% CI)")
    ax.xaxis.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    prop_lddt_plot_path = os.path.join(output_dir, "barplot_prop_lddt_over_0_7.png")
    fig.savefig(prop_lddt_plot_path, dpi=200)
    plt.close(fig)

    print(f"Saved: {mean_plot_path}")
    print(f"Saved: {prop_plot_path}")
    print(f"Saved: {mean_lddt_plot_path}")
    print(f"Saved: {prop_lddt_plot_path}")


def main() -> None:
    df = load_and_prepare_dataframe()
    # Ensure required columns exist
    required_cols = {
        "tm_with_msa",
        "tm_no_msa",
        "tm_with_synthetic",
        "lddt_with_msa",
        "lddt_no_msa",
        "lddt_with_synthetic",
    }
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    output_dir = "plots_for_paper"
    make_barplots(df, output_dir)


if __name__ == "__main__":
    main()
