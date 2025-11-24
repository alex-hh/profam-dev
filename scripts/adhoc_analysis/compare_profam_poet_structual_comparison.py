import matplotlib.pyplot as plt
import matplotlib as mpl
import pandas as pd
import seaborn as sns
import numpy as np
from statsmodels.nonparametric.smoothers_lowess import lowess
import os

# Set Times New Roman as the default font
mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['font.serif'] = ['Times New Roman', 'Times', 'DejaVu Serif', 'serif']
mpl.rcParams['mathtext.fontset'] = 'stix'  # For math text compatibility with Times

colors = {
    # Use more contrasted blue/green while keeping hue family
    "ProFam": "#0072B2",  # deeper, more saturated blue
    "PoET": "#009E73",    # distinct, colorblind-friendly green
    "Random": "#808080",  # gray
}
# profam_csv_ensemble = "../sampling_results/colabfold_outputs/profam_structural_evaluation.csv"

# poet_csv = "../sampling_results/colabfold_outputs/poet_structural_eval/poet_structural_evaluation.csv"
# profam_csv = "../sampling_results/colabfold_outputs/foldseek_combined_val_test_2025_09_17_seq_sim_lt_0p5/structural_evaluation.csv"

# random_csv = "../sampling_results/randomly_mutated_sequences/random_colabfold_outputs/random_structural_evaluation.csv"
# profam_csv_single = "../sampling_results/colabfold_outputs/foldseek_combined_val_test_poet_exact_prompts_no_ensemble_2025_10_01//structural_evaluation.csv"
# poet_csv = "../sampling_results/colabfold_outputs/poet_structural_eval/poet_structural_evaluation.csv"
# profam_csv_ensemble = "/mnt/disk2/cath_plm/sampling_results/colabfold_outputs/profam_structural_evaluation.csv"
poet_csv = "../sampling_results/poet/poet_colabfold_outputs_seq_sim_lt_0p5/structural_evaluation.csv"
profam_csv_single = "../sampling_results/foldseek_combined_val_test_poet_exact_prompts_no_ensemble_2025_10_01/seq_id_lt_0p5_median_only/colabfold_outputs/structural_evaluation.csv"
profam_csv_ensemble = "../sampling_results/foldseek_combined_val_test_ensemble8_single_colabfold_fastas_seq_sim_lt_0p5/colabfold_outputs/structural_evaluation.csv"
random_csv = "../sampling_results/randomly_mutated_sequences/random_colabfold_outputs/random_structural_evaluation.csv"




profam_df_ensemble = pd.read_csv(profam_csv_ensemble)
profam_df_single = pd.read_csv(profam_csv_single)
print(f"ProFam ensemble df: {profam_df_ensemble.shape}")
print(f"ProFam single df: {profam_df_single.shape}")
poet_df = pd.read_csv(poet_csv)
print(f"PoET df: {poet_df.shape}")
random_df = pd.read_csv(random_csv)
print(f"Random df: {random_df.shape}")

def entropy_correlation_density_plots():
    profam_df_path = "../sampling_results/profam_ec_single_seq_synthetic_msas/profam_sequence_only_evaluation_ec_single_sequence.csv"
    poet_df_path = "../sampling_results/poet/poet_ec_single_seq_synthetic_msas/poet_sequence_only_evaluation_ec_single_sequence.csv"
    corr_col = "entropy_correlation"
    save_path = "plots_for_paper/entropy_correlation_ec_single_sequence.png"
    # Load data
    profam_seq_df = pd.read_csv(profam_df_path)
    poet_seq_df = pd.read_csv(poet_df_path)
    if "ec_num" not in poet_seq_df.columns:
        poet_seq_df['ec_num'] = poet_seq_df['aligned_prompt_path'].apply(lambda x: x.split("/")[-1].split("_samples50")[0])
    if "ec_num" not in profam_seq_df.columns:
        profam_seq_df['ec_num'] = profam_seq_df['aligned_prompt_path'].apply(lambda x: x.split("/")[-1].split("_generated")[0])
    
    poet_seq_df = poet_seq_df[poet_seq_df.ec_num.isin(profam_seq_df.ec_num)]
    profam_seq_df = profam_seq_df[profam_seq_df.ec_num.isin(poet_seq_df.ec_num)]
    print(f"ProFam seq df: {profam_seq_df.shape}")
    print(f"PoET seq df: {poet_seq_df.shape}")
    # Extract and clean correlation values
    profam_vals = pd.to_numeric(profam_seq_df.get(corr_col), errors="coerce")
    poet_vals = pd.to_numeric(poet_seq_df.get(corr_col), errors="coerce")
    profam_vals = profam_vals[np.isfinite(profam_vals)]
    poet_vals = poet_vals[np.isfinite(poet_vals)]

    # Plot densities with Times New Roman font
    plt.figure(figsize=(8, 6))
    if len(profam_vals) > 1:
        sns.kdeplot(x=profam_vals, label="ProFam Single", color="#ff7f0e", fill=True, common_norm=False, linewidth=2)
    if len(poet_vals) > 1:
        sns.kdeplot(x=poet_vals, label="PoET", color=colors["PoET"], fill=True, common_norm=False, linewidth=2)
    
    # Set font properties explicitly for all text elements
    plt.xlabel("Average per-position entropy correlation family vs. generated", fontfamily='serif', fontsize=12)
    plt.ylabel("Density", fontfamily='serif', fontsize=12)
    plt.title("Position-wise correlation of sequence conservation \nbetween family and generated sequences \nconditioning on a single EC sequence", 
              fontfamily='serif', fontsize=14, pad=20)
    plt.xlim(-1.0, 1.0)
    
    # Update legend and tick labels to use Times New Roman
    legend = plt.legend(frameon=False)
    for text in legend.get_texts():
        text.set_fontfamily('serif')
        text.set_fontsize(12)
    
    # Update tick labels
    plt.xticks(fontfamily='serif', fontsize=10)
    plt.yticks(fontfamily='serif', fontsize=10)
    
    plt.tight_layout()

    # Ensure directory exists and save with high DPI
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def barplot_prop_with_good_tm_score(
    profam_ensemble_df,
    profam_single_df,
    poet_df,
    random_df,
    seq_threshold=0.5,
    tm_threshold=0.5,
    include_ci=True,
    save_path=None,
):
    # Match colors and font scales used in make_structure_sequence_similarity_plots
    colors_local = {
        "profam_ensemble": "#0072B2",  # blue (contrasted)
        "profam_single": "#ff7f0e",    # orange
        "poet": "#009E73",             # green (contrasted)
        "random": "#808080",           # gray
    }
    label_fontsize = 26
    tick_fontsize = 22
    title_fontsize = 28

    def wilson_ci(num_success, num_total, z=1.96):
        if num_total == 0:
            return np.nan, np.nan
        p_hat = num_success / num_total
        denom = 1.0 + (z ** 2) / num_total
        center = (p_hat + (z ** 2) / (2 * num_total)) / denom
        half_width = (
            z
            * np.sqrt(
                (p_hat * (1.0 - p_hat)) / num_total + (z ** 2) / (4.0 * (num_total ** 2))
            )
            / denom
        )
        low = max(0.0, center - half_width)
        high = min(1.0, center + half_width)
        return low, high

    results = []
    for name, df, color_key in [
        ("ProFam ensemble", profam_ensemble_df, "profam_ensemble"),
        ("ProFam single", profam_single_df, "profam_single"),
        ("PoET", poet_df, "poet"),
        ("Random", random_df, "random"),
    ]:
        df_filt = df.copy()
        # Filter on finite values and thresholds
        df_filt = df_filt[
            np.isfinite(df_filt["seq_identity_max"]) & np.isfinite(df_filt["tm_max"])
        ]
        df_filt = df_filt[df_filt.seq_identity_max < seq_threshold]
        n = len(df_filt)
        k = int((df_filt.tm_max >= tm_threshold).sum())
        prop = (k / n) if n > 0 else np.nan
        print(f"{name}: {prop} (k={k}, n={n})")
        low, high = (np.nan, np.nan)
        if include_ci and n > 0:
            low, high = wilson_ci(k, n)
        results.append(
            {
                "name": name,
                "prop": prop,
                "low": low,
                "high": high,
                "n": n,
                "k": k,
                "color_key": color_key,
            }
        )

    # Prepare horizontal barplot
    labels = [r["name"] for r in results]
    props = [r["prop"] for r in results]
    bar_colors = [colors_local[r["color_key"]] for r in results]

    if include_ci:
        # xerr expects shape (2, N) for asymmetric errors
        lower_err = [
            (p - l) if (np.isfinite(p) and np.isfinite(l)) else 0.0
            for p, l in [(r["prop"], r["low"]) for r in results]
        ]
        upper_err = [
            (h - p) if (np.isfinite(p) and np.isfinite(h)) else 0.0
            for p, h in [(r["prop"], r["high"]) for r in results]
        ]
        xerr = np.array([lower_err, upper_err])
    else:
        xerr = None

    y_pos = np.arange(len(labels))
    plt.figure(figsize=(11, 8), dpi=350)
    plt.barh(y_pos, props, color=bar_colors, xerr=xerr, capsize=4)
    plt.xlim(0, 0.55)
    plt.xlabel(
        f"Proportion with TM-score ≥ {tm_threshold}",
        fontsize=label_fontsize,
    )
    plt.yticks(y_pos, labels, fontsize=tick_fontsize)
    # Ensure visual top-to-bottom order: ProFam ensemble, ProFam single, PoET, Random
    plt.gca().invert_yaxis()
    plt.xticks(fontsize=tick_fontsize)
    plt.title(
        f"Prop. with PIDE < {int(seq_threshold*100)} that have TM-score ≥ {tm_threshold}",
        fontsize=title_fontsize,
    )
    plt.tight_layout()

    if save_path is None:
        save_path = (
            f"plots_for_paper/prop_good_tm_seq_lt_{seq_threshold}_tm_ge_{tm_threshold}.png"
        )
    plt.savefig(save_path, dpi=350, bbox_inches="tight")
    plt.close()

def make_structure_sequence_similarity_plots(
    profam_ensemble_df: pd.DataFrame,
    profam_single_df: pd.DataFrame,
    poet_df: pd.DataFrame, 
    random_df: pd.DataFrame,
    plot_ensemble: bool = True,
    plot_single: bool = True,
    plot_poet: bool = True,
    plot_random: bool = True,
    save_name: str = "",
):
    structure_metrics = ["tm_max", "lddt_max", "mean_plddt"]
    y_axis_label = {
        "tm_max": "Max TM-score to family structure",
        "lddt_max": "Max LDDT to family structure",
        "mean_plddt": "Mean pLDDT (per-residue)",
    }
    # Harmonize with global palette; use more contrasted blue/green
    colors = {
        "profam_ensemble": "#0072B2",  # blue (contrasted)
        "profam_single": "#ff7f0e",    # orange
        "poet": "#009E73",             # green (contrasted)
        "random": "#808080",           # gray
    }
    # Distinct marker shapes per method
    markers = {
        "profam_ensemble": "o",  # circle
        "profam_single": "^",    # triangle
        "poet": "s",             # square
        "random": "D",           # diamond
    }
    # Scales for readability
    marker_size = 120
    line_width = 8
    label_fontsize = 26
    tick_fontsize = 22
    legend_fontsize = 26

    for structure_metric in structure_metrics:
        plt.figure(figsize=(8, 11), dpi=350)

        # ProFam ensemble
        if plot_ensemble:
            x = profam_ensemble_df["seq_identity_max"].to_numpy(dtype=float)
            y = profam_ensemble_df[structure_metric].to_numpy(dtype=float)
            mask = np.isfinite(x) & np.isfinite(y)
            print(f"ProFam ensemble: {len(x[mask])} points")
            x_valid, y_valid = x[mask], y[mask]
            if x_valid.size > 0:
                plt.scatter(
                    x_valid,
                    y_valid,
                    s=marker_size,
                    alpha=0.5,
                    label="ProFam ensemble",
                    color=colors["profam_ensemble"],
                    marker=markers["profam_ensemble"],
                    edgecolors="none",
                )
                try:
                    smoothed = lowess(y_valid, x_valid, frac=0.6, return_sorted=True)
                    plt.plot(
                        smoothed[:, 0],
                        smoothed[:, 1],
                        color=colors["profam_ensemble"],
                        linewidth=line_width,
                    )
                except Exception:
                    pass

        # ProFam single
        if plot_single:
            x = profam_single_df["seq_identity_max"].to_numpy(dtype=float)
            y = profam_single_df[structure_metric].to_numpy(dtype=float)
            mask = np.isfinite(x) & np.isfinite(y)
            print(f"ProFam single: {len(x[mask])} points")
            x_valid, y_valid = x[mask], y[mask]
            if x_valid.size > 0:
                plt.scatter(
                    x_valid,
                    y_valid,
                    s=marker_size,
                    alpha=0.5,
                    label="ProFam single",
                    color=colors["profam_single"],
                    marker=markers["profam_single"],
                    edgecolors="none",
                )
                try:
                    smoothed = lowess(y_valid, x_valid, frac=0.6, return_sorted=True)
                    plt.plot(
                        smoothed[:, 0],
                        smoothed[:, 1],
                        color=colors["profam_single"],
                        linewidth=line_width,
                    )
                except Exception:
                    pass

        # PoET (no mode subset)
        if plot_poet:
            x = poet_df["seq_identity_max"].to_numpy(dtype=float)
            y = poet_df[structure_metric].to_numpy(dtype=float)
            mask = np.isfinite(x) & np.isfinite(y)
            print(f"PoET: {len(x[mask])} points")
            x_valid, y_valid = x[mask], y[mask]
            if x_valid.size > 0:
                plt.scatter(
                    x_valid,
                    y_valid,
                    s=marker_size,
                    alpha=0.5,
                    label="PoET",
                    color=colors["poet"],
                    marker=markers["poet"],
                    edgecolors="none",
                )
                try:
                    smoothed = lowess(y_valid, x_valid, frac=0.6, return_sorted=True)
                    plt.plot(
                        smoothed[:, 0],
                        smoothed[:, 1],
                        color=colors["poet"],
                        linewidth=line_width,
                    )
                except Exception:
                    pass

        # Random
        if plot_random:
            x = random_df["seq_identity_max"].to_numpy(dtype=float)
            y = random_df[structure_metric].to_numpy(dtype=float)
            mask = np.isfinite(x) & np.isfinite(y)
            print(f"Random: {len(x[mask])} points")
            x_valid, y_valid = x[mask], y[mask]
            if x_valid.size > 0:
                plt.scatter(
                    x_valid,
                    y_valid,
                    s=marker_size,
                    alpha=0.5,
                    label="Random",
                    color=colors["random"],
                    marker=markers["random"],
                    edgecolors="none",
                )
                try:
                    smoothed = lowess(y_valid, x_valid, frac=0.6, return_sorted=True)
                    plt.plot(
                        smoothed[:, 0],
                        smoothed[:, 1],
                        color=colors["random"],
                        linewidth=line_width,
                    )
                except Exception:
                    pass

        plt.xlabel("Max sequence identity prompt", fontsize=label_fontsize)
        plt.ylabel(y_axis_label[structure_metric], fontsize=label_fontsize)
        plt.xticks(fontsize=tick_fontsize)
        plt.yticks(fontsize=tick_fontsize)
        plt.legend(frameon=False, fontsize=legend_fontsize)
        plt.xlim(-0.03, 1.05)
        plt.tight_layout()
        figname = "structure_sequence_similarity"
        if plot_ensemble:
            figname += "_ensemble"
        if plot_single:
            figname += "_single"
        if plot_poet:
            figname += "_poet"
        if plot_random:
            figname += "_random"
        plt.savefig(f"plots_for_paper/{figname}_{structure_metric}_{save_name}.png", dpi=350, bbox_inches='tight')
        plt.close()



# # entropy_correlation_density_plots()
# make_structure_sequence_similarity_plots(
#     profam_ensemble_df = profam_df[profam_df.generated_pdb.str.contains("ensemble")], 
#     profam_single_df = profam_df[profam_df.generated_pdb.str.contains("single")], 
#     poet_df = poet_df, 
#     random_df = random_df, 
#     plot_ensemble=True, 
#     plot_single=True, 
#     plot_poet=True, 
#     plot_random=True,
#     save_name="foldseek_combined_val_test_2025_11_19",
# )
seq_threshold = 0.5
tm_threshold = 0.5
barplot_prop_with_good_tm_score(
    profam_df_ensemble,
    profam_df_single,
    poet_df,
    random_df,
    seq_threshold=seq_threshold,
    tm_threshold=tm_threshold,
    include_ci=True,
    save_path=f"plots_for_paper/prop_good_tm_seq_lt_{seq_threshold}_tm_ge_{tm_threshold}_2025_11_22.png",
)
