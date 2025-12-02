import pandas as pd
import numpy as np
import glob
import os
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from statsmodels.nonparametric.smoothers_lowess import lowess

"""
Created by Jude Wells 2025-08-04
Generates plots showing the number of ensembed predictions and 
the spearman correlation.
"""

def get_spearman_scores(data):
    dms_scores = data["dms_scores"]
    lls = data["lls"]
    spearman_scores = []
    for i in range(lls.shape[0]):
        spearman_scores.append(spearmanr(lls[i,:], dms_scores)[0])
    return spearman_scores

if __name__ == "__main__":

    npz_files = glob.glob("logs/saturn_cloud_good_runs/abyoeovl_openfold_fs50_ur90_memmap_251m/copied_2025-06-23_22-18/2025-06-10_22-48-14-455325/indels_poet_msa_diversity_weighting_only/*.npz")
    save_dir = "plots_for_paper/INDELS_gym_spearman_by_n_samples_and_likelihood_abyoeovl_poet_msa_diversity_weighting_only/eda_plots"


    os.makedirs(save_dir, exist_ok=True)
    target_score = -1.3
    dms_df = pd.read_csv("../data/ProteinGym/DMS_indels.csv")
    tokens_used = []
    min_coverages = []
    spearman_scores = []
    normalised_spearman_scores = []
    for npz_file in npz_files:
        data = np.load(npz_file)
        matched_row = dms_df[dms_df.DMS_id == npz_file.split("/")[-1].split("_v9")[0].replace("batch_", "")]
        if len(matched_row) != 1:
            bp=1
        sequence_length = matched_row.seq_len.values[0]
        tokens_used.extend(list(data['tok_cnt_list'] + sequence_length))
        sp_scores = get_spearman_scores(data)
        spearman_scores.extend(sp_scores)
        sp_scores = np.asarray(sp_scores)
        sp_scores_norm = (sp_scores - np.min(sp_scores)) / (np.max(sp_scores) - np.min(sp_scores))
        normalised_spearman_scores.extend(list(sp_scores_norm))
    

    # Convert to numpy arrays for LOWESS
    tokens_used_np = np.asarray(tokens_used)
    spearman_np = np.asarray(spearman_scores)
    normalised_np = np.asarray(normalised_spearman_scores, dtype=float)
    correlation = spearmanr(tokens_used_np, spearman_np)[0]

    # Scatter with LOWESS (raw Spearman)
    plt.figure(figsize=(7, 5))
    plt.scatter(tokens_used_np, spearman_np, alpha=0.5, s=10, label="Runs")
    lowess_fit = lowess(spearman_np, tokens_used_np, frac=0.3, it=0, return_sorted=True)
    plt.plot(lowess_fit[:, 0], lowess_fit[:, 1], color="red", linewidth=2, label="LOWESS (frac=0.3)")
    plt.xlabel("Number of tokens used")
    plt.ylabel("Spearman correlation")
    plt.title("Spearman correlation vs. number of tokens used")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{save_dir}/spearman_correlation_vs_tokens_used.png", dpi=200)
    plt.close()

    # Scatter with LOWESS (normalised Spearman)
    corr_norm = spearmanr(tokens_used_np, normalised_np)[0]
    plt.figure(figsize=(7, 5))
    plt.scatter(tokens_used_np, normalised_np, alpha=0.5, s=10, label="Runs")
    lowess_fit_norm = lowess(normalised_np, tokens_used_np, frac=0.3, it=0, return_sorted=True)
    plt.plot(lowess_fit_norm[:, 0], lowess_fit_norm[:, 1], color="red", linewidth=2, label="LOWESS (frac=0.3)")
    plt.xlabel("Number of tokens used")
    plt.ylabel("Normalised Spearman correlation")
    plt.title("Normalised Spearman vs. number of tokens used")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{save_dir}/normalised_spearman_vs_tokens_used.png", dpi=200)
    plt.close()



