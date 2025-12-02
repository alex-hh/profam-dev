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


if __name__ == "__main__":
    # npz_files = glob.glob("logs/abyoeovl_openfold_fs50_ur90_memmap_251m_copied_2025-06-23_22-18/20250726_173620/*.npz")
    # npz_files = glob.glob("logs/abyoeovl_openfold_fs50_ur90_memmap_251m_copied_2025-06-23_22-18/20250730_183304_100_reps/*.npz")
    # npz_files = glob.glob("logs/proteingym_eval_results/20250808_000300_PoET_MSAs_BO/*.npz")
    # npz_files = glob.glob("logs/proteingym_eval_results/20250810_135739_poet_msas_random_sampling_v4/*.npz")
    # npz_files = glob.glob("logs/abyoeovl_openfold_fs50_ur90_memmap_251m_copied_2025-06-23_22-18/20250810_135739_full_gym/*.npz")
    # npz_files = glob.glob("logs/abyoeovl_openfold_fs50_ur90_memmap_251m_copied_2025-06-23_22-18/20250810_135739_v6_full_gym/*v6_lls.npz")
    # npz_files = glob.glob("logs/abyoeovl_openfold_fs50_ur90_memmap_251m_copied_2025-06-23_22-18/20250828_v6_gym_msas/*v6_lls.npz")
    # npz_files = glob.glob("logs/abyoeovl_openfold_fs50_ur90_memmap_251m_copied_2025-06-23_22-18/20250829_v6_gym_msas_filtered/*v6_lls.npz")
    npz_files = glob.glob("logs/abyoeovl_openfold_fs50_ur90_memmap_251m_copied_2025-06-23_22-18/20250829_msa_pariformer_exp_2_gym_msas_unfiltered/*v7_lls.npz")
    npz_files = glob.glob("filtered_poet_msas_no_weighting_v9/20250831_154342/*.npz")
    npz_files = glob.glob("filtered_poet_msas_with_weighting_v9/20250831_154342/*.npz")
    npz_files = glob.glob("filtered_poet_msas_with_no_weighting_v9/20250831_211318/*.npz")
    npz_files = glob.glob("filtered_poet_msas_with_only_diversity_weighting_v9/20250831_221004/*.npz")
    
    # save_dir = "gym_spearman_likelihood_plots_subsample_filtered_poet_msas_diversity_weighting_abyoeovl"
    npz_files = glob.glob("logs/saturn_cloud_good_runs/uljreks3_ted_s100_ff50_ff100_openfold_fs100_fs50_ur90_lr0.0004_acc1_wd0.4_pack28000_8GPU_ur90crop320_ur90crop1024-554M/copied_2025-06-30_14-57/2025-06-23_12-25-03-504044/unfiltered_poet_msas_with_only_diversity_weighting_v9/*_v9_lls.npz")
    npz_files = glob.glob("logs/saturn_cloud_good_runs/abyoeovl_openfold_fs50_ur90_memmap_251m/copied_2025-06-23_22-18/2025-06-10_22-48-14-455325/unfiltered_poet_msas_with_only_diversity_weighting_v9/*.npz")
    
    npz_files = glob.glob("logs/saturn_cloud_good_runs/abyoeovl_openfold_fs50_ur90_memmap_251m/copied_2025-06-23_22-18/2025-06-10_22-48-14-455325/2025_10_14_v10_poet_unfiltered_/*.npz")
    
    npz_files = glob.glob("logs/abyoeovl_openfold_fs50_ur90_memmap_251m_copied_2025-06-23_22-18/2025_10_14_v10_poet_unfiltered_fast/*.npz")
    npz_files = glob.glob("logs/abyoeovl_openfold_fs50_ur90_memmap_251m_copied_2025-06-23_22-18/2025_10_14_v10_poet_unfiltered_fast_no_diversity_weights/*.npz")
    npz_files = glob.glob("logs/abyoeovl_openfold_fs50_ur90_memmap_251m_copied_2025-06-23_22-18/2025_10_21_v10_poet_unfiltered_fast_w_div_wt_no_downweight/*.npz")
    
    npz_files = glob.glob("logs/abyoeovl_openfold_fs50_ur90_memmap_251m_copied_2025-06-23_22-18/2025_10_21_v10_poet_unfiltered_fast_w_div_wt_no_downweight_lb2/*.npz")
    save_dir = "plots_for_paper/gym_spearman_by_n_samples_and_likelihood_abyoeovl_2025_10_21_v10_poet_unfiltered_fast_w_div_wt_no_downweight_lb2/eda_plots"

    # npz_files = glob.glob("logs/saturn_cloud_good_runs/abyoeovl_openfold_fs50_ur90_memmap_251m/copied_2025-06-23_22-18/2025-06-10_22-48-14-455325/indels_poet_msa_diversity_weighting_only/*.npz")
    # save_dir = "plots_for_paper/INDELS_gym_spearman_by_n_samples_and_likelihood_abyoeovl_poet_msa_diversity_weighting_only"

    os.makedirs(save_dir, exist_ok=True)
    target_score = -1.3
    dms_df = pd.read_csv("../data/ProteinGym/DMS_substitutions.csv")
    tokens_used = []
    spearman_scores = []
    normalised_spearman_scores = []
    min_coverages = []
    mean_coverages = []
    for npz_file in npz_files:
        data = np.load(npz_file)
        matched_row = dms_df[dms_df.DMS_id == npz_file.split("/")[-1].split("_v10")[0].replace("batch_", "")]
        if len(matched_row) != 1:
            bp=1
        sequence_length = matched_row.seq_len.values[0]
        min_coverages.extend(list(data['min_coverage_list']))
        mean_coverages.extend(list(data['mean_coverage_list']))
        tokens_used.extend(list(data['tok_cnt_list'] + sequence_length))
        spearman_scores.extend(list(data['spearman_list']))
        sp_scores = data['spearman_list']
        # normalise per-file to [0, 1] and extend
        sp_min = np.min(sp_scores)
        sp_max = np.max(sp_scores)
        if sp_max > sp_min:
            sp_norm = (sp_scores - sp_min) / (sp_max - sp_min)
        else:
            sp_norm = np.zeros_like(sp_scores, dtype=float)
        normalised_spearman_scores.extend(list(sp_norm))
    

    # Convert to numpy arrays for LOWESS
    tokens_used_np = np.asarray(tokens_used)
    spearman_np = np.asarray(spearman_scores)
    normalised_np = np.asarray(normalised_spearman_scores, dtype=float)
    min_coverages_np = np.asarray(min_coverages)
    mean_coverages_np = np.asarray(mean_coverages)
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


    # Scatter with LOWESS (normalised Spearman)
    corr_norm = spearmanr(min_coverages_np, spearman_np)[0]
    plt.figure(figsize=(7, 5))
    plt.scatter(min_coverages_np, spearman_np, alpha=0.5, s=10, label="Runs")
    lowess_fit_min_cov = lowess(spearman_np, min_coverages_np, frac=0.3, it=0, return_sorted=True)
    plt.plot(lowess_fit_min_cov[:, 0], lowess_fit_min_cov[:, 1], color="red", linewidth=2, label="LOWESS (frac=0.3)")
    plt.xlabel("Minimum coverage")
    plt.ylabel("Spearman correlation")
    plt.title("Spearman vs. minimum coverage")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{save_dir}/spearman_vs_minimum_coverage.png", dpi=200)
    plt.close()

    # Scatter with LOWESS (normalised Spearman)
    corr_norm = spearmanr(mean_coverages_np, spearman_np)[0]
    plt.figure(figsize=(7, 5))
    plt.scatter(mean_coverages_np, spearman_np, alpha=0.5, s=10, label="Runs")
    lowess_fit_mean_cov = lowess(spearman_np, mean_coverages_np, frac=0.3, it=0, return_sorted=True)
    plt.plot(lowess_fit_mean_cov[:, 0], lowess_fit_mean_cov[:, 1], color="red", linewidth=2, label="LOWESS (frac=0.3)")
    plt.xlabel("Mean coverage")
    plt.ylabel("Spearman correlation")
    plt.title("Spearman vs. mean coverage")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{save_dir}/spearman_vs_mean_coverage.png", dpi=200)
    plt.close()



