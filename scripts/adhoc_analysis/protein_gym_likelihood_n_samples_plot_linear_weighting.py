import pandas as pd
import numpy as np
import glob
import os
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

"""
Created by Jude Wells 2025-08-04
Generates plots showing the number of ensembed predictions and 
the spearman correlation.
"""

def load_dms_scores(csv_path, seed=42, max_mutated_sequences=3000):
    dms_df = pd.read_csv(csv_path)
    if max_mutated_sequences is not None and max_mutated_sequences < len(dms_df):
        dms_df = dms_df.sample(n=max_mutated_sequences, random_state=seed)
    return dms_df

def threshold_lls(lls, lls_mean, threshold, top_k):
    mask = lls_mean < threshold
    if np.sum(mask) == 0:
        lowest_10_indices = np.argsort(lls_mean)[:10]
        selected = lls[lowest_10_indices]
        selected_means = lls_mean[lowest_10_indices]
    else:
        selected = lls[mask]
        selected_means = lls_mean[mask]
    if top_k < len(selected):
        top_k_indices = np.argsort(-selected_means)[:top_k]
        selected = selected[top_k_indices]
    return selected

def get_weighted_mean(lls, target_ll):
    lls = np.asarray(lls)
    # Weight each sample (row) based on how close its mean is to target_ll
    sample_means = lls.mean(axis=1)
    distances = np.abs(sample_means - target_ll)
    ranks = np.argsort(np.argsort(distances))
    weights = np.linspace(1, 0, lls.shape[0])[ranks]
    weighted_mean = (weights[:, None] * lls).sum(axis=0) / np.sum(weights)
    return weighted_mean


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
    save_dir = "plots_for_paper/gym_spearman_by_n_samples_and_likelihood_abyoeovl_2025_10_21_v10_poet_unfiltered_fast_w_div_wt_no_downweight_lb2"
    
    npz_files = glob.glob("logs/saturn_cloud_good_runs/abyoeovl_openfold_fs50_ur90_memmap_251m/copied_2025-06-23_22-18/2025-06-10_22-48-14-455325/indels_poet_msa_diversity_weighting_only_v10_no_downweight/*.npz")
    save_dir = "plots_for_paper/INDELS_gym_spearman_by_n_samples_and_likelihood_abyoeovl_poet_msa_diversity_weighting_only_v10_no_downweight"

    os.makedirs(save_dir, exist_ok=True)
    target_scores = [-1.4]
    for target_score in target_scores:
        print(f"Found {len(npz_files)} npz files")
        results_rows = []
        completed_dms_ids = []
        samps_used = []
        spearman_corrs = []
        sorted_spearman_corrs = []
        weighted_spearman_corrs = []
        # for i in [1, 2, 5, 10, 20, 30, 50, 80, 120, 160, 200]:
        for i in [1, 2, 5, 10, 20, 30, 50, 80, 90, 100, 110, 120]:
            print(f"Processing {i} samples")
            one_value_spearman_corrs = []
            one_value_spearman_corrs_sorted = []
            one_value_spearman_corrs_weighted = []
            for npz_file in npz_files:
                # npz_file = npz_file.replace("20250829_msa_pariformer_exp_2_gym_msas_unfiltered", "20250828_v6_gym_msas").replace("v7_lls.npz", "v6_lls.npz")
                data = np.load(npz_file)
                dms_scores = data["dms_scores"]
                assert len(dms_scores) == data["lls"].shape[1], "Number of lls and dms scores must match"
                lls_to_use = data["lls"][:i]
                lls_mean = lls_to_use.mean(axis=0)
                spearman_score = spearmanr(lls_mean, dms_scores)[0]
                if not np.isfinite(spearman_score):
                    bp=1
                else:
                    one_value_spearman_corrs.append(spearman_score)
                # linear weighting (unsorted): weight samples by closeness to target score
                lls_weighted_mean = get_weighted_mean(lls_to_use, target_score)
                spearman_score_weighted = spearmanr(lls_weighted_mean, dms_scores)[0]
                if np.isfinite(spearman_score_weighted):
                    one_value_spearman_corrs_weighted.append(spearman_score_weighted)

                # sort the lls by the mean likelihood
                mutant_means = data["lls"].mean(axis=1)
                lls_distances = np.abs(mutant_means - target_score)
                lls_mean_sorted_indices = np.argsort(lls_distances)
                lls_sorted = data["lls"][lls_mean_sorted_indices]
                lls_to_use_sorted = lls_sorted[:i]

                lls_mean_sorted = lls_to_use_sorted.mean(axis=0)
                spearman_score_sorted = spearmanr(lls_mean_sorted, dms_scores)[0]
                if not np.isfinite(spearman_score_sorted):
                    bp=1
                else:
                    one_value_spearman_corrs_sorted.append(spearman_score_sorted)

            samps_used.append(i)
            spearman_corrs.append(np.mean(one_value_spearman_corrs))
            sorted_spearman_corrs.append(np.mean(one_value_spearman_corrs_sorted))
            weighted_spearman_corrs.append(np.mean(one_value_spearman_corrs_weighted))

        plt.plot(samps_used, sorted_spearman_corrs, label=f"Sorted {target_score}")
        plt.plot(samps_used, weighted_spearman_corrs, label=f"Linear weighted {target_score}", linestyle="--")
        if target_score == target_scores[0]:
            plt.plot(samps_used, spearman_corrs, label="Unsorted", color="blue")
        plt.xlabel("Number of samples used")
        plt.ylabel("Spearman correlation")
        plt.title("Spearman correlation vs. number of samples used")
        plt.legend()
        plt.savefig(f"{save_dir}/protein_gym_likelihood_n_samples_plot_{target_score}.png")
        print(f"Target score: {target_score}, max spearman correlation: {round(np.max(sorted_spearman_corrs), 3)}, max linear-weighted spearman: {round(np.max(weighted_spearman_corrs), 3)}")



