import glob
import os
import subprocess
import shutil
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from Bio.PDB import PDBParser

# Constant for Stride executable
STRIDE_EXE = "/Users/judewells/Documents/dataScienceProgramming/chainsaw/stride/stride"

# Matplotlib / Seaborn style
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 16,
})
sns.set_theme(style="whitegrid", context="talk")

def get_mean_plddt(pdb_path):
    """
    Calculates the mean pLDDT from a PDB file.
    Assumes pLDDT is stored in the B-factor column (0-100 scale).
    Returns a value between 0 and 1.
    """
    parser = PDBParser(QUIET=True)
    try:
        structure = parser.get_structure("temp", pdb_path)
        plddts = []
        for model in structure:
            for chain in model:
                for residue in chain:
                    for atom in residue:
                        if atom.name == "CA":
                            plddts.append(atom.bfactor)
        
        if not plddts:
            return None
            
        mean_val = np.mean(plddts)
        # Normalize to 0-1 if in 0-100 range
        if mean_val > 1.0:
            return mean_val / 100.0
        return mean_val
    except Exception as e:
        print(f"Error parsing PDB for pLDDT {pdb_path}: {e}")
        return None

def run_stride_and_parse(pdb_path):
    """
    Runs Stride on a PDB file and returns the proportion of secondary structure (Helix + Sheet).
    """
    if not os.path.exists(pdb_path):
        return None
        
    try:
        # Run stride
        result = subprocess.run([STRIDE_EXE, pdb_path], capture_output=True, text=True)
        if result.returncode != 0:
            # print(f"Stride failed for {pdb_path}: {result.stderr}")
            return None

        # Parse output
        ss_counts = {'H': 0, 'E': 0, 'C': 0, 'Total': 0}
        
        for line in result.stdout.splitlines():
            if line.startswith("ASG"):
                # Format: ASG  RES C  NUM  ORD   SS
                # SS code is at index 24
                if len(line) > 24:
                    ss_code = line[24]
                    # Grouping
                    # Helix: H, G, I
                    # Sheet: E, B
                    # Coil: T, C, S, " " (Turn, Coil, Bend)
                    if ss_code in ['H', 'G', 'I']:
                        ss_counts['H'] += 1
                    elif ss_code in ['E', 'B']:
                        ss_counts['E'] += 1
                    else:
                        ss_counts['C'] += 1
                    ss_counts['Total'] += 1
        
        if ss_counts['Total'] == 0:
            return None
            
        # Proportion secondary structure = (Helix + Sheet) / Total
        prop_ss = (ss_counts['H'] + ss_counts['E']) / ss_counts['Total']
        return prop_ss

    except Exception as e:
        print(f"Error running stride: {e}")
        return None

if __name__ == "__main__":
    # Output directory for plots
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.abspath(
        os.path.join("plots_for_paper", "afdb_disordered")
    )
    os.makedirs(output_dir, exist_ok=True)
    selected_pdb_dir = os.path.join(output_dir, "selected_pdbs_no_msa")
    os.makedirs(selected_pdb_dir, exist_ok=True)

    synthetic_pdbs = glob.glob("../sampling_results/colabfold_outputs/profam_synthetic_350_id_95_afdb_disordered/*/*_rank_001_*.pdb")
    afdb_pdbs = glob.glob("../data/afdb_disordered/cropped_regions/*.pdb")
    no_msa_pdbs = glob.glob("../sampling_results/colabfold_outputs/afdb_disordered_original_no_msa/*/*_rank_001_*.pdb")
    natural_msas_pdbs = glob.glob("../sampling_results/colabfold_outputs/afdb_disordered_original_with_msa/*/*_rank_001_*.pdb")
    # Check if we found files
    print(f"Found {len(synthetic_pdbs)} synthetic PDBs")
    print(f"Found {len(afdb_pdbs)} AFDB PDBs")
    print(f"Found {len(no_msa_pdbs)} no-MSA PDBs")
    print(f"Found {len(natural_msas_pdbs)} natural-MSA PDBs")

    data = {
        # AFDB vs synthetic
        'afdb_plddt': [],
        'synth_plddt_afdb': [],
        'afdb_ss': [],
        'synth_ss_afdb': [],
        # No-MSA vs synthetic
        'no_msa_plddt': [],
        'synth_plddt_no_msa': [],
        'no_msa_ss': [],
        'synth_ss_no_msa': [],
        # Natural-MSAs vs synthetic
        'natural_plddt': [],
        'synth_plddt_natural': [],
        'natural_ss': [],
        'synth_ss_natural': [],
    }

    for synthetic_pdb in synthetic_pdbs:
        # Logic provided by user to match files
        ident = os.path.basename(synthetic_pdb).split("_95_unrelaxed")[0]
        ident = ident.split("_unrelaxed")[0]
        parts = ident.split("-")
        if len(parts) > 1:
            up_id = parts[1]
        else:
            # Fallback or skip if format is unexpected
            continue
            
        span_parts = ident.split("_")
        if span_parts:
            span = span_parts[-1]
        else:
            continue

        matching_afdb_pdb = [p for p in afdb_pdbs if up_id in p and (span in p or span.replace("-", "_") in p)]
        matching_no_msa_pdb = [p for p in no_msa_pdbs if up_id in p and (span in p or span.replace("-", "_") in p)]
        matching_natural_pdb = [p for p in natural_msas_pdbs if up_id in p and (span in p or span.replace("-", "_") in p)]
        
        if len(matching_afdb_pdb) == 0:
            continue
        elif len(matching_afdb_pdb) > 1:
            # Using the first match as per user code snippet logic
            pass
            
        afdb_pdb_path = matching_afdb_pdb[0]
        no_msa_pdb_path = matching_no_msa_pdb[0] if matching_no_msa_pdb else None
        natural_pdb_path = matching_natural_pdb[0] if matching_natural_pdb else None
        
        # Calculate metrics
        s_plddt = get_mean_plddt(synthetic_pdb)
        a_plddt = get_mean_plddt(afdb_pdb_path)
        
        s_ss = run_stride_and_parse(synthetic_pdb)
        a_ss = run_stride_and_parse(afdb_pdb_path)
        # if a_ss > 0.25:
        #     continue
        
        # AFDB vs synthetic pair
        if all(v is not None for v in [s_plddt, a_plddt, s_ss, a_ss]):
            data['synth_plddt_afdb'].append(s_plddt)
            data['afdb_plddt'].append(a_plddt)
            data['synth_ss_afdb'].append(s_ss)
            data['afdb_ss'].append(a_ss)

        # No-MSA vs synthetic pair (if available)
        if no_msa_pdb_path is not None:
            n_plddt = get_mean_plddt(no_msa_pdb_path)
            n_ss = run_stride_and_parse(no_msa_pdb_path)
            if all(v is not None for v in [s_plddt, n_plddt, s_ss, n_ss]):
                data['synth_plddt_no_msa'].append(s_plddt)
                data['no_msa_plddt'].append(n_plddt)
                data['synth_ss_no_msa'].append(s_ss)
                data['no_msa_ss'].append(n_ss)

        # Natural-MSAs vs synthetic pair (if available)
        if natural_pdb_path is not None:
            nat_plddt = get_mean_plddt(natural_pdb_path)
            nat_ss = run_stride_and_parse(natural_pdb_path)
            if all(v is not None for v in [s_plddt, nat_plddt, s_ss, nat_ss]):
                data['synth_plddt_natural'].append(s_plddt)
                data['natural_plddt'].append(nat_plddt)
                data['synth_ss_natural'].append(s_ss)
                data['natural_ss'].append(nat_ss)

                # Identify cases of interest and copy corresponding PDBs
                cond_plddt = (n_plddt < 0.7) and (s_plddt > 0.7) and (s_ss > 0.4) and (s_ss > n_ss)
                cond_ss = (s_ss >= n_ss + 0.2) and (s_ss > 0.3) and (s_plddt > 0.6) and (s_plddt > n_plddt)

                # cond_plddt = (nat_plddt < 0.7) and (s_plddt > 0.7) and (s_ss > 0.3) and (s_ss > nat_ss)
                # cond_ss = (s_ss >= nat_ss + 0.1) and (s_ss > 0.3) and (s_plddt > 0.6) and (s_plddt > nat_plddt)

                if cond_plddt or cond_ss:
                    synth_base = os.path.splitext(os.path.basename(synthetic_pdb))[0]
                    nat_base = os.path.splitext(os.path.basename(natural_pdb_path))[0]
                    n_base = os.path.splitext(os.path.basename(no_msa_pdb_path))[0]

                    synth_filename = f"{synth_base}_synth_plddt_{s_plddt:.2f}_ss_{s_ss:.2f}.pdb"
                    nat_filename = f"{nat_base}_natural_plddt_{nat_plddt:.2f}_ss_{nat_ss:.2f}.pdb"
                    n_filename = f"{n_base}_no_msa_plddt_{n_plddt:.2f}_ss_{n_ss:.2f}.pdb"

                    synth_dest = os.path.join(selected_pdb_dir, synth_filename)
                    nat_dest = os.path.join(selected_pdb_dir, nat_filename)
                    n_dest = os.path.join(selected_pdb_dir, n_filename)
                    try:
                        if not os.path.exists(synth_dest):
                            shutil.copyfile(synthetic_pdb, synth_dest)
                        # if not os.path.exists(nat_dest):
                        #     shutil.copyfile(natural_pdb_path, nat_dest)
                        if not os.path.exists(n_dest):
                            shutil.copyfile(no_msa_pdb_path, n_dest)
                    except Exception as e:
                        print(f"Error copying selected PDBs for {synthetic_pdb} and {natural_pdb_path}: {e}")
            
    print(f"Processed {len(data['synth_plddt_afdb'])} AFDB vs synthetic matched pairs.")
    print(f"Processed {len(data['synth_plddt_no_msa'])} no-MSA vs synthetic matched pairs.")
    print(f"Processed {len(data['synth_plddt_natural'])} natural-MSA vs synthetic matched pairs.")

    # Plotting
    # AFDB vs synthetic plots
    if len(data['synth_plddt_afdb']) > 0:
        # pLDDT Plot
        g1 = sns.jointplot(
            x=data['afdb_plddt'],
            y=data['synth_plddt_afdb'],
            xlim=(0, 1),
            ylim=(0, 1),
            kind="scatter",
            height=8,
            s=40,
        )
        g1.set_axis_labels("AFDB pLDDT", "Synthetic pLDDT", fontsize=18)
        g1.ax_joint.plot([0, 1], [0, 1], 'r--', linewidth=1.5)
        g1.fig.suptitle("AFDB vs Synthetic pLDDT", y=1.02, fontsize=20)
        g1.ax_joint.tick_params(axis='both', which='major', labelsize=14)
        plddt_afdb_path = os.path.join(output_dir, "plddt_comparison_afdb_vs_synthetic.png")
        g1.fig.savefig(plddt_afdb_path, dpi=300, bbox_inches="tight")
        plt.close(g1.fig)

        # SS Plot
        g2 = sns.jointplot(
            x=data['afdb_ss'],
            y=data['synth_ss_afdb'],
            xlim=(0, 1),
            ylim=(0, 1),
            kind="scatter",
            height=8,
            s=40,
        )
        g2.set_axis_labels(
            "AFDB Secondary Structure Proportion",
            "Synthetic Secondary Structure Proportion",
            fontsize=18,
        )
        g2.ax_joint.plot([0, 1], [0, 1], 'r--', linewidth=1.5)
        g2.fig.suptitle("AFDB vs Synthetic Secondary Structure Proportion", y=1.02, fontsize=20)
        g2.ax_joint.tick_params(axis='both', which='major', labelsize=14)
        ss_afdb_path = os.path.join(output_dir, "ss_comparison_afdb_vs_synthetic.png")
        g2.fig.savefig(ss_afdb_path, dpi=300, bbox_inches="tight")
        plt.close(g2.fig)

        print(f"AFDB vs synthetic plots saved to {output_dir}")

    # no-MSA vs synthetic plots
    if len(data['synth_plddt_no_msa']) > 0:
        g3 = sns.jointplot(
            x=data['no_msa_plddt'],
            y=data['synth_plddt_no_msa'],
            xlim=(0, 1),
            ylim=(0, 1),
            kind="scatter",
            height=8,
            s=40,
        )
        g3.set_axis_labels("No-MSA pLDDT", "Synthetic pLDDT", fontsize=18)
        g3.ax_joint.plot([0, 1], [0, 1], 'r--', linewidth=1.5)
        g3.fig.suptitle("No-MSA vs Synthetic pLDDT", y=1.02, fontsize=20)
        g3.ax_joint.tick_params(axis='both', which='major', labelsize=14)
        plddt_no_msa_path = os.path.join(output_dir, "plddt_comparison_no_msa_vs_synthetic.png")
        g3.fig.savefig(plddt_no_msa_path, dpi=300, bbox_inches="tight")
        plt.close(g3.fig)

        g4 = sns.jointplot(
            x=data['no_msa_ss'],
            y=data['synth_ss_no_msa'],
            xlim=(0, 1),
            ylim=(0, 1),
            kind="scatter",
            height=8,
            s=40,
        )
        g4.set_axis_labels(
            "No-MSA Secondary Structure Proportion",
            "Synthetic Secondary Structure Proportion",
            fontsize=18,
        )
        g4.ax_joint.plot([0, 1], [0, 1], 'r--', linewidth=1.5)
        g4.fig.suptitle("No-MSA vs Synthetic Secondary Structure Proportion", y=1.02, fontsize=20)
        g4.ax_joint.tick_params(axis='both', which='major', labelsize=14)
        ss_no_msa_path = os.path.join(output_dir, "ss_comparison_no_msa_vs_synthetic.png")
        g4.fig.savefig(ss_no_msa_path, dpi=300, bbox_inches="tight")
        plt.close(g4.fig)

        print(f"No-MSA vs synthetic plots saved to {output_dir}")

    # Natural-MSAs vs synthetic plots
    if len(data['synth_plddt_natural']) > 0:
        g5 = sns.jointplot(
            x=data['natural_plddt'],
            y=data['synth_plddt_natural'],
            xlim=(0, 1),
            ylim=(0, 1),
            kind="scatter",
            height=8,
            s=40,
        )
        g5.set_axis_labels("Natural-MSA pLDDT", "Synthetic pLDDT", fontsize=18)
        g5.ax_joint.plot([0, 1], [0, 1], 'r--', linewidth=1.5)
        g5.fig.suptitle("Natural-MSA vs Synthetic pLDDT", y=1.02, fontsize=20)
        g5.ax_joint.tick_params(axis='both', which='major', labelsize=14)
        plddt_natural_path = os.path.join(output_dir, "plddt_comparison_natural_msa_vs_synthetic.png")
        g5.fig.savefig(plddt_natural_path, dpi=300, bbox_inches="tight")
        plt.close(g5.fig)

        g6 = sns.jointplot(
            x=data['natural_ss'],
            y=data['synth_ss_natural'],
            xlim=(0, 1),
            ylim=(0, 1),
            kind="scatter",
            height=8,
            s=40,
        )
        g6.set_axis_labels(
            "Natural-MSA Secondary Structure Proportion",
            "Synthetic Secondary Structure Proportion",
            fontsize=18,
        )
        g6.ax_joint.plot([0, 1], [0, 1], 'r--', linewidth=1.5)
        g6.fig.suptitle("Natural-MSA vs Synthetic Secondary Structure Proportion", y=1.02, fontsize=20)
        g6.ax_joint.tick_params(axis='both', which='major', labelsize=14)
        ss_natural_path = os.path.join(output_dir, "ss_comparison_natural_msa_vs_synthetic.png")
        g6.fig.savefig(ss_natural_path, dpi=300, bbox_inches="tight")
        plt.close(g6.fig)

        print(f"Natural-MSA vs synthetic plots saved to {output_dir}")

    if (
        len(data['synth_plddt_afdb']) == 0
        and len(data['synth_plddt_no_msa']) == 0
        and len(data['synth_plddt_natural']) == 0
    ):
        print("No matched data found to plot.")
