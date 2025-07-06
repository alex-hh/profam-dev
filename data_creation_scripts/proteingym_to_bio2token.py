"""
Created by JW, 2025-07-06
iterates over the proteinGym proteins and converts them into bio2token format
for each proteinGym assay:
    - identify the WT sequence 
    - identify the corresponding pdb file
    - align the WT sequence with the sequence of the pdb file
    - work out the start end of the alignment 
    - trim the start and end of the pdb file to only include the aligned segment
    - remove all atoms except for the 4 backbone atoms from the pdb file
    - convert the pdb file into bio2token format
    - save the data in parquet data format 

Parquet data columns:
- DMS_id
- fam_id (UniProt_ID)
- WT_sequence
- structure_aligned_sequence
- bio2token_sequence
- N_bio2t
- CA_bio2t
- C_bio2t
- O_bio2t


first row of proteinGym csv file:
DMS_id,DMS_filename,UniProt_ID,taxon,source_organism,target_seq,seq_len,includes_multiple_mutants,DMS_total_number_mutants,DMS_number_single_mutants,DMS_number_multiple_mutants,DMS_binarization_cutoff,DMS_binarization_method,first_author,title,year,jo,region_mutated,molecule_name,selection_assay,selection_type,MSA_filename,MSA_start,MSA_end,MSA_len,MSA_bitscore,MSA_theta,MSA_num_seqs,MSA_perc_cov,MSA_num_cov,MSA_N_eff,MSA_Neff_L,MSA_Neff_L_category,MSA_num_significant,MSA_num_significant_L,raw_DMS_filename,raw_DMS_phenotype_name,raw_DMS_directionality,raw_DMS_mutant_column,weight_file_name,pdb_file,ProteinGym_version,raw_mut_offset,coarse_selection_type
A0A140D2T1_ZIKV_Sourisseau_2019,A0A140D2T1_ZIKV_Sourisseau_2019.csv,A0A140D2T1_ZIKV,Virus,Zika virus,MKNPKKKSGGFRIVNMLKRGVARVNPLGGLKRLPAGLLLGHGPIRMVLAILAFLRFTAIKPSLGLINRWGSVGKKEAMEIIKKFKKDLAAMLRIINARKERKRRGADTSIGIIGLLLTTAMAAEITRRGSAYYMYLDRSDAGKAISFATTLGVNKCHVQIMDLGHMCDATMSYECPMLDEGVEPDDVDCWCNTTSTWVVYGTCHHKKGEARRSRRAVTLPSHSTRKLQTRSQTWLESREYTKHLIKVENWIFRNPGFALVAVAIAWLLGSSTSQKVIYLVMILLIAPAYSIRCIGVSNRDFVEGMSGGTWVDVVLEHGGCVTVMAQDKPTVDIELVTTTVSNMAEVRSYCYEASISDMASDSRCPTQGEAYLDKQSDTQYVCKRTLVDRGWGNGCGLFGKGSLVTCAKFTCSKKMTGKSIQPENLEYRIMLSVHGSQHSGMIVNDTGYETDENRAKVEVTPNSPRAEATLGGFGSLGLDCEPRTGLDFSDLYYLTMNNKHWLVHKEWFHDIPLPWHAGADTGTPHWNNKEALVEFKDAHAKRQTVVVLGSQEGAVHTALAGALEAEMDGAKGKLFSGHLKCRLKMDKLRLKGVSYSLCTAAFTFTKVPAETLHGTVTVEVQYAGTDGPCKIPVQMAVDMQTLTPVGRLITANPVITESTENSKMMLELDPPFGDSYIVIGVGDKKITHHWHRSGSTIGKAFEATVRGAKRMAVLGDTAWDFGSVGGVFNSLGKGIHQIFGAAFKSLFGGMSWFSQILIGTLLVWLGLNTKNGSISLTCLALGGVMIFLSTAVSADVGCSVDFSKKETRCGTGVFIYNDVEAWRDRYKYHPDSPRRLAAAVKQAWEEGICGISSVSRMENIMWKSVEGELNAILEENGVQLTVVVGSVKNPMWRGPQRLPVPVNELPHGWKAWGKSYFVRAAKTNNSFVVDGDTLKECPLEHRAWNSFLVEDHGFGVFHTSVWLKVREDYSLECDPAVIGTAVKGREAAHSDLGYWIESEKNDTWRLKRAHLIEMKTCEWPKSHTLWTDGVEESDLIIPKSLAGPLSHHNTREGYRTQVKGPWHSEELEIRFEECPGTKVYVEETCGTRGPSLRSTTASGRVIEEWCCRECTMPPLSFRAKDGCWYGMEIRPRKEPESNLVRSMVTAGSTDHMDHFSLGVLVILLMVQEGLKKRMTTKIIMSTSMAVLVVMILGGFSMSDLAKLVILMGATFAEMNTGGDVAHLALVAAFKVRPALLVSFIFRANWTPRESMLLALASCLLQTAISALEGDLMVLINGFALAWLAIRAMAVPRTDNIALPILAALTPLARGTLLVAWRAGLATCGGIMLLSLKGKGSVKKNLPFVMALGLTAVRVVDPINVVGLLLLTRSGKRSWPPSEVLTAVGLICALAGGFAKADIEMAGPMAAVGLLIVSYVVSGKSVDMYIERAGDITWEKDAEVTGNSPRLDVALDESGDFSLVEEDGPPMREIILKVVLMAICGMNPIAIPFAAGAWYVYVKTGKRSGALWDVPAPKEVKKGETTDGVYRVMTRRLLGSTQVGVGVMQEGVFHTMWHVTKGAALRSGEGRLDPYWGDVKQDLVSYCGPWKLDAAWDGLSEVQLLAVPPGERARNIQTLPGIFKTKDGDIGAVALDYPAGTSGSPILDKCGRVIGLYGNGVVIKNGSYVSAITQGKREEETPVECFEPSMLKKKQLTVLDLHPGAGKTRRVLPEIVREAIKKRLRTVILAPTRVVAAEMEEALRGLPVRYMTTAVNVTHSGTEIVDLMCHATFTSRLLQPIRVPNYNLYIMDEAHFTDPSSIAARGYISTRVEMGEAAAIFMTATPPGTRDAFPDSNSPIMDTEVEVPERAWSSGFDWVTDHSGKTVWFVPSVRNGNEIAACLTKAGKRVIQLSRKTFETEFQKTKNQEWDFVITTDISEMGANFKADRVIDSRRCLKPVILDGERVILAGPMPVTHASAAQRRGRIGRNPNKPGDEYMYGGGCAETDEGHAHWLEARMLLDNIYLQDGLIASLYRPEADKVAAIEGEFKLRTEQRKTFVELMKRGDLPVWLAYQVASAGITYTDRRWCFDGTTNNTIMEDSVPAEVWTKYGEKRVLKPRWMDARVCSDHAALKSFKEFAAGKRGAALGVMEALGTLPGHMTERFQEAIDNLAVLMRAETGSRPYKAAAAQLPETLETIMLLGLLGTVSLGIFFVLMRNKGIGKMGFGMVTLGASAWLMWLSEIEPARIACVLIVVFLLLVVLIPEPEKQRSPQDNQMAIIIMVAVGLLGLITANELGWLERTKNDIAHLMGRREEGATMGFSMDIDLRPASAWAIYAALTTLITPAVQHAVTTSYNNYSLMAMATQAGVLFGMGKGMPFYAWDLGVPLLMMGCYSQLTPLTLIVAIILLVAHYMYLIPGLQAAAARAAQKRTAAGIMKNPVVDGIVVTDIDTMTIDPQVEKKMGQVLLIAVAISSAVLLRTAWGWGEAGALITAATSTLWEGSPNKYWNSSTATSLCNIFRGSYLAGASLIYTVTRNAGLVKRRGGGTGETLGEKWKARLNQMSALEFYSYKKSGITEVCREEARRALKDGVATGGHAVSRGSAKLRWLVERGYLQPYGKVVDLGCGRGGWSYYAATIRKVQEVRGYTKGGPGHEEPMLVQSYGWNIVRLKSGVDVFHMAAEPCDTLLCDIGESSSSPEVEETRTLRVLSMVGDWLEKRPGAFCIKVLCPYTSTMMETMERLQRRHGGGLVRVPLSRNSTHEMYWVSGAKSNIIKSVSTTSQLLLGRMDGPRRPVKYEEDVNLGSGTRAVASCAEAPNMKIIGRRIERIRNEHAETWFLDENHPYRTWAYHGSYEAPTQGSASSLVNGVVRLLSKPWDVVTGVTGIAMTDTTPYGQQRVFKEKVDTRVPDPQEGTRQVMNIVSSWLWKELGKRKRPRVCTKEEFINKVRSNAALGAIFEEEKEWKTAVEAVNDPRFWALVDREREHHLRGECHSCVYNMMGKREKKQGEFGKAKGSRAIWYMWLGARFLEFEALGFLNEDHWMGRENSGGGVEGLGLQRLGYILEEMNRAPGGKMYADDTAGWDTRISKFDLENEALITNQMEEGHRTLALAVIKYTYQNKVVKVLRPAEGGKTVMDIISRQDQRGSGQVVTYALNTFTNLVVQLIRNMEAEEVLEMQDLWLLRKPEKVTRWLQSNGWDRLKRMAVSGDDCVVKPIDDRFAHALRFLNDMGKVRKDTQEWKPSTGWSNWEEVPFCSHHFNKLYLKDGRSIVVPCRHQDELIGRARVSPGAGWSIRETACLAKSYAQMWQLLYFHRRDLRLMANAICSAVPVDWVPTGRTTWSIHGKGEWMTTEDMLMVWNRVWIEENDHMEDKTPVTKWTDIPYLGKREDLWCGSLIGHRPRTTWAENIKDTVNMVRRIIGDEEKYMDYLSTQVRYLGEEGSTPGVL,3423,False,9576,9576,0,0.04324892146,median,Sourisseau,Deep Mutational Scanning Comprehensively Maps How Zika Envelope Protein Mutations Affect Viral Growth and Antibody Escape,2019,10.1128/JVI.01291-19,291-794,Zika virus env,Viral replication,Growth,A0A140D2T1_ZIKV_theta0.99_281-804_11-26-2021_b02.a2m,281,804,524,0.2,0.01,16501,0.948,497.0,1357.9,2.732193159,medium,329.0,0.661971831,A0A140D2T1_ZIKV_Sourisseau_growth_2019.csv,effect,1,mutant,A0A140D2T1_ZIKV_theta_0.01.npy,A0A140D2T1_ZIKV.pdb,0.1,,OrganismalFitness    

pdb_files:
(venvPF) [jwells@pchuckle ProteinGym]$ ls /SAN/orengolab/cath_plm/ProFam/data/ProteinGym/ProteinGym_AF2_structures
A0A140D2T1_ZIKV.pdb   BBC1_YEAST.pdb             CCR5_HUMAN.pdb    FECA_ECOLI.pdb    KCNH2_HUMAN.pdb  NUSA_ECOLI.pdb    POLG_HCVJF.pdb    RASK_HUMAN.pdb   SDA_BACSU.pdb    TNKS2_HUMAN.pdb
"""

import os
import glob
import json
from typing import Dict, List

import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
from Bio.PDB import PDBParser, PPBuilder
from Bio import pairwise2

# ------------------------------------------------------------------------------------------------------------------
# Bio2Token helpers – we reuse the utilities that are already implemented in pdb_to_bio2token.py so that we avoid
# code duplication and guarantee identical behaviour.
# ------------------------------------------------------------------------------------------------------------------
from data_creation_scripts.pdb_to_bio2token import (
    load_model,  # loads the auto-encoder from config + checkpoint
    pdb_2_dict,  # converts a BioPython Structure into the dictionary expected by uniform_dataframe
)
from bio2token.data.utils.utils import uniform_dataframe, compute_masks  # heavy-lifting utilities

# ------------------------------------------------------------------------------------------------------------------
# Utility functions
# ------------------------------------------------------------------------------------------------------------------

def extract_sequence_from_structure(structure) -> str:
    """Return the concatenated one-letter AA sequence of ALL polypeptide chains in *structure*."""
    ppb = PPBuilder()
    seq = ""
    for pp in ppb.build_peptides(structure):
        seq += str(pp.get_sequence())
    return seq


def tokens_and_backbone(structure, pdb_id: str, model, device):
    """Run the Bio2Token model and return
    1) *all_tokens*: the raw token array that the model outputs (np.ndarray)
    2) *bb_tokens*: dict with keys N / CA / C / O – each value is List[int] of the corresponding residue-level token.
    """
    # Convert structure → dataframe compatible arrays
    pdb_dict = pdb_2_dict(structure, pdb_id)

    structure_arr, unknown_structure, residue_name, residue_ids, token_class, atom_names = uniform_dataframe(
        pdb_dict["seq"],
        pdb_dict["res_types"],
        pdb_dict["coords_groundtruth"],
        pdb_dict["atom_names"],
        pdb_dict["res_atom_start"],
        pdb_dict["res_atom_end"],
    )

    # Build batch and mask out unknown atoms
    batch = {
        "structure": torch.tensor(structure_arr).float(),
        "unknown_structure": torch.tensor(unknown_structure).bool(),
        "residue_ids": torch.tensor(residue_ids).long(),
        "token_class": torch.tensor(token_class).long(),
    }
    batch = {k: v[~batch["unknown_structure"]] for k, v in batch.items()}
    batch = compute_masks(batch, structure_track=True)
    batch = {k: v[None].to(device) for k, v in batch.items()}

    with torch.no_grad():
        out = model(batch)

    all_tokens = out["indices"][0].detach().cpu().numpy()

    # Keep atom_names after dropping "unknown_structure"
    atom_names = np.asarray(atom_names)[~unknown_structure]

    bb_tokens: Dict[str, List[int]] = {atm: [] for atm in ["N", "CA", "C", "O"]}
    for tok, name in zip(all_tokens, atom_names):
        if name in bb_tokens:
            bb_tokens[name].append(int(tok))

    return all_tokens, bb_tokens


# ------------------------------------------------------------------------------------------------------------------
# Alignment helper
# ------------------------------------------------------------------------------------------------------------------

def align_wt_to_pdb(wt_seq: str, pdb_seq: str):
    """Align WT and PDB sequences and return:
    1) aligned_pairs – ordered list of (wt_idx, pdb_idx) where both have residues (no gaps)
    2) coverage – fraction of WT residues that are aligned to a concrete PDB residue (len(aligned_pairs)/len(wt_seq))
    3) percent_identity – fraction of WT residues that are identical to the corresponding PDB residue (matches/len(wt_seq))
    """
    if len(wt_seq) == 0:
        return [], 0.0, 0.0

    # Simple global alignment with match score 1, mismatch/gap 0.
    alignment = pairwise2.align.globalxx(wt_seq, pdb_seq, one_alignment_only=True)[0]
    aln_wt, aln_pdb = alignment.seqA, alignment.seqB

    aligned_pairs = []
    wt_pos = -1
    pdb_pos = -1
    identical = 0
    for a_wt, a_pdb in zip(aln_wt, aln_pdb):
        if a_wt != "-":
            wt_pos += 1
        if a_pdb != "-":
            pdb_pos += 1
        # Only consider positions where both sequences have a residue (no gap)
        if a_wt != "-" and a_pdb != "-":
            aligned_pairs.append((wt_pos, pdb_pos))
            if a_wt == a_pdb:
                identical += 1

    coverage = len(aligned_pairs) / len(wt_seq)
    percent_identity = identical / len(wt_seq) if len(wt_seq) else 0.0
    return aligned_pairs, coverage, percent_identity


# ------------------------------------------------------------------------------------------------------------------
# Main script
# ------------------------------------------------------------------------------------------------------------------

if __name__ == "__main__":

    # ---- paths (these match the locations on the CATH-PLM cluster) ---- #
    protein_gym_pdb_dir = '/SAN/orengolab/cath_plm/ProFam/data/ProteinGym/ProteinGym_AF2_structures'
    pg_csv_file = '/SAN/orengolab/cath_plm/ProFam/data/ProteinGym/DMS_substitutions.csv'
    parquet_save_path = '/SAN/orengolab/cath_plm/ProFam/data/ProteinGym/single_sequence_bio2token_parquet'

    os.makedirs(parquet_save_path, exist_ok=True)

    # ---- model ---- #
    # NOTE: update these two paths if you are using a different checkpoint/config.
    config_file = 'test_pdb.yaml'
    checkpoint_file = 'checkpoints/bio2token/bio2token_pretrained/epoch=0243-val_loss_epoch=0.71-best-checkpoint.ckpt'

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(config_file, checkpoint_file, device)

    # ---- load ProteinGym meta data ---- #
    pg_df = pd.read_csv(pg_csv_file)

    parser = PDBParser(QUIET=True)

    records = []  # parquet rows
    stats_records = []  # alignment statistics rows

    for _, row in tqdm(pg_df.iterrows(), total=len(pg_df)):
        pdb_filename = row.get('pdb_file')
        if not isinstance(pdb_filename, str) or not pdb_filename.endswith('.pdb'):
            continue  # malformed row

        pdb_path = os.path.join(protein_gym_pdb_dir, pdb_filename)
        if not os.path.exists(pdb_path):
            print(f"⚠️  PDB file missing for {row['DMS_id']} → {pdb_filename}")
            continue

        try:
            structure = parser.get_structure(row['DMS_id'], pdb_path)
        except Exception as e:
            print(f"⚠️  Could not parse PDB {pdb_filename}: {e}")
            continue

        wt_seq = row['target_seq']
        pdb_seq = extract_sequence_from_structure(structure)

        # ---- sequence alignment ---- #
        aligned_pairs, coverage, pid = align_wt_to_pdb(wt_seq, pdb_seq)
        if coverage == 0:
            print(f"⚠️  No overlap between WT and PDB for {row['DMS_id']} – skipping.")
            continue

        # Record stats (always, even if later components fail)
        stats_records.append(
            {
                'DMS_id': row['DMS_id'],
                'coverage': coverage,
                'percent_identity': pid,
            }
        )

        # ---- run Bio2Token ---- #
        all_tokens, bb_tokens = tokens_and_backbone(structure, pdb_filename, model, device)

        # Slice backbone tokens to aligned region (order follows WT positions)
        pdb_indices_ordered = [pdb_idx for (wt_idx, pdb_idx) in aligned_pairs]
        cropped_bb_tokens = {atm: [bb_tokens[atm][idx] for idx in pdb_indices_ordered] for atm in bb_tokens}

        structure_aligned_seq = ''.join([pdb_seq[idx] for idx in pdb_indices_ordered])

        records.append(
            {
                'DMS_id': row['DMS_id'],
                'fam_id': row['UniProt_ID'],
                'WT_sequence': wt_seq,
                'structure_aligned_sequence': structure_aligned_seq,
                # Using CA tokens as per-residue representation
                'bio2token_sequence': cropped_bb_tokens['CA'],
                'N_bio2t': cropped_bb_tokens['N'],
                'CA_bio2t': cropped_bb_tokens['CA'],
                'C_bio2t': cropped_bb_tokens['C'],
                'O_bio2t': cropped_bb_tokens['O'],
            }
        )

    if not records:
        raise RuntimeError("No valid ProteinGym assays were processed – nothing to save!")

    out_df = pd.DataFrame.from_records(records)
    out_path = os.path.join(parquet_save_path, 'protein_gym_bio2token.parquet')
    out_df.to_parquet(out_path, index=False)

    print(f"✅ Saved {len(out_df)} assays → {out_path}")

    if not stats_records:
        raise RuntimeError("No alignment statistics were generated – check input data.")

    stats_df = pd.DataFrame.from_records(stats_records)
    stats_out_path = os.path.join(parquet_save_path, 'protein_gym_alignment_stats.csv')
    stats_df.to_csv(stats_out_path, index=False)

    print(f"✅ Saved alignment statistics → {stats_out_path}")
