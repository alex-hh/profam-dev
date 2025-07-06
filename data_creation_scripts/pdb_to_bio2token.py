import argparse
import os
import torch
import numpy as np
from tqdm import tqdm
from bio2token.models.autoencoder import Autoencoder, AutoencoderConfig
from bio2token.utils.configs import utilsyaml_to_dict, pi_instantiate
from bio2token.data.utils.utils import compute_masks, uniform_dataframe
from bio2token.utils.lightning import find_lowest_val_loss_checkpoint
from bio2token.data.utils.molecule_conventions import (
    SC_ATOMS_AA,
    SC_ATOMS_RNA,
    AMINO_ACID_ABBRS,
    AA_ABRV_REVERSED,
    RNA_ABRV_REVERSED,
    BB_ATOMS_AA,
    BB_ATOMS_RNA,
    AA_C_REF,
    RNA_C_REF,
    AA_BB_REF,
    RNA_BB_REF,
    ABBRS
)
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import time
from Bio.PDB.StructureBuilder import StructureBuilder


def calc_rmsd(coords1, coords2):
    assert coords1.shape == coords2.shape
    diff = coords1 - coords2
    rmsd = np.sqrt((diff ** 2).sum(axis=1).mean())
    
    return float(rmsd)

def load_model(config_file, checkpoint_file, device):
    """加载模型，只加载一次"""
    config = utilsyaml_to_dict(config_file)
    model_config = pi_instantiate(AutoencoderConfig, yaml_dict=config["model"])
    model = Autoencoder(model_config)
    state_dict = torch.load(checkpoint_file, map_location=device)
    state_dict = state_dict["state_dict"] if "state_dict" in state_dict else state_dict
    state_dict = {k.replace("model.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    model.eval()
    model.to(device)
    return model

def plot_rmsd_comparison(rmsd_dict):
    import seaborn as sns
    import matplotlib.pyplot as plt
    import pandas as pd

    # 整理数据
    data = []
    for input_type in rmsd_dict:
        for v, rmsd in zip(['BB-RMSD', 'CA-RMSD'], [rmsd_dict[input_type]['bb'], rmsd_dict[input_type]['ca']]):
            for value in rmsd:
                data.append({'Input Type': input_type, 'RMSD Type': v, 'RMSD': value})
    df = pd.DataFrame(data)

    sns.set_theme(style="whitegrid", font_scale=1.2)
    plt.figure(figsize=(10, 6))
    ax = sns.boxplot(
        x="Input Type", y="RMSD", hue="RMSD Type", data=df,
        palette="Set2", width=0.6, fliersize=0, linewidth=2
    )
    ax.legend(title="RMSD Type", loc="upper left")
    plt.title('RMSD Distribution for Different Input Types')
    plt.tight_layout()
    plt.savefig('rmsd_comparison.png', dpi=200)
    # plt.show()

# One-letter to three-letter amino acid map
AA1TO3 = {
    'A':'ALA','R':'ARG','N':'ASN','D':'ASP','C':'CYS','E':'GLU','Q':'GLN','G':'GLY',
    'H':'HIS','I':'ILE','L':'LEU','K':'LYS','M':'MET','F':'PHE','P':'PRO','S':'SER',
    'T':'THR','W':'TRP','Y':'TYR','V':'VAL','B':'ASX','Z':'GLX','X':'UNK','U':'SEC','O':'PYL'
}

def save_structure_to_pdb(structure, output_path):

    try:
        from Bio.PDB import PDBIO
        io = PDBIO()
        io.set_structure(structure)
        io.save(output_path)
        return True
    except Exception as e:
        print(f"保存 PDB 文件时出错: {str(e)}")
        return False

def example_to_biopython_structure(
    example: dict,
    sequence_col: str = "sequences"):

    # 原始坐标数组
    ns = example["N"]
    cas = example["CA"]
    cs = example["C"]
    oxys = example["O"]

    pdb_id = example["accessions"]

    structure_list = []
    pdb_id_list = []

    for selected_ids in range(len(ns)):
        seq = example[sequence_col][selected_ids]
        pdb_id = pdb_id[selected_ids]
        n, ca, c, o = ns[selected_ids], cas[selected_ids], cs[selected_ids], oxys[selected_ids]

        # 组织成 (L, 4, 3) 的坐标数组
        L = len(seq)
        coords = np.zeros((L, 4, 3), dtype=float)
        coords[:, 0, :] = np.array(n).reshape(-1, 3)
        coords[:, 1, :] = np.array(ca).reshape(-1, 3)
        coords[:, 2, :] = np.array(c).reshape(-1, 3)
        coords[:, 3, :] = np.array(o).reshape(-1, 3)

        # 用 StructureBuilder 构造 Biopython Structure
        sb = StructureBuilder()
        struct_id = f"{example.get('id', 'X')}_{selected_ids}"
        sb.init_structure(struct_id)
        sb.init_model(0)
        sb.init_chain("A")

        atom_serial = 1
        for res_i, aa in enumerate(seq, start=1):
            res_name = AA1TO3.get(aa.upper(), "UNK")
            sb.init_residue(res_name, " ", res_i, " ")
            for atom_name, xyz in zip(["N", "CA", "C", "O"], coords[res_i-1]):
                sb.init_atom(
                    atom_name,
                    np.array(xyz),
                    serial_number=atom_serial,
                    element=atom_name[0],
                    fullname=atom_name,
                    b_factor=0.0,
                    occupancy=1.0,
                    altloc=" ",
                )
                atom_serial += 1
        
        # save_structure_to_pdb(sb.get_structure(), "test.pdb")
        structure_list.append(sb.get_structure())
        pdb_id_list.append(pdb_id)

    return structure_list, pdb_id_list

def pdb_2_dict(structure, pdb_id):
    seq = ""
    coords = []
    atom_names = []
    atom_types = []
    res_names = []
    chain_ids = []
    res_ids = []
    res_types = []
    continuous_res_ids = []
    res_atom_start = []
    res_atom_end = []
    full_res_names = []
    pdb_ids = []
    
    chains = [chain.id for chain in structure.get_chains()]
    
    continuous_res_id = 0
    continuous_atom_id = 0
    for chain in structure.get_chains():
        if chain.id not in chains:
            pass
        else:
            res_id = 0
            for residue in chain:
                resname = residue.get_resname()
                if len(resname) == 3:
                    ABBRS_REVERSED = AA_ABRV_REVERSED
                    res_type = "aa"
                else:
                    ABBRS_REVERSED = RNA_ABRV_REVERSED
                    res_type = "rna"
                if resname not in ABBRS_REVERSED:
                    pass
                else:
                    res = ABBRS_REVERSED[resname]
                    seq += res
                    res_atom_start.append(continuous_atom_id)
                    res_types.append(res_type)
                    for atom in residue:
                        atom_name = atom.get_name()
                        if atom_name[0] == "H":
                            pass
                        else:
                            atom_names.append(atom.get_name())
                            atom_types.append(atom.get_name()[0])
                            chain_ids.append(chain.id)
                            pdb_ids.append(pdb_id)
                            coords.append(np.array(atom.get_coord()))
                            res_names.append(res)
                            full_res_names.append(resname)
                            res_ids.append(res_id)
                            continuous_res_ids.append(continuous_res_id)

                            continuous_atom_id += 1
                            res_id += 1
                    res_atom_end.append(continuous_atom_id)
                    continuous_res_id += 1
    
    coords = np.vstack(coords)
    # print(f"PDB loading. N residues: {len(res_atom_start)}")
    # print(f"PDB loading. N atoms: {len(atom_names)}")

    pdb_dict = {
        "pdb_id": pdb_ids,
        "seq": seq,
        "res_names": res_names,
        "coords_groundtruth": coords,
        "atom_names": atom_names,
        "atom_types": atom_types,
        "seq_length": len(seq),
        "atom_length": len(atom_names),
        "chains": chain_ids,
        "res_ids": res_ids,
        "continuous_res_ids": continuous_res_ids,
        "res_types": res_types,
        "res_atom_start": res_atom_start,
        "res_atom_end": res_atom_end,
        "full_res_names": full_res_names,

    }

    return pdb_dict

def main(biopython_structure, pdb_id, model, device):

    dict = pdb_2_dict(biopython_structure, pdb_id)
    structure, unknown_structure, residue_name, residue_ids, token_class, atom_names_reordered = uniform_dataframe(
        dict["seq"], dict["res_types"], dict["coords_groundtruth"], dict["atom_names"], dict["res_atom_start"], dict["res_atom_end"]
    )
    batch = {
        "structure": torch.tensor(structure).float(),
        "unknown_structure": torch.tensor(unknown_structure).bool(),
        "residue_ids": torch.tensor(residue_ids).long(),
        "token_class": torch.tensor(token_class).long(),
    }
    batch = {k: v[~batch["unknown_structure"]] for k, v in batch.items()}
    batch = compute_masks(batch, structure_track=True)
    batch = {k: v[None].to(device) for k, v in batch.items()}

    # 推理
    with torch.no_grad():
        out = model(batch)
    
    # # gt/rec结构
    # gt_coords = batch["structure"][0].detach().cpu().numpy()
    # rec_coords = out["all_atom_coords"][0].detach().cpu().numpy()
    # ca_mask = batch["cref_mask"][0].cpu().numpy().astype(bool)
    
    # # rmsd = out["losses"]["structure_rmsd"].item()
    # rmsd_bb = out["losses"]["structure_rmsd_bb"].item()
    # rmsd_ca = calc_rmsd(gt_coords[ca_mask], rec_coords[ca_mask])
    # print(f"{os.path.basename(pdb_path)}\tBB-RMSD: {rmsd_bb:.4f}\tCA-RMSD: {rmsd_ca:.4f}")
    # return rmsd_bb, rmsd_ca

    # bio2token structure tokens
    bio2token_struct_token = out["indices"][0].detach().cpu().numpy()
    return bio2token_struct_token




def analyze_pdbs(pdb_path, pdb_path_Ca, pdb_path_bb, model, device):
    # pdbs = os.listdir(pdb_path)[:3]

    # 分别为三种输入类型维护BB和CA的RMSD列表和耗时
    rmsd_dict = {
        'Full-atom': {'bb': [], 'ca': [], 'time': []},
        'Backbone-only': {'bb': [], 'ca': [], 'time': []},
        'CA-only': {'bb': [], 'ca': [], 'time': []}
    }
    input_type_list = []

    for pdb_file in tqdm(pdbs, desc="Processing PDB files", total=len(pdbs)):
        # 全原子
        pdb_full_path = os.path.join(pdb_path, pdb_file)
        t0 = time.time()
        rmsd_bb, rmsd_ca = main(pdb_full_path, model, device)
        t1 = time.time()
        rmsd_dict['Full-atom']['bb'].append(rmsd_bb)
        rmsd_dict['Full-atom']['ca'].append(rmsd_ca)
        rmsd_dict['Full-atom']['time'].append(t1 - t0)
        input_type_list.append('Full-atom')

        # 主链
        pdb_bb_path = os.path.join(pdb_path_bb, pdb_file)
        if os.path.exists(pdb_bb_path):
            t0 = time.time()
            rmsd_bb, rmsd_ca = main(pdb_bb_path, model, device)
            t1 = time.time()
            rmsd_dict['Backbone-only']['bb'].append(rmsd_bb)
            rmsd_dict['Backbone-only']['ca'].append(rmsd_ca)
            rmsd_dict['Backbone-only']['time'].append(t1 - t0)
            input_type_list.append('Backbone-only')

        # CA
        pdb_ca_path = os.path.join(pdb_path_Ca, pdb_file)
        if os.path.exists(pdb_ca_path):
            t0 = time.time()
            rmsd_bb, rmsd_ca = main(pdb_ca_path, model, device)
            t1 = time.time()
            rmsd_dict['CA-only']['bb'].append(rmsd_bb)
            rmsd_dict['CA-only']['ca'].append(rmsd_ca)
            rmsd_dict['CA-only']['time'].append(t1 - t0)
            input_type_list.append('CA-only')

    # 整理统计结果为表格
    rows = []
    for k in rmsd_dict:
        bb_arr = np.array(rmsd_dict[k]['bb'])
        ca_arr = np.array(rmsd_dict[k]['ca'])
        time_arr = np.array(rmsd_dict[k]['time'])
        row = {
            'Input Type': k,
            'BB-RMSD Mean': bb_arr.mean() if len(bb_arr) > 0 else np.nan,
            'BB-RMSD Std': bb_arr.std() if len(bb_arr) > 0 else np.nan,
            'CA-RMSD Mean': ca_arr.mean() if len(ca_arr) > 0 else np.nan,
            'CA-RMSD Std': ca_arr.std() if len(ca_arr) > 0 else np.nan,
            'Total Time (s)': time_arr.sum() if len(time_arr) > 0 else np.nan,
            'Avg Time (s)': time_arr.mean() if len(time_arr) > 0 else np.nan
        }
        rows.append(row)
    df = pd.DataFrame(rows)
    print("\nRMSD and Timing Summary Table:")
    try:
        print(df.to_markdown(index=False))
    except Exception:
        print(df)

    # 绘制箱型图
    plot_rmsd_comparison(rmsd_dict)



if __name__ == "__main__":
    # 配置和路径
    config_file = "test_pdb.yaml"
    checkpoint_file = "checkpoints/bio2token/bio2token_pretrained/epoch=0243-val_loss_epoch=0.71-best-checkpoint.ckpt"
    parquet_file_path = "/SAN/orengolab/cath_plm/ProFam/data/foldseek/foldseek_s50_struct"

    # 加载模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = load_model(config_file, checkpoint_file, device)

    # 读取指定路径下所有的parquet文件
    parquet_files = glob.glob(os.path.join(parquet_file_path, "*.parquet"))

    # 读取parquet文件
    
    for parquet_file in parquet_files:
        example = pd.read_parquet(parquet_file)
        for index, row in tqdm(example.iterrows(), total=len(example)): 
            tokens_list = []
            structure_list, pdb_id_list = example_to_biopython_structure(row.to_dict())
            for structure, pdb_id in zip(structure_list, pdb_id_list):
                tokens = main(structure, pdb_id, model, device)
                tokens_list.append(tokens)
            # 将tokens_list转换为对象数组
            example.at[index, 'bio2token_tokens'] = np.array(tokens_list, dtype=object)

        example.to_parquet(parquet_file)
        

    # 分析PDB文件
    # analyze_pdbs(pdb_path, pdb_path_Ca, pdb_path_bb, model, device)

