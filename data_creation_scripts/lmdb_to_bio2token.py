import argparse
import os
import torch
import numpy as np
from tqdm import tqdm
from bio2token.models.autoencoder import Autoencoder, AutoencoderConfig
from bio2token.utils.configs import utilsyaml_to_dict, pi_instantiate
from bio2token.data.utils.utils import compute_masks, pdb_2_dict, uniform_dataframe
from bio2token.utils.lightning import find_lowest_val_loss_checkpoint
from bio2token.data.utils.molecule_conventions import ABBRS
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import time
import pickle
import lmdb
import glob
import argparse
import json
import tarfile
import io
import pathlib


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



def main(dict, model, device):
    """进行单个PDB文件的分析"""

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
    
    # gt/rec结构
    # gt_coords = batch["structure"][0].detach().cpu().numpy()
    # rec_coords = out["all_atom_coords"][0].detach().cpu().numpy()
    # ca_mask = batch["cref_mask"][0].cpu().numpy().astype(bool)
    
    # rmsd = out["losses"]["structure_rmsd"].item()
    # rmsd_bb = out["losses"]["structure_rmsd_bb"].item()
    # rmsd_ca = calc_rmsd(gt_coords[ca_mask], rec_coords[ca_mask])

    tokens = out["indices"][0].detach().cpu().numpy()

    return tokens

def pdb_test(pdb_path, model, device):
    dict = pdb_2_dict(pdb_path)
    tokens = main(dict, model, device)
    return tokens

def compare_tokens(tokens1, tokens2):
    # compare two numpy arrays 
    assert np.array_equal(tokens1, tokens2)

def read_tar_gz_json(tar_gz_path):
    with tarfile.open(tar_gz_path, "r:gz") as tar:
        f = tar.extractfile(tar.next())
        return json.loads(f.read().decode('utf-8'))

def read_missing_parquet_files(missing_txt_file):
    with open(missing_txt_file, "r") as f:
        missing = f.read().splitlines()
    missing_list = sorted([f"{i}.parquet" for i in missing]) # sorted by name
    return missing_list

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--job-idx", type=int,
        default=int(os.environ.get('SGE_TASK_ID', 1)),
        help="Index of this array job (from SGE_TASK_ID)"
    )
    parser.add_argument(
        "--num-jobs", type=int,
        default=int(os.environ.get('NUM_JOBS', 20)),
        help="Total number of array jobs (from NUM_JOBS env)"
    )
    args = parser.parse_args()
    job_idx = args.job_idx
    num_jobs = args.num_jobs

    config_file = "test_pdb.yaml"
    checkpoint_file = "checkpoints/bio2token/bio2token_pretrained/epoch=0243-val_loss_epoch=0.71-best-checkpoint.ckpt"
    parquet_dir = "/SAN/orengolab/cath_plm/ProFam/data/foldseek/foldseek_s50_struct"
    output_dir = "/SAN/orengolab/cath_plm/ProFam/data/foldseek/foldseek_s50_struct/bio2token_tokens"
    completed_tar_gz_paths = "/SAN/orengolab/cath_plm/ProFam/data/foldseek/foldseek_s50_struct/bio2token_tokens"

    os.makedirs(output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(config_file, checkpoint_file, device)

    lmdb_path = "/SAN/orengolab/cath_plm/ProFam/data/foldseek/foldseek_s50_struct/bio2token_features_lmdb"
    env = lmdb.open(
        lmdb_path,
        readonly=True,
        lock=False,
        readahead=False,  # key switch
        map_size=0         # auto map actual used pages (must be with readahead=False)
    )
    
    # all_files = glob.glob(os.path.join(parquet_dir, "*.parquet"))
    # completed_filepaths = glob.glob(f"{completed_tar_gz_paths}/**/*.tar.gz")
    completed_filepaths = glob.glob(f"{completed_tar_gz_paths}/*.tar.gz")
    completed_jsonpaths = glob.glob(f"{completed_tar_gz_paths}/*.json")
    missing_list = read_missing_parquet_files("missing_both.txt")
    file_parts = np.array_split(missing_list, num_jobs)

    if job_idx < 1 or job_idx > len(file_parts):
        raise ValueError(f"job_idx {job_idx} is out of range for {len(file_parts)} chunks")
    files_to_process = file_parts[job_idx - 1].tolist()
    
    for fp in tqdm(files_to_process, total=len(files_to_process)):
        fp_name = os.path.basename(fp)
        output_tar_gz_path = os.path.join(completed_tar_gz_paths, fp_name.replace(".parquet", ".tar.gz"))
        json_path = os.path.join(output_dir, fp_name.replace(".parquet", ".json"))

        # check if the file has been processed
        if os.path.exists(json_path) or os.path.exists(output_tar_gz_path) or output_tar_gz_path in completed_filepaths or json_path in completed_jsonpaths:
            print(f"⏩ Skipping {fp_name}, already processed.")
            continue

        output_json = {}
        fp_full_path = os.path.join(parquet_dir, fp)
        df = pd.read_parquet(fp_full_path)

        with env.begin() as txn:
            for _, row in df.iterrows():
                for acc in row["accessions"]:
                    raw = txn.get(acc.encode("utf-8"))
                    data_dict = pickle.loads(raw)
                    tokens = main(data_dict, model, device)
                    output_json[acc] = tokens.tolist()
        
        # json_data = json.dumps(output_json).encode('utf-8')
        # json_file = io.BytesIO(json_data)
        # json_file.seek(0)

        # with tarfile.open(output_tar_gz_path, "w:gz") as tar:
        #     tarinfo = tarfile.TarInfo(name=fp_name.replace(".parquet", ".json"))
        #     tarinfo.size = len(json_data)
        #     tar.addfile(tarinfo, json_file)
        
        with open(json_path, "w") as f:
            json.dump(output_json, f)

        print(f"✅ All tokens are saved to {json_path}")