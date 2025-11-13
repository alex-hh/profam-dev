import argparse
import os
import random
import string
import time
from typing import List, Tuple

import numpy as np
import torch
import rootutils

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.models.llama import LlamaLitModule
from src.data.objects import ProteinDocument
from src.data.tokenizers import ProFamTokenizer
from src.utils.utils import seed_all


AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")


def generate_random_protein(length: int) -> str:
    return "".join(random.choices(AMINO_ACIDS, k=int(length)))


def build_prompt_for_target_tokens(
    tokenizer: ProFamTokenizer,
    target_prompt_tokens: int,
    min_protein_len: int,
    max_protein_len: int,
    document_token: str = "[RAW]",
    add_final_sep: bool = True,
) -> Tuple[torch.LongTensor, torch.LongTensor, int]:
    """
    Build a synthetic prompt (sequence-of-sequences) whose encoded token length
    is approximately target_prompt_tokens. Uses proteins of length in [min_protein_len, max_protein_len].
    Returns (input_ids, residue_index, actual_prompt_len_tokens).
    """
    assert target_prompt_tokens > 0
    # Greedy accumulation using the tokenizer's structural accounting:
    # len = num_start_tokens + sum(L_i) + (n_seqs - 1) + (1 if add_final_sep)
    sequences: List[str] = []
    est_len = tokenizer.num_start_tokens + (1 if add_final_sep else 0)
    while est_len < target_prompt_tokens:
        L = random.randint(int(min_protein_len), int(max_protein_len))
        sequences.append(generate_random_protein(L))
        # Each additional sequence contributes L + 1 (for [SEP]), except the very first contributes L (sep between sequences)
        if len(sequences) == 1:
            est_len += L
        else:
            est_len += L + 1
        # Safety: avoid pathological loops
        if len(sequences) > 100000:
            break

    proteins = ProteinDocument(
        sequences=sequences if len(sequences) > 0 else [generate_random_protein(min_protein_len)],
        accessions=[f"seq_{i}" for i in range(len(sequences))] if len(sequences) > 0 else ["seq_0"],
        identifier="synthetic_prompt",
        representative_accession=None,
    )
    tok = tokenizer.encode(
        proteins,
        document_token=document_token,
        padding="do_not_pad",
        max_length=None,
        add_final_sep=add_final_sep,
        allow_unk=False,
    )
    input_ids_np = tok.input_ids.astype(np.int64)
    res_idx_np = tok.data["residue_index"].astype(np.int64)
    input_ids = torch.from_numpy(input_ids_np).unsqueeze(0)  # (1, L)
    residue_index = torch.from_numpy(res_idx_np).unsqueeze(0)  # (1, L)
    actual_len = int(input_ids.shape[1])
    return input_ids, residue_index, actual_len


def parse_int_list(arg: str) -> List[int]:
    # Accept comma-separated or space-separated lists; also support "log2:50:32768" style?
    if arg is None:
        return []
    if ":" in arg and arg.startswith("log2"):
        # Format: log2:start:end (inclusive), doubling each step
        _, start, end = arg.split(":")
        start_val = int(start)
        end_val = int(end)
        vals = []
        v = start_val
        while v <= end_val:
            vals.append(int(v))
            v *= 2
        if vals[-1] != end_val:
            vals.append(end_val)
        return sorted(list(set(vals)))
    # Else CSV or space sep list of ints
    parts = []
    for token in arg.replace(",", " ").split():
        token = token.strip()
        if token:
            parts.append(int(token))
    return parts


def main():
    parser = argparse.ArgumentParser(description="Benchmark generation time vs context and generated length")
    parser.add_argument("--checkpoint_dir", type=str, default="model_checkpoints/abyoeovl", help="Checkpoint run directory (contains .hydra and checkpoints)")
    parser.add_argument("--save_csv", type=str, default="benchmark_results/generation_time.csv", help="Output CSV path for results")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--attn_implementation", type=str, default=None, choices=["sdpa", "flash_attention_2", "eager"], help="Override attention implementation before model init")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--document_token", type=str, default="[RAW]")
    parser.add_argument("--min_protein_len", type=int, default=50)
    parser.add_argument("--max_protein_len", type=int, default=500)
    parser.add_argument("--context_lengths", type=str, default="50,100,200,400,800,1600,3200,6400,12800,25600,32768")
    parser.add_argument("--generated_lengths", type=str, default="32,64,128,256,512,1024")
    parser.add_argument("--max_total_tokens", type=int, default=32768, help="Hard cap on prompt + generated tokens for safety")
    parser.add_argument("--repeats", type=int, default=3, help="Repeat each measurement and average")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup runs before timing")
    parser.add_argument("--block_special_tokens", action="store_true", default=True, help="Block generation of special tokens (recommended)")
    parser.add_argument("--verbose", action="store_true", default=False)
    args = parser.parse_args()

    seed_all(args.seed)

    ckpt_path = os.path.join(args.checkpoint_dir, "checkpoints/last.ckpt")
    override_attn_impl = args.attn_implementation or None
    if override_attn_impl is not None:
        try:
            ckpt_blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            hyper_params = ckpt_blob.get("hyper_parameters", {})
            cfg_obj = hyper_params.get("config", None)
            if cfg_obj is None:
                raise RuntimeError("Could not find 'config' in checkpoint hyper_parameters to override attn implementation")
            setattr(cfg_obj, "attn_implementation", override_attn_impl)
            setattr(cfg_obj, "_attn_implementation", override_attn_impl)
            model: LlamaLitModule = LlamaLitModule.load_from_checkpoint(ckpt_path, config=cfg_obj)
        except Exception as e:
            raise RuntimeError(f"Failed to override attention implementation: {e}")
    else:
        model: LlamaLitModule = LlamaLitModule.load_from_checkpoint(ckpt_path)
    model.eval()
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    model.to(args.device, dtype=dtype_map[args.dtype])
    tokenizer: ProFamTokenizer = model.tokenizer

    os.makedirs(os.path.dirname(args.save_csv), exist_ok=True)

    # Prepare sweeps
    context_targets = parse_int_list(args.context_lengths)
    gen_lengths = parse_int_list(args.generated_lengths)
    if len(context_targets) == 0:
        context_targets = [50, 100, 200, 400, 800, 1600, 3200, 6400, 12800, 25600, 32768]
    if len(gen_lengths) == 0:
        gen_lengths = [32, 64, 128, 256, 512]

    # Warmup: small prompt and small gen
    with torch.no_grad():
        warm_prompt_ids, warm_res_idx, _ = build_prompt_for_target_tokens(
            tokenizer=tokenizer,
            target_prompt_tokens=128,
            min_protein_len=args.min_protein_len,
            max_protein_len=args.max_protein_len,
            document_token=args.document_token,
            add_final_sep=True,
        )
        warm_prompt_ids = warm_prompt_ids.to(args.device)
        warm_res_idx = warm_res_idx.to(args.device)
        generation_kwargs = {
            "min_new_tokens": 32,
            "max_new_tokens": 32,
            "eos_token_id": None,
            "pad_token_id": tokenizer.pad_token_id,
            "do_sample": False,
            "temperature": None,
        }
        if args.block_special_tokens:
            bad_words_ids = [[tok_id] for tok_id in tokenizer.all_special_ids if tok_id != tokenizer.eos_token_id]
            generation_kwargs["bad_words_ids"] = bad_words_ids
        for _ in range(max(0, int(args.warmup))):
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            _ = model.model.generate(
                input_ids=warm_prompt_ids,
                residue_index=warm_res_idx if model.embed_residue_index else None,
                use_cache=True,
                return_dict_in_generate=False,
                **generation_kwargs,
            )
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()

    # Benchmark
    rows: List[str] = []
    header = [
        "prompt_tokens",
        "generated_tokens",
        "total_tokens",
        "repeat_ix",
        "elapsed_s",
        "time_per_generated_token_ms",
        "device",
        "dtype",
        "attn_impl",
    ]
    rows.append(",".join(header))

    with torch.no_grad():
        for target_prompt in context_targets:
            # Build prompt close to target
            prompt_ids, residue_index, actual_prompt_len = build_prompt_for_target_tokens(
                tokenizer=tokenizer,
                target_prompt_tokens=int(target_prompt),
                min_protein_len=args.min_protein_len,
                max_protein_len=args.max_protein_len,
                document_token=args.document_token,
                add_final_sep=True,
            )
            prompt_ids = prompt_ids.to(args.device)
            residue_index = residue_index.to(args.device)
            for gen_len in gen_lengths:
                gen_len = int(gen_len)
                if gen_len <= 0:
                    continue
                if actual_prompt_len + gen_len > int(args.max_total_tokens):
                    if args.verbose:
                        print(f"Skipping prompt={actual_prompt_len}, gen={gen_len} (exceeds max_total_tokens={args.max_total_tokens})")
                    continue
                generation_kwargs = {
                    "min_new_tokens": gen_len,
                    "max_new_tokens": gen_len,
                    "eos_token_id": None,
                    "pad_token_id": tokenizer.pad_token_id,
                    "do_sample": False,
                    "temperature": None,
                }
                if args.block_special_tokens:
                    bad_words_ids = [[tok_id] for tok_id in tokenizer.all_special_ids if tok_id != tokenizer.eos_token_id]
                    generation_kwargs["bad_words_ids"] = bad_words_ids

                # Repeat measurements
                for r in range(max(1, int(args.repeats))):
                    if args.device.startswith("cuda"):
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    out = model.model.generate(
                        input_ids=prompt_ids,
                        residue_index=residue_index if model.embed_residue_index else None,
                        use_cache=True,
                        return_dict_in_generate=True,
                        **generation_kwargs,
                    )
                    if args.device.startswith("cuda"):
                        torch.cuda.synchronize()
                    t1 = time.perf_counter()
                    total_elapsed = t1 - t0

                    seqs = out.sequences  # (1, L_total)
                    total_len = int(seqs.shape[1])
                    measured_generated = max(0, total_len - actual_prompt_len)
                    per_token_ms = (total_elapsed / max(1, measured_generated)) * 1000.0
                    row = [
                        str(actual_prompt_len),
                        str(measured_generated),
                        str(total_len),
                        str(r),
                        f"{total_elapsed:.6f}",
                        f"{per_token_ms:.6f}",
                        args.device,
                        args.dtype,
                        str(override_attn_impl) if override_attn_impl is not None else str(getattr(model.model.config, "_attn_implementation", None)),
                    ]
                    rows.append(",".join(row))
                    
                    print(f"prompt={actual_prompt_len:6d} gen={measured_generated:6d} total={total_len:6d} | elapsed={total_elapsed:.4f}s ({per_token_ms:.3f} ms/token)")

    # Save CSV
                    with open(args.save_csv, "w") as f:
                        f.write("\n".join(rows) + "\n")
                    print(f"Wrote results to {args.save_csv}")


if __name__ == "__main__":
    main()


