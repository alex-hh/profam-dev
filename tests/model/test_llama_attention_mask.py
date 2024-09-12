from typing import List, Optional
import os
import hydra
import numpy as np
import torch

from src.constants import BASEDIR
from hydra import initialize, compose


def test_seq_scoring_batched(profam_tokenizer, proteingym_batch):
    with initialize(config_path=os.path.join(BASEDIR, "configs/model"), version_base="1.3"):
        llama_cfg = compose(
            config_name="llama_tiny.yaml",
            return_hydra_config=True,
        )
    model = hydra.utils.instantiate(llama_cfg, tokenizer=profam_tokenizer)
    masked_model = hydra.utils.instantiate(llama_cfg, use_semi_causal_attention=True, tokenizer=profam_tokenizer)
    standard_model = standard_model.eval()
    state_dict = standard_model.state_dict()
    masked_model.load_state_dict(state_dict)
    masked_model = masked_model.eval()

    with torch.no_grad():
        kv_scores = model.score_seqs(
            input_ids=proteingym_batch["input_ids"],
            completion_ids=proteingym_batch["completion_ids"][:, :4],
            use_cache=True,
            batch_size=2,
            input_seq_pos=proteingym_batch.get("seq_pos", None),
            completion_seq_pos=proteingym_batch.get("completion_seq_pos", None),
        )
        kv_scores_masked = masked_model.score_seqs(
            input_ids=proteingym_batch["input_ids"],
            completion_ids=proteingym_batch["completion_ids"][:, :4],
            use_cache=True,
            batch_size=2,
            input_seq_pos=proteingym_batch.get("seq_pos", None),
            completion_seq_pos=proteingym_batch.get("completion_seq_pos", None),
        )

        scores = model.score_seqs(
            input_ids=proteingym_batch["input_ids"],
            completion_ids=proteingym_batch["completion_ids"][:, :4],
            use_cache=False,
            batch_size=1,
            input_seq_pos=proteingym_batch.get("seq_pos", None),
            completion_seq_pos=proteingym_batch.get("completion_seq_pos", None),
        )
        scores_masked = masked_model.score_seqs(
            input_ids=proteingym_batch["input_ids"],
            completion_ids=proteingym_batch["completion_ids"][:, :4],
            use_cache=False,
            batch_size=1,
            input_seq_pos=proteingym_batch.get("seq_pos", None),
            completion_seq_pos=proteingym_batch.get("completion_seq_pos", None),
        )
        assert np.isclose(kv_scores, scores).all(), f"{kv_scores} {scores}"
        assert np.isclose(kv_scores_masked, scores_masked).all(), f"{kv_scores} {scores}"
        assert np.isclose(kv_scores, kv_scores_masked).all(), f"{kv_scores} {kv_scores_masked}"

