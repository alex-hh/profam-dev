from typing import List, Optional

import torch
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
from transformers.cache_utils import StaticCache

from src.models.attention_masking import build_semi_causal_attention_mask
from src.models.base import BaseFamilyLitModule, BaseSingleSequenceLitModule
from src.models.wrapper import WrappedHFModelWithPositionEmbeddingsMixin


class LlamaSingleSequenceLitModule(BaseSingleSequenceLitModule):
    def __init__(
        self,
        config: LlamaConfig,
        tokenizer: PreTrainedTokenizerFast,
        lr: float = 1e-4,
        weight_decay: float = 0.1,
        scheduler_name: Optional[str] = None,
        num_warmup_steps: int = 1000,
        num_training_steps: Optional[int] = None,
        scoring_max_tokens: int = 64000,
    ) -> None:
        model = LlamaForCausalLM(config)
        super().__init__(
            model,
            tokenizer,
            lr=lr,
            weight_decay=weight_decay,
            scheduler_name=scheduler_name,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
            scoring_max_tokens=scoring_max_tokens,
        )


class HybridCausalBidirectionalAttentionLlamaModelMixin:
    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        seq_pos: Optional[torch.LongTensor] = None,  # added this line for PFLM
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        coords: Optional[torch.FloatTensor] = None,
        last_sep_index: Optional[torch.LongTensor] = None,
        sep_token_for_attention_mask_id: Optional[int] = None,
        cache_position: Optional[torch.LongTensor] = None,
        enable_bidirectional: Optional[bool] = True,
        **kwargs,  # e.g. labels
    ):
        """Basically skips update_causal_mask by precomputing."""
        assert sep_token_for_attention_mask_id is not None
        if past_key_values is not None:
            assert last_sep_index is not None

        # Needed for device, dtype
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        # compute cache_position.
        # TODO: may need to assert type of cache...
        if cache_position is None:
            past_seen_tokens = (
                past_key_values.get_seq_length() if past_key_values is not None else 0
            )
            cache_position = torch.arange(
                past_seen_tokens,
                past_seen_tokens + inputs_embeds.shape[1],
                device=inputs_embeds.device,
            )

        # TODO: check attention implementation - c.f. comment on eager in update_causal_mask
        if self.config._attn_implementation == "flash_attention_2":
            raise ValueError("Flash attention doesn't support 4d masks")

        # Q. is any of this model-specific?
        past_seen_tokens = (
            past_key_values.get_seq_length() if past_key_values is not None else 0
        )
        using_static_cache = isinstance(past_key_values, StaticCache)

        dtype, device = inputs_embeds.dtype, inputs_embeds.device
        min_dtype = torch.finfo(dtype).min
        sequence_length = inputs_embeds.shape[1]
        if using_static_cache:
            target_length = past_key_values.get_max_length()
        else:
            target_length = (
                attention_mask.shape[-1]
                if isinstance(attention_mask, torch.Tensor)
                else past_seen_tokens + sequence_length + 1
            )

        attention_mask = build_semi_causal_attention_mask(
            input_ids,
            sep_token_for_attention_mask_id,
            cache_position=cache_position,
            last_sep_index=last_sep_index,
            target_length=target_length,
            dtype=dtype,
            device=device,
            min_dtype=min_dtype,
            batch_size=input_ids.shape[0],
            using_cache=past_seen_tokens > 0,
            enable_bidirectional=enable_bidirectional,
        )

        super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            seq_pos=seq_pos,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            coords=coords,
            **kwargs,
        )


class WrappedLlamaForCausalLM(
    WrappedHFModelWithPositionEmbeddingsMixin, LlamaForCausalLM
):
    pass


class WrappedLlamaForSemiCausalLM(
    WrappedHFModelWithPositionEmbeddingsMixin,
    HybridCausalBidirectionalAttentionLlamaModelMixin,
    LlamaForCausalLM,
):
    pass


class LlamaLitModule(BaseFamilyLitModule):
    def __init__(
        self,
        config: LlamaConfig,
        tokenizer: PreTrainedTokenizerFast,
        lr: float = 3e-4,
        weight_decay: float = 0.1,
        scheduler_name: Optional[str] = None,
        num_warmup_steps: int = 1000,
        num_training_steps: Optional[int] = None,
        scoring_max_tokens: int = 10240,
        use_kv_cache_for_scoring: bool = True,
        embed_coords: bool = False,
        use_semi_causal_attention: bool = False,
    ) -> None:
        """
        From the paper:
        We trained using the AdamW optimizer (Loshchilov and Hutter, 2017),
        with beta1=0.9,beta2=0.95,eps=10-5. We use a cosine learning rate schedule, with warmup
        of 2000 steps, and decay final learning rate down to 10% of the peak learning rate (3e-4-1.5e-4).
        We use a weight decay of 0.1 and gradient clipping of 1.0.
        """
        self.use_semi_causal_attention = use_semi_causal_attention
        if use_semi_causal_attention:
            model = WrappedLlamaForSemiCausalLM(
                config,
                token_embedder="model.embed_tokens",
                embedding_dim=config.hidden_size,
                use_seq_pos=tokenizer.use_seq_pos,
                max_seq_pos=tokenizer.max_seq_pos,
                embed_coords=embed_coords,
            )

        if (
            tokenizer.use_seq_pos or embed_coords,
        ):  # commenting out to check computation of inputs embeds is working
            model = WrappedLlamaForCausalLM(
                config,
                token_embedder="model.embed_tokens",
                embedding_dim=config.hidden_size,
                use_seq_pos=tokenizer.use_seq_pos,
                max_seq_pos=tokenizer.max_seq_pos,
                embed_coords=embed_coords,
            )
        else:
            model = LlamaForCausalLM(config)
        super().__init__(
            model,
            tokenizer,
            lr=lr,
            weight_decay=weight_decay,
            scheduler_name=scheduler_name,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
            scoring_max_tokens=scoring_max_tokens,
            use_kv_cache_for_scoring=use_kv_cache_for_scoring,
        )

    def _init_forward_with_cache_kwargs(self, input_ids):
        # point is that we need to know the last sep index
        # (and the target length - but this can be inferred from the cache)
        if self.use_semi_causal_attention:
            last_sep_index = input_ids == self.tokenizer.sep_token_id
            # Create a mask where the sep_token_id occurs
            sep_mask = (
                input_ids == self.tokenizer.sep_token_id
            )  # shape: (batch_size, sequence_length)

            # Get the last occurrence by finding the max index where sep_mask is True
            # We need to multiply by torch.arange so that the non-sep indices don't interfere.
            batch_size, seq_len = input_ids.shape
            indices = (
                torch.arange(seq_len, device=input_ids.device)
                .unsqueeze(0)
                .expand_as(input_ids)
            )

            # Masked indices (where sep_token_id occurs)
            sep_indices = torch.where(
                sep_mask, indices, torch.tensor(-1, device=input_ids.device)
            )

            # Get the max index for each sequence in the batch (which gives the last occurrence)
            last_sep_index = sep_indices.max(dim=1).values  # shape: (batch_size)
            assert not (
                input_ids == self.tokenizer.seq_struct_sep_token_id
            ).any(), "interleaving not supported"
            return {
                "last_sep_index": last_sep_index,
                "sep_token_for_attention_mask_id": self.tokenizer.sep_token_id,
            }
        else:
            return {}
