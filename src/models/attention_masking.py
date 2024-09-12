"""Attention mask processing workflow:

TBH It might be better to write this as a model-specific wrapper rather than a general one.
A lot of the attention handling is model-specific in HF, because of dependency on
e.g. supported attention implementations.

My assumption is that 4D mask needs to be shape (L_new, L_full) if using cache.
"""
from typing import List, Optional

import torch
from transformers.cache_utils import StaticCache


# just an annotated copy of hf function
# https://github.com/huggingface/transformers/blob/c35d2ccf5a5ebcab24a0b9da3cb2527b3ae565a0/src/transformers/models/llama/modeling_llama.py#L59C1-L109C23
def _prepare_4d_causal_attention_mask_with_cache_position(
    attention_mask: torch.Tensor,
    sequence_length: int,
    target_length: int,
    dtype: torch.dtype,
    device: torch.device,
    min_dtype: float,
    cache_position: torch.Tensor,
    batch_size: int,
):
    """
    Creates a causal 4D mask of shape `(batch_size, 1, query_length, key_value_length)` from a 2D mask of shape
    `(batch_size, key_value_length)`, or if the input `attention_mask` is already 4D, do nothing.

    If attention mask is 2D, 1 indicates that a position should be attended to and 0 that it should not.

    Args:
        attention_mask (`torch.Tensor`):
            A 2D attention mask of shape `(batch_size, key_value_length)` or a 4D attention mask of shape `(batch_size, 1, query_length, key_value_length)`.
        sequence_length (`int`):
            The sequence length being processed.
        target_length (`int`):
            The target length: when generating with static cache, the mask should be as long as the static cache, to account for the 0 padding, the part of the cache that is not filled yet.
        dtype (`torch.dtype`):
            The dtype to use for the 4D attention mask.
        device (`torch.device`):
            The device to plcae the 4D attention mask on.
        min_dtype (`float`):
            The minimum value representable with the dtype `dtype`.
        cache_position (`torch.Tensor`):
            Indices depicting the position of the input sequence tokens in the sequence.
        batch_size (`torch.Tensor`):
            Batch size.
    """
    if attention_mask is not None and attention_mask.dim() == 4:
        # In this case we assume that the mask comes already in inverted form and requires no inversion or slicing.
        causal_mask = attention_mask
        # TODO: we should still cast in this case
    else:
        causal_mask = torch.full(
            (sequence_length, target_length),
            fill_value=min_dtype,
            dtype=dtype,
            device=device,
        )
        if sequence_length != 1:
            causal_mask = torch.triu(causal_mask, diagonal=1)
        # this line computes a rectangular causal mask between new positions and full input
        causal_mask *= torch.arange(
            target_length, device=device
        ) > cache_position.reshape(-1, 1)
        # currently, -inf is disallowed, 0 is allowed

        # this would be equivalent to the above... what does the triu achieve?
        # causal_mask = torch.where(torch.arange(target_length, device=device) > cache_position.reshape(-1, 1), min_dtype, 0.)
        causal_mask = causal_mask[None, None, :, :].expand(batch_size, 1, -1, -1)
        if attention_mask is not None:
            causal_mask = (
                causal_mask.clone()
            )  # copy to contiguous memory for in-place edit
            mask_length = attention_mask.shape[-1]
            padding_mask = (
                causal_mask[:, :, :, :mask_length] + attention_mask[:, None, None, :]
            )
            padding_mask = (
                padding_mask == 0
            )  # places which are masked out (0) in attention mask but allowed (0) in causal mask currently
            causal_mask[:, :, :, :mask_length] = causal_mask[
                :, :, :, :mask_length
            ].masked_fill(padding_mask, min_dtype)

    return causal_mask


def build_semi_causal_attention_mask(
    input_ids,
    sep_token_id,
    cache_position,
    last_sep_index,
    target_length,
    dtype: torch.dtype,
    device: torch.device,
    min_dtype: float,
    batch_size: int,
    using_cache: bool,
    attention_mask_2d: Optional[torch.Tensor] = None,
    enable_bidirectional: bool = True,
):
    """Create a 4D mask that is causal between sequences and non-causal within sequences.

    We can do this by combining a causal mask with a sequence mask.

    https://huggingface.co/blog/poedator/4d-masks

    https://huggingface.co/blog/poedator/4d-masks#2-sequences-packing-in-sft-supervised-finetuning-training
    """
    # we'll assume we're not using interleaving
    # one worry: in the flash attention implementation it checks for 0. in mask
    # but more natural mask would be -inf.

    # another worry: we need to be careful about cache:
    # c.f. https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py#L59

    # c.f. https://github.com/huggingface/transformers/blob/c35d2ccf5a5ebcab24a0b9da3cb2527b3ae565a0/src/transformers/modeling_attn_mask_utils.py#L23
    if attention_mask_2d is not None:
        assert attention_mask_2d.ndim == 2

    causal_mask = _prepare_4d_causal_attention_mask_with_cache_position(
        attention_mask=attention_mask_2d,
        sequence_length=input_ids.shape[1],
        target_length=target_length,
        dtype=dtype,
        device=device,
        min_dtype=min_dtype,
        cache_position=cache_position,
        batch_size=batch_size,
    )  # -inf at disallowed positions, 0. at allowed positions
    if not enable_bidirectional:
        return causal_mask

    # if we're using cache, we need to know the index at which the current sequence starts (last_sep_index)
    if torch.is_tensor(last_sep_index):
        assert (
            last_sep_index[0] == last_sep_index
        ).all(), "All sequences must start at the same index currently"
        last_sep_index = last_sep_index[0].item()

    if using_cache:
        input_sequence_index = torch.zeros(batch_size, target_length)
        input_sequence_index[:, last_sep_index:cache_position] = 1
        input_sequence_index[:, cache_position:] = 1 + torch.cumsum(
            (input_ids == sep_token_id).float(), dim=-1
        )
        same_sequence_mask = (
            input_sequence_index[:, None, cache_position:]
            == input_sequence_index[:, :, None]
        )
    else:
        assert target_length == input_ids.shape[1]  # possibly add 1...
        sequence_index = torch.cumsum(
            (input_ids == sep_token_id).float(), dim=-1
        )  # b, l
        same_sequence_mask = (
            sequence_index[:, None, :] == sequence_index[:, :, None]
        )  # b, l, l
    attention_mask = torch.where(same_sequence_mask, 0.0, causal_mask).to(causal_mask)

    return attention_mask


class HybridCausalBidirectionalAttentionMaskingLearnerMixin:
    def _init_forward_with_cache_kwargs(self, input_ids):
        # point is that we need to know the last sep index
        # (and the target length - but this can be inferred from the cache)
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
