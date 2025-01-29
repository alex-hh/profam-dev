from typing import Optional, Tuple, Unpack, Callable

import torch
import torch.nn as nn
from transformers import (
    LlamaPreTrainedModel,
    LlamaForCausalLM,
    LlamaConfig,
    LlamaModel,
    ROPE_INIT_FUNCTIONS,
)
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.cache_utils import Cache
from transformers.models.llama.modeling_llama import (
    FlashAttentionKwargs,
    LlamaAttention,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
    apply_rotary_pos_emb,
    eager_attention_forward,
    logger,
    LlamaDecoderLayer,
)

"""
Created by Jude Wells 2025-01-28
experimental implementation of multi-rope embeddings for llama
doc_position_ids and seq_position_ids are the position ids for 
the document and sequence positions respectively. For now we
will just consider the case where we have 2 position ids for each
token, but we will aim to make it extendable to more.

MADE FOR TRANSFORMERS VERSION 4.48.1
previous repo version: 4.44.2

Here is the inheritance and dependency structure:
LLamaForCausalLMMultiRope ** created here
^ inherits from:
LlamaForCausalLM
^ intialised with:
LlamaModel
^ initialised with:
LlamaRotaryEmbedding, LlamaDecoderLayer

We want to change as few classes as possible!

Let's track how the position_embeddings are passed through the model:
LlamaForCausalLM.forward()
LlamaModel.forward()
# position_embeddings = self.rotary_emb(hidden_states, position_ids)
LlamaRotaryEmbedding.forward() # returns cos, sin - or in the case of multi-rope, cos1, sin1, cos2, sin2...

# for decoder_layer in self.layers:
    self._gradient_checkpointing_func(..., position_embeddings)
    OR
    decoder_layer(..., position_embeddings)

LlamaDecoderLayer.forward()
# hidden_states, self_attn_weights = self.self_attn(
LlamaAttention.forward()
# cos, sin = position_embeddings
# query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)


Let's enumerate the differences:
1) position_embeddings in the forward methods is now a tuple of tensors
2) in LlamaAttention, we need to overwrite the forward method
instead of cos, sin we have now have cos1, sin1, cos2, sin2...
We need to split on the attention_heads dimension, compute each
set of queries and keys then concatenate them back together.

Given that we need to change the LlamaAttention class, we will also
need to change the init method of the LlamaDecoderLayer class.
Given that we need to change the LlamaDecoderLayer class, we will also
need to change the init method of the LlamaModel class.
Given that we need to change the LlamaModel class, we will also
need to change the init method of the LlamaForCausalLM class.

Note that by default when position_ids are not passed in the forward
call then they get computed from the cache_position inside 
LlamaModel.forward()
the datatype is torch.long shape (batch_size, seq_len)
after that  position_ids get transformed by the rotary_emb.forward()
position_embeddings is a tuple of float tensors (cos, sin)
each of cos, sin are of shape (batch_size, seq_len, key_val_size )

Then position_embeddings gets passed the forward method of each decoder layer.
At this stage postion embeddings is a tuple of tensors shape (batch_size, seq_len, key_val_size)
possibly the last dimension is the hidden_size / num_attention_heads / num_key_value_heads
also position_ids are passed too: this is torch.long shape (batch_size, seq_len)
each hidden_layer applies self.self_attn.forward(position_ids, position_embeddings)
This will be routed to one of following:
LlamaSdpaAttention
LlamaFlashAttention
LlamaAttention (Eager)

eg llamaSdpaAttention.forward() has the following:
query_states=(bs, num_attention_heads, seq_len, key_val_size)
key_states=(bs, num_key_value_heads, seq_len, key_val_size)
cos, sin = (bs, seq_len, key_val_size)
query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

"""

class LlamaForCausalLMMultiRope(LlamaForCausalLM):
    _tied_weights_keys = ["lm_head.weight"]
    _tp_plan = {"lm_head": "colwise_rep"}
    def __init__(self, config):
        LlamaPreTrainedModel.__init__(self, config)
        self.model = LlamaModelMultiRope(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

class LlamaModelMultiRope(LlamaModel):
    """
    Transformer decoder consisting of *config.num_hidden_layers* layers. Each layer is a [`LlamaDecoderLayer`]

    Args:
        config: LlamaConfig
    """

    def __init__(self, config: LlamaConfig):
        LlamaPreTrainedModel.__init__(self, config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [LlamaDecoderLayerMultiRope(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = LlamaRotaryEmbedding(config=config)
        self.gradient_checkpointing = False

        # Initialize weights and apply final processing
        self.post_init()

class LlamaDecoderLayerMultiRope(LlamaDecoderLayer):
    def __init__(self, config: LlamaConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        # super_init will set self.self_attn and then we overwrite it:
        self.self_attn = LlamaAttentionMultiRope(config=config, layer_idx=layer_idx)


class LlamaAttentionMultiRope(LlamaAttention):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: LlamaConfig, layer_idx: int):
        super().__init__(config, layer_idx)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_value: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos1, sin1, cos2, sin2 = position_embeddings
        # split out the positional embeddings (at the moment we only allow 2)
        num_heads = query_states.shape[1]
        num_k_v_heads = key_states.shape[1]
        split_q = num_heads // 2  # Assume even split
        split_k_v = num_k_v_heads // 2  # Assume even split
        # Split queries and keys
        query1, query2 = torch.split(query_states, split_q, dim=1)
        key1, key2 = torch.split(key_states, split_k_v, dim=1)
        
        # Apply RoPE to each group
        query1, key1 = apply_rotary_pos_emb(query1, key1, cos1, sin1)
        query2, key2 = apply_rotary_pos_emb(query2, key2, cos2, sin2)
        
        # Concatenate results
        query_states = torch.cat([query1, query2], dim=1)
        key_states = torch.cat([key1, key2], dim=1)
        # query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_value is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"sin": sin1, "cos": cos1, "cache_position": cache_position} # todo fix cacheing
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        attention_interface: Callable = eager_attention_forward
        if self.config._attn_implementation != "eager":
            if self.config._attn_implementation == "sdpa" and kwargs.get("output_attentions", False):
                logger.warning_once(
                    "`torch.nn.functional.scaled_dot_product_attention` does not support `output_attentions=True`. Falling back to "
                    'eager attention. This warning can be removed using the argument `attn_implementation="eager"` when loading the model.'
                )
            else:
                attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


class LlamaRotaryEmbedding(nn.Module):
    def __init__(self, config: LlamaConfig, device=None):
        super().__init__()
        # BC: "rope_type" was originally "type"
        if hasattr(config, "rope_scaling") and config.rope_scaling is not None:
            self.rope_type = config.rope_scaling.get("rope_type", config.rope_scaling.get("type"))
        else:
            self.rope_type = "default"
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = config
        self.rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]

        inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.original_inv_freq = self.inv_freq

    def _dynamic_frequency_update(self, position_ids, device):
        """
        dynamic RoPE layers should recompute `inv_freq` in the following situations:
        1 - growing beyond the cached sequence length (allow scaling)
        2 - the current sequence length is in the original scale (avoid losing precision with small sequences)
        """
        seq_len = torch.max(position_ids) + 1
        if seq_len > self.max_seq_len_cached:  # growth
            inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device, seq_len=seq_len)
            self.register_buffer("inv_freq", inv_freq, persistent=False)  # TODO joao: may break with compilation
            self.max_seq_len_cached = seq_len

        if seq_len < self.original_max_seq_len and self.max_seq_len_cached > self.original_max_seq_len:  # reset
            # This .to() is needed if the model has been moved to a device after being initialized (because
            # the buffer is automatically moved, but not the original copy)
            self.original_inv_freq = self.original_inv_freq.to(device)
            self.register_buffer("inv_freq", self.original_inv_freq, persistent=False)
            self.max_seq_len_cached = self.original_max_seq_len
    
    
    @torch.no_grad()
    def forward(self, x, position_ids):
        if "dynamic" in self.rope_type:
            self._dynamic_frequency_update(position_ids, device=x.device)

        # Core RoPE block,
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        position_ids_expanded1 = position_ids[:, None, :].float()[..., 0] # (bs, 1, seq_len)
        position_ids_expanded2 = position_ids[:, None, :].float()[..., 1]
        # Force float32 (see https://github.com/huggingface/transformers/pull/29285)
        device_type = x.device.type
        device_type = device_type if isinstance(device_type, str) and device_type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs1 = (inv_freq_expanded.float() @ position_ids_expanded1.float()).transpose(1, 2)
            freqs2 = (inv_freq_expanded.float() @ position_ids_expanded2.float()).transpose(1, 2)
            emb1 = torch.cat((freqs1, freqs1), dim=-1)
            emb2 = torch.cat((freqs2, freqs2), dim=-1)
            cos1 = emb1.cos()
            sin1 = emb1.sin()
            cos2 = emb2.cos()
            sin2 = emb2.sin()

        # Advanced RoPE types (e.g. yarn) apply a post-processing scaling factor, equivalent to scaling attention
        cos1 = cos1 * self.attention_scaling
        sin1 = sin1 * self.attention_scaling
        cos2 = cos2 * self.attention_scaling
        sin2 = sin2 * self.attention_scaling

        return cos1.to(dtype=x.dtype), sin1.to(dtype=x.dtype), cos2.to(dtype=x.dtype), sin2.to(dtype=x.dtype)



# class LlamaModelMultiRope(LlamaModel):
#     """
#     Transformer decoder consisting of *config.num_hidden_layers* layers. Each layer is a [`LlamaDecoderLayer`]

#     Args:
#         config: LlamaConfig
#     """

#     def __init__(self, config: LlamaConfig):
#         super().__init__(config)
#         self.padding_idx = config.pad_token_id
#         self.vocab_size = config.vocab_size

#         self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
#         self.layers = nn.ModuleList(
#             [LlamaDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
#         )
#         self.norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
#         self.rotary_emb = LlamaRotaryEmbedding(config=config)
#         self.rotary_emb_doc = LlamaRotaryEmbedding(config=config)  # For document positions
#         self.rotary_emb_seq = LlamaRotaryEmbedding(config=config)  # For sequence positions
#         self.gradient_checkpointing = False

#         # Initialize weights and apply final processing
#         self.post_init()

#     def get_input_embeddings(self):
#         return self.embed_tokens

#     def set_input_embeddings(self, value):
#         self.embed_tokens = value

#     @add_start_docstrings_to_model_forward(LLAMA_INPUTS_DOCSTRING)
#     def forward(
#         self,
#         input_ids: torch.LongTensor = None,
#         attention_mask: Optional[torch.Tensor] = None,
#         position_ids: Optional[torch.LongTensor] = None,
#         past_key_values: Optional[Cache] = None,
#         inputs_embeds: Optional[torch.FloatTensor] = None,
#         use_cache: Optional[bool] = None,
#         output_attentions: Optional[bool] = None,
#         output_hidden_states: Optional[bool] = None,
#         return_dict: Optional[bool] = None,
#         cache_position: Optional[torch.LongTensor] = None,

#         doc_position_ids: Optional[torch.LongTensor] = None,  # New
#         seq_position_ids: Optional[torch.LongTensor] = None,  # New


#         **flash_attn_kwargs: Unpack[FlashAttentionKwargs],
#     ) -> Union[Tuple, BaseModelOutputWithPast]:
#         output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
#         output_hidden_states = (
#             output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
#         )
#         use_cache = use_cache if use_cache is not None else self.config.use_cache
#         return_dict = return_dict if return_dict is not None else self.config.use_return_dict

#         if (input_ids is None) ^ (inputs_embeds is not None):
#             raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

#         if self.gradient_checkpointing and self.training and use_cache:
#             logger.warning_once(
#                 "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`."
#             )
#             use_cache = False

#         if inputs_embeds is None:
#             inputs_embeds = self.embed_tokens(input_ids)

#         if use_cache and past_key_values is None:
#             past_key_values = DynamicCache()

#         if cache_position is None:
#             past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
#             cache_position = torch.arange(
#                 past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
#             )

#         if position_ids is None:
#             position_ids = cache_position.unsqueeze(0)

#         causal_mask = self._update_causal_mask(
#             attention_mask, inputs_embeds, cache_position, past_key_values, output_attentions
#         )

#         hidden_states = inputs_embeds

#         # create position embeddings to be shared across the decoder layers
#         position_embeddings = self.rotary_emb(hidden_states, position_ids)
        
#         cos_doc, sin_doc = self.rotary_emb_doc(hidden_states, doc_position_ids)
#         cos_seq, sin_seq = self.rotary_emb_seq(hidden_states, seq_position_ids)
#         multi_position_embeddings = (cos_doc, sin_doc, cos_seq, sin_seq)

#         # decoder layers
#         all_hidden_states = () if output_hidden_states else None
#         all_self_attns = () if output_attentions else None

#         for decoder_layer in self.layers[: self.config.num_hidden_layers]:
#             if output_hidden_states:
#                 all_hidden_states += (hidden_states,)

#             if self.gradient_checkpointing and self.training:
#                 layer_outputs = self._gradient_checkpointing_func(
#                     decoder_layer.__call__,
#                     hidden_states,
#                     causal_mask,
#                     position_ids,
#                     past_key_values,
#                     output_attentions,
#                     use_cache,
#                     cache_position,
#                     position_embeddings,
#                 )
#             else:
#                 layer_outputs = decoder_layer(
#                     hidden_states,
#                     attention_mask=causal_mask,
#                     position_ids=position_ids,
#                     past_key_value=past_key_values,
#                     output_attentions=output_attentions,
#                     use_cache=use_cache,
#                     cache_position=cache_position,
#                     position_embeddings=position_embeddings,
#                     **flash_attn_kwargs,
#                 )

#             hidden_states = layer_outputs[0]

#             if output_attentions:
#                 all_self_attns += (layer_outputs[1],)

#         hidden_states = self.norm(hidden_states)

#         # add hidden states from the last decoder layer
#         if output_hidden_states:
#             all_hidden_states += (hidden_states,)

#         output = BaseModelOutputWithPast(
#             last_hidden_state=hidden_states,
#             past_key_values=past_key_values if use_cache else None,
#             hidden_states=all_hidden_states,
#             attentions=all_self_attns,
#         )
#         return output if return_dict else output.to_tuple()

#     def _update_causal_mask(
#         self,
#         attention_mask: torch.Tensor,
#         input_tensor: torch.Tensor,
#         cache_position: torch.Tensor,
#         past_key_values: Cache,
#         output_attentions: bool,
#     ):
#         if self.config._attn_implementation == "flash_attention_2":
#             if attention_mask is not None and (attention_mask == 0.0).any():
#                 return attention_mask
#             return None

#         # For SDPA, when possible, we will rely on its `is_causal` argument instead of its `attn_mask` argument, in
#         # order to dispatch on Flash Attention 2. This feature is not compatible with static cache, as SDPA will fail
#         # to infer the attention mask.
#         past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
#         using_static_cache = isinstance(past_key_values, StaticCache)

#         # When output attentions is True, sdpa implementation's forward method calls the eager implementation's forward
#         if self.config._attn_implementation == "sdpa" and not using_static_cache and not output_attentions:
#             if AttentionMaskConverter._ignore_causal_mask_sdpa(
#                 attention_mask,
#                 inputs_embeds=input_tensor,
#                 past_key_values_length=past_seen_tokens,
#                 is_training=self.training,
#             ):
#                 return None

#         dtype, device = input_tensor.dtype, input_tensor.device
#         sequence_length = input_tensor.shape[1]
#         if using_static_cache:
#             target_length = past_key_values.get_max_cache_shape()
#         else:
#             target_length = (
#                 attention_mask.shape[-1]
#                 if isinstance(attention_mask, torch.Tensor)
#                 else past_seen_tokens + sequence_length + 1
#             )

#         # In case the provided `attention` mask is 2D, we generate a causal mask here (4D).
#         causal_mask = self._prepare_4d_causal_attention_mask_with_cache_position(
#             attention_mask,
#             sequence_length=sequence_length,
#             target_length=target_length,
#             dtype=dtype,
#             device=device,
#             cache_position=cache_position,
#             batch_size=input_tensor.shape[0],
#         )

#         if (
#             self.config._attn_implementation == "sdpa"
#             and attention_mask is not None
#             and attention_mask.device.type == "cuda"
#             and not output_attentions
#         ):
#             # Attend to all tokens in fully masked rows in the causal_mask, for example the relevant first rows when
#             # using left padding. This is required by F.scaled_dot_product_attention memory-efficient attention path.
#             # Details: https://github.com/pytorch/pytorch/issues/110213
#             min_dtype = torch.finfo(dtype).min
#             causal_mask = AttentionMaskConverter._unmask_unattended(causal_mask, min_dtype)

#         return causal_mask

#     @staticmethod
#     def _prepare_4d_causal_attention_mask_with_cache_position(
#         attention_mask: torch.Tensor,
#         sequence_length: int,
#         target_length: int,
#         dtype: torch.dtype,
#         device: torch.device,
#         cache_position: torch.Tensor,
#         batch_size: int,
#         **kwargs,
#     ):
#         """
#         Creates a causal 4D mask of shape `(batch_size, 1, query_length, key_value_length)` from a 2D mask of shape
#         `(batch_size, key_value_length)`, or if the input `attention_mask` is already 4D, do nothing.

#         Args:
#             attention_mask (`torch.Tensor`):
#                 A 2D attention mask of shape `(batch_size, key_value_length)` or a 4D attention mask of shape
#                 `(batch_size, 1, query_length, key_value_length)`.
#             sequence_length (`int`):
#                 The sequence length being processed.
#             target_length (`int`):
#                 The target length: when generating with static cache, the mask should be as long as the static cache,
#                 to account for the 0 padding, the part of the cache that is not filled yet.
#             dtype (`torch.dtype`):
#                 The dtype to use for the 4D attention mask.
#             device (`torch.device`):
#                 The device to plcae the 4D attention mask on.
#             cache_position (`torch.Tensor`):
#                 Indices depicting the position of the input sequence tokens in the sequence.
#             batch_size (`torch.Tensor`):
#                 Batch size.
#         """
#         if attention_mask is not None and attention_mask.dim() == 4:
#             # In this case we assume that the mask comes already in inverted form and requires no inversion or slicing.
#             causal_mask = attention_mask
#         else:
#             min_dtype = torch.finfo(dtype).min
#             causal_mask = torch.full(
#                 (sequence_length, target_length), fill_value=min_dtype, dtype=dtype, device=device
#             )
#             if sequence_length != 1:
#                 causal_mask = torch.triu(causal_mask, diagonal=1)
#             causal_mask *= torch.arange(target_length, device=device) > cache_position.reshape(-1, 1)
#             causal_mask = causal_mask[None, None, :, :].expand(batch_size, 1, -1, -1)
#             if attention_mask is not None:
#                 causal_mask = causal_mask.clone()  # copy to contiguous memory for in-place edit
#                 mask_length = attention_mask.shape[-1]
#                 padding_mask = causal_mask[:, :, :, :mask_length] + attention_mask[:, None, None, :]
#                 padding_mask = padding_mask == 0
#                 causal_mask[:, :, :, :mask_length] = causal_mask[:, :, :, :mask_length].masked_fill(
#                     padding_mask, min_dtype
#                 )

#         return causal_mask