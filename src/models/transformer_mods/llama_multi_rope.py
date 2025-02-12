from typing import Callable, Optional, Tuple, Unpack

import torch
import torch.nn as nn
from transformers import (
    ROPE_INIT_FUNCTIONS,
    LlamaConfig,
    LlamaForCausalLM,
    LlamaModel,
    LlamaPreTrainedModel,
)
from transformers.cache_utils import Cache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.llama.modeling_llama import (
    FlashAttentionKwargs,
    LlamaAttention,
    LlamaDecoderLayer,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
    apply_rotary_pos_emb,
    eager_attention_forward,
    logger,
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

Note that when you initialise the LlamaRotaryEmbedding object,
it creates a cache of the inverse frequencies. The dimension
is half of the dims in the key_val_size (each pair has a freq).
inv_freq will look something like [1, 0.1, 0.01, 0.001...]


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

        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, self.padding_idx
        )
        self.layers = nn.ModuleList(
            [
                LlamaDecoderLayerMultiRope(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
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
            cache_kwargs = {
                "sin": sin1,
                "cos": cos1,
                "cache_position": cache_position,
            }  # todo fix cacheing
            key_states, value_states = past_key_value.update(
                key_states, value_states, self.layer_idx, cache_kwargs
            )

        attention_interface: Callable = eager_attention_forward
        if self.config._attn_implementation != "eager":
            if self.config._attn_implementation == "sdpa" and kwargs.get(
                "output_attentions", False
            ):
                logger.warning_once(
                    "`torch.nn.functional.scaled_dot_product_attention` does not support `output_attentions=True`. Falling back to "
                    'eager attention. This warning can be removed using the argument `attn_implementation="eager"` when loading the model.'
                )
            else:
                attention_interface = ALL_ATTENTION_FUNCTIONS[
                    self.config._attn_implementation
                ]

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
            self.rope_type = config.rope_scaling.get(
                "rope_type", config.rope_scaling.get("type")
            )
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
            inv_freq, self.attention_scaling = self.rope_init_fn(
                self.config, device, seq_len=seq_len
            )
            self.register_buffer(
                "inv_freq", inv_freq, persistent=False
            )  # TODO joao: may break with compilation
            self.max_seq_len_cached = seq_len

        if (
            seq_len < self.original_max_seq_len
            and self.max_seq_len_cached > self.original_max_seq_len
        ):  # reset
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
        inv_freq_expanded = (
            self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        )
        position_ids_expanded1 = position_ids[:, None, :].float()[
            ..., 0
        ]  # (bs, 1, seq_len)
        position_ids_expanded2 = position_ids[:, None, :].float()[..., 1]
        # Force float32 (see https://github.com/huggingface/transformers/pull/29285)
        device_type = x.device.type
        device_type = (
            device_type
            if isinstance(device_type, str) and device_type != "mps"
            else "cpu"
        )
        with torch.autocast(device_type=device_type, enabled=False):
            # each position is multiplied and broadcast to expand single int to dim floats
            # where dim is the key_val_size / 2:
            # eg: 1 -> [1, 0.1, 0.01, 0.001] 2 -> [2, 0.2, 0.02, 0.002]
            # final transpose swaps last 2 to get [batch_size, seq_len, dim]
            freqs1 = (
                inv_freq_expanded.float() @ position_ids_expanded1.float()
            ).transpose(1, 2)
            freqs2 = (
                inv_freq_expanded.float() @ position_ids_expanded2.float()
            ).transpose(1, 2)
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

        return (
            cos1.to(dtype=x.dtype),
            sin1.to(dtype=x.dtype),
            cos2.to(dtype=x.dtype),
            sin2.to(dtype=x.dtype),
        )
