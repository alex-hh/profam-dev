"""
Created by Jude Wells 2025-04-14

This module contains a mixin class for Perceiver based models.
forward method requires input_ids_context and input_ids_completion.
Perceiver model is used to encode the context as a fixed length set of embeddings.
subsequently LlamaForCausalLM model is used to predict the completion sequences
autoregressively.

We create a new Mixin class which has is wrapped with a LlamaForCausalLM model
and the Perceiver mixing class needs to be instantiated with a context_encoder

Forward method consists of the following steps:
1. create the token embeddings for the context and the completion sequences (including residue pos, coords, etc)
2. pass the context token embeddings through the doc encoder (Perceiver) to get a fixed length set of embeddings
3. forward pass the context context embeddings with the cache to get llama model KV cache
4. create batches where each element is the cached context and a single completion sequence embedding
5. Do llama forward pass on the batch
6. mask the loss to ensure we don't calculate loss for the context
"""

from typing import Any, Dict, List, Optional, Union
import random
import numpy as np

import torch
from torch import nn
from transformers import GenerationConfig, PreTrainedModel
from transformers import LlamaForCausalLM, LlamaConfig
from transformers.cache_utils import Cache
from transformers.utils import ModelOutput
from transformers import PerceiverModel, PerceiverConfig

from src.data.tokenizers import ProFamTokenizer
from src.models.utils import InputAwareDynamicCache
from src.utils.utils import nested_getattr

def basic_batch_collator(completion_input_ids, pad_id):
    """
    pads all to max length in list and stacks
    """
    max_length = max(len(ids) for ids in completion_input_ids)
    return torch.nn.utils.rnn.pad_sequence(
        completion_input_ids,
        batch_first=True,
        padding_value=pad_id,
    )

class PerceiverContextEncoder(nn.Module):
    """
    Perceiver model takes embeddings for a variable length context
    maps these down to a fixed number of learned latent vectors using
    cross-attention. Followed by multiple layers of self-attention on
    the latent vectors.
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.encoder = PerceiverModel(config)
    
    def forward(self, context_token_embeddings, attention_mask=None):
        embeddings = self.encoder(
            inputs=context_token_embeddings,
            attention_mask=attention_mask,
            output_hidden_states=False,
            return_dict=True,
        )
        return embeddings["last_hidden_state"]


class ContextEncoderMixin:
    def __init__(
        self,
        config: LlamaConfig,
        token_embedder: str,
        embedding_dim: int,
        tokenizer: ProFamTokenizer,
        context_encoder: PerceiverContextEncoder,
        require_residue_index: bool = False,
        embed_coords: bool = False,
        start_residue_index: int = 2,
        embed_sequence_index: bool = False,
        pass_constant_position_ids: bool = False,
        pass_res_pos_in_seq_as_position_ids: bool = False,
        pass_res_pos_in_doc_as_position_ids: bool = False,
        max_seq_pos_in_doc: int = 1024,
        ignore_index: int = -100,
    ):
        super().__init__(config)
        self.tokenizer = tokenizer
        self.context_encoder = context_encoder
        self.embed_residue_index = tokenizer.embed_residue_index
        self.start_residue_index = (
            start_residue_index  # TODO: double-check this is consistent
        )
        # TODO: avoid re-tracking - does this happen automatically?
        self.token_embedder = nested_getattr(
            self, token_embedder
        )  # TODO: use self.embed_tokens or sthg
        self.require_residue_index = require_residue_index
        self.tokenizer = tokenizer
        self.embed_coords = embed_coords
        self.start_residue_index = start_residue_index
        self.num_atoms = 4
        self.embed_sequence_index = embed_sequence_index
        self.max_seq_pos_in_doc = max_seq_pos_in_doc
        self.pass_constant_position_ids = pass_constant_position_ids
        self.pass_res_pos_in_seq_as_position_ids = pass_res_pos_in_seq_as_position_ids
        self.pass_res_pos_in_doc_as_position_ids = pass_res_pos_in_doc_as_position_ids
        self.ignore_index = ignore_index
        assert (
            sum(
                [
                    self.pass_constant_position_ids,
                    self.pass_res_pos_in_seq_as_position_ids,
                    self.pass_res_pos_in_doc_as_position_ids,
                ]
            )
            <= 1
        ), (
            "Only one of pass_constant_position_ids_for_global_index,"
            "pass_residue_position_ids_in_seq_for_global_index, pass_residue_position_ids_in_doc_for_global_index can be True"
        )
        if self.embed_coords:
            self.coords_embedding = nn.Linear(
                self.num_atoms * 3,
                embedding_dim,
                bias=False,
            )
        if self.tokenizer.embed_residue_index:
            self.residue_index_embedding = nn.Embedding(
                self.tokenizer.max_res_pos_in_seq, embedding_dim
            )
        if self.embed_sequence_index:
            self.sequence_index_embedding = nn.Embedding(
                self.max_seq_pos_in_doc,
                embedding_dim,
            )
    
    def embed_inputs(
            self,
            input_ids_context,
            input_ids_completion,
            ):
        inputs_embeds_context = self.token_embedder(input_ids_context)
        inputs_embeds_completion = self.token_embedder(input_ids_completion)
        if hasattr(self, "dtype"):
            inputs_embeds_context = inputs_embeds_context.to(self.dtype)
            inputs_embeds_completion = inputs_embeds_completion.to(self.dtype)

        return inputs_embeds_context, inputs_embeds_completion


    
    def context_forward(self, context_embeddings):
        past_key_values = InputAwareDynamicCache()
        outputs = super().forward(
            input_ids = None,
            attention_mask=None,
            position_ids=None,
            past_key_values=past_key_values,
            inputs_embeds=context_embeddings,
            use_cache=True,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
        )
        # we can add input_ids to dynamic cache but may not be necessary
        # as these would just be fixed number of mask tokens anyway
        return outputs

    def forward_with_context(
            self,
            input_ids_context,
            input_ids_completion,
            labels=None,
            ):
        """Compute loss for *all* completion sequences in one decoder pass.

        Steps:
            1. Encode the evolutionary context once with the Perceiver → KV cache.
            2. Tile (repeat) that cache along the batch dimension for each completion.
            3. Flatten the completions to shape (B*M, L_max) and run a single Llama
               forward call conditioned on the cached context.
            4. Reshape logits / input_ids back to (B, M*L, …) so the outer
               aggregation logic remains unchanged.
        """

        # ------------------------------------------------------------------
        # 1. Encode context & build KV cache
        # ------------------------------------------------------------------
        context_embeddings = self.token_embedder(input_ids_context)
        if hasattr(self, "dtype"):
            context_embeddings = context_embeddings.to(self.dtype)

        encoded_context = self.context_encoder(context_embeddings)

        context_outputs = self.context_forward(encoded_context)
        cache: InputAwareDynamicCache = context_outputs.past_key_values

        # ------------------------------------------------------------------
        # 2. Tile cache for each completion
        # ------------------------------------------------------------------
        batch_size, n_completions, comp_len = input_ids_completion.shape  # B, M, L
        if n_completions > 1:
            cache.batch_repeat_interleave(n_completions)  # in‑place

        # ------------------------------------------------------------------
        # 3. Flatten completions and build labels / masks
        # ------------------------------------------------------------------
        flat_input_ids = input_ids_completion.view(batch_size * n_completions, comp_len)

        # Labels: ignore PAD tokens
        flat_labels = flat_input_ids.clone()
        flat_labels[flat_labels == self.tokenizer.pad_token_id] = self.ignore_index

        # ------------------------------------------------------------------
        # 4. Single decoder pass for all completions
        # ------------------------------------------------------------------
        outputs = super().forward(
            input_ids=flat_input_ids,
            attention_mask=None,
            labels=flat_labels,
            past_key_values=cache,
            use_cache=True,  # we pass a cache, so keep this True
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
        )

        # ------------------------------------------------------------------
        # 5. Reshape results back to (B, M*L, …) so caller code is unchanged
        # ------------------------------------------------------------------
        logits = outputs.logits  # (B*M, L, vocab)
        logits = logits.view(batch_size, n_completions * comp_len, -1)

        outputs.logits = logits
        outputs.input_ids = flat_input_ids.view(batch_size, n_completions * comp_len)
        # loss is already aggregated inside `outputs` (over non‑ignored tokens)
        return outputs
    

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        residue_index: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        coords: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        **kwargs,  
    ):
        batches = self.reformat_inputs_for_context_encoding(input_ids)
        assert len(batches) > 0
        labels=None
        losses = []
        logits = []
        new_input_ids = []
        for batch in batches:
            outputs = self.forward_with_context(
                batch["input_ids_context"],
                batch["input_ids_completion"],
                labels=labels,
            )
            losses.append(outputs.loss)
            logits.append(outputs.logits)
            new_input_ids.append(outputs.input_ids)
        outputs.loss = torch.stack(losses).mean()
        outputs.logits = torch.cat(logits, dim=1)
        outputs.input_ids = torch.cat(new_input_ids, dim=1)
        return outputs

    def reformat_inputs_for_context_encoding(self, input_ids):
        """
        Transforms a packed batch into the requried format for the context encoder.
        Should be used for debugging only.
        """
        assert input_ids.shape[0] == 1
        sep_id = self.tokenizer.sep_token_id # marks end of a single sequence
        doc_start_id = self.tokenizer.bos_token_id # marks start of a document
        doc_start_indices = (input_ids == doc_start_id).nonzero()[:, 1]
        n_docs_in_batch = len(doc_start_indices)
        documents = []
        start_idx = 0
        for doc_idx in range(n_docs_in_batch):
            doc_end_idx = doc_start_indices[doc_idx + 1] if doc_idx < n_docs_in_batch - 1 else input_ids.shape[1]
            documents.append(input_ids[0, start_idx:doc_end_idx])
            start_idx = doc_end_idx
        assert len(documents) == n_docs_in_batch

        batches = []
        for doc in documents:
            n_seqs_in_doc = (doc == sep_id).sum().item()
            
            # Ensure we have at least 2 sequences for context + completion
            if n_seqs_in_doc < 2:
                continue
            
            # Select a random number of sequences for context (at least 1, at most n_seqs_in_doc - 1)
            n_context_seqs = random.randint(1, n_seqs_in_doc - 1)
            
            # Use all remaining sequences as completions
            n_completion_seqs = n_seqs_in_doc - n_context_seqs
            
            sequence_end_indices = (doc == sep_id).nonzero()[:, 0]
            context_end_idx = sequence_end_indices[n_context_seqs - 1].item() + 1
            context = doc[:context_end_idx]
            assert context[-1] == sep_id
            
            completions = []
            completion_start_idx = context_end_idx
            for end_of_seq_idx in sequence_end_indices[n_context_seqs:]:
                completion = doc[completion_start_idx:end_of_seq_idx + 1]
                assert completion[-1] == sep_id
                completions.append(completion)
                completion_start_idx = end_of_seq_idx + 1
            
            # Use the collator to pad and stack in one step
            completions_tensor = basic_batch_collator(completions, self.tokenizer.pad_token_id)
            batches.append(
                {
                    "input_ids_context": context.unsqueeze(0),
                    "input_ids_completion": completions_tensor.unsqueeze(0),
                }
            )
        return batches


if __name__ == "__main__":
    from transformers import LlamaForCausalLM, LlamaConfig
    from src.models.llama import ContextEncoderWrappedLlamaModel
    
    vocab_size = 68
    llama_config = LlamaConfig(
        hidden_size=128,
        intermediate_size=512,
        num_attention_heads=2,
        num_hidden_layers=5,
        vocab_size=vocab_size,
    )

    perceiver_config = PerceiverConfig(
            num_latents=29,            # Number of latent vectors
            latent_dim=llama_config.hidden_size // 2,      # Size of latent vectors
            d_model=llama_config.hidden_size,              # input embedding dimension (must match llama model hidden size)
            d_latents=llama_config.hidden_size,  # output dimension (must match the llama model hidden size)
            num_self_attends_per_block=6,       # Number of self-attention layers per block
            num_self_attention_heads=llama_config.num_attention_heads,         # Number of attention heads for self-attention
            num_cross_attention_heads=llama_config.num_attention_heads,        # Number of attention heads for cross-attention
            attention_probs_dropout_prob=0.1,   # Dropout probability for attention
            hidden_dropout_prob=0.1,            # Dropout probability for hidden layers
            vocab_size=vocab_size               # Size of vocabulary for MSA tokens
        )


    tokenizer = ProFamTokenizer(
        tokenizer_file="data/profam_tokenizer.json",
        unk_token="[UNK]",
        pad_token="[PAD]",
        bos_token="[start-of-document]",
        sep_token="[SEP]",
        mask_token="?",
        seq_struct_sep_token="|",
        add_final_sep=True,
        add_bos_token=True,
        add_document_token=True,
        mask_below_plddt=80,  # > 90 is 'very high' confidence in af browser
        max_res_pos_in_seq=1024,
        embed_residue_index=True, 

    )


    context_encoder = PerceiverContextEncoder(perceiver_config)
    llama_model = LlamaForCausalLM(llama_config)

    model = ContextEncoderWrappedLlamaModel(
        config=llama_config,
        token_embedder="model.embed_tokens",
        embedding_dim=llama_config.hidden_size,
        tokenizer=tokenizer,
        context_encoder=context_encoder,
    )


    batch = {
        "input_ids_context": torch.randint(0, vocab_size, (1, 333)),
        "input_ids_completion": torch.randint(0, vocab_size, (1, 3, 15)),
    }
    model(**batch)