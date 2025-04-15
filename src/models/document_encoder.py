"""
Created by Jude Wells 2025-04-14

This module contains a mixin class for Perceiver based models.
forward method requires input_ids_prompt and input_ids_completion.
Perceiver model is used to encode the prompt as a fixed length set of embeddings.
subsequently LlamaForCausalLM model is used to predict the completion sequences
autoregressively.

We create a new Mixin class which has is wrapped with a LlamaForCausalLM model
and the Perceiver mixing class needs to be instantiated with a document_encoder

Forward method consists of the following steps:
1. create the token embeddings for the prompt and the completion sequences (including residue pos, coords, etc)
2. pass the prompt token embeddings through the doc encoder to get a fixed length set of embeddings
3. forward pass the prompt document embeddings with the cache to get llama model KV cache
4. create batches where each element is the cached document and a single completion sequence embedding
5. Do llama forward pass on the batch
6. mask the loss to ensure we don't calculate loss for the prompt
"""

from typing import Any, Dict, List, Optional, Union

import torch
from torch import nn
from transformers import GenerationConfig, PreTrainedModel
from transformers.cache_utils import Cache
from transformers.utils import ModelOutput
from transformers import PerceiverModel, PerceiverConfig

from src.data.tokenizers import ProFamTokenizer
from src.models.utils import InputAwareDynamicCache
from src.utils.utils import nested_getattr


class PerceiverDocumentEncoder(nn.Module):
    """
    Perceiver model takes embeddings for a variable length document
    maps these down to a fixed number of learned latent vectors using
    cross-attention. Followed by multiple layers of self-attention on
    the latent vectors.
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.encoder = PerceiverModel(config)
    
    def forward(self, document_embeddings, attention_mask=None):
        embeddings = self.encoder(
            inputs=document_embeddings,
            attention_mask=attention_mask,
            output_hidden_states=False,
            return_dict=True,
        )
        return embeddings["last_hidden_state"]


class DocumentEncoderMixin:
    def __init__(
        self,
        config,
        token_embedder: str,
        embedding_dim: int,
        tokenizer: ProFamTokenizer,
        document_encoder: PerceiverDocumentEncoder,
        require_residue_index: bool = True,
        embed_coords: bool = False,
        start_residue_index: int = 2,
        embed_sequence_index: bool = False,
        pass_constant_position_ids: bool = False,
        pass_res_pos_in_seq_as_position_ids: bool = False,
        pass_res_pos_in_doc_as_position_ids: bool = False,
        max_seq_pos_in_doc: int = 1024,
    ):
        super().__init__(config)
        self.tokenizer = tokenizer
        self.document_encoder = document_encoder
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
            input_ids_prompt,
            input_ids_completion,
            ):
        pass
    
    def prompt_forward(self, prompt_embeddings):
        past_key_values = InputAwareDynamicCache()
        outputs = super().forward(
            input_ids = None,
            attention_mask=None,
            position_ids=None,
            past_key_values=past_key_values,
            inputs_embeds=prompt_embeddings,
            use_cache=True,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
        )
        # we can add input_ids to dynamic cache but may not be necessary
        # as these would just be fixed number of mask tokens anyway
        return outputs

    def forward(
            self,
            input_ids_prompt,
            input_ids_completion,
            ):
        
        prompt_embeddings, completion_embeddings = self.embed_inputs(
            input_ids_prompt,
            input_ids_completion,
        )
        
        encoded_prompt = self.document_encoder(
            prompt_embeddings,
        )

        prompt_outputs = self.prompt_forward(encoded_prompt)
        past_key_values = prompt_outputs.past_key_values

        # for now let's just do a single completion at a time
        for comp_embed in completion_embeddings:
            concat_embeds = torch.cat((encoded_prompt, comp_embed), dim=1)
            outputs = super().forward(
                input_ids = None,
                attention_mask = None,
                position_ids = None,
                past_key_values = None,
                inputs_embeds = concat_embeds,
                use_cache = False,
                output_attentions = False,
                output_hidden_states = False,
                return_dict = True,
            )
            bp=1
    
    def reformat_inputs_for_document_encoding(self):
        print("Should be used for debugging only")
    

if __name__ == "__main__":
    from transformers import LlamaForCausalLM, LlamaConfig

    llama_config = LlamaConfig(
        hidden_size=512,
        intermediate_size=2048,
        num_attention_heads=8,
        num_hidden_layers=6,
    )

    perceiver_config = PerceiverConfig(
            num_latents=128,            # Number of latent vectors
            latent_dim=latent_dim,              # Size of latent vectors
            d_model=embedding_dim,              # Dimension of the model's hidden layers
            num_self_attends_per_block=6,       # Number of self-attention layers per block
            num_self_attention_heads=8,         # Number of attention heads for self-attention
            num_cross_attention_heads=8,        # Number of attention heads for cross-attention
            attention_probs_dropout_prob=0.1,   # Dropout probability for attention
            hidden_dropout_prob=0.1,            # Dropout probability for hidden layers
            vocab_size=vocab_size               # Size of vocabulary for MSA tokens
        )
    class DocumentEncoderWrappedLlamaModel(
        DocumentEncoderMixin, LlamaForCausalLM
    ):
        document_encoder = PerceiverDocumentEncoder(perceiver_config)
        tokenizer = ProFamTokenizer()
        llama_model = LlamaForCausalLM(config)
        model = DocumentEncoderWrappedLlamaModel()