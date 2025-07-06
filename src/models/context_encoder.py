"""
Created by Jude Wells 2025-04-14

This module contains a model that uses a Perceiver to encode context for a Llama model.
The Perceiver model encodes a variable-length context into a fixed-size set of latent embeddings.
These latents are then prepended to the input of a LlamaForCausalLM, which predicts
completion sequences autoregressively.

The forward method consists of the following steps:
1. Reformat a packed batch of documents into context and completion sequences.
2. Embed the context tokens and add positional information.
3. Pass the context embeddings through the Perceiver encoder to get a fixed number of latent embeddings.
4. Prepare a new batch where each item consists of the encoded context latents followed by a completion sequence's embeddings.
5. Perform a single forward pass through the base Llama model using the combined embeddings.
6. Calculate loss only on the completion part of the sequences.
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
from src.models.utils import InputAwareDynamicCache, log_likelihood_from_outputs
from src.utils.utils import nested_getattr

def basic_batch_collator(completion_input_ids, pad_id):
    """
    Pads all to max length in list and stacks.
    """
    max_length = max(len(ids) for ids in completion_input_ids)
    return torch.nn.utils.rnn.pad_sequence(
        completion_input_ids,
        batch_first=True,
        padding_value=pad_id,
    )

class PerceiverContextEncoder(nn.Module):
    """
    Perceiver model that encodes a packed set of protein **context** tokens.

    This encoder supports two kinds of learned position-aware embeddings thatlt
    are added *before* the Perceiver blocks:

      • **Residue index** – position of the residue within its protein sequence.
      • **Sequence index** – index of the protein within the packed context.

    The latter allows the Perceiver to distinguish which residues belong to the
    same protein.
    """

    def __init__(
        self,
        config: PerceiverConfig,
        embedding_dim: int,
        max_res_pos_in_seq: int,
        *,
        embed_sequence_index: bool = False,
        max_seq_pos_in_doc: int = 1024,
        max_tokens_in_batch: int = 20_000,
    ):
        super().__init__()

        self.config = config
        self.embed_sequence_index = embed_sequence_index
        self.max_tokens_in_batch = max_tokens_in_batch
        self.encoder = PerceiverModel(config)
        self.residue_index_embedding = nn.Embedding(
            max_res_pos_in_seq, embedding_dim
        )

        # Optional sequence-level embeddings so the model can identify which
        # residues belong to the same protein.
        if self.embed_sequence_index:
            self.sequence_index_embedding = nn.Embedding(
                max_seq_pos_in_doc,
                embedding_dim,
            )

    def forward(
        self,
        context_token_embeddings: torch.FloatTensor,
        context_residue_index: Optional[torch.LongTensor] = None,
        context_sequence_index: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.FloatTensor:
        """Encode the context tokens.

        Args:
            context_token_embeddings: Token embeddings `(b, L, d)` extracted from
                the shared token embedding matrix.
            context_residue_index: Residue-relative positions `(b, L)`.
            context_sequence_index: Protein sequence indices `(b, L)`.
            attention_mask: Optional Perceiver attention mask.
        Returns:
            The Perceiver latent representations `(b, num_latents, d)`.
        """

        if context_residue_index is None:
            raise ValueError("`context_residue_index` is required for residue position embedding.")

        positional_embeds = self.residue_index_embedding(context_residue_index)
        final_embeddings = context_token_embeddings + positional_embeds

        if self.embed_sequence_index:
            if context_sequence_index is None:
                raise ValueError(
                    "`context_sequence_index` must be provided when `embed_sequence_index=True`."
                )
            seq_embeds = self.sequence_index_embedding(context_sequence_index)
            final_embeddings = final_embeddings + seq_embeds

        embeddings = self.encoder(
            inputs=final_embeddings,
            attention_mask=attention_mask,
            output_hidden_states=False,
            return_dict=True,
        )

        return embeddings["last_hidden_state"]


class ContextEncoderLlamaModel(LlamaForCausalLM):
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
        max_context_length_proportion: float = 0.7,
        abs_max_context_tokens: int = 128_000,
        max_tokens_in_batch: int = 20_000,
    ):
        # Call the parent constructor FIRST. This is required for all nn.Module subclasses.
        # It initializes the base Llama model and its weights.
        super().__init__(config)
        self.add_module("context_encoder", context_encoder)

        # Now, define and assign all custom attributes and layers.
        # PyTorch will automatically register these as submodules.
        self.tokenizer = tokenizer
        self.context_encoder = context_encoder
        self.embed_residue_index = tokenizer.embed_residue_index
        self.start_residue_index = start_residue_index
        self.token_embedder_path = token_embedder
        self.post_init()
        self.require_residue_index = require_residue_index
        self.embed_coords = embed_coords
        self.num_atoms = 4
        self.embed_sequence_index = embed_sequence_index
        self.max_seq_pos_in_doc = max_seq_pos_in_doc
        self.pass_constant_position_ids = pass_constant_position_ids
        self.pass_res_pos_in_seq_as_position_ids = pass_res_pos_in_seq_as_position_ids
        self.pass_res_pos_in_doc_as_position_ids = pass_res_pos_in_doc_as_position_ids
        self.ignore_index = ignore_index
        self.max_context_length_proportion = max_context_length_proportion
        self.abs_max_context_tokens = abs_max_context_tokens
        self.max_tokens_in_batch = max_tokens_in_batch
        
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
            "Only one of pass_constant_position_ids, pass_res_pos_in_seq_as_position_ids, "
            "and pass_res_pos_in_doc_as_position_ids can be True."
        )
        
        if self.embed_coords:
            raise NotImplementedError("Coords embedding not implemented yet")
        if not self.tokenizer.embed_residue_index:
             raise ValueError("Residue Index embedding must be enabled in the tokenizer for ContextEncoderLlamaModel.")
        
        # Optional sequence index embeddings for the Perceiver context encoder
        if self.embed_sequence_index and not hasattr(self.context_encoder, "embed_sequence_index"):
            raise ValueError("Context encoder does not support `embed_sequence_index`, but it was requested.")
        if self.embed_sequence_index and not self.context_encoder.embed_sequence_index:
            # Warn user that the flag wasn't enabled on the context encoder config
            import warnings
            warnings.warn(
                "`embed_sequence_index` is True for ContextEncoderLlamaModel but False for the attached "
                "PerceiverContextEncoder. The flag on the encoder will be enabled automatically.")
            self.context_encoder.embed_sequence_index = True
            # Dynamically create the embedding layer if it does not exist (this happens if encoder was
            # instantiated with embed_sequence_index=False).
            if not hasattr(self.context_encoder, "sequence_index_embedding"):
                self.context_encoder.sequence_index_embedding = nn.Embedding(
                    self.max_seq_pos_in_doc,
                    embedding_dim,
                )

        # Finally, get a reference to the token embedder layer from the base model.
        self.token_embedder = nested_getattr(self, self.token_embedder_path)

    def get_input_embeddings(self):
        return self.token_embedder

    def set_input_embeddings(self, value):
        self.token_embedder = value

    def prepare_embeddings(self, input_ids, coords=None, sequence_index=None):
        if input_ids is None:
            return None

        base_embeds = self.token_embedder(input_ids)
        
        if self.embed_coords and coords is not None and hasattr(self, "coords_embedding"):
             raise NotImplementedError("Coords embedding not implemented yet")
        
        return base_embeds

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
        # 1. Reformat the packed batch into lists of contexts and completions
        reformatted_inputs = self.reformat_inputs_for_context_encoding(
            input_ids,
            residue_index=residue_index
        )
        all_contexts, all_completions, context_completion_map = (
            reformatted_inputs['contexts'], 
            reformatted_inputs['completions'], 
            reformatted_inputs['context_completion_map']
        )
        
        if not all_completions['input_ids']:
            # Handle case where no valid context/completion pairs are found
            class DummyOutput(ModelOutput):
                def __init__(self, loss, logits, input_ids):
                    self.loss = loss
                    self.logits = logits
                    self.input_ids = input_ids
            return DummyOutput(
                loss=torch.tensor(0.0, device=input_ids.device, requires_grad=True),
                logits=torch.empty((1,0,self.config.vocab_size), device=input_ids.device),
                input_ids=torch.empty((1,0), dtype=torch.long, device=input_ids.device)
            )

        # 2. Enforce max_tokens_in_batch by truncating if necessary
        n_completions = len(all_completions['input_ids'])
        padded_completion_len = max(len(c) for c in all_completions['input_ids'])
        context_len = self.context_encoder.config.num_latents
        final_seq_len = context_len + padded_completion_len
        total_tokens = n_completions * final_seq_len
        
        if total_tokens > self.max_tokens_in_batch:
            new_n_completions = max(1, self.max_tokens_in_batch // final_seq_len)
            indices = torch.randperm(n_completions)[:new_n_completions].tolist()
            all_completions['input_ids'] = [all_completions['input_ids'][i] for i in indices]
            if 'residue_index' in all_completions:
                all_completions['residue_index'] = [all_completions['residue_index'][i] for i in indices]
            context_completion_map = [context_completion_map[i] for i in indices]

        # 3. Filter contexts to only those needed and create final padded tensors
        context_completion_map_tensor = torch.tensor(context_completion_map, dtype=torch.long, device=input_ids.device)
        used_context_indices, remap_indices = torch.unique(context_completion_map_tensor, return_inverse=True)

        final_contexts_list = {
            'input_ids': [all_contexts['input_ids'][i] for i in used_context_indices.tolist()]
        }
        if 'residue_index' in all_contexts:
            final_contexts_list['residue_index'] = [all_contexts['residue_index'][i] for i in used_context_indices.tolist()]
        if 'coords' in all_contexts:
             raise NotImplementedError("Coords not implemented yet")
        
        padded_contexts_input_ids = basic_batch_collator(final_contexts_list['input_ids'], self.tokenizer.pad_token_id)
        context_attention_mask = (padded_contexts_input_ids != self.tokenizer.pad_token_id).long()
        
        padded_contexts_residue_index = None
        if 'residue_index' in final_contexts_list:
            padded_contexts_residue_index = basic_batch_collator(
                final_contexts_list['residue_index'], 0  # pad with 0 for residue indices
            )

        # Compute sequence indices for each token in the (padded) contexts if requested.
        padded_contexts_sequence_index = None
        if self.embed_sequence_index:
            padded_contexts_sequence_index = self.compute_sequence_index(padded_contexts_input_ids)

        padded_completions = basic_batch_collator(all_completions['input_ids'], self.tokenizer.pad_token_id)
        
        # 4. Embed all contexts and completions
        context_embeddings = self.prepare_embeddings(
            input_ids=padded_contexts_input_ids,
        )
        # For completions, we only need token embeddings, as RoPE is applied inside Llama.
        completion_embeddings = self.token_embedder(padded_completions)
        
        if hasattr(self, "dtype"):
            context_embeddings = context_embeddings.to(self.dtype)
            completion_embeddings = completion_embeddings.to(self.dtype)

        # 5. Encode all **unique** contexts with the Perceiver
        encoded_contexts = self.context_encoder(
            context_embeddings,
            padded_contexts_residue_index,
            padded_contexts_sequence_index if self.embed_sequence_index else None,
            attention_mask=context_attention_mask,
        )  # (n_used_contexts, n_latents, hidden)

        # 6. Select the encoded context corresponding to each completion using `remap_indices`
        selected_context_embeddings = encoded_contexts[remap_indices]  # (n_completions, n_latents, hidden)

        # 7. Concatenate context and completion embeddings along length dimension
        final_embeddings = torch.cat([selected_context_embeddings, completion_embeddings], dim=1)
        
        # 8. Create labels, masking out the context part
        completion_labels = padded_completions.clone()
        completion_labels[completion_labels == self.tokenizer.pad_token_id] = self.ignore_index
        
        context_len = selected_context_embeddings.shape[1]
        context_labels = torch.full(
            (completion_labels.shape[0], context_len), 
            self.ignore_index, 
            dtype=torch.long, 
            device=input_ids.device
        )
        
        final_labels = torch.cat([context_labels, completion_labels], dim=1)

        # 9. A single forward pass through the base Llama model
        outputs = super().forward(
            input_ids=None,
            attention_mask=None, # Causal mask is applied by default in Llama
            inputs_embeds=final_embeddings,
            labels=final_labels,
            use_cache=False, # Not using cache during training with this setup
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        outputs['input_ids'] = final_labels # for backward compatibility
        return outputs

    def reformat_inputs_for_context_encoding(self, input_ids, **tensors_to_split):
        """
        Transforms a packed batch into a format suitable for batch processing.
        It parses the packed `input_ids` to extract documents, then splits each
        document into a context and one or more completion sequences.

        The number of sequences in the context is chosen adaptively for each batch
        to minimize padding. A target context length is sampled relative to the
        longest document in the batch, and each document's context is constructed
        to be as close to this target length as possible.

        Returns:
            A dictionary with 'contexts', 'completions', and 'context_completion_map'.
        """
        if input_ids.shape[0] != 1:
            raise ValueError("reformat_inputs_for_context_encoding expects a batch size of 1 for the packed input.")

        for name, tensor in tensors_to_split.items():
            if tensor is not None and tensor.shape != input_ids.shape:
                raise ValueError(f"Shape of '{name}' does not match 'input_ids'.")

        sep_id = self.tokenizer.sep_token_id
        doc_start_id = self.tokenizer.bos_token_id
        
        doc_start_indices = (input_ids[0] == doc_start_id).nonzero(as_tuple=True)[0]
        n_docs_in_batch = len(doc_start_indices)
        
        if n_docs_in_batch == 0:
            return {'contexts': {}, 'completions': {}, 'context_completion_map': []}

        documents = {}
        main_tensor = input_ids[0]
        documents['input_ids'] = []
        for name, tensor in tensors_to_split.items():
            if tensor is not None:
                documents[name] = []

        for i in range(n_docs_in_batch):
            start_idx = doc_start_indices[i]
            end_idx = doc_start_indices[i+1] if i < n_docs_in_batch - 1 else input_ids.shape[1]
            documents['input_ids'].append(main_tensor[start_idx:end_idx])
            for name, tensor in tensors_to_split.items():
                 if tensor is not None:
                    documents[name].append(tensor[0, start_idx:end_idx])

        # adaptive context length selection
        max_doc_len = max(len(d) for d in documents['input_ids'])
        max_target_len = min(int(max_doc_len * self.max_context_length_proportion), self.abs_max_context_tokens)
        target_len = random.randint(0, max_target_len)

        all_contexts = {'input_ids': []}
        all_completions = {'input_ids': []}
        for name in tensors_to_split:
            if tensors_to_split[name] is not None:
                all_contexts[name] = []
                all_completions[name] = []
        
        context_completion_map = []

        for i in range(len(documents['input_ids'])):
            doc = documents['input_ids'][i]
            sequence_end_indices = (doc == sep_id).nonzero(as_tuple=True)[0]
            n_seqs_in_doc = len(sequence_end_indices)

            if n_seqs_in_doc < 2:
                continue

            cumulative_lengths = sequence_end_indices + 1
            possible_n_context = (cumulative_lengths < target_len).sum().item()
            n_context_seqs = max(1, possible_n_context)
            n_context_seqs = min(n_context_seqs, n_seqs_in_doc - 1)

            context_end_idx = sequence_end_indices[n_context_seqs - 1] + 1
            
            context_input_ids = doc[:context_end_idx]
            all_contexts['input_ids'].append(context_input_ids)
            for name in tensors_to_split:
                if tensors_to_split[name] is not None:
                    all_contexts[name].append(documents[name][i][:context_end_idx])
            
            completion_start_idx = context_end_idx
            for seq_end_idx in sequence_end_indices[n_context_seqs:]:
                completion_input_ids = doc[completion_start_idx : seq_end_idx + 1]
                all_completions['input_ids'].append(completion_input_ids)

                for name in tensors_to_split:
                    if tensors_to_split[name] is not None:
                        all_completions[name].append(documents[name][i][completion_start_idx : seq_end_idx + 1])

                context_completion_map.append(len(all_contexts['input_ids']) - 1)
                completion_start_idx = seq_end_idx + 1

        if not all_completions['input_ids']:
             return {'contexts': all_contexts, 'completions': all_completions, 'context_completion_map': []}

        return {'contexts': all_contexts, 'completions': all_completions, 'context_completion_map': context_completion_map}

    def score_seqs(
        self,
        input_ids: torch.LongTensor,
        completion_ids: torch.LongTensor,
        use_cache: bool = False,
        batch_size: int = 1,
        coords: Optional[torch.FloatTensor] = None,
        input_residue_index: Optional[torch.LongTensor] = None,
        completion_residue_index: Optional[torch.LongTensor] = None,
        verbose: bool = False,
    ):
        """Compute log-likelihoods of *completion_ids* conditioned on a single *input_ids* context.

        This method is designed for the ProteinGym evaluation setting where:
          • ``input_ids`` contains **one** packed protein family (batch size = 1).
          • ``completion_ids`` has shape ``(1, n_completions, L)``.

        The context is first encoded with the Perceiver to obtain a fixed-length set of
        latent embeddings.  For each completion sequence we concatenate the encoded
        context with the token embeddings of the completion and run a single forward
        pass through the base Llama model to obtain the log-likelihood.

        At present key/value caching is **not** supported for this path.  The signature
        mirrors ``BaseFamilyLitModule.score_seqs`` so that the parent Lightning module
        can seamlessly delegate to this implementation when it detects that
        ``self.model`` is an instance of ``ContextEncoderLlamaModel``.
        """
        if use_cache:
            # KV caching would require careful alignment of rotary embeddings for the
            # completion tokens w.r.t. the prepended context latents.  This can be
            # added later – for now we fall back to a no-cache implementation.
            raise NotImplementedError("KV-cache scoring is not yet supported for ContextEncoderLlamaModel.")

        # -------- Argument validation --------
        assert (
            input_ids.shape[0] == 1
        ), "Only batch size 1 is supported when scoring with the context encoder"
        assert (
            input_ids.ndim == 2 and completion_ids.ndim == 3 and completion_ids.shape[0] == 1
        ), f"Unexpected shapes: input_ids {input_ids.shape}, completion_ids {completion_ids.shape}"

        device = input_ids.device
        n_completions, completion_len = completion_ids.shape[1], completion_ids.shape[2]

        # -------- Encode context once --------
        context_attention_mask = (input_ids != self.tokenizer.pad_token_id).long()
        context_embeddings = self.prepare_embeddings(input_ids)

        # Compute sequence indices for the context if requested.
        context_sequence_index = None
        if self.embed_sequence_index:
            context_sequence_index = self.compute_sequence_index(input_ids)

        encoded_context = self.context_encoder(
            context_embeddings,
            input_residue_index if input_residue_index is not None else None,
            context_sequence_index if self.embed_sequence_index else None,
            attention_mask=context_attention_mask,
        )  # (1, n_latents, hidden)
        encoded_context = encoded_context.squeeze(0)  # (n_latents, hidden)
        context_len = encoded_context.shape[0]

        # We'll accumulate log-likelihoods for each completion
        all_lls = []

        # Remove the leading batch dimension for easier slicing: (n_completions, L)
        flat_completions = completion_ids.squeeze(0)

        for batch_start in range(0, n_completions, batch_size):
            batch_end = min(batch_start + batch_size, n_completions)
            this_completion_ids = flat_completions[batch_start:batch_end].to(device)  # (b, L)

            # Token embeddings for the completion sequences
            completion_embeds = self.token_embedder(this_completion_ids)

            # Repeat encoded context for this mini-batch
            this_context_embeds = encoded_context.unsqueeze(0).expand(
                this_completion_ids.size(0), -1, -1
            )  # (b, n_latents, hidden)

            # Concatenate context + completion
            final_embeddings = torch.cat([this_context_embeds, completion_embeds], dim=1)

            # -------- Build labels --------
            completion_labels = this_completion_ids.clone()
            completion_labels[
                completion_labels == self.tokenizer.pad_token_id
            ] = self.ignore_index

            context_labels = torch.full(
                (this_completion_ids.size(0), context_len),
                self.ignore_index,
                dtype=torch.long,
                device=device,
            )
            labels = torch.cat([context_labels, completion_labels], dim=1)

            # -------- Forward pass through the base Llama --------
            outputs = super(ContextEncoderLlamaModel, self).forward(
                input_ids=None,
                inputs_embeds=final_embeddings,
                labels=labels,
                use_cache=False,
            )

            # -------- Compute log likelihood --------
            log_likelihood = log_likelihood_from_outputs(
                outputs, labels, start_ix=context_len
            )  # (b, L)
            all_lls.append(log_likelihood.mean(-1).detach().cpu())

        return torch.cat(all_lls).float().numpy()

    # ---------------------------------------------------------------------
    # Helper utilities
    # ---------------------------------------------------------------------

    def compute_sequence_index(self, input_ids: torch.LongTensor, start_sequence_index: int = 0):
        """Compute the protein sequence index for each token.

        The sequence index is incremented whenever the previous *token* is a
        sequence separator (`tokenizer.sep_token_id`).  For example, if the
        packed token sequence is "BOS AAA SEP BBB SEP", then the returned
        indices are `[0, 0, 0, 1, 1, 1]` (ignoring BOS here for clarity).

        This function is a minimal re-implementation of the helper in
        `wrapper.WrappedHFModelWithPositionEmbeddingsMixin` so that the context
        encoder can be used without depending on that mix-in.
        """

        # Shape: (b, L)
        assert input_ids.ndim == 2, input_ids.shape

        # Identify separator tokens in the *current* position so that the index
        # of the *next* residue is incremented.
        sep_mask = (input_ids == self.tokenizer.sep_token_id).float()

        # Cumulative sum over the sequence length dimension.
        cumsum = torch.cumsum(sep_mask, dim=-1).long()

        # Shift right by one so that the separator token itself keeps the index
        # of the preceding protein (this matches the behaviour in `wrapper.py`).
        sequence_index = torch.cat(
            (
                torch.full_like(input_ids[..., :1], 0),
                cumsum[..., :-1],
            ),
            dim=-1,
        )

        if start_sequence_index != 0:
            sequence_index = sequence_index + start_sequence_index

        return sequence_index


if __name__ == "__main__":
    from transformers import LlamaForCausalLM, LlamaConfig
    
    vocab_size = 68
    llama_config = LlamaConfig(
        hidden_size=128,
        intermediate_size=512,
        num_attention_heads=2,
        num_hidden_layers=5,
        vocab_size=vocab_size,
    )

    perceiver_config = PerceiverConfig(
            num_latents=29,
            latent_dim=llama_config.hidden_size // 2,
            d_model=llama_config.hidden_size,
            d_latents=llama_config.hidden_size,
            num_self_attends_per_block=6,
            num_self_attention_heads=llama_config.num_attention_heads,
            num_cross_attention_heads=llama_config.num_attention_heads,
            attention_probs_dropout_prob=0.1,
            hidden_dropout_prob=0.1,
            vocab_size=vocab_size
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
        add_bos_token=False, # This is handled manually by the packing logic
        add_document_token=True,
        mask_below_plddt=80,
        max_res_pos_in_seq=1024,
        embed_residue_index=True, 
    )

    context_encoder = PerceiverContextEncoder(
        perceiver_config,
        embedding_dim=llama_config.hidden_size,
        max_res_pos_in_seq=tokenizer.max_res_pos_in_seq
    )
    
    model = ContextEncoderLlamaModel(
        config=llama_config,
        token_embedder="model.embed_tokens",
        embedding_dim=llama_config.hidden_size,
        tokenizer=tokenizer,
        context_encoder=context_encoder,
    )

    bos = tokenizer.bos_token_id
    sep = tokenizer.sep_token_id
    
    doc1_seq1 = torch.randint(10, 50, (20,))
    doc1_seq2 = torch.randint(10, 50, (30,))
    doc1 = torch.cat([torch.tensor([bos]), doc1_seq1, torch.tensor([sep]), doc1_seq2, torch.tensor([sep])])

    doc2_seq1 = torch.randint(10, 50, (15,))
    doc2_seq2 = torch.randint(10, 50, (25,))
    doc2_seq3 = torch.randint(10, 50, (35,))
    doc2 = torch.cat([torch.tensor([bos]), doc2_seq1, torch.tensor([sep]), doc2_seq2, torch.tensor([sep]), doc2_seq3, torch.tensor([sep])])

    packed_input_ids = torch.cat([doc1, doc2]).unsqueeze(0)
    
    packed_residue_index = torch.arange(packed_input_ids.shape[1]).unsqueeze(0) % 1024

    batch = {
        "input_ids": packed_input_ids,
        "residue_index": packed_residue_index,
    }
    outputs = model(**batch)
    print("Test successful. Output loss:", outputs.loss)

