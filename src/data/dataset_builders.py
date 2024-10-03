import glob
import os
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from omegaconf.listconfig import ListConfig

from src.data.dataset_builders import Dataset, load_dataset
from src.data.objects import ProteinDocument
from src.data.preprocessing import ProteinDocumentPreprocessor
from src.data.utils import examples_to_list_of_dicts
from src.utils.tokenizers import ProFamTokenizer


@dataclass
class ProteinDatasetConfig:
    """Config for file-based datasets.

    TODO: rename (what should we call file-based datasets?)
    """

    data_path_pattern: Optional[str] = None
    holdout_data_files: Optional[str] = None
    holdout_identifiers: Optional[List[str]] = None
    identifier_col: Optional[str] = "fam_id"
    sequence_col: Optional[str] = "sequences"
    structure_tokens_col: Optional[str] = "structure_tokens"
    data_path_file: Optional[str] = None
    minimum_sequences: Optional[int] = None
    file_repeats: int = 1
    length_filter: Optional[str] = "max_tokens"
    shuffle: bool = True
    max_sequences_per_document: Optional[int] = None
    infer_representative_from_identifier: bool = False
    total_num_train_samples: Optional[int] = None


def build_documents_helper(
    examples,
    document_builder,
    max_tokens: Optional[int] = None,
    shuffle: bool = True,
):
    """We assume that documents should be concatenated up to max_tokens.

    TODO: implement document-aware attention masking
    """
    example_dicts = examples_to_list_of_dicts(examples)
    proteins_list = [
        document_builder(example_dict, max_tokens=max_tokens, shuffle=shuffle)
        for example_dict in example_dicts
    ]
    document_lengths = [sum(proteins.sequence_lengths) for proteins in proteins_list]
    merged_documents = []
    current_document = None
    total_sequence_length = 0
    for proteins, length in zip(proteins_list, document_lengths):
        if current_document is None:
            current_document = proteins.clone()
        else:
            if sum(current_document.sequence_lengths) + length <= (max_tokens or 1e8):
                current_document = current_document.extend(proteins)
                total_sequence_length += sum(proteins.sequence_lengths)
            else:
                merged_documents.append(current_document)
                current_document = proteins.clone()
                total_sequence_length = sum(current_document.sequence_lengths)
    if current_document is not None:
        merged_documents.append(current_document)

    return merged_documents


def prepare_data_files(data_dir, cfg, world_size=1, stream: bool = True):
    if cfg.data_path_pattern is not None:
        # replace hf path resolution with manual glob, to allow repetition
        # https://github.com/huggingface/datasets/blob/98fdc9e78e6d057ca66e58a37f49d6618aab8130/src/datasets/data_files.py#L323
        data_files = glob.glob(os.path.join(data_dir, cfg.data_path_pattern))
        assert (
            len(data_files) > 0
        ), f"No files found for pattern {cfg.data_path_pattern} in {data_dir}"
    else:
        assert cfg.data_path_file is not None
        with open(os.path.join(data_dir, cfg.data_path_file), "r") as f:
            data_files = [
                os.path.join(data_dir, data_file) for data_file in f.read().splitlines()
            ]
            assert all([os.path.exists(f) for f in data_files])

    if cfg.holdout_data_files is not None:
        if isinstance(cfg.holdout_data_files, str):
            holdout_files = [cfg.holdout_data_files]
        else:
            assert isinstance(cfg.holdout_data_files, list) or isinstance(
                cfg.holdout_data_files, ListConfig
            ), f"holdout files is {type(cfg.holdout_data_files)} not list"
            holdout_files = cfg.holdout_data_files

        holdout_files = [os.path.join(data_dir, f) for f in holdout_files]
        assert all(
            [f in data_files for f in holdout_files]
        ), f"Not all holdout files {holdout_files} found in data files"

        all_files = len(data_files)
        data_files = [f for f in data_files if f not in holdout_files]
        print("Excluding", all_files - len(data_files), "holdout files")
        assert len(data_files) > 0, "No files left after holdout"

    assert isinstance(data_files, list)
    data_files = sorted(data_files) * cfg.file_repeats
    print(
        f"Loading dataset from {len(data_files)} files, "
        f"({cfg.file_repeats} repeats), "
        f"{os.path.join(data_dir, cfg.data_path_pattern)}"
    )

    if stream:
        # ensure no issues with ddp by skipping shards
        # should result in each worker using the same number of shards
        # https://github.com/huggingface/datasets/issues/6623
        # print("Slicing data files to ensure equal distribution across workers")
        if len(data_files) // world_size == 0:
            raise ValueError(
                f"Fewer data files ({len(data_files)}) than world size ({world_size}), difficult to handle in ddp"
            )
        else:
            data_files = data_files[: (len(data_files) // world_size) * world_size]
    return data_files


class BaseProteinDatasetBuilder:
    """For core hf related dataset building c.f. https://huggingface.co/docs/datasets/en/dataset_script.

    This class is different in that it is more focussed on preprocessing.
    It might be useful however to move towards the standardised splits.
    - although this is basically just directory-based
    """

    def __init__(
        self,
        name: str,
        preprocessor: Optional[ProteinDocumentPreprocessor] = None,
        required_keys: Optional[List[str]] = None,
    ):
        self.name = name
        self.preprocessor = preprocessor
        self.required_keys = required_keys

    @property
    def interleave_structure_sequence(self):
        if self.preprocessor is None:
            return False
        return self.preprocessor.interleave_structure_sequence

    def process(
        self,
        dataset: Dataset,
        tokenizer: ProFamTokenizer,
        max_tokens_per_example: Optional[int] = None,
        shuffle_proteins_in_document: bool = True,
    ):
        raise NotImplementedError("Must implement process method")

    def load(self, data_dir="data", world_size: int = 1, verbose: bool = False):
        raise NotImplementedError("Must implement load method")

    def _build_documents(
        self,
        examples,
        max_tokens: Optional[int] = None,
        shuffle: bool = True,
    ):
        return build_documents_helper(
            examples,
            self._build_document,
            max_tokens=max_tokens,
            shuffle=shuffle,
        )

    def _build_document(
        self, example, max_tokens: Optional[int] = None, shuffle: bool = True
    ):
        # private method has fixed signature; static methods can have variable signature
        raise NotImplementedError(
            "Must implement build_document method on child dataset builder"
        )

    def filter_fn(self, example, **kwargs):
        if self.required_keys is not None:
            for k in self.required_keys:
                if k not in example or not example[k]:
                    return False
        return True


class FileBasedProteinDatasetBuilder(BaseProteinDatasetBuilder):
    def __init__(
        self,
        name: str,
        cfg: ProteinDatasetConfig,
        preprocessor: Optional[ProteinDocumentPreprocessor] = None,
        required_keys: Optional[List[str]] = None,
    ):
        super().__init__(name, preprocessor, required_keys=required_keys)
        self.cfg = cfg

    def preprocess_examples(
        self,
        examples,
        tokenizer: ProFamTokenizer,
        max_tokens_per_example: Optional[int] = None,
        shuffle_proteins_in_document: bool = True,
    ):
        """Function to be mapped.

        a map is an instruction for converting an example to a new example.
        it should return a datapoint dict.

        a batched map is an instruction for converting a set of examples to a
        new set of examples (not necessarily of the same size). it should return a dict of lists,
        where the length of the lists determines the size of the new set of examples.
        """
        if isinstance(examples, list):
            # batched preprocessing
            proteins_list = self._build_documents(
                examples,
                max_tokens=max_tokens_per_example,
                shuffle=shuffle_proteins_in_document,
            )
            examples = self.preprocessor.batched_preprocess_protein_data(
                proteins_list,
                tokenizer,
                max_tokens=max_tokens_per_example,
                shuffle=shuffle_proteins_in_document,
            )
            examples["ds_name"] = [self.name] * len(examples["input_ids"])
            if "identifier" in examples:
                examples["identifier"] = [
                    self.name + "/" + ident for ident in examples["identifier"]
                ]
            return examples
        else:
            assert isinstance(examples, dict)
            # examples is a single row dict in this case
            proteins = self._build_document(
                examples,
                max_tokens=max_tokens_per_example,
                shuffle=shuffle_proteins_in_document,
            )
            examples = self.preprocessor.preprocess_protein_data(
                proteins,
                tokenizer,
                max_tokens=max_tokens_per_example,
                shuffle=shuffle_proteins_in_document,
            )
            examples["ds_name"] = self.name
            if "identifier" in examples:
                examples["identifier"] = self.name + "/" + examples["identifier"]
            return examples
