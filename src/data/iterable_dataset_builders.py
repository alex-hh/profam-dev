from typing import List, Optional

from src.data.dataset_builders import (
    FileBasedProteinDatasetBuilder,
    ProteinDatasetConfig,
    prepare_data_files,
)
from src.data.iterable_datasets import (
    ParquetIterableDataset,
    ShardedIterableDataset,
    TextFileIterableDataset,
    split_dataset_by_node,
)
from src.data.preprocessing import ProteinDocumentPreprocessor
from src.utils.tokenizers import ProFamTokenizer


class IterableProteinDatasetConfig(ProteinDatasetConfig):
    buffer_size: int = 100


class FileBasedIterableDatasetBuilder(FileBasedProteinDatasetBuilder):
    def __init__(
        self,
        name: str,
        cfg: IterableProteinDatasetConfig,
        preprocessor: Optional[ProteinDocumentPreprocessor] = None,
        required_keys: Optional[List[str]] = None,
    ):
        super().__init__(
            name=name,
            cfg=cfg,
            preprocessor=preprocessor,
            required_keys=required_keys,
        )

    def load(
        self,
        data_dir="data",
        world_size: int = 1,
        verbose: bool = False,
    ):
        data_files = prepare_data_files(
            data_dir, self.cfg, world_size=world_size, stream=True
        )
        if self.cfg.file_type == "text":
            dataset = TextFileIterableDataset(
                files=data_files,
                buffer_size=self.cfg.buffer_size,
            )
        elif self.cfg.file_type == "parquet":
            dataset = ParquetIterableDataset(
                files=data_files,
                buffer_size=self.cfg.buffer_size,
            )
        else:
            raise ValueError(f"Unsupported file type: {self.cfg.file_type}")
        return dataset

    def process(
        self,
        dataset: ShardedIterableDataset,
        tokenizer: ProFamTokenizer,
        max_tokens_per_example: Optional[int] = None,
        shuffle_proteins_in_document: bool = True,
        feature_names: Optional[List[str]] = None,
    ):
        dataset = dataset.filter(self.filter_fn, fn_kwargs={"tokenizer": tokenizer})
        if self.preprocessor is not None:
            dataset = dataset.map(
                self.preprocess_examples,
                fn_kwargs={
                    "tokenizer": tokenizer,
                    "max_tokens_per_example": max_tokens_per_example,
                    "shuffle_proteins_in_document": shuffle_proteins_in_document,
                },
            )
        return dataset

    def split_by_node(
        self,
        dataset: ShardedIterableDataset,
        num_nodes: int,
        node_rank: int,
        total_samples_per_node: int,
    ):
        dataset = split_dataset_by_node(dataset, num_nodes, node_rank)
        return dataset.take(total_samples_per_node, repeat_if_needed=True)
