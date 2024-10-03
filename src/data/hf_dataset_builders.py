from typing import List, Optional

from datasets import Dataset, IterableDataset
from datasets.distributed import split_dataset_by_node
from datasets.iterable_dataset import _BaseExamplesIterable

from src.data.dataset_builders import (
    FileBasedProteinDatasetBuilder,
    ProteinDatasetConfig,
    load_dataset,
    prepare_data_files,
)
from src.data.preprocessing import ProteinDocumentPreprocessor
from src.utils.tokenizers import ProFamTokenizer


class HFProteinDatasetConfig(ProteinDatasetConfig):
    batched_map: bool = False
    map_batch_size: int = 100
    file_type: str = "parquet"
    process_online: bool = True
    shuffle_buffer_size: int = 250


class HFProteinDatasetBuilder(FileBasedProteinDatasetBuilder):
    def __init__(
        self,
        name: str,
        cfg: HFProteinDatasetConfig,
        preprocessor: Optional[ProteinDocumentPreprocessor] = None,
        required_keys: Optional[List[str]] = None,
    ):
        super().__init__(
            name=name, cfg=cfg, preprocessor=preprocessor, required_keys=required_keys
        )

    def load(
        self,
        data_dir="data",
        world_size: int = 1,
        verbose: bool = False,
    ):
        # TODO: maybe handle world size elsewhere by shard slicing...
        data_files = prepare_data_files(
            data_dir, self.cfg, world_size=world_size, stream=True
        )
        print("data_files", data_files[:5])
        load_kwargs = {"sample_by": "document"} if self.cfg.file_type == "text" else {}
        dataset = load_dataset(
            self.cfg.file_type,
            data_files=data_files,
            split="train",  # just automatically assigns all files to train - get this 'split'
            streaming=True,
            **load_kwargs,
        )

        print("Dataset n shards", dataset.n_shards)
        if verbose:
            print("Verifying dataset content:")
            for i, item in enumerate(dataset.take(3)):
                print(f"  Item {i + 1}:")
                for key, value in item.items():
                    if isinstance(value, str):
                        value_to_print = value[:100]
                    elif isinstance(value, list):
                        # TODO: if its a list of lists we want to print only first few elements
                        if isinstance(value[0], list):
                            value_to_print = f"[{value[0][:10]},...]"
                        else:
                            value_to_print = (
                                f"{value[:3]}..." if len(value) > 3 else value
                            )
                    else:
                        value_to_print = value
                    print(f"    {key}: {value_to_print}")
                print()

        return dataset


class MemoryMappedHFProteinDatasetBuilder(HFProteinDatasetBuilder):
    # n.b. could actually be in memory with keep_in_memory=True
    def process(
        self,
        dataset: Dataset,
        tokenizer: ProFamTokenizer,
        max_tokens_per_example: Optional[int] = None,
        shuffle_proteins_in_document: bool = True,
        feature_names: Optional[List[str]] = None,
    ):
        """Speed issues:

        https://huggingface.co/docs/datasets/en/about_mapstyle_vs_iterable#speed-differences

        However as soon as your Dataset has an indices mapping (via Dataset.shuffle() for example),
        the speed can become 10x slower. This is because there is an extra step to get the row index
        to read using the indices mapping, and most importantly, you aren’t reading contiguous chunks
        of data anymore. To restore the speed, you’d need to rewrite the entire dataset on your disk
        again using Dataset.flatten_indices(), which removes the indices mapping. This may take a lot
        of time depending on the size of your dataset though:

        In this case, we recommend switching to an IterableDataset and leveraging its fast approximate
        shuffling method IterableDataset.shuffle(). It only shuffles the shards order and adds a shuffle
        buffer to your dataset, which keeps the speed of your dataset optimal. You can also reshuffle
        the dataset easily:

        If you want to shuffle your dataset or use it with a PyTorch DataLoader, we recommend generating a sharded IterableDataset:

        Copied
        my_iterable_dataset = my_dataset.to_iterable_dataset(num_shards=1024)
        my_iterable_dataset.n_shards  # 1024
        """
        assert isinstance(dataset, Dataset)
        dataset = dataset.filter(self.filter_fn, fn_kwargs={"tokenizer": tokenizer})
        if self.preprocessor is not None and not self.process_online:
            if dataset.column_names is not None:
                # Q: what causes None? maybe loading text rather than parquet
                remove_columns = [
                    c for c in dataset.column_names if c not in (feature_names or [])
                ]  # shouldnt be necessary but is for plddts - bug?
            else:
                remove_columns = None
            dataset = dataset.map(
                self.preprocess_examples,
                batched=self.batched_map,
                batch_size=self.map_batch_size,
                remove_columns=remove_columns,
                fn_kwargs={
                    "tokenizer": tokenizer,
                    "max_tokens_per_example": max_tokens_per_example,
                    "shuffle_proteins_in_document": shuffle_proteins_in_document,
                },
            )
        else:
            raise NotImplementedError("Must implement online processing method")
        return dataset

    def split_by_node(
        self, dataset: Dataset, rank: int, world_size: int, total_samples_per_node: int
    ):
        # No-op for map-style datasets
        return dataset


# TODO: consider breaking out document building into a separate class
# for re-use in pipelines
class StreamedHFProteinDatasetBuilder(HFProteinDatasetBuilder):
    def process(
        self,
        dataset: IterableDataset,
        tokenizer: ProFamTokenizer,
        max_tokens_per_example: Optional[int] = None,
        shuffle_proteins_in_document: bool = True,
        feature_names: Optional[List[str]] = None,
    ):
        """
        Process a dataset with a preprocessor.

        feature_names: names of features to keep
        """
        assert isinstance(dataset, IterableDataset)
        dataset = self.filter(dataset, tokenizer)
        if self.preprocessor is not None:
            # Q. how does batched map interact with interleave datasets?
            if dataset.column_names is not None:
                # Q: what causes None? maybe loading text rather than parquet
                remove_columns = [
                    c for c in dataset.column_names if c not in (feature_names or [])
                ]  # shouldnt be necessary but is for plddts - bug?
            else:
                remove_columns = None
            dataset = dataset.map(
                self.preprocess_examples,
                batched=self.batched_map,
                batch_size=self.map_batch_size,
                remove_columns=remove_columns,
                fn_kwargs={
                    "tokenizer": tokenizer,
                    "max_tokens_per_example": max_tokens_per_example,
                    "shuffle_proteins_in_document": shuffle_proteins_in_document,
                },
            )
            # n.b. coords is returned as a list...

        return dataset

    def split_by_node(
        self,
        dataset: IterableDataset,
        rank: int,
        world_size: int,
    ):
        assert isinstance(dataset, IterableDataset)
        # TODO: implement: look at what happens after StopIteration in e.g. set_epoch as starting point
        total_samples_per_node = self.cfg.total_num_train_samples // world_size
        raise NotImplementedError(
            "We need to write logic to support repeating data to avoid timeouts"
        )
        return split_dataset_by_node(dataset, rank=rank, world_size=world_size)
