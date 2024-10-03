from typing import Dict, List, Optional

import torch
from datasets import interleave_datasets as interleave_datasets_hf
from datasets.iterable_dataset import IterableDataset
from lightning import LightningDataModule
from torch.utils.data import DataLoader

from src.constants import DEFAULT_FEATURE_NAMES
from src.data.dataset_builders import ProteinDatasetConfig
from src.data.iterable_datasets import ShardedIterableDataset
from src.data.iterable_datasets import (
    interleave_datasets as interleave_iterable_datasets,
)
from src.data.utils import CustomDataCollator
from src.utils.tokenizers import ProFamTokenizer


class BaseProteinDataModule(LightningDataModule):
    """Base class for protein data modules."""

    def __init__(
        self,
        tokenizer: ProFamTokenizer,
        data_dir: str,
        batch_size: int = 8,
        max_tokens: int = 8192,
        num_workers: Optional[int] = None,
        shuffle: bool = True,
        ignore_gaps: bool = False,
        max_train_samples: Optional[int] = None,
        seed: int = 42,
        feature_names: Optional[List[str]] = None,
        val_dataset_batch_sizes: Optional[Dict[str, int]] = None,
        val_dataset_builders: Optional[Dict[str, ProteinDatasetConfig]] = None,
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.val_dataset_batch_sizes = val_dataset_batch_sizes
        self.val_dataset_builders = val_dataset_builders
        print("Val dataset batch sizes", self.val_dataset_batch_sizes)
        self.num_workers = num_workers
        self.max_tokens = max_tokens
        self.shuffle = shuffle
        # N.B. feature names only needs to be applied for training
        # i.e. to standardise features across interleaved datasets
        self.feature_names = feature_names or DEFAULT_FEATURE_NAMES
        self.train_collator = CustomDataCollator(
            self.tokenizer,
            mlm=False,
            ignore_gaps=ignore_gaps,
            feature_names=self.feature_names,
        )
        self.val_collator = CustomDataCollator(
            self.tokenizer,
            mlm=False,
            ignore_gaps=ignore_gaps,
            feature_names=None,
        )
        self._is_setup = False
        self.max_train_samples = max_train_samples
        self.seed = seed

    def _build_dataset(
        self,
        dataset_builder: ProteinDatasetConfig,
        rank: int,
        world_size: int,
        shuffle: bool = False,
        seed: int = 42,
    ):
        dataset = dataset_builder.load(
            data_dir=self.data_dir,
            world_size=self.trainer.world_size,
            verbose=False,
        )
        dataset = dataset_builder.process(
            dataset,
            tokenizer=self.tokenizer,
            max_tokens_per_example=self.max_tokens,
            shuffle_proteins_in_document=self.shuffle,
            feature_names=self.feature_names,
        )
        if shuffle:
            # HF iterable datasets have to be shuffled in same way
            # in general we should shuffle in same way across nodes to ensure consistency when splitting across nodes
            if isinstance(dataset, IterableDataset):
                # HF IterableDataset will partition shards across nodes only if n_shards % world_size == 0
                dataset = dataset.shuffle(
                    seed=seed, buffer_size=dataset_builder.cfg.shuffle_buffer_size
                )
                assert (
                    dataset.n_shards % world_size == 0
                ), "For efficiency during training, we expect n_shards % world_size == 0"
            else:
                dataset = dataset.shuffle(seed=seed)

        if world_size > 1:
            dataset = dataset_builder.split_by_node(
                dataset, rank=rank, world_size=world_size
            )
        return dataset

    def _setup_val_datasets(self, rank: int, world_size: int):
        self.val_datasets = []
        self.val_dataset_names = []
        for v_ds_name, val_batch_size in self.val_dataset_batch_sizes.items():
            if int(val_batch_size) > 1:
                print(
                    "Warning: val_batch_size > 1 will not work for scoring validations (fine for standard val datasets)"
                )
            dataset_builder = self.val_dataset_builders[v_ds_name]
            assert (
                dataset_builder.name == v_ds_name
            ), f"Dataset builder name {dataset_builder.name} must match data key {v_ds_name}"

            raise NotImplementedError(
                "TODO: ensure consistent val datasets in distributed setting"
            )
            # https://github.com/alex-hh/profam/blob/9d1967072beb098a60c1c90955ac46f92cdad813/src/data/hf_protein_datamodule.py#L245
            dataset = self._build_dataset(
                dataset_builder,
                rank=rank,
                world_size=world_size,
                shuffle=False,
                seed=self.seed,
            )
            self.val_datasets.append(dataset)
            self.val_dataset_names.append(v_ds_name)

    def train_dataloader(self) -> List[DataLoader]:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            collate_fn=self.train_collator,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers
            > 0,  # https://lightning.ai/docs/pytorch/stable/advanced/speed.html
            shuffle=True,  # presumably does not affect iterable datasets
        )

    def val_dataloader(self) -> List[DataLoader]:
        loaders = [
            DataLoader(
                val_ds,
                batch_size=int(self.val_dataset_batch_sizes[val_ds_name]),
                collate_fn=self.val_collator,
                shuffle=False,
                num_workers=self.num_workers // 2,
                persistent_workers=self.num_workers > 1,
            )
            for val_ds, val_ds_name in zip(self.val_datasets, self.val_dataset_names)
        ]
        return loaders

    def test_dataloader(self) -> List[DataLoader]:
        loaders = [
            DataLoader(
                self.test_dataset,
                batch_size=self.batch_size,
                collate_fn=self.val_collator,
                shuffle=False,
                num_workers=self.num_workers // 2,
                persistent_workers=self.num_workers > 1,
            )
        ]
        return loaders


class ProteinDataModule(BaseProteinDataModule):
    """Data module for single dataset training."""

    def __init__(
        self,
        dataset_builder: ProteinDatasetConfig,
        tokenizer: ProFamTokenizer,
        data_dir: str,
        batch_size: int = 8,
        max_tokens: int = 8192,
        seed: int = 42,
        num_workers: Optional[int] = None,
        shuffle: bool = True,
        ignore_gaps: bool = False,
        max_train_samples: Optional[int] = None,
        feature_names: Optional[List[str]] = None,
        total_num_train_samples: Optional[int] = None,
        val_dataset_batch_sizes: Optional[Dict[str, int]] = None,
        val_dataset_builders: Optional[Dict[str, ProteinDatasetConfig]] = None,
    ):
        super().__init__(
            tokenizer=tokenizer,
            data_dir=data_dir,
            batch_size=batch_size,
            max_tokens=max_tokens,
            num_workers=num_workers,
            shuffle=shuffle,
            ignore_gaps=ignore_gaps,
            max_train_samples=max_train_samples,
            feature_names=feature_names,
            total_num_train_samples=total_num_train_samples,
            seed=seed,
            val_dataset_batch_sizes=val_dataset_batch_sizes,
            val_dataset_builders=val_dataset_builders,
        )
        self.dataset_builder = dataset_builder

    def setup(self, stage: Optional[str] = None) -> None:
        raise NotImplementedError(
            "TODO: handle epoch end behaviour - shuffling / repeating for both dataset types"
        )
        if not self._is_setup:
            world_size = self.trainer.world_size
            rank = self.trainer.global_rank
            self.train_dataset = self._build_dataset(
                self.dataset_builder,
                rank=rank,
                world_size=world_size,
                shuffle=self.shuffle,
                seed=self.seed,
            )
            self._setup_val_datasets()
            self._is_setup = True


class BaseProteinDataMixture(BaseProteinDataModule):
    """Base data module for training on mixture of datasets.

    total_num_train_samples: estimate of total number of samples across all datasets
        (because of on-the-fly filtering, may not be exact). used to ensure the
        same number of samples are seen on each device when using distributed
        training. If the dataset on a given device has fewer than total_num_train_samples
        samples, it will be repeated to ensure the same number of samples are seen
        on each device. However total_num_train_samples must be no greater than twice
        the number of samples on any single device. TODO: figure out some way of
        raising an error if this is exceeded.
    """

    def __init__(
        self,
        dataset_builders: Dict[str, ProteinDatasetConfig],
        data_weights: Dict[str, float],
        tokenizer: ProFamTokenizer,
        data_dir: str,
        val_dataset_batch_sizes: Dict[str, int],
        batch_size: int = 8,
        max_tokens: int = 8192,
        num_workers: Optional[int] = None,
        shuffle: bool = True,
        ignore_gaps: bool = False,
        max_train_samples: Optional[int] = None,
        feature_names: Optional[List[str]] = None,
    ):
        super().__init__(
            tokenizer=tokenizer,
            data_dir=data_dir,
            batch_size=batch_size,
            max_tokens=max_tokens,
            num_workers=num_workers,
            shuffle=shuffle,
            ignore_gaps=ignore_gaps,
            max_train_samples=max_train_samples,
            feature_names=feature_names,
        )
        self.dataset_builders = dataset_builders
        self.data_weights = data_weights
        self.val_dataset_batch_sizes = val_dataset_batch_sizes

    def _build_datasets_for_mixture(
        self, shuffle: bool = False, dataset_type: Optional[Any] = None
    ):
        train_datasets = []
        train_data_weights = []
        train_dataset_names = []
        world_size = self.trainer.world_size
        rank = self.trainer.global_rank
        print("World size", world_size)
        for data_key, dataset_builder in self.dataset_builders.items():
            assert (
                dataset_builder.name == data_key
            ), f"Dataset builder name {dataset_builder.name} must match data key {data_key}"
            if data_key not in self.val_dataset_batch_sizes:
                # we could split individual datasets if we knew individual dataset sizes
                dataset = self._build_dataset(
                    dataset_builder,
                    rank=rank,
                    world_size=world_size,
                    shuffle=shuffle,
                    seed=self.seed,
                )
                if dataset_type is not None:
                    assert isinstance(
                        dataset, dataset_type
                    ), f"Dataset {data_key} is not an instance of {dataset_type}"

                print(
                    f"Dataset {data_key} keys in example datapoint",
                    list(next(iter(dataset)).keys())
                    if isinstance(dataset, IterableDataset)
                    else list(dataset[0].keys()),
                )
                train_datasets.append(dataset)
                # TODO: we could also shuffle individual datasets here - is there a reason we might want to?
                # https://github.com/huggingface/datasets/issues/6623#issuecomment-2367769573 c.f. currently wont aßffect interleave anyways
                train_data_weights.append(self.data_weights[data_key])
                train_dataset_names.append(data_key)

        train_data_weights = [w / sum(train_data_weights) for w in train_data_weights]
        return train_datasets, train_data_weights


class HFProteinDataMixture(BaseProteinDataMixture):
    """Data module for training on mixture of HF iterabledatasets."""

    def __init__(self, *args, shuffle_buffer_size: Optional[int] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.shuffle_buffer_size = shuffle_buffer_size

    def setup(self, stage: Optional[str] = None) -> None:
        # happens on every gpu
        if not self._is_setup:
            # no point shuffling because interleave datasets resets state
            train_datasets, train_data_weights = self._build_datasets_for_mixture(
                shuffle=self.shuffle, dataset_type=ShardedIterableDataset
            )
            assert len(train_datasets) > 0
            # need to shuffle after interleave for hf for example.
            # for hf we want to use hf-specific interleaving code.
            # for non-hf we need to be careful about shuffling at epoch end.
            raise NotImplementedError("TODO: handle interleaving")
            self.train_dataset = interleave_datasets_hf(
                train_datasets,
                probabilities=train_data_weights,
                stopping_strategy="all_exhausted",
                split="train",
                seed=42,
            )
            self.train_dataset = self.train_dataset.shuffle(
                seed=self.seed, buffer_size=self.shuffle_buffer_size
            )
            self._setup_val_datasets()
            self._is_setup = True


class IterableProteinDataMixture(BaseProteinDataMixture):
    """Data module for training on mixture of iterabledatasets."""

    def setup(self, stage: Optional[str] = None) -> None:
        # happens on every gpu
        if not self._is_setup:
            raise NotImplementedError(
                "TODO: implement interleaving for IterableProteinDataMixture"
            )
            train_datasets, train_data_weights = self._build_datasets_for_mixture(
                shuffle=self.shuffle, dataset_type=IterableDataset
            )
            assert len(train_datasets) > 0
            self.train_dataset = interleave_iterable_datasets(
                train_datasets, train_data_weights
            )
            self._setup_val_datasets()
            self._is_setup = True
