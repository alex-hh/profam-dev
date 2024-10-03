import copy
import math
from functools import partial
from typing import Any, Callable, Dict, Iterator, List, Literal, Optional

import numpy as np
import torch

from src.data.dataset_builders import Dataset
from src.data.utils import examples_to_list_of_dicts


class ShardedIterableDataset(torch.utils.data.IterableDataset):
    """Simple iterable dataset designed to offer similar functionality to HF IterableDataset without the headaches.

    files: List[str] - List of files to iterate over. Each file can contain multiple samples.
    buffer_size: int - Number of samples to buffer in memory. Has no effect if number of samples in file is less than buffer size.
    filter_fn: Optional[Callable] - Function to filter samples. If None, all samples are returned.
    transform_fn: Optional[Callable] - Function to transform samples. If None, no transformation is applied.
    repeats: Optional[int] - Number of times to repeat the dataset. If None, the dataset will be repeated indefinitely.
    shuffle_on_repeat: bool - Whether to shuffle the dataset after each repeat.
    _should_shuffle: bool - Whether to shuffle the buffers within shards.
    """

    def __init__(
        self,
        files: List[str],
        buffer_size: int = 100,
        filter_fn: Optional[Callable] = None,
        transform_fn: Optional[Callable] = None,
        repeats: Optional[int] = 1,
        shuffle_on_repeat: bool = False,
        _should_shuffle: bool = False,
        stop_iterating_after_num_samples: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
    ):
        self.files = files
        self.buffer_size = buffer_size
        self.filter_fn = filter_fn
        self.transform_fn = transform_fn
        self.repeats = repeats
        self.shuffle_on_repeat = shuffle_on_repeat
        self._should_shuffle = _should_shuffle
        self.stop_iterating_after_num_samples = stop_iterating_after_num_samples
        self.rng = rng or np.random.default_rng()

    def clone(self, **kwargs):
        return ShardedIterableDataset(
            files=kwargs.get("files", copy.deepcopy(self.files)),
            buffer_size=kwargs.get("buffer_size", self.buffer_size),
            filter_fn=kwargs.get("filter_fn", self.filter_fn),
            transform_fn=kwargs.get("transform_fn", self.transform_fn),
            repeats=kwargs.get("repeats", self.repeats),
            shuffle_on_repeat=kwargs.get("shuffle_on_repeat", self.shuffle_on_repeat),
            _should_shuffle=kwargs.get("_should_shuffle", self._should_shuffle),
            stop_iterating_after_num_samples=kwargs.get(
                "stop_iterating_after_num_samples",
                self.stop_iterating_after_num_samples,
            ),
            rng=kwargs.get("rng", self.rng),
        )

    def shuffle(self, seed: int):
        """Shuffles the dataset."""
        rng = np.random.default_rng(seed)
        return self.clone(
            files=list(rng.permutation(self.files)), _should_shuffle=True, rng=rng
        )

    def set_epoch(self, epoch: int):
        """Sets the epoch for shuffling."""
        # I think because we have an explicit rng and not just a seed we don't need to do anything
        pass

    def __iter__(self):
        # c.f. https://pytorch.org/docs/stable/data.html#torch.utils.data.IterableDataset
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:  # single-process data loading, return the full iterator
            files = self.files
        else:  # in a worker process
            # split workload
            worker_id = worker_info.id
            files = self.files[::worker_id]
        rng_state = self.rng.bit_generator.state
        for _ in range(self.repeats or 1e8):
            for file in files:
                buffer_iterator = self.load_shard(
                    file, self.buffer_size, shuffle=self._should_shuffle, rng=self.rng
                )
                for buffer in buffer_iterator:
                    for sample in buffer:
                        if self.filter_fn is None or self.filter_fn(sample):
                            if self.transform_fn is not None:
                                sample = self.transform_fn(sample)
                            yield sample
            if self.shuffle_on_repeat:
                files = list(self.rng.permutation(files))
                self._should_shuffle = True
            else:
                self.rng.bit_generator.state = rng_state

    def repeat(
        self, num_repeats: Optional[int] = None, shuffle_on_repeat: bool = False
    ):
        return self.clone(repeats=num_repeats, shuffle_on_repeat=shuffle_on_repeat)

    def load_shard(
        self,
        file: str,
        buffer_size: int,
        shuffle: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Loads a shard of the dataset from a file."""
        raise NotImplementedError("This method must be implemented by a subclass.")

    def filter(self, filter_fn: Callable, fn_kwargs: Optional[Dict[str, Any]] = None):
        """Filters the dataset using a filter function."""
        if fn_kwargs is not None:
            filter_fn = partial(filter_fn, **fn_kwargs)
        return self.clone(filter_fn=filter_fn)

    def map(self, transform_fn: Callable, fn_kwargs: Optional[Dict[str, Any]] = None):
        """Transforms the dataset on the fly using a transform function.

        Equivalent to hf IterableDataset.map
        """
        if fn_kwargs is not None:
            transform_fn = partial(transform_fn, **fn_kwargs)
        return self.clone(transform_fn=transform_fn)

    def take(
        self,
        num_samples: int,
        repeat_if_needed: bool = False,
        shuffle_on_repeat: bool = False,
    ):
        """Takes a subset of the dataset."""
        return self.clone(
            repeats=None if repeat_if_needed else 1,
            shuffle_on_repeat=shuffle_on_repeat,
            stop_iterating_after_num_samples=num_samples,
        )


class TextFileIterableDataset(ShardedIterableDataset):
    def __init__(
        self,
        files: List[str],
        buffer_size: int = 100,
        filter_fn: Optional[Callable] = None,
        transform_fn: Optional[Callable] = None,
        repeats: Optional[int] = 1,
        shuffle_on_repeat: bool = False,
        _should_shuffle: bool = False,
    ):
        super().__init__(
            files=files,
            buffer_size=buffer_size,
            filter_fn=filter_fn,
            transform_fn=transform_fn,
            repeats=repeats,
            shuffle_on_repeat=shuffle_on_repeat,
            _should_shuffle=_should_shuffle,
        )

    def load_shard(
        self,
        file: str,
        buffer_size: int,
        shuffle: bool = False,
        rng: Optional[np.random.Generator] = None,
    ):
        with open(file, "r") as f:
            lines = f.readlines()
            if shuffle:
                lines = rng.permutation(lines)
            for start_line in range(0, len(lines), buffer_size):
                end_line = start_line + buffer_size
                yield [{"text": line} for line in lines[start_line:end_line]]


class ParquetIterableDataset(ShardedIterableDataset):
    def __init__(
        self,
        files: List[str],
        buffer_size: int = 100,
        filter_fn: Optional[Callable] = None,
        transform_fn: Optional[Callable] = None,
        repeats: Optional[int] = 1,
        shuffle_on_repeat: bool = False,
        _should_shuffle: bool = False,
        format_str: Optional[str] = None,
        format_columns: Optional[List[str]] = None,
        output_all_columns: bool = False,
    ):
        super().__init__(
            files=files,
            buffer_size=buffer_size,
            filter_fn=filter_fn,
            transform_fn=transform_fn,
            repeats=repeats,
            shuffle_on_repeat=shuffle_on_repeat,
            _should_shuffle=_should_shuffle,
        )
        self.format_str = format_str
        self.format_columns = format_columns
        self.output_all_columns = output_all_columns

    def load_shard(
        self,
        file: str,
        buffer_size: int,
        shuffle: bool = False,
        rng: Optional[np.random.Generator] = None,
    ):
        shard_data = Dataset.from_parquet(file, keep_in_memory=True)
        shard_data.set_format(
            type="numpy",
            columns=self.format_columns,
            output_all_columns=self.output_all_columns,
        )
        if shuffle:
            shard_data = shard_data.shuffle(generator=rng, keep_in_memory=True)
        for buffer in shard_data.iter(batch_size=buffer_size):
            yield examples_to_list_of_dicts(buffer)


def split_dataset_by_node(
    dataset: ShardedIterableDataset,
    rank: int,
    world_size: int,
    repeat_files_for_even_split: bool = False,
    buffer_size: Optional[int] = None,
):
    """Splits the dataset across nodes."""
    files = dataset.files
    num_files = len(files)
    if num_files % world_size != 0:
        if repeat_files_for_even_split:
            files = files * 3
            files_per_node = math.ceil(num_files / world_size)
            files = files[: files_per_node * world_size]
            assert len(files) % world_size == 0

    return dataset.clone(
        files=files[::rank],
        buffer_size=buffer_size or dataset.buffer_size,
    )


def interleave_datasets(
    datasets: List[ShardedIterableDataset],
    probabilities: List[float],
    stopping_strategy: Literal["first_exhausted", "all_exhausted"] = "all_exhausted",
    seed: int = 42,
):
    """Interleaves multiple datasets.

    # the iterator is exhausted
    if nexts[i] is False:
        is_exhausted[i] = True
        if self._state_dict:
            self._state_dict["is_exhausted"][i] = True
        # we reset it in case the stopping crtieria isn't met yet
        nexts[i] = None
        if self._state_dict:
            self._state_dict["ex_iterables"][i] = self.ex_iterables[i]._init_state_dict()
            self._state_dict["previous_states"][i] = None
        iterators[i] = iter(self.ex_iterables[i])

    """
    # TODO: see how interleave_datasets handles over-sampling: this will solve the issue of repeat/take
    # TODO: see how interleave_datasets handles shuffling at the end of the epoch
    # TODO: to handle shuffling and maintain a consistent API it might be best to return an InterleavedShardedIterableDataset
    rng = np.random.default_rng(seed)
    iterators = [iter(dataset) for dataset in datasets]
    exhausted_datasets = [False] * len(datasets)
    while True:
        dataset_idx = rng.choice(len(datasets), p=probabilities)
        try:
            sample = next(iterators[dataset_idx])
            yield sample
        except StopIteration:
            if stopping_strategy == "first_exhausted":
                break
            exhausted_datasets[dataset_idx] = True
            if stopping_strategy == "all_exhausted":
                if all(exhausted_datasets):
                    break
                else:
                    raise NotImplementedError("TODO: repeat datasets")
            else:
                raise ValueError(
                    f"Stopping strategy {stopping_strategy} not supported."
                )
