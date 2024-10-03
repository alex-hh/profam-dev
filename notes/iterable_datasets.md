## Background: Iterators and iterables

An iterable (a class with an __iter__ method that specifies how to create a new iterator object). The simplest implementation of an __iter__ method would just return an iterator directly. Alternatively, __iter__ can be a generator function (a function containing yield statement). When called, a generator function returns a generator objects, which is a type of iterator

The basic idea of iterable datasets is this: the dataset is an iterator

Each epoch we create a (new) iterator by calling iter(dataset)
This calls __iter__, returning a new iterator.
If HF datasets, the random generator associated with the iterator returned
by __iter__ is a function of the epoch (which is updated by calling set epoch),
as well as a basic seed, set by calling shuffle. This is safer than passing around
a global generator, since this generator could diverge between processes based on different
data being seen on different devices. However, this only matters if different devices
are iterating over the same data.

HF datasets also shuffles shards across devices, but this seems unnecessary.

N.B. some code removed for clarity:
```python
class DataLoader:   
    def __iter__(self) -> '_BaseDataLoaderIter':
        if self.persistent_workers and self.num_workers > 0:
            if self._iterator is None:
                self._iterator = self._get_iterator()
            else:
                self._iterator._reset(self)
            return self._iterator
        else:
            # creates a new _SingleProcessDataLoaderIter and associated fetcher
            return self._get_iterator()


class _SingleProcessDataLoaderIter(_BaseDataLoaderIter):
    def __init__(self, loader):
        super().__init__(loader)
        assert self._timeout == 0
        assert self._num_workers == 0

        self._dataset_fetcher = _DatasetKind.create_fetcher(
            self._dataset_kind, self._dataset, self._auto_collation, self._collate_fn, self._drop_last)

    def _next_data(self):
        index = self._next_index()  # may raise StopIteration
        data = self._dataset_fetcher.fetch(index)  # may raise StopIteration
        if self._pin_memory:
            data = _utils.pin_memory.pin_memory(data, self._pin_memory_device)
        return data

    def __next__(self) -> Any:
        with torch.autograd.profiler.record_function(self._profile_name):
            if self._sampler_iter is None:
                # TODO(https://github.com/pytorch/pytorch/issues/76750)
                self._reset()  # type: ignore[call-arg]
            data = self._next_data()
    
    def _reset(self, loader, first_iter=False):
        self._sampler_iter = iter(self._index_sampler)
        self._num_yielded = 0
        self._IterableDataset_len_called = loader._IterableDataset_len_called


class _IterableDatasetFetcher(_BaseDatasetFetcher):
    def __init__(self, dataset, auto_collation, collate_fn, drop_last):
        super().__init__(dataset, auto_collation, collate_fn, drop_last)
        self.dataset_iter = iter(dataset)
        self.ended = False

    def fetch(self, possibly_batched_index):
        if self.ended:
            raise StopIteration
        # ... (fetching logic omitted for brevity)

```

If persistent_workers is True, the MultiProcessingDataLoaderIter will create a new
fetcher (thereby creating a new iterator).

