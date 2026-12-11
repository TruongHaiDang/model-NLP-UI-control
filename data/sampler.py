import math
import random
from functools import cached_property

from torch.utils.data import Sampler


class ContextBatchSampler(Sampler):
    """Pack bounded windows, with epoch-dependent window and batch order."""

    def __init__(self, sizes, config: dict, shuffle: bool, seed: int, describe=None, max_elements=None):
        self.sizes, self.config, self.shuffle, self.seed = sizes, config, shuffle, seed
        self.describe, self.max_elements = describe, max_elements
        self.epoch = 0
        self.window = max(config["bucket_size"], config["batch_size"])

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _fits(self, batch_size: int, n: int) -> bool:
        elements = self.config["max_padded_elements_per_batch"]
        attention = self.config["max_context_attention_cost"]
        return (
            batch_size <= self.config["batch_size"]
            and (elements is None or batch_size * n <= elements)
            and (attention is None or batch_size * n * n <= attention)
        )

    def _pack(self, start: int):
        indices = list(range(start, min(start + self.window, len(self.sizes))))
        if self.config["bucket_by_context_size"]:
            indices.sort(key=lambda i: self.sizes[i])
        batch, largest = [], 0
        for index in indices:
            size = int(self.sizes[index])
            if (self.max_elements is not None and size > self.max_elements) or not self._fits(1, size):
                limits = {
                    "dataset.max_elements": (self.max_elements, size),
                    "dataloader.max_padded_elements_per_batch": (
                        self.config["max_padded_elements_per_batch"], size),
                    "dataloader.max_context_attention_cost": (
                        self.config["max_context_attention_cost"], size * size),
                }
                needed = ", ".join(f"{k} needs >= {v}" for k, (limit, v) in limits.items()
                                   if limit is not None and v > limit)
                sample = self.describe(index) if self.describe else f"sample index {index}"
                raise ValueError(f"Context with {size} elements ({sample}) exceeds limits: {needed}")
            if not self._fits(len(batch) + 1, max(largest, size)):
                yield batch
                batch, largest = [], 0
            batch.append(index)
            largest = max(largest, size)
        if batch:
            yield batch

    @cached_property
    def _length(self) -> int:
        return sum(1 for start in range(0, len(self.sizes), self.window) for _ in self._pack(start))

    def __len__(self) -> int:
        return self._length

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        windows = math.ceil(len(self.sizes) / self.window)
        offset, stride = 0, 1
        if self.shuffle and windows > 1:
            offset = rng.randrange(windows)
            stride = rng.randrange(1, windows)
            while math.gcd(stride, windows) != 1:
                stride = rng.randrange(1, windows)
        for position in range(windows):
            start = ((offset + position * stride) % windows) * self.window
            batches = list(self._pack(start))
            if self.shuffle:
                rng.shuffle(batches)
                for batch in batches:
                    rng.shuffle(batch)
            yield from batches
