import json
from contextlib import contextmanager
from functools import partial

import torch
from torch.utils.data import DataLoader

from data.collate import GroundingCollator
from data.dataset import GroundingDataset
from data.indexing import build_index, mmap_index, sample_name
from data.sampler import ContextBatchSampler
from utils.config import dataset_paths, resolve, split_limit


def describe(samples, rows, index):
    with samples.open("rb") as stream:
        stream.seek(int(rows[index, 0]))
        return sample_name(json.loads(stream.readline()))


@contextmanager
def make_loader(config: dict, split: str, tokenizer, roles: dict, device):
    database, paths = dataset_paths(config)
    samples = paths[split]
    dataset = config["dataset"]
    loader_config = config["dataloader"]
    index = build_index(samples, database, resolve(dataset["index_directory"]), split_limit(config, split))
    source = GroundingDataset(samples, database, index, tokenizer, config, roles)
    rows = mmap_index(index)
    sampler = ContextBatchSampler(
        rows[:, 1], loader_config, split == "train" and loader_config["shuffle"], config["seed"],
        describe=partial(describe, samples, rows), max_elements=dataset["max_elements"],
    )
    workers = loader_config["num_workers"]
    loader = DataLoader(
        source, batch_sampler=sampler, num_workers=workers,
        persistent_workers=bool(workers and loader_config["persistent_workers"]),
        pin_memory=device.type == "cuda" and loader_config["pin_memory"] is not False,
        collate_fn=GroundingCollator(tokenizer.pad_token_id),
        generator=torch.Generator().manual_seed(config["seed"]),
        multiprocessing_context="spawn" if workers else None,
        **({"prefetch_factor": 1} if workers else {}),
    )
    try:
        yield loader
    finally:
        # DataLoader has no public close method for persistent workers.
        if loader._iterator is not None:
            loader._iterator._shutdown_workers()
        source.close()
