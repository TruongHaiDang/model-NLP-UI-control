from collections import defaultdict
from math import isfinite
from time import perf_counter

import torch
import torch.nn.functional as F
from tqdm import tqdm

from models.model import model_inputs
from utils.device import autocast, synchronize


def ranks(logits, targets, mask):
    """Rank by score descending, breaking ties by original candidate index."""
    scores = logits.gather(1, targets[:, None])
    index = torch.arange(logits.size(1), device=logits.device)
    ahead = (logits > scores) | ((logits == scores) & (index < targets[:, None]))
    return 1 + (ahead & mask).sum(dim=1)


def size_bucket(size: int) -> str:
    for upper, name in ((32, "1-32"), (128, "33-128"), (512, "129-512"), (2048, "513-2048")):
        if size <= upper:
            return name
    return "2049+"


class Totals:
    def __init__(self, top_k: list[int], mrr: bool):
        self.count = 0
        self.loss = 0.0
        self.hits = dict.fromkeys(top_k, 0)
        self.mrr = 0.0 if mrr else None

    def add(self, loss: float, rank: int) -> None:
        self.count += 1
        self.loss += loss
        for k in self.hits:
            self.hits[k] += rank <= k
        if self.mrr is not None:
            self.mrr += 1 / rank

    def report(self) -> dict:
        if not self.count:
            raise ValueError("Cannot report metrics for an empty split")
        result = {"samples": self.count, "loss": self.loss / self.count}
        result.update({f"top{k}": hits / self.count for k, hits in self.hits.items()})
        if self.mrr is not None:
            result["mrr"] = self.mrr / self.count
        return result


@torch.inference_mode()
def evaluate(model, loader, config: dict, device, dtype=None, *, description="Evaluation") -> dict:
    model.eval()
    settings = config["evaluation"]

    def totals():
        return Totals(settings["top_k"], settings["calculate_mrr"])

    overall = totals()
    groups = {key: defaultdict(totals) for key in ("source", "language", "context_size")}
    truncation = defaultdict(int)
    timed = settings["measure_latency"]
    forward_seconds = input_seconds = 0.0
    start = perf_counter()
    iterator = iter(loader)
    input_seconds += perf_counter() - start
    with tqdm(total=len(loader), desc=description, unit="batch") as progress:
        while True:
            before_input = perf_counter()
            try:
                batch = next(iterator)
            except StopIteration:
                break
            inputs = model_inputs(batch, device)
            target = batch["target_index"].to(device)
            if timed:
                synchronize(device)
                before_model = perf_counter()
                input_seconds += before_model - before_input
            with autocast(device, dtype):
                logits = model(inputs)
            if timed:
                synchronize(device)
                forward_seconds += perf_counter() - before_model
            losses = F.cross_entropy(logits.float(), target, reduction="none").cpu().tolist()
            ordered = ranks(logits, target, inputs["context_mask"]).cpu().tolist()
            for loss, rank, meta, ids in zip(losses, ordered, batch["metadata"], batch["element_ids"], strict=True):
                if not isfinite(loss):
                    raise FloatingPointError(f"Non-finite evaluation loss for {meta}")
                overall.add(loss, rank)
                groups["context_size"][size_bucket(len(ids))].add(loss, rank)
                for key in ("source", "language"):
                    if isinstance(meta.get(key), str) and meta[key]:
                        groups[key][meta[key]].add(loss, rank)
            for key, count in batch["truncation"].items():
                truncation[key] += count
            progress.update()
    result = overall.report()
    result.update(
        groups={key: {label: stats.report() for label, stats in sorted(group.items())}
                for key, group in groups.items()},
        truncation=dict(truncation),
    )
    if timed:
        result["latency_ms_per_sample"] = {
            "model_forward": forward_seconds * 1000 / overall.count,
            "input_wait_and_transfer": input_seconds * 1000 / overall.count,
            "end_to_end": (perf_counter() - start) * 1000 / overall.count,
        }
    return result


def parameter_counts(model) -> dict:
    return {
        "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
    }
