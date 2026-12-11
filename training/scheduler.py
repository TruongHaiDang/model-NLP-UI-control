import math

from torch.optim.lr_scheduler import LambdaLR


def make_scheduler(optimizer, kind: str, total: int, warmup_ratio: float):
    warmup = int(warmup_ratio * total)

    def scale(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        if kind == "constant":
            return 1.0
        progress = min(1.0, (step - warmup) / max(total - warmup, 1))
        return 1 - progress if kind == "linear" else (1 + math.cos(math.pi * progress)) / 2

    return LambdaLR(optimizer, scale)
