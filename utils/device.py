from contextlib import nullcontext

import torch


def select_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and (
        not torch.cuda.is_available()
        or device.index is not None and device.index >= torch.cuda.device_count()
    ):
        raise ValueError(f"Requested CUDA device is unavailable: {name}")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("Requested MPS device is unavailable")
    if device.type not in {"mps", "cuda", "cpu"}:
        raise ValueError(f"Unsupported device {name}")
    return device


def precision_dtype(device, mode: str):
    if mode == "off" or mode == "auto" and device.type != "cuda":
        return None
    if device.type != "cuda":
        raise ValueError(f"Use mixed_precision: off or auto on {device.type}")
    with torch.cuda.device(device):
        supports_bf16 = torch.cuda.is_bf16_supported()
    if mode == "bf16" and not supports_bf16:
        raise ValueError("Selected CUDA device does not support bf16")
    return torch.bfloat16 if mode == "bf16" or mode == "auto" and supports_bf16 else torch.float16


def autocast(device, dtype):
    return torch.autocast(device.type, dtype=dtype) if dtype else nullcontext()


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def oom_context(error: RuntimeError) -> None:
    if isinstance(error, torch.OutOfMemoryError) or any(phrase in str(error).lower() for phrase in (
        "out of memory", "can't allocate memory", "not enough memory",
    )):
        raise RuntimeError(
            f"{error}\nReduce batch_size, set padded-element and attention budgets, or reduce "
            "element_chunk_size. If one full context exhausts memory, use more memory, freeze "
            "the backbone, or disable context Self-Attention for that run."
        ) from error
