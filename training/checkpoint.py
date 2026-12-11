import tempfile
from pathlib import Path

import torch

from data.tokenizer import load_tokenizer
from data.vocabulary import validate_roles
from models.model import GroundingModel
from models.text_encoder import load_backbone
from utils.files import atomic_write
from utils.seed import restore_rng

VERSION = 1


def save_checkpoint(path: Path, state: dict) -> None:
    atomic_write(path, lambda stream: torch.save({"version": VERSION, **state}, stream))


def load_checkpoint(path: Path) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if state.get("version") != VERSION:
        raise ValueError(f"Unsupported checkpoint version in {path}")
    return state


def tokenize_snapshot(tokenizer) -> dict:
    with tempfile.TemporaryDirectory() as directory:
        tokenizer.save_pretrained(directory)
        return {file.name: file.read_bytes() for file in Path(directory).iterdir() if file.is_file()}


def restore_tokenizer(snapshot: dict):
    with tempfile.TemporaryDirectory() as directory:
        for name, content in snapshot.items():
            if Path(name).name != name:
                raise ValueError("Invalid tokenizer snapshot filename")
            (Path(directory) / name).write_bytes(content)
        return load_tokenizer(directory)


def restore_model(state: dict, config: dict) -> GroundingModel:
    roles = validate_roles(state["roles"])
    model = GroundingModel(
        config["model"], len(roles) + 2, load_backbone(
            config["model"]["text_encoder"]["name"], state["backbone_config"]
        ),
    )
    model.load_state_dict(state["model"], strict=True)
    return model


def restore_training(state, optimizer, scheduler, scaler, device):
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    if (state["scaler"] is None) != (scaler is None):
        raise ValueError("Resume requires the same gradient scaling mode")
    if scaler is not None:
        scaler.load_state_dict(state["scaler"])
    restore_rng(state["rng"], device)


def find_best(root: Path) -> Path:
    paths = list(root.glob("*/best.pt"))
    if not paths:
        raise FileNotFoundError(f"No best.pt under {root}. Select a checkpoint with --checkpoint.")
    return max(paths, key=lambda path: (path.stat().st_mtime_ns, str(path)))
