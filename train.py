"""Train the full-context UI grounding model."""
import argparse
import math
from contextlib import ExitStack, closing
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import torch
from tqdm import tqdm

from data.dataloader import make_loader
from data.indexing import build_index, connect, fingerprint
from data.tokenizer import load_tokenizer, validate_token_limits
from data.vocabulary import role_vocabulary
from models.model import GroundingModel
from training.checkpoint import (
    load_checkpoint, restore_model, restore_tokenizer, restore_training, save_checkpoint, tokenize_snapshot,
)
from training.metrics import evaluate, parameter_counts
from training.scheduler import make_scheduler
from training.trainer import make_optimizer, train_epoch
from utils.config import DEFAULT, dataset_paths, load_config, resolve, split_limit
from utils.device import oom_context, precision_dtype, select_device
from utils.files import atomic_link
from utils.logging import RunLog, write_json
from utils.seed import rng_state, set_seed


def improved(value, best, mode):
    return best is None or (value > best if mode == "max" else value < best)


def validate_resume(state, config, signatures, roles):
    saved = state["config"]
    for section in ("model", "dataset", "dataloader", "evaluation", "seed"):
        if saved[section] != config[section]:
            raise ValueError(f"Resume configuration mismatch in {section}")
    for key in config["training"].keys() - {"resume_from", "device"}:
        if saved["training"][key] != config["training"][key]:
            raise ValueError(f"Resume configuration mismatch in training.{key}")
    for key in ("monitor", "mode"):
        if saved["checkpoint"][key] != config["checkpoint"][key]:
            raise ValueError(f"Resume configuration mismatch in checkpoint.{key}")
    if roles != state["roles"] or signatures != state["data_signatures"]:
        raise ValueError("Resume requires the original role vocabulary and dataset fingerprints")


def run(config: dict) -> None:
    set_seed(config["seed"])
    settings = config["training"]
    device = select_device(settings["device"])
    dtype = precision_dtype(device, settings["mixed_precision"])
    database, paths = dataset_paths(config)
    splits = ["train", "validation"]
    if config["evaluation"]["evaluate_test_after_training"]:
        splits.extend(("test_web", "test_mobile"))
    with closing(connect(database)) as db:
        db.execute("SELECT context_id, payload, element_count FROM contexts LIMIT 0")
    signatures = {split: fingerprint(paths[split], database, limit=split_limit(config, split)) for split in splits}
    roles = role_vocabulary(
        paths["train"], database, resolve(config["dataset"]["vocabulary_path"]), split_limit(config, "train")
    )
    index_directory = resolve(config["dataset"]["index_directory"])
    for split in splits:
        build_index(paths[split], database, index_directory, split_limit(config, split))
    resume_path = resolve(settings["resume_from"]) if settings["resume_from"] else None
    resume = load_checkpoint(resume_path) if resume_path else None
    name = config["model"]["text_encoder"]["name"]
    if resume is not None:
        validate_resume(resume, config, signatures, roles)
    tokenizer = restore_tokenizer(resume["tokenizer"]) if resume else load_tokenizer(name)
    validate_token_limits(tokenizer, config["dataset"])
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:10]
    folder = resolve(config["checkpoint"]["directory"]) / run_id
    epoch_start, step, best, early_best, stale = 1, 0, None, None, 0
    best_path = last_path = None

    with ExitStack() as stack:
        loaders = stack.enter_context(ExitStack())
        train_loader = loaders.enter_context(make_loader(config, "train", tokenizer, roles, device))
        val_loader = loaders.enter_context(make_loader(config, "validation", tokenizer, roles, device))
        total = settings["epochs"] * math.ceil(len(train_loader) / settings["gradient_accumulation_steps"])
        len(val_loader)  # Check context resource budgets before initializing weights.
        model = (restore_model(resume, config) if resume else GroundingModel(config["model"], len(roles) + 2)).to(device)
        counts = parameter_counts(model)
        print(model)
        print(f"Device {device} | precision {dtype or 'float32'} | parameters {counts}")
        optimizer = make_optimizer(model, settings)
        scheduler = make_scheduler(optimizer, settings["scheduler"], total, settings["warmup_ratio"])
        scaler = torch.amp.GradScaler("cuda") if dtype == torch.float16 else None
        if resume:
            if str(dtype) != resume["precision"]:
                raise ValueError("Resume requires the original precision dtype")
            restore_training(resume, optimizer, scheduler, scaler, device)
            epoch_start, step = resume["epoch"] + 1, resume["step"]
            best, early_best, stale = resume["best"], resume["early_best"], resume["stale"]
            best_path = resolve(resume["best_path"]) if resume["best_path"] else None
            if best_path is not None and not best_path.is_file():
                sibling = resume_path.parent / Path(best_path).name
                if sibling.is_file():
                    best_path = sibling
                elif resume["validation_metric"] == best:
                    best_path = resume_path
                else:
                    tqdm.write(f"Previous best checkpoint is unavailable at {best_path}")
                    best_path = None
            last_path = resume_path
        tokenizer_state = resume["tokenizer"] if resume else tokenize_snapshot(tokenizer)
        del resume
        log = stack.enter_context(RunLog(resolve(config["logging"]["directory"]) / run_id, config, roles))
        cp = config["checkpoint"]
        es = settings["early_stopping"]
        report = {"model": counts, "resumed_from": str(resume_path) if resume_path else None}
        validation = None
        for epoch in range(epoch_start, settings["epochs"] + 1):
            if es["enabled"] and stale >= es["patience"]:
                break
            with torch.autograd.set_detect_anomaly(config["debug"]["detect_anomaly"]):
                train_stats, step = train_epoch(
                    model, train_loader, optimizer, scheduler, scaler, config, device, dtype, epoch, step, log
                )
            validation = evaluate(model, val_loader, config, device, dtype, description=f"Validation {epoch}")
            log.record("train", epoch, train_stats)
            log.record("validation", epoch, validation)
            accuracy = f"{validation['top1']:.4f}" if "top1" in validation else "n/a"
            tqdm.write(
                f"Epoch {epoch} loss {train_stats['loss']:.5f}, validation loss {validation['loss']:.5f}, "
                f"accuracy {accuracy}, "
                f"truncation {train_stats['truncation']} (train), {validation['truncation']} (validation)"
            )
            metric = validation[cp["monitor"].removeprefix("validation_")]
            early_metric = validation[es["monitor"].removeprefix("validation_")]
            new_best = improved(metric, best, cp["mode"])
            if new_best:
                best = metric
            if improved(early_metric, early_best, es["mode"]):
                early_best, stale = early_metric, 0
            else:
                stale += 1
            destinations = []
            if new_best and cp["save_best"]:
                # The immutable artifact keeps historical resume points linked to the correct best.
                best_path = folder / f"best_epoch_{epoch:03d}.pt"
                destinations.append(best_path)
            if cp["save_last"]:
                destinations.append(folder / "last.pt")
            if cp["save_every_n_epochs"] and epoch % cp["save_every_n_epochs"] == 0:
                destinations.append(folder / f"epoch_{epoch:03d}.pt")
            if destinations:
                last_path = destinations[0]
                state = {
                    "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict() if scaler else None,
                    "epoch": epoch, "step": step, "best": best, "early_best": early_best, "stale": stale,
                    "config": config, "roles": roles, "rng": rng_state(device),
                    "backbone_config": model.text.backbone.config.to_dict(), "tokenizer": tokenizer_state,
                    "best_path": str(best_path) if best_path else None, "validation_metric": metric,
                    "data_signatures": signatures, "precision": str(dtype),
                }
                save_checkpoint(last_path, state)
                for path in destinations[1:]:
                    atomic_link(last_path, path)
                if new_best and cp["save_best"]:
                    atomic_link(best_path, folder / "best.pt")
                del state
        del optimizer, scheduler, scaler
        selected = best_path or last_path
        if best_path:
            model.load_state_dict(load_checkpoint(best_path)["model"])
        report["checkpoint"] = str(selected) if selected else None
        report["model"]["checkpoint_bytes"] = selected.stat().st_size if selected else None
        report["best_validation_metric"] = best
        report["validation"] = (
            evaluate(model, val_loader, config, device, dtype, description="Selected model validation")
            if best_path or validation is None else validation
        )
        loaders.close()
        for split in splits[2:]:
            with make_loader(config, split, tokenizer, roles, device) as loader:
                report[split] = evaluate(model, loader, config, device, dtype, description=split)
                log.record(split, step, report[split])
        write_json(log.directory / "evaluation.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT)
    args = parser.parse_args()
    try:
        run(load_config(args.config))
    except RuntimeError as error:
        oom_context(error)
        raise


if __name__ == "__main__":
    main()
