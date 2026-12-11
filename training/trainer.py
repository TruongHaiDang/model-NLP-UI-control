from collections import defaultdict

import torch
from torch import nn
from tqdm import tqdm

from models.model import model_inputs
from utils.device import autocast


def make_optimizer(model, settings):
    backbone = [p for p in model.text.backbone.parameters() if p.requires_grad]
    id_set = {id(p) for p in backbone}
    head = [p for p in model.parameters() if p.requires_grad and id(p) not in id_set]
    groups = [{"params": head, "lr": settings["learning_rate"]}]
    if backbone:
        groups.append({"params": backbone, "lr": settings["backbone_learning_rate"]})
    return torch.optim.AdamW(groups, weight_decay=settings["weight_decay"])


def train_epoch(model, loader, optimizer, scheduler, scaler, config, device, dtype, epoch, step, log):
    model.train()
    loader.batch_sampler.set_epoch(epoch)
    criterion = nn.CrossEntropyLoss(reduction="sum")
    settings = config["training"]
    accumulation = settings["gradient_accumulation_steps"]
    total_batches = len(loader)
    trainable = [p for p in model.parameters() if p.requires_grad]
    loss_sum, samples, group_samples, skipped = 0.0, 0, 0, 0
    truncation = defaultdict(int)
    optimizer.zero_grad(set_to_none=True)
    with tqdm(loader, total=total_batches, desc=f"Epoch {epoch}/{settings['epochs']}", unit="batch") as progress:
        for number, batch in enumerate(progress, start=1):
            target = batch["target_index"].to(device, non_blocking=device.type == "cuda")
            with autocast(device, dtype):
                logits = model(model_inputs(batch, device))
                loss = criterion(logits.float(), target)
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"Non-finite training loss in epoch {epoch} for {batch['metadata']}")
            if scaler is None:
                loss.backward()
            else:
                scaler.scale(loss).backward()
            b = target.numel()
            loss_sum += loss.detach().item()
            samples += b
            group_samples += b
            for key, count in batch["truncation"].items():
                truncation[key] += count
            if number % accumulation and number != total_batches:
                continue
            if scaler is not None:
                scaler.unscale_(optimizer)
            for parameter in trainable:
                if parameter.grad is not None:
                    parameter.grad.div_(group_samples)
            norm = nn.utils.clip_grad_norm_(
                trainable, settings["gradient_clip_norm"], error_if_nonfinite=scaler is None,
            )
            if scaler is None:
                optimizer.step()
                updated = True
            else:
                previous = scaler.get_scale()
                if not torch.isfinite(norm).item():
                    scaler.update(new_scale=previous * scaler.get_backoff_factor())
                    updated = False
                else:
                    scaler.step(optimizer)
                    scaler.update()
                    updated = scaler.get_scale() >= previous
                if not updated:
                    skipped += 1
                    tqdm.write(f"FP16 gradient overflow in epoch {epoch}, batch {number}. Reduced loss scale.")
            if updated:
                scheduler.step()
                step += 1
            optimizer.zero_grad(set_to_none=True)
            group_samples = 0
            stats = {"loss": loss_sum / samples, "learning_rate": optimizer.param_groups[0]["lr"]}
            progress.set_postfix(step=step, **stats)
            if updated and step % config["logging"]["log_every_n_steps"] == 0:
                log.record("train_step", step, stats)
    return {"loss": loss_sum / samples, "samples": samples, "fp16_skipped_updates": skipped,
            "truncation": dict(truncation)}, step
