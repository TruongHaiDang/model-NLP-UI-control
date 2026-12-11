"""Evaluate a checkpoint on validation, web test and mobile test."""
import argparse
from datetime import datetime, timezone
from uuid import uuid4

from data.dataloader import make_loader
from data.tokenizer import validate_token_limits
from training.checkpoint import find_best, load_checkpoint, restore_model, restore_tokenizer
from training.metrics import evaluate, parameter_counts
from utils.config import DEFAULT, load_config, resolve, validate_config
from utils.device import oom_context, precision_dtype, select_device
from utils.logging import write_json
from utils.seed import set_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--checkpoint")
    parser.add_argument("--device", help="Override the checkpoint device for evaluation")
    parser.add_argument("--split", nargs="+", choices=["validation", "test_web", "test_mobile"],
                        default=["validation", "test_web", "test_mobile"])
    args = parser.parse_args()
    current = load_config(args.config or DEFAULT)
    path = resolve(args.checkpoint) if args.checkpoint else find_best(resolve(current["checkpoint"]["directory"]))
    state = load_checkpoint(path)
    config = validate_config(state["config"])
    if args.config:
        config["dataset"]["root"] = current["dataset"]["root"]
    device = select_device(args.device or current["training"]["device"])
    dtype = precision_dtype(device, current["training"]["mixed_precision"])
    set_seed(config["seed"])
    try:
        roles = state["roles"]
        tokenizer = restore_tokenizer(state["tokenizer"])
        validate_token_limits(tokenizer, config["dataset"])
        model = restore_model(state, config).to(device)
        del state
        results = {
            "checkpoint": str(path),
            "model": {**parameter_counts(model), "checkpoint_bytes": path.stat().st_size},
        }
        for split in args.split:
            with make_loader(config, split, tokenizer, roles, device) as loader:
                results[split] = evaluate(model, loader, config, device, dtype, description=split)
    except RuntimeError as error:
        oom_context(error)
        raise
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:10]
    output = resolve(current["logging"]["directory"]) / f"evaluation-{run_id}" / "evaluation.json"
    write_json(output, results)
    print(output)


if __name__ == "__main__":
    main()
