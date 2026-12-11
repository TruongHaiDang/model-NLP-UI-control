"""Strict validation and project-relative path resolution for YAML configuration."""
import math
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "config.yaml"
SPLITS = ("train", "validation", "test_web", "test_mobile")


class ConfigLoader(yaml.SafeLoader):
    """Read YAML with true/false booleans so names such as off remain strings."""

    yaml_implicit_resolvers = {
        prefix: [(tag, pattern) for tag, pattern in resolvers if tag != "tag:yaml.org,2002:bool"]
        for prefix, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
    }


ConfigLoader.add_implicit_resolver(
    "tag:yaml.org,2002:bool", re.compile(r"^(?:true|false)$", re.IGNORECASE), "tTfF"
)


def _read_yaml(path: Path) -> dict:
    return yaml.load(path.read_text(encoding="utf-8"), Loader=ConfigLoader)

SCHEMA = {
    'seed': int,
    'dataset': {
        'root': str,
        'context_database': str,
        'train_file': str,
        'validation_file': str,
        'test_web_file': str,
        'test_mobile_file': str,
        'max_query_tokens': int,
        'max_element_tokens': int,
        'max_elements': None,
        'context_cache_size': int,
        'sanitize_html': bool,
        'train_limit': None,
        'validation_limit': None,
        'test_limit': None,
        'index_directory': str,
        'vocabulary_path': str,
    },
    'dataloader': {
        'batch_size': int,
        'num_workers': int,
        'pin_memory': str,
        'persistent_workers': bool,
        'shuffle': bool,
        'bucket_by_context_size': bool,
        'bucket_size': int,
        'max_padded_elements_per_batch': None,
        'max_context_attention_cost': None,
    },
    'model': {
        'text_encoder': {
            'name': str,
            'freeze': bool,
            'pooling': str,
            'element_chunk_size': int,
            'gradient_checkpointing': bool,
        },
        'element_encoder': {
            'role_embedding_dim': int,
            'bbox_embedding_dim': int,
            'clickable_embedding_dim': int,
            'enabled_embedding_dim': int,
            'output_dim': int,
        },
        'context_encoder': {
            'enabled': bool,
            'num_layers': int,
            'num_heads': int,
            'feedforward_dim': int,
            'dropout': float,
        },
        'hierarchy': {
            'enabled': bool,
        },
        'cross_attention': {
            'enabled': bool,
            'num_heads': int,
            'dropout': float,
        },
        'pointer_head': {
            'type': str,
            'hidden_dim': int,
        },
        'features': {
            'text': bool,
            'role': bool,
            'bbox': bool,
            'clickable': bool,
            'enabled': bool,
        },
    },
    'training': {
        'device': str,
        'epochs': int,
        'learning_rate': float,
        'backbone_learning_rate': float,
        'weight_decay': float,
        'optimizer': str,
        'scheduler': str,
        'warmup_ratio': float,
        'gradient_clip_norm': float,
        'gradient_accumulation_steps': int,
        'mixed_precision': str,
        'early_stopping': {
            'enabled': bool,
            'patience': int,
            'monitor': str,
            'mode': str,
        },
        'resume_from': None,
    },
    'evaluation': {
        'top_k': list,
        'calculate_mrr': bool,
        'measure_latency': bool,
        'evaluate_test_after_training': bool,
    },
    'checkpoint': {
        'directory': str,
        'save_best': bool,
        'save_last': bool,
        'save_every_n_epochs': int,
        'monitor': str,
        'mode': str,
    },
    'logging': {
        'directory': str,
        'log_every_n_steps': int,
        'tensorboard': bool,
        'csv': bool,
    },
    'debug': {
        'detect_anomaly': bool,
    },
    'inspection': {
        'sample_limit': int,
        'output': str,
    },
}

NULL_INT = {
    "max_elements", "train_limit", "validation_limit", "test_limit",
    "max_padded_elements_per_batch", "max_context_attention_cost",
}
NONNEGATIVE = {"seed", "context_cache_size", "num_workers", "save_every_n_epochs"}
CHOICES = {
    "pooling": {"mean", "cls"}, "type": {"additive"}, "optimizer": {"adamw"},
    "scheduler": {"cosine", "linear", "constant"},
    "mode": {"min", "max"},
    "mixed_precision": {"auto", "off", "fp16", "bf16"},
}


def _merge(schema: dict, default: dict, supplied: dict, prefix: str = "") -> dict:
    if not isinstance(supplied, dict):
        raise ValueError(f"{prefix or 'config'} must be a mapping")
    for key in (supplied.keys() | default.keys()) - schema.keys():
        raise ValueError(f"Unsupported configuration option {prefix}{key}")
    result = {}
    for key, expected in schema.items():
        name = prefix + key
        if key not in default and key not in supplied:
            raise ValueError(f"Missing configuration option {name}")
        value = supplied.get(key, default.get(key))
        if isinstance(expected, dict):
            value = _merge(expected, default.get(key, {}), value, name + ".")
        elif key in NULL_INT:
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{name} must be a positive integer or null")
        elif key == "resume_from":
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a path or null")
        elif key == "pin_memory":
            if value != "auto" and type(value) is not bool:
                raise ValueError(f"{name} must be auto, true or false")
        elif expected is int:
            if type(value) is not int or value < (0 if key in NONNEGATIVE else 1):
                raise ValueError(f"Invalid integer for {name}")
        elif expected is float:
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            if key in {"dropout", "warmup_ratio"}:
                if not 0 <= value < 1:
                    raise ValueError(f"{name} must be in [0, 1)")
            elif value < 0 or (value == 0 and key != "weight_decay"):
                raise ValueError(f"Invalid value for {name}")
        elif type(value) is not expected or (isinstance(value, str) and not value.strip()):
            raise ValueError(f"Invalid value for {name}")
        if key in CHOICES and value not in CHOICES[key]:
            raise ValueError(f"Unsupported value for {name}: {value}")
        result[key] = value
    return result


def validate_config(supplied: dict) -> dict:
    defaults = _merge(SCHEMA, {}, _read_yaml(DEFAULT))
    c = _merge(SCHEMA, defaults, supplied)
    if c["seed"] >= 2**32:
        raise ValueError("seed must be below 2**32")
    if min(c["dataset"][key] for key in ("max_query_tokens", "max_element_tokens")) < 3:
        raise ValueError("Token limits must be at least 3")
    model = c["model"]
    if not any(model["features"].values()):
        raise ValueError("Enable at least one element feature")
    dim = model["element_encoder"]["output_dim"]
    for key in ("context_encoder", "cross_attention"):
        if model[key]["enabled"] and dim % model[key]["num_heads"]:
            raise ValueError(f"element output_dim must be divisible by {key}.num_heads")
    if model["text_encoder"]["freeze"] and model["text_encoder"]["gradient_checkpointing"]:
        raise ValueError("Gradient checkpointing requires a trainable backbone")
    top_k = c["evaluation"]["top_k"]
    if not top_k or any(type(k) is not int or k < 1 for k in top_k) or len(set(top_k)) != len(top_k):
        raise ValueError("evaluation.top_k must contain unique positive integers")
    monitors = {"validation_loss", *(f"validation_top{k}" for k in top_k)}
    if c["evaluation"]["calculate_mrr"]:
        monitors.add("validation_mrr")
    for section in (c["checkpoint"], c["training"]["early_stopping"]):
        if section["monitor"] not in monitors:
            raise ValueError(f"Unavailable validation monitor {section['monitor']}")
    device = c["training"]["device"]
    if device not in {"auto", "cpu", "mps", "cuda"} and not (
        device.startswith("cuda:") and device[5:].isascii() and device[5:].isdigit()
    ):
        raise ValueError(f"Unsupported device {device}")
    return c


def resolve(path: str | Path) -> Path:
    return (ROOT / path).resolve()


def load_config(path: str | Path = DEFAULT) -> dict:
    return validate_config(_read_yaml(resolve(path)))


def dataset_paths(config: dict) -> tuple[Path, dict[str, Path]]:
    dataset = config["dataset"]
    root = resolve(dataset["root"])
    return root / dataset["context_database"], {
        split: root / dataset[f"{split}_file"] for split in SPLITS
    }


def split_limit(config: dict, split: str) -> int | None:
    return config["dataset"][f"{split if split in ('train', 'validation') else 'test'}_limit"]
