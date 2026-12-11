import json
import math
import os
from collections import OrderedDict
from pathlib import Path

from torch.utils.data import Dataset

from data.indexing import connect, mmap_index, sample_name, RECORD
from data.tokenizer import element_text, encode

FLOAT32_MAX = 3.4028234663852886e38


def bbox_features(raw) -> tuple[list[float], bool]:
    if isinstance(raw, (list, tuple)) and len(raw) == 4:
        if all(type(x) in (int, float) and -FLOAT32_MAX <= x <= FLOAT32_MAX for x in raw):
            x1, y1, x2, y2 = map(float, raw)
            width, height = x2 - x1, y2 - y1
            if all(math.isfinite(x) for x in (width, height)) and (
                0 <= width <= FLOAT32_MAX and 0 <= height <= FLOAT32_MAX
            ):
                return [x1, y1, x2, y2, width, height], True
    return [0.0] * 6, False


def boolean_id(value) -> int:
    return 3 if value is True else 2 if value is False else 1


def prepare_context(elements: list, tokenizer, dataset: dict, roles: dict, use_text: bool) -> dict:
    if not isinstance(elements, list) or not elements:
        raise ValueError("Expected a nonempty context")
    n = len(elements)
    maximum = dataset["max_elements"]
    if maximum is not None and n > maximum:
        raise ValueError(f"{n} elements exceed dataset.max_elements={maximum}")
    ids = [element["id"] for element in elements]
    if any(type(eid) not in (str, int) or not str(eid) for eid in ids):
        raise ValueError("Invalid element ID")
    ids = list(map(str, ids))
    positions = {eid: i for i, eid in enumerate(ids)}
    if len(positions) != n:
        raise ValueError("Duplicate element IDs")
    tokens = None
    truncated = 0
    if use_text:
        tokens = []
        for start in range(0, n, 128):
            texts = [element_text(e, dataset["sanitize_html"]) for e in elements[start:start + 128]]
            chunk, count = encode(tokenizer, texts, dataset["max_element_tokens"])
            tokens.extend(chunk)
            truncated += count
    boxes, valid = zip(*(bbox_features(e.get("bbox")) for e in elements))
    return {
        "element_ids": ids, "positions": positions, "element_tokens": tokens,
        "element_truncated": truncated, "element_bbox": boxes, "element_bbox_mask": valid,
        "element_roles": [roles.get(e["role"], 1) if isinstance(e.get("role"), str) else 1 for e in elements],
        "element_clickable": [boolean_id(e.get("clickable")) for e in elements],
        "element_enabled": [boolean_id(e.get("enabled")) for e in elements],
        "element_parent_index": [positions.get(str(e.get("parent_id")), -1)
                                 if e.get("parent_id") is not None else -1 for e in elements],
    }


def prepare_sample(sample: dict, context: dict, tokenizer, config: dict, *, supervised=True) -> dict:
    query = sample["query"]
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Expected a nonempty query")
    tokens, truncated = encode(tokenizer, [query], config["max_query_tokens"])
    result = {
        **context, "query_tokens": tokens[0], "query_truncated": truncated,
        "metadata": {key: sample.get(key) for key in ("sample_id", "context_id", "source", "language")},
    }
    if supervised:
        target = sample["target_id"]
        if type(target) not in (str, int) or str(target) not in context["positions"]:
            raise ValueError(f"Unknown target ID {target!r}")
        result["target_index"] = context["positions"][str(target)]
    return result


class GroundingDataset(Dataset):
    def __init__(self, samples: Path, database: Path, index: Path, tokenizer, config: dict, roles: dict):
        self.samples, self.database, self.index_path = samples, database, index
        self.tokenizer, self.roles = tokenizer, roles
        self.config = config["dataset"]
        self.use_text = config["model"]["features"]["text"]
        self.count = index.stat().st_size // RECORD.size
        if not self.count:
            raise ValueError(f"No samples in {samples}")
        self.pid = None
        self.db = self.stream = self.index = None
        self.cache = OrderedDict()

    def __len__(self):
        return self.count

    def __getstate__(self):
        return dict(vars(self), pid=None, db=None, stream=None, index=None, cache=OrderedDict())

    def close(self):
        for resource in (self.db, self.stream):
            if resource is not None:
                resource.close()
        self.db = self.stream = self.index = None
        self.pid = None
        self.cache.clear()

    def __getitem__(self, index: int) -> dict:
        if not 0 <= index < self.count:
            raise IndexError(index)
        if self.pid != os.getpid():
            self.close()
            self.db = connect(self.database)
            self.stream = self.samples.open("rb")
            self.index = mmap_index(self.index_path)
            self.pid = os.getpid()
        offset, size = map(int, self.index[index])
        self.stream.seek(offset)
        sample = json.loads(self.stream.readline())
        cid = sample.get("context_id")
        try:
            maximum = self.config["max_elements"]
            if maximum is not None and size > maximum:
                raise ValueError(f"{size} elements exceed dataset.max_elements={maximum}")
            if cid not in self.cache:
                row = self.db.execute("SELECT payload FROM contexts WHERE context_id = ?", (cid,)).fetchone()
                if row is None:
                    raise ValueError("Missing context")
                elements = json.loads(row[0])["context"]
                if len(elements) != size:
                    raise ValueError("Context size differs from the index or SQLite element_count")
                context = prepare_context(elements, self.tokenizer, self.config, self.roles, self.use_text)
                if self.config["context_cache_size"]:
                    self.cache[cid] = context
                    if len(self.cache) > self.config["context_cache_size"]:
                        self.cache.popitem(last=False)
            else:
                context = self.cache[cid]
                self.cache.move_to_end(cid)
            return prepare_sample(sample, context, self.tokenizer, self.config)
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise ValueError(f"Invalid {sample_name(sample)}: {error}") from error
