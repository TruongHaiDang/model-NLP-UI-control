"""Stream dataset statistics for a prefix of each split or the full dataset."""
import argparse
import json
import math
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing

from data.dataset import bbox_features
from data.indexing import connect, records
from data.tokenizer import MARKUP, element_text, load_tokenizer
from utils.config import DEFAULT, dataset_paths, load_config, resolve
from utils.logging import write_json


def histogram(counter: Counter) -> dict:
    size = sum(counter.values())
    if not size:
        return {"count": 0, "distribution": {}}
    pairs = sorted(counter.items())

    def percentile(q: float):
        index = (size - 1) * q

        def at(rank: int):
            remaining = rank
            for value, count in pairs:
                remaining -= count
                if remaining < 0:
                    return value

        lo, hi = math.floor(index), math.ceil(index)
        return at(lo) + (at(hi) - at(lo)) * (index - lo)

    return {
        "count": size, "min": pairs[0][0], "max": pairs[-1][0],
        "mean": sum(value * count for value, count in pairs) / size,
        **{name: percentile(q) for name, q in (("median", .5), ("p90", .9), ("p95", .95), ("p99", .99))},
        "distribution": dict(pairs),
    }


def blank(value) -> bool:
    return not isinstance(value, str) or not value.strip()


def tristate(value) -> str:
    return "true" if value is True else "false" if value is False else "null_or_other"


def count_lengths(tokenizer, texts, output):
    if texts:
        ids = tokenizer(texts, truncation=False, return_attention_mask=False, verbose=False)["input_ids"]
        output.update(map(len, ids))


class ContextStatistics:
    def __init__(self, tokenizer, sanitize):
        self.tokenizer, self.sanitize = tokenizer, sanitize
        self.sizes, self.lengths, self.roles = Counter(), Counter(), Counter()
        self.clickable, self.enabled, self.counts = Counter(), Counter(), Counter()

    def add(self, elements, ids):
        self.sizes[len(elements)] += 1
        texts = []
        for item in elements:
            text, label = item.get("text"), item.get("label")
            parent = item.get("parent_id")
            self.counts["elements"] += 1
            self.counts["missing_bbox"] += item.get("bbox") is None
            self.counts["malformed_bbox"] += item.get("bbox") is not None and not bbox_features(item["bbox"])[1]
            self.counts["empty_text"] += blank(text)
            self.counts["empty_label"] += blank(label)
            self.counts["empty_text_and_label"] += blank(text) and blank(label)
            self.counts["missing_parent_references"] += parent is not None and str(parent) not in ids
            self.counts["raw_html"] += isinstance(text, str) and bool(MARKUP.search(text))
            self.roles[str(item.get("role") or "<unknown>")] += 1
            self.clickable[tristate(item.get("clickable"))] += 1
            self.enabled[tristate(item.get("enabled"))] += 1
            texts.append(element_text(item, self.sanitize))
            if len(texts) == 128:
                count_lengths(self.tokenizer, texts, self.lengths)
                texts.clear()
        count_lengths(self.tokenizer, texts, self.lengths)

    def report(self):
        n = self.counts["elements"]
        return {
            "unique_contexts": sum(self.sizes.values()), "context_sizes": histogram(self.sizes),
            "element_text_token_lengths": histogram(self.lengths), "role_frequencies": dict(self.roles),
            "clickable": dict(self.clickable), "enabled": dict(self.enabled),
            **self.counts,
            **{key + "_ratio": self.counts[key] / n if n else None for key in (
                "missing_bbox", "malformed_bbox", "empty_text", "empty_label", "empty_text_and_label", "raw_html",
            )},
        }


def inspect(config, limit):
    database, paths = dataset_paths(config)
    tokenizer = load_tokenizer(config["model"]["text_encoder"]["name"])
    sanitize = config["dataset"]["sanitize_html"]
    result = {"sample_limit_per_split": limit, "splits": {}}
    overall = ContextStatistics(tokenizer, sanitize)
    with tempfile.TemporaryDirectory() as directory, closing(connect(database)) as db:
        with closing(sqlite3.connect(f"{directory}/seen.sqlite")) as seen:
            seen.execute("CREATE TABLE unique_ids (scope TEXT, id TEXT, PRIMARY KEY(scope, id)) WITHOUT ROWID")
            for split, path in paths.items():
                statistics = ContextStatistics(tokenizer, sanitize)
                counts = dict.fromkeys(("samples", "missing_context_references", "invalid_target_references",
                                        "malformed_context_references", "invalid_queries"), 0)
                query_lengths, queries = Counter(), []
                # Consecutive samples often share a context. Retain only the most recent one.
                previous, ids, status = object(), set(), None
                for _, sample in records(path, limit):
                    counts["samples"] += 1
                    query = sample.get("query")
                    if blank(query):
                        counts["invalid_queries"] += 1
                    else:
                        queries.append(query)
                        if len(queries) == 128:
                            count_lengths(tokenizer, queries, query_lengths)
                            queries.clear()
                    cid = sample.get("context_id")
                    if cid != previous:
                        previous = cid
                        row = db.execute("SELECT payload FROM contexts WHERE context_id = ?", (cid,)).fetchone() if isinstance(cid, str) else None
                        ids, status = set(), "missing_context_references"
                        if row:
                            status = "malformed_context_references"
                            try:
                                elements = json.loads(row[0])["context"]
                                ids = {str(e["id"]) for e in elements}
                                if elements and len(ids) == len(elements):
                                    status = None
                            except (ValueError, KeyError, TypeError):
                                pass
                            if status is None:
                                for scope, stats in ((split, statistics), ("all", overall)):
                                    if seen.execute("INSERT OR IGNORE INTO unique_ids VALUES (?, ?)", (scope, cid)).rowcount:
                                        stats.add(elements, ids)
                    if status is not None:
                        counts[status] += 1
                    elif str(sample.get("target_id")) not in ids or sample.get("target_id") is None:
                        counts["invalid_target_references"] += 1
                count_lengths(tokenizer, queries, query_lengths)
                result["splits"][split] = {
                    **counts, "query_token_lengths": histogram(query_lengths), **statistics.report(),
                }
    result["all_contexts"] = overall.report()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--limit", type=int, help="Maximum JSONL records per split")
    mode.add_argument("--full", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    config = load_config(args.config)
    limit = None if args.full else args.limit or config["inspection"]["sample_limit"]
    output = resolve(args.output or config["inspection"]["output"])
    write_json(output, inspect(config, limit))
    print(output)


if __name__ == "__main__":
    main()
