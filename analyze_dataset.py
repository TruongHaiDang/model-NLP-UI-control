#!/usr/bin/env python3
"""Profile a unified UI grounding dataset without loading the JSONL files into RAM."""
from collections import Counter
import logging
import math

from dataset_pipeline import (
    bbox_status, digest, identifier, increment, model_signature, normalized,
    overlap_report, parser, register_example, register_key, report_counts, run,
    target_status, visibility, write_json,
)


def lengths(counts, field, value):
    if isinstance(value, str):
        increment(counts, f"{field}_characters", len(value))
        increment(counts, f"{field}_words", len(value.split()))
    else:
        increment(counts, "issues", f"invalid_{field}_type")


def profile(db, split, source, row, counts):
    if not isinstance(row, dict):
        increment(counts, "issues", "sample_not_object")
        return
    for field in ("sample_id", "group_id"):
        value = row.get(field)
        if identifier(value):
            kind = "group" if field == "group_id" else field
            register_key(db, kind, digest(value), split, source)
        else:
            increment(counts, "issues", f"invalid_{field}")
    try:
        register_key(db, "raw", digest(row), split, source)
    except (ValueError, RecursionError):
        increment(counts, "issues", "noncanonical_sample")
    lengths(counts, "query", row.get("query"))
    if normalized(row.get("query")) == "":
        increment(counts, "issues", "empty_query")
    elements = row.get("context")
    if not isinstance(elements, list):
        increment(counts, "issues", "invalid_context")
        return
    increment(counts, "context_size", len(elements))
    increment(counts, "elements", n=len(elements))
    increment(counts, "target_status", target_status(row))
    ids = Counter(e["id"] for e in elements if isinstance(e, dict) and identifier(e.get("id")))
    next_ids = set()
    exact = set()
    equivalent = set()
    for element in elements:
        if not isinstance(element, dict):
            increment(counts, "issues", "element_not_object")
            continue
        eid = element.get("id")
        if not identifier(eid):
            increment(counts, "issues", "invalid_element_id")
        elif eid in next_ids:
            increment(counts, "issues", "repeated_element_id")
        else:
            next_ids.add(eid)
        parent = element.get("parent_id")
        if parent is not None and (not identifier(parent) or parent not in ids or parent == eid):
            increment(counts, "issues", "invalid_parent")
        try:
            element_hash = digest(element)
            feature_hash = digest({k: v for k, v in element.items() if k != "id"})
            if element_hash in exact:
                increment(counts, "issues", "duplicate_element_exact")
            if feature_hash in equivalent:
                increment(counts, "issues", "duplicate_element_except_id")
            exact.add(element_hash)
            equivalent.add(feature_hash)
        except (ValueError, RecursionError):
            increment(counts, "issues", "noncanonical_element")
        for field in ("text", "label"):
            lengths(counts, field, element.get(field))
        if not any(normalized(element.get(field)) for field in ("text", "label")):
            increment(counts, "issues", "no_text_or_label")
        role = element.get("role")
        increment(counts, "role", normalized(role) or "<missing_or_invalid>")
        for field in ("clickable", "enabled"):
            value = element.get(field)
            increment(counts, field, {True: "true", False: "false"}[value] if type(value) is bool
                      else "unknown" if value is None else "invalid")
        increment(counts, "visibility", visibility(element))
        for field in ("bbox", "bbox_px"):
            increment(counts, field, bbox_status(element.get(field)))
    try:
        signature = model_signature(row)
        if signature is not None:
            register_example(db, signature, split, source)
    except (ValueError, RecursionError):
        increment(counts, "issues", "unindexable_inputs")


def summarize(histogram):
    values = sorted((int(value), count) for value, count in histogram.items())
    total = sum(count for _, count in values)
    if not total:
        return None

    def at(rank):
        for value, count in values:
            if rank <= count:
                return value
            rank -= count

    return {
        "min": values[0][0], "max": values[-1][0], "count": total,
        "mean": sum(value * count for value, count in values) / total,
        "median": (at((total + 1) // 2) + at((total + 2) // 2)) / 2,
        **{f"p{p}": at(math.ceil(p * total / 100)) for p in (90, 95, 99)},
    }


def finish(db, output, scope):
    counts = report_counts(db)
    totals = Counter()
    for split, sources in counts.items():
        samples = sum(metrics["samples_parsed"] for metrics in sources.values() if "samples_parsed" in metrics)
        for source, metrics in sources.items():
            parsed = metrics.get("samples_parsed", 0)
            totals[source] += parsed
            metrics["sample_share_in_split"] = parsed / samples if samples else None
            for name, histogram in list(metrics.items()):
                if name == "context_size" or name.endswith(("_characters", "_words")):
                    metrics[f"{name}_summary"] = summarize(histogram)
    duplicates = [
        dict(split=split, source=source, kind=kind, groups=groups, excess_samples=excess)
        for split, source, kind, groups, excess in db.execute("""
            SELECT split,source,kind,count(*),sum(n-1) FROM row_keys
            WHERE kind IN ('raw','sample_id') AND n>1 GROUP BY split,source,kind
            UNION ALL
            SELECT split,source,'same_inputs_same_target',count(*),sum(n-1)
            FROM examples WHERE n>1 GROUP BY split,source
        """)
    ]
    overall_n = sum(totals.values())
    source_totals = {source: {"samples": count, "share": count / overall_n if overall_n else None}
                     for source, count in totals.items()}
    write_json(output / "analysis.json", dict(scope=scope, by_split_and_source=counts,
                                             dataset_source_totals=source_totals, duplicates=duplicates,
                                             **overlap_report(db)))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parser(__doc__, "reports/dataset_analysis").parse_args()
    run(args, "analyze", {}, profile, finish)
