#!/usr/bin/env python3
"""Clean unified UI grounding JSONL with conservative, configurable rules."""
from collections import Counter
import json
import logging
from pathlib import Path
import re

from dataset_pipeline import (
    FRAMES, bbox_status, digest, dump, finite, identifier, increment, model_signature,
    normalized, overlap_report, parser, register_example, register_key, report_counts,
    run, target_status, visibility, write_json,
)

DEFAULTS = {
    "normalize_strings": True,
    "normalize_roles": True,
    "rewrite_web_query": True,
    "remove_invalid_elements": True,
    "clear_invalid_boxes": True,
    "deduplicate_elements": True,
    "deduplicate_samples": True,
    "remove_cross_split_duplicates": True,
    "drop_hidden_non_targets": False,
    "warn_context_size_above": None,
}
ROLE_MAP = {
    "a": "link", "img": "image", "select": "combobox", "textarea": "textbox",
    "label": "text", "presentation": "generic", "none": "generic",
    "edittext": "textbox", "imagebutton": "button", "button": "button",
    "spinner": "combobox", "seekbar": "slider", "imageview": "image", "textview": "text",
    "checkbox": "checkbox", "radiobutton": "radio", "switch": "switch",
}
ACTION = re.compile(r"^\[([^\]]+)\]\s*(.*?)\s*->\s*(CLICK|TYPE|SELECT)(?:\s*:\s*(.*))?$")


def rewrite(query, provenance):
    match = ACTION.fullmatch(query)
    operation = provenance.get("operation")
    if not match or not isinstance(operation, dict):
        return None
    role, description, action, value = match.groups()
    if operation.get("op") != action or not description:
        return None
    if action == "CLICK":
        return f'Click the {role} described as “{description}”' if not value else None
    if not value or normalized(operation.get("value")) != normalized(value):
        return None
    if action == "TYPE":
        return f'Type “{value}” into the {role} described as “{description}”'
    return f'Select “{value}” from the {role} described as “{description}”'


def repair_parents(elements, original_parents, counts):
    ids = {e["id"] for e in elements}
    for element in elements:
        eid = element["id"]
        parent = element["parent_id"]
        visited = {eid}
        while identifier(parent) and parent not in ids and parent not in visited:
            visited.add(parent)
            parent = original_parents.get(parent)
        if not identifier(parent) or parent == eid or parent not in ids:
            parent = None
        if parent != element["parent_id"]:
            increment(counts, "repairs", "parent_relinked_or_cleared")
        element["parent_id"] = parent
    by_id = {e["id"]: e for e in elements}
    done = set()
    for eid in by_id:
        chain = set()
        while eid is not None and eid not in done:
            chain.add(eid)
            parent = by_id[eid]["parent_id"]
            if parent in chain:
                by_id[eid]["parent_id"] = None
                increment(counts, "repairs", "parent_cycle_broken")
                break
            eid = parent
        done.update(chain)


def output_valid(row):
    source = row["source"]
    frame = row["coordinate_frame"]
    if frame.get("kind") != FRAMES[source]:
        return False
    for key in ("width", "height"):
        value = frame.get(key)
        if value is not None and (not finite(value) or value <= 0):
            return False
    ids = {e["id"] for e in row["context"]}
    if len(ids) != len(row["context"]) or row["target_id"] not in ids:
        return False
    for e in row["context"]:
        if not all(isinstance(e.get(f), str) for f in ("id", "text", "label", "role")):
            return False
        if any(e[f] is not None and type(e[f]) is not bool for f in ("clickable", "enabled")):
            return False
        if any(bbox_status(e.get(f)) == "invalid" for f in ("bbox", "bbox_px")):
            return False
        if e["parent_id"] is not None and (e["parent_id"] not in ids or e["parent_id"] == e["id"]):
            return False
        if not isinstance(e["attributes"], dict):
            return False
    return True


def clean_row(row, source, cfg, counts):
    if not isinstance(row, dict):
        return None, "sample_not_object"
    if source not in FRAMES:
        return None, "invalid_source"
    for field in ("sample_id", "group_id", "query"):
        if not identifier(row.get(field)):
            return None, f"invalid_{field}"
    if row.get("language") != "en":
        return None, "invalid_language"
    context, frame, provenance = (row.get(k) for k in ("context", "coordinate_frame", "provenance"))
    if not isinstance(context, list):
        return None, "invalid_context"
    if not isinstance(frame, dict) or frame.get("kind") != FRAMES[source]:
        return None, "invalid_coordinate_frame"
    if not isinstance(provenance, dict):
        return None, "invalid_provenance"
    status = target_status(row)
    if status != "valid":
        return None, status
    threshold = cfg["warn_context_size_above"]
    if threshold is not None and len(context) > threshold:
        increment(counts, "warnings", "large_context")
    original = {}
    elements = []
    for element in context:
        if not isinstance(element, dict) or not identifier(element.get("id")):
            if not cfg["remove_invalid_elements"]:
                return None, "invalid_element_id_or_type"
            increment(counts, "elements_removed_from_kept_samples_by_reason", "invalid_element_id_or_type")
            continue
        eid = element["id"]
        if eid in original:
            if element != original[eid] or not cfg["deduplicate_elements"]:
                return None, "duplicate_element_id"
            increment(counts, "elements_removed_from_kept_samples_by_reason", "identical_element_same_id")
            continue
        original[eid] = element
        visible = visibility(element)
        if visible == "hidden":
            if eid == row["target_id"]:
                increment(counts, "warnings", "hidden_target_retained")
            elif cfg["drop_hidden_non_targets"]:
                increment(counts, "elements_removed_from_kept_samples_by_reason", "explicitly_hidden")
                continue
        fixed = dict(element)
        for field in ("text", "label"):
            value = fixed.get(field)
            fixed[field] = (normalized(value) if cfg["normalize_strings"] else value) if isinstance(value, str) else ""
            if fixed[field] != value:
                increment(counts, "repairs", f"{field}_normalized_or_defaulted")
        role = fixed.get("role")
        if not identifier(role):
            fixed["role"] = "generic"
        elif cfg["normalize_roles"]:
            canonical = normalized(role).lower()
            suffix = canonical.rsplit(".", 1)[-1] if source == "rico_sca" else canonical
            fixed["role"] = ROLE_MAP.get(suffix, canonical)
        if fixed["role"] != role:
            increment(counts, "repairs", "role_normalized_or_defaulted")
        for field in ("clickable", "enabled"):
            val = fixed.get(field)
            fixed[field] = val if type(val) is bool else None
            if val is not None and type(val) is not bool:
                increment(counts, "repairs", f"invalid_{field}_cleared")
        for field in ("bbox", "bbox_px"):
            fixed[field] = fixed.get(field)
            if bbox_status(fixed[field]) == "invalid":
                if not cfg["clear_invalid_boxes"]:
                    return None, f"invalid_{field}"
                fixed[field] = None
                increment(counts, "repairs", f"invalid_{field}_cleared")
        fixed.setdefault("parent_id", None)
        if not isinstance(fixed.get("attributes"), dict):
            fixed["attributes"] = {}
            increment(counts, "repairs", "invalid_attributes_defaulted")
        elements.append(fixed)
    repair_parents(elements, {eid: e.get("parent_id") for eid, e in original.items()}, counts)
    frame = dict(frame)
    for field in ("width", "height"):
        value = frame.get(field)
        frame[field] = value
        if value is not None and (not finite(value) or value <= 0):
            frame[field] = None
            increment(counts, "repairs", f"invalid_frame_{field}_cleared")
    query = normalized(row["query"]) if cfg["normalize_strings"] else row["query"]
    if query != row["query"]:
        increment(counts, "repairs", "query_normalized")
    cleaned = dict(row, query=query, context=elements, coordinate_frame=frame)
    if source == "mind2web" and cfg["rewrite_web_query"]:
        rewritten = rewrite(query, provenance)
        if rewritten is None:
            increment(counts, "warnings", "web_query_retained")
        else:
            cleaned["provenance"] = dict(provenance, original_query=row["query"])
            cleaned["query"] = rewritten
            increment(counts, "repairs", "web_query_rewritten")
    if not output_valid(cleaned):
        return None, "output_schema_invalid"
    return cleaned, None


def process_row(db, split, source, row, counts, cfg):
    context = row.get("context") if isinstance(row, dict) else None
    before = len(context) if isinstance(context, list) else 0
    increment(counts, "elements_before", n=before)
    changes = Counter()
    try:
        cleaned, reason = clean_row(row, source, cfg, changes)
    except RecursionError:
        cleaned, reason = None, "excessive_nesting"
    counts.update({key: value for key, value in changes.items() if key[0] == "warnings"})
    raw_signature = None
    if cleaned is not None:
        try:
            # Verify preserved extra fields before altering indexes or output.
            dump(cleaned)
            signature = model_signature(cleaned)
        except (ValueError, RecursionError):
            reason = "non_json_output"
        if reason is None and cfg["remove_cross_split_duplicates"]:
            try:
                raw_signature = model_signature(row)
            except (ValueError, RecursionError):
                increment(counts, "warnings", "unindexable_raw_inputs")
    if cleaned is not None and reason is None:
        fingerprint, target = signature
        same_target = db.execute("""
            SELECT split FROM examples WHERE fingerprint=? AND source=? AND target=?
        """, (fingerprint, source, target)).fetchall()
        identical_id = db.execute("""
            SELECT split FROM row_keys WHERE kind='sample_id' AND key=? AND source=?
        """, (digest(cleaned["sample_id"]), source)).fetchall()
        raw_cross_split = raw_signature is not None and db.execute("""
            SELECT 1 FROM row_keys WHERE kind='raw_input_target' AND key=? AND source=? AND split<>?
        """, (digest([raw_signature[0].hex(), raw_signature[1]]), source, split)).fetchone()
        if cfg["remove_cross_split_duplicates"] and (
            raw_cross_split or any(s != split for (s,) in same_target)
        ):
            reason = "cross_split_duplicate"
        elif any(s == split for (s,) in identical_id):
            reason = "duplicate_sample_id"
        elif cfg["deduplicate_samples"] and (split,) in same_target:
            reason = "duplicate_sample"
        elif identical_id:
            increment(counts, "warnings", "cross_split_sample_id_collision")
        if reason is None:
            register_example(db, signature, split, source)
            if raw_signature is not None:
                register_key(db, "raw_input_target", digest([raw_signature[0].hex(), raw_signature[1]]), split, source)
            register_key(db, "sample_id", digest(cleaned["sample_id"]), split, source)
            register_key(db, "group", digest(cleaned["group_id"]), split, source)
    if reason is not None:
        increment(counts, "samples_removed", reason)
        increment(counts, "elements_removed_with_sample", reason, before)
        return None
    counts.update({key: value for key, value in changes.items() if key[0] != "warnings"})
    after = len(cleaned["context"])
    increment(counts, "samples_after")
    increment(counts, "elements_after", n=after)
    increment(counts, "elements_removed_from_kept_samples", n=before - after)
    return cleaned


def finish(db, output, scope, cfg, source_metadata):
    counts = report_counts(db)
    for sources in counts.values():
        for metrics in sources.values():
            bad_json = metrics.get("read_errors", {}).get("invalid_json", 0)
            metrics["samples_before"] = metrics.get("samples_parsed", 0) + bad_json
            removed = metrics.setdefault("samples_removed", {})
            if bad_json:
                removed["invalid_json"] = bad_json
            metrics["samples_removed_total"] = sum(removed.values())
            metrics.setdefault("samples_after", 0)
            metrics.setdefault("elements_before", 0)
            metrics.setdefault("elements_after", 0)
            metrics["elements_removed_total"] = metrics["elements_before"] - metrics["elements_after"]
    write_json(output / "statistics.json", dict(scope=scope, by_split_and_source=counts,
                                                **overlap_report(db)))
    metadata = dict(source_metadata, schema_version=1, language="en", cleaning_rules=cfg,
                    scope=scope, web_query="Rule-based English instructions when supported; original kept in provenance")
    metadata.pop("group_counts", None)
    metadata["group_counts"] = dict(db.execute(
        "SELECT split,count(*) FROM row_keys WHERE kind='group' GROUP BY split"
    ))
    write_json(output / "metadata.json", metadata)


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cli = parser(__doc__, "datasets/cleaned")
    cli.add_argument("--config", type=Path, help="JSON object overriding defaults")
    args = cli.parse_args()
    cfg = DEFAULTS.copy()
    if args.config:
        overrides = json.loads(args.config.read_text(encoding="utf-8"))
        if not isinstance(overrides, dict) or overrides.keys() - cfg.keys():
            cli.error("Configuration must be an object containing only known keys")
        cfg.update(overrides)
    if any(type(cfg[k]) is not bool for k, default in DEFAULTS.items() if type(default) is bool):
        cli.error("Expected JSON booleans for rule switches")
    size = cfg["warn_context_size_above"]
    if size is not None and (type(size) is not int or size < 1):
        cli.error("warn_context_size_above must be null or a positive integer")
    metadata_file = args.input / "metadata.json"
    metadata = json.loads(metadata_file.read_text(encoding="utf-8")) if metadata_file.exists() else {}
    run(args, "clean", dict(rules=cfg, input_metadata=metadata),
        lambda db, split, source, row, counts: process_row(db, split, source, row, counts, cfg),
        lambda db, output, scope: finish(db, output, scope, cfg, metadata))


if __name__ == "__main__":
    main()
