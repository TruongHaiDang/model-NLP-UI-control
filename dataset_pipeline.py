"""Shared schema, signatures and transactional JSONL processing (Python 3.10+)."""
import argparse
from collections import Counter
from contextlib import nullcontext
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import sqlite3
import unicodedata

from tqdm import tqdm

SPLITS = ("test_web", "test_mobile", "validation", "train")
FRAMES = {"mind2web": "document_root", "rico_sca": "screen_root"}
VERSION = 1


def dump(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, allow_nan=False)


def digest(value):
    return hashlib.sha256(dump(value).encode("ascii")).digest()


def normalized(value):
    return " ".join(unicodedata.normalize("NFC", value).split()) if isinstance(value, str) else ""


def identifier(value):
    return isinstance(value, str) and bool(value.strip())


def finite(value):
    return type(value) in (int, float) and abs(value) <= 1.7976931348623157e308


def bbox_status(value):
    if value is None:
        return "missing"
    if (isinstance(value, list) and len(value) == 4 and all(map(finite, value))
            and value[0] < value[2] and value[1] < value[3]):
        return "valid"
    return "invalid"


def visibility(element):
    attrs = element.get("attributes")
    if not isinstance(attrs, dict):
        return "unknown"
    explicit = attrs.get("visible-to-user")
    state = normalized(attrs.get("visibility")).lower()
    if explicit is False or state in {"gone", "invisible", "hidden"}:
        return "hidden"
    return "visible" if explicit is True or state == "visible" else "unknown"


def source_of(row):
    source = row.get("source") if isinstance(row, dict) else None
    return source if isinstance(source, str) and source in FRAMES else "unknown"


def target_status(row):
    target = row.get("target_id")
    if not identifier(target):
        return "invalid_target_id"
    match = [e for e in row["context"] if isinstance(e, dict) and e.get("id") == target]
    if not match:
        return "target_not_found"
    if len(match) > 1 and any(e != match[0] for e in match[1:]):
        return "ambiguous_target_id"
    return "valid"


def model_signature(row):
    """Ordered model inputs with local IDs represented as positions."""
    elements = row["context"]
    positions = {}
    for index, element in enumerate(elements):
        if not isinstance(element, dict) or not identifier(element.get("id")):
            return None
        positions.setdefault(element["id"], index)
    if target_status(row) != "valid" or not identifier(row.get("query")):
        return None
    features = []
    for element in elements:
        feature = {key: value for key, value in element.items() if key not in {"id", "parent_id"}}
        parent = element.get("parent_id")
        feature["parent_id"] = positions.get(parent, ["unresolved", parent]) if parent is not None and identifier(parent) else parent
        features.append(feature)
    return digest([row.get("source"), row.get("coordinate_frame"), row["query"], features]), positions[row["target_id"]]


SCHEMA = """
CREATE TABLE IF NOT EXISTS settings (value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS progress (
    split TEXT PRIMARY KEY, lines INTEGER, input_offset INTEGER,
    output_offset INTEGER, done INTEGER
);
CREATE TABLE IF NOT EXISTS counts (
    split TEXT, source TEXT, metric TEXT, category TEXT, n INTEGER,
    PRIMARY KEY (split, source, metric, category)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS examples (
    fingerprint BLOB, split TEXT, source TEXT, target INTEGER, n INTEGER,
    PRIMARY KEY (fingerprint, split, source, target)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS row_keys (
    kind TEXT, key BLOB, split TEXT, source TEXT, n INTEGER,
    PRIMARY KEY (kind, key, split, source)
) WITHOUT ROWID;
"""


def register_example(db, signature, split, source):
    key, target = signature
    db.execute("""
        INSERT INTO examples VALUES (?, ?, ?, ?, 1)
        ON CONFLICT DO UPDATE SET n = n + 1
    """, (key, split, source, target))


def register_key(db, kind, key, split, source):
    db.execute("""
        INSERT INTO row_keys VALUES (?, ?, ?, ?, 1)
        ON CONFLICT DO UPDATE SET n = n + 1
    """, (kind, key, split, source))


def overlap_report(db):
    pairs = {}
    for i, left in enumerate(SPLITS):
        for right in SPLITS[i + 1:]:
            fields = {}
            for kind in ("sample_id", "group", "raw"):
                fields[kind] = dict(db.execute("""
                    SELECT a.source, count(*) FROM row_keys a JOIN row_keys b
                    ON a.kind=b.kind AND a.key=b.key AND a.source=b.source
                    WHERE a.kind=? AND a.split=? AND b.split=? GROUP BY a.source
                """, (kind, left, right)))
            fields["same_inputs_same_target"] = dict(db.execute("""
                SELECT a.source, count(*) FROM examples a JOIN examples b
                ON a.fingerprint=b.fingerprint AND a.source=b.source AND a.target=b.target
                WHERE a.split=? AND b.split=? GROUP BY a.source
            """, (left, right)))
            pairs[f"{left}/{right}"] = fields
    conflicts = [dict(scope=split, source=source, inputs=groups, samples=rows)
                 for split, source, groups, rows in db.execute("""
        SELECT split, source, count(*), sum(rows) FROM (
            SELECT split, source, sum(n) AS rows FROM examples
            GROUP BY split, source, fingerprint HAVING min(target) != max(target)
        ) GROUP BY split, source
        UNION ALL
        SELECT 'all', source, count(*), sum(rows) FROM (
            SELECT source, sum(n) AS rows FROM examples
            GROUP BY source, fingerprint HAVING min(target) != max(target)
        ) GROUP BY source
    """)]
    return {"split_pairs": pairs, "conflicting_targets": conflicts}


def report_counts(db):
    result = {}
    for split, source, metric, category, count in db.execute(
        "SELECT * FROM counts ORDER BY split, source, metric, category"
    ):
        metrics = result.setdefault(split, {}).setdefault(source, {})
        if category == "":
            metrics[metric] = count
        else:
            metrics.setdefault(metric, {})[category] = count
    return result


def increment(counts, metric, category="", n=1):
    counts[metric, str(category)] += n


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=True, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def parser(description, output):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("--input", type=Path, default=Path("datasets/unified"))
    cli.add_argument("--output", type=Path, default=Path(output))
    cli.add_argument("--limit", type=int, help="Read at most this many physical lines per split")
    cli.add_argument("--seed", type=int, default=0, help="Recorded for reproducibility; prefix order is deterministic")
    cli.add_argument("--batch-size", type=int, default=128)
    cli.add_argument("--resume", action="store_true")
    return cli


def _fingerprint(path):
    stat = path.stat()
    return [str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def _reject_constant(value):
    # Keep non-finite numbers diagnosable by field validators.
    return float(value)


def run(args, mode, config, process, finish):
    if (args.limit is not None and args.limit < 0) or args.batch_size < 1:
        raise SystemExit("--limit must be nonnegative and --batch-size must be positive")
    input_dir, output = args.input.resolve(), args.output.resolve()
    if output == input_dir or input_dir in output.parents:
        raise SystemExit("Choose an output outside the input dataset")
    paths = {split: input_dir / f"{split}.jsonl" for split in SPLITS}
    settings = dump(dict(version=VERSION, mode=mode, limit=args.limit, seed=args.seed,
                         config=config, inputs={s: _fingerprint(p) for s, p in paths.items()}))
    if args.resume:
        if not (output / "checkpoint.sqlite3").is_file():
            raise SystemExit("Checkpoint not found in --output")
    else:
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            raise SystemExit("Output directory is occupied. Use --resume or choose a new directory.")
    with (output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("This output directory already has a running process") from None
        db = sqlite3.connect(output / "checkpoint.sqlite3")
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=FULL")
            db.executescript(SCHEMA)
            saved = db.execute("SELECT value FROM settings").fetchone()
            if saved is not None and (not args.resume or saved[0] != settings):
                raise SystemExit("Checkpoint does not match mode, inputs, limit, seed or configuration")
            if saved is None:
                with db:
                    db.execute("INSERT INTO settings VALUES (?)", (settings,))
            for split, path in paths.items():
                state = db.execute("SELECT lines,input_offset,output_offset,done FROM progress WHERE split=?",
                                   (split,)).fetchone()
                lines, offset, written, done = state or (0, 0, 0, 0)
                if done:
                    if mode == "clean" and (output / path.name).stat().st_size != written:
                        raise SystemExit(f"Committed output has changed: {path.name}")
                    continue
                destination = output / path.name
                target = (destination.open("r+b" if destination.exists() else "w+b")
                          if mode == "clean" else nullcontext())
                with path.open("rb") as stream, target as out:
                    stream.seek(offset)
                    if out is not None:
                        if out.seek(0, os.SEEK_END) < written:
                            raise SystemExit(f"Committed output is shorter than checkpoint: {destination}")
                        out.seek(written)
                        out.truncate()
                    limited = args.limit is not None
                    total = args.limit if limited else path.stat().st_size
                    logging.info("%s: starting at line %d, byte %d", split, lines, offset)
                    with tqdm(desc=split, total=total, initial=lines if limited else offset,
                              unit="line" if limited else "B", unit_scale=not limited) as bar:
                        while not done:
                            metrics = {}
                            start_lines, start_offset = lines, offset
                            with db:
                                for _ in range(args.batch_size):
                                    if limited and lines >= args.limit:
                                        done = True
                                        break
                                    data = stream.readline()
                                    if not data:
                                        done = True
                                        break
                                    lines += 1
                                    offset += len(data)
                                    try:
                                        row = json.loads(data, parse_constant=_reject_constant)
                                    except (ValueError, RecursionError):
                                        increment(metrics.setdefault("unknown", Counter()), "read_errors", "invalid_json")
                                        continue
                                    source = source_of(row)
                                    counts = metrics.setdefault(source, Counter())
                                    increment(counts, "samples_parsed")
                                    cleaned = process(db, split, source, row, counts)
                                    if out is not None and cleaned is not None:
                                        out.write(dump(cleaned).encode("ascii") + b"\n")
                                db.executemany("""
                                    INSERT INTO counts VALUES (?, ?, ?, ?, ?)
                                    ON CONFLICT DO UPDATE SET n = n + excluded.n
                                """, ((split, source, metric, category, n)
                                      for source, counts in metrics.items()
                                      for (metric, category), n in counts.items()))
                                if out is not None:
                                    out.flush()
                                    os.fsync(out.fileno())
                                    written = out.tell()
                                db.execute("REPLACE INTO progress VALUES (?, ?, ?, ?, ?)",
                                           (split, lines, offset, written, done))
                            bar.update(lines - start_lines if limited else offset - start_offset)
                logging.info("%s: finished after %d lines", split, lines)
            scope = dict(limit_per_split=args.limit, seed=args.seed, split_order=list(SPLITS),
                         lines_read=dict(db.execute("SELECT split,lines FROM progress")),
                         input_bytes_consumed=dict(db.execute("SELECT split,input_offset FROM progress")))
            finish(db, output, scope)
        finally:
            db.close()
