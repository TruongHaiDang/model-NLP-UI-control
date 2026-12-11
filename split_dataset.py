#!/usr/bin/env python3

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path
from collections import Counter

from tqdm import tqdm


SPLITS = (
    "train",
    "validation",
    "test_web",
    "test_mobile",
)


def serialize(data):
    return json.dumps(
        data,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def create_context(row):
    context = {
        "source": row["source"],
        "coordinate_frame": row["coordinate_frame"],
        "context": row["context"],
    }

    payload = serialize(context)

    context_id = hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()

    return context_id, payload


def init_database(path):
    db = sqlite3.connect(path)

    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")

    db.execute("""
        CREATE TABLE IF NOT EXISTS contexts (
            context_id TEXT PRIMARY KEY,
            payload TEXT NOT NULL,
            element_count INTEGER NOT NULL
        ) WITHOUT ROWID
    """)

    db.commit()

    return db


def process_split(db, input_path, output_path, limit):
    stats = Counter()

    with (
        input_path.open("r", encoding="utf-8") as src,
        output_path.open("w", encoding="utf-8") as dst,
        tqdm(
            total=input_path.stat().st_size,
            desc=input_path.stem,
            unit="B",
            unit_scale=True,
        ) as progress,
    ):
        for index, line in enumerate(src):
            if limit is not None and index >= limit:
                break

            progress.update(len(line.encode("utf-8")))

            row = json.loads(line)

            elements = row["context"]
            target_id = row["target_id"]

            if not any(e["id"] == target_id for e in elements):
                raise ValueError(
                    f"Invalid target: {row['sample_id']}"
                )

            context_id, payload = create_context(row)

            cursor = db.execute("""
                INSERT OR IGNORE INTO contexts
                (context_id, payload, element_count)
                VALUES (?, ?, ?)
            """, (
                context_id,
                payload,
                len(elements),
            ))

            if cursor.rowcount == 1:
                stats["new_contexts"] += 1
                stats["unique_elements"] += len(elements)
            else:
                stats["reused_contexts"] += 1

            sample = {
                key: value
                for key, value in row.items()
                if key not in ("context", "coordinate_frame")
            }

            sample["context_id"] = context_id

            dst.write(serialize(sample) + "\n")

            stats["samples"] += 1
            stats["original_elements"] += len(elements)

            if stats["samples"] % 1000 == 0:
                db.commit()

        db.commit()

    return dict(stats)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("datasets/cleaned"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("datasets/final"),
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum samples per split",
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    for split in SPLITS:
        path = args.input / f"{split}.jsonl"

        if not path.is_file():
            raise FileNotFoundError(path)

    if args.output.exists():
        raise FileExistsError(
            f"Output already exists: {args.output}"
        )

    args.output.mkdir(parents=True)

    db = init_database(
        args.output / "contexts.sqlite"
    )

    statistics = {}

    try:
        for split in SPLITS:
            statistics[split] = process_split(
                db,
                args.input / f"{split}.jsonl",
                args.output / f"{split}.jsonl",
                args.limit,
            )

        unique_contexts, unique_elements = db.execute("""
            SELECT COUNT(*), COALESCE(SUM(element_count), 0)
            FROM contexts
        """).fetchone()

        total_samples = sum(
            s["samples"] for s in statistics.values()
        )

        statistics["overall"] = {
            "total_samples": total_samples,
            "unique_contexts": unique_contexts,
            "unique_elements": unique_elements,
            "reused_contexts": total_samples - unique_contexts,
            "context_reduction_ratio": (
                1 - unique_contexts / total_samples
                if total_samples else 0
            ),
        }

        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    finally:
        db.close()

    metadata_path = args.input / "metadata.json"

    metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_path.exists()
        else {}
    )

    metadata.update({
        "schema_version": 2,
        "context_storage": "contexts.sqlite",
        "context_id_algorithm": "sha256",
        "context_hash_fields": [
            "source",
            "coordinate_frame",
            "context",
        ],
        "sample_limit_per_split": args.limit,
    })

    for filename, data in (
        ("metadata.json", metadata),
        ("statistics.json", statistics),
    ):
        (args.output / filename).write_text(
            json.dumps(data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    print(json.dumps(statistics, indent=2))


if __name__ == "__main__":
    main()