"""Persistent, memory-mapped offset and context-size index."""
import hashlib
import json
import os
import sqlite3
import struct
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np

RECORD = struct.Struct("<QQ")


def connect(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def fingerprint(*paths: Path, limit: int | None) -> str:
    files = [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in paths]
    return hashlib.sha256(json.dumps([1, files, limit]).encode()).hexdigest()


def records(path: Path, limit: int | None = None):
    with path.open("rb") as stream:
        count = 0
        while limit is None or count < limit:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.strip():
                continue
            try:
                sample = json.loads(line)
                if not isinstance(sample, dict):
                    raise ValueError("Expected a JSON object")
            except ValueError as error:
                raise ValueError(f"{path} at byte {offset}: {error}") from error
            count += 1
            yield offset, sample


def sample_name(sample: dict) -> str:
    return f"sample_id={sample.get('sample_id')!r}, context_id={sample.get('context_id')!r}"


def build_index(path: Path, database: Path, directory: Path, limit: int | None) -> Path:
    signature = fingerprint(path, database, limit=limit)
    index = directory / f"{path.stem}-{signature}.bin"
    if index.exists():
        return index
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            with closing(connect(database)) as db:
                for offset, sample in records(path, limit):
                    cid = sample.get("context_id")
                    if not isinstance(cid, str) or not cid:
                        raise ValueError(f"Invalid context ID for {sample_name(sample)}")
                    row = db.execute(
                        "SELECT element_count FROM contexts WHERE context_id = ?",
                        (cid,),
                    ).fetchone()
                    if not row or type(row[0]) is not int or row[0] < 1:
                        raise ValueError(f"Missing or empty context for {sample_name(sample)}")
                    stream.write(RECORD.pack(offset, row[0]))
            stream.close()
            os.replace(temporary, index)
        finally:
            temporary.unlink(missing_ok=True)
    return index


def mmap_index(path: Path) -> np.memmap:
    return np.memmap(path, dtype="<u8", mode="r", shape=(path.stat().st_size // RECORD.size, 2))
