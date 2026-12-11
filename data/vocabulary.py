import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from data.indexing import connect, fingerprint, records, sample_name
from utils.files import atomic_write

PAD, UNKNOWN = 0, 1


def role_vocabulary(train: Path, database: Path, path: Path, limit: int | None) -> dict:
    signature = fingerprint(train, database, limit=limit)
    if path.exists():
        cached = json.loads(path.read_text())
        if cached.get("signature") == signature:
            return validate_roles(cached["roles"])
    roles = set()
    with tempfile.TemporaryDirectory() as temp, closing(connect(database)) as db:
        with closing(sqlite3.connect(Path(temp) / "seen.sqlite")) as seen:
            seen.execute("CREATE TABLE seen (id TEXT PRIMARY KEY) WITHOUT ROWID")
            for _, sample in records(train, limit):
                cid = sample.get("context_id")
                if not isinstance(cid, str) or not cid:
                    raise ValueError(f"Invalid context ID for {sample_name(sample)}")
                if not seen.execute("INSERT OR IGNORE INTO seen VALUES (?)", (cid,)).rowcount:
                    continue
                row = db.execute("SELECT payload FROM contexts WHERE context_id = ?", (cid,)).fetchone()
                if row is None:
                    raise ValueError(f"Missing context for {sample_name(sample)}")
                try:
                    for element in json.loads(row[0])["context"]:
                        role = element.get("role")
                        if isinstance(role, str) and role:
                            roles.add(role)
                except (ValueError, KeyError, TypeError, AttributeError) as error:
                    raise ValueError(f"Invalid payload for {sample_name(sample)}: {error}") from error
    vocabulary = {role: number for number, role in enumerate(sorted(roles), start=2)}
    atomic_write(path, lambda stream: stream.write(
        json.dumps({"signature": signature, "roles": vocabulary}, ensure_ascii=False).encode()
    ))
    return vocabulary


def validate_roles(roles: dict) -> dict:
    if not isinstance(roles, dict) or any(
        not isinstance(role, str) or not role or type(i) is not int for role, i in roles.items()
    ) or sorted(roles.values()) != list(range(2, len(roles) + 2)):
        raise ValueError("Role vocabulary must have consecutive IDs starting at 2")
    return roles
