"""Deterministic artifacts and transactional event storage."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import sqlite3
from pathlib import Path


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def config_hash(config):
    return hashlib.sha256(canonical(config.model_dump()).encode()).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def environment():
    packages = {}
    for name in [
        "footfall-lab",
        "numpy",
        "opencv-python",
        "torch",
        "torchvision",
        "ultralytics",
        "scipy",
        "fastapi",
        "onnxruntime",
    ]:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {
        "python": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "packages": packages,
    }


class EventStore:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS events (event_id TEXT PRIMARY KEY, payload TEXT NOT NULL)"
        )
        self.db.commit()

    def append(self, events):
        with self.db:
            self.db.executemany(
                "INSERT OR IGNORE INTO events VALUES (?, ?)",
                [(e.event_id, canonical(e.model_dump())) for e in events],
            )

    def close(self):
        self.db.close()


def code_hash():
    package = Path(__file__).parent
    files = {str(p.relative_to(package)): file_hash(p) for p in sorted(package.glob("*.py"))}
    return hashlib.sha256(canonical(files).encode()).hexdigest()
