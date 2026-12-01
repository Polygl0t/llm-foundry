"""Shared file I/O helpers."""

import json
import os


def append_jsonl(path: str | os.PathLike, record: dict, *, ensure_ascii: bool = False) -> None:
    """Serialise `record` as one JSON line and append it to the file at `path`."""
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=ensure_ascii) + "\n")
