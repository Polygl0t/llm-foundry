"""Shared file I/O helpers."""

import json
import os
from collections.abc import Iterator


def append_jsonl(path: str | os.PathLike, record: dict, *, ensure_ascii: bool = False) -> None:
    """Serialise `record` as one JSON line and append it to the file at `path`."""
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=ensure_ascii) + "\n")


def iter_jsonl(path: str | os.PathLike) -> Iterator[dict]:
    """Yield the JSON objects in `path`, skipping blank, malformed and non-object lines.

    A missing file yields nothing, so callers can use this to resume interrupted runs.
    """
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict):
                yield record
