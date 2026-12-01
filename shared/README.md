# Shared Utilities

This folder contains utility modules shared across the major pipeline folders.

## Modules

| Module                                   | Provides        | Notes                                                             |
|------------------------------------------|-----------------|-------------------------------------------------------------------|
| [`dataset_loader.py`](dataset_loader.py) | `DatasetLoader` | Loads `.jsonl`/`.json`/`.parquet`/`.txt`/`.csv` files, directories, or HuggingFace Hub datasets (`load_rows()` returns a list of dicts). |
| [`logging.py`](logging.py)               | `get_logger`    | Creates a logger with a consistent format.                        |
| [`save_dataset.py`](save_dataset.py)     | `save_dataset`  | Saves a dataset to disk, splitting into token-counted chunks.     |
| [`files.py`](files.py) | `list_matching_files`, `infer_file_features` | Glob file listing and feature inference from parquet/jsonl shards. |
| [`metadata.py`](metadata.py) | `read_metadata`, `write_metadata`, `save_metadata`, `initialize_or_load_metadata` | Helpers for reading and writing `.metadata` files (`save_metadata(dir, **kv)` writes `<dir>/.metadata` and returns its path). |
| [`io.py`](io.py) | `append_jsonl` | Appends one JSON record as a line to a JSONL file. |
| [`triton_cache.py`](triton_cache.py) | `setup_triton_cache` | Per-rank Triton cache directory (uses `TRITON_CACHE_DIR` as-is if set, otherwise job-scoped) with stale-file cleanup. |

## Usage

Each pipeline folder re-exports these utilities from its own `utils.py`, so the existing `from utils import ...` imports keep working.

```python
from shared.dataset_loader import DatasetLoader
from shared.logging import get_logger
from shared.save_dataset import save_dataset
from shared.triton_cache import setup_triton_cache
```

Local `utils.py` files add the repository root to `sys.path` (by walking up to `pyproject.toml`) before importing from `shared`, since the project is not installed as a Python package (for now).

## Adding new shared utilities

1. Put the function/class in a new or existing module in this folder.
2. Re-export it from the relevant local `utils.py` files.
3. Update this README's module table.
