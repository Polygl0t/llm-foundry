"""On-disk contract for prebuilt datasets, shared by the alignment and distributed pipelines.

A prebuilt dataset is the `<root>/train` + `<root>/validation` pair produced by materialising
a `datasets.Dataset` with `Dataset.save_to_disk`, so training jobs memory-map Arrow instead of
rebuilding it from raw shards on every rank:

    <root>/
        train/          # output of Dataset.save_to_disk()
        validation/     # output of Dataset.save_to_disk()
        .metadata       # build provenance, written by the builder
"""

import os
import shutil

import datasets

from shared.metadata import save_metadata

PREBUILT_TRAIN_SUBDIR = "train"
PREBUILT_VAL_SUBDIR = "validation"

# Files `Dataset.save_to_disk()` leaves behind, enough for a cheap "is this a
# prebuilt dataset?" check before attempting to load.
_PREBUILT_REQUIRED_FILES = ("dataset_info.json", "state.json")


def is_prebuilt_dataset(path):
    """Whether `path` looks like a dataset materialised with `Dataset.save_to_disk`."""
    if not path:
        return False

    path = os.path.abspath(os.fspath(path))
    if not os.path.isdir(path):
        return False

    return all(os.path.isfile(os.path.join(path, name)) for name in _PREBUILT_REQUIRED_FILES)


def resolve_prebuilt_dataset(
    root, *, train_subdir=PREBUILT_TRAIN_SUBDIR, val_subdir=PREBUILT_VAL_SUBDIR
):
    """Return the `(train, validation)` directories inside `root`.

    Args:
        root: The prebuilt root. `None` (or an empty string) means "no prebuilt
            dataset": the caller then builds from the raw shards instead.
        train_subdir: Name of the training subdirectory.
        val_subdir: Name of the validation subdirectory.

    Returns:
        `(train_path, val_path)`, or None when `root` is not set.

    Raises:
        ValueError: If `root` is set but does not hold a materialised dataset pair.
            Failing loudly keeps a typo from silently triggering an expensive
            rebuild from the raw shards.
    """
    if not root:
        return None

    root = os.path.abspath(os.fspath(root))
    train_path = os.path.join(root, train_subdir)
    val_path = os.path.join(root, val_subdir)

    if not is_prebuilt_dataset(train_path) or not is_prebuilt_dataset(val_path):
        raise ValueError(
            f"`prebuilt_dataset_dir` is set to '{root}', but it does not hold a prebuilt "
            f"dataset. Expected both '{train_path}' and '{val_path}' to exist. Build it "
            "with the matching `prebuilt_dataset.py` builder, or unset `prebuilt_dataset_dir` "
            "to build from the raw shards."
        )

    return train_path, val_path


def load_dataset_from_disk(path, *, validate_column=None):
    """Read a dataset materialised with `save_dataset_to_disk`.

    Args:
        path: Directory holding the output of `Dataset.save_to_disk()`.
        validate_column: Optional column that must be present (e.g. `input_ids`).

    Returns:
        The loaded `datasets.Dataset`.

    Raises:
        FileNotFoundError: If `path` is not an existing directory.
        ValueError: If `path` holds multiple splits (one split per path is expected)
            or is missing `validate_column`.
    """
    path = os.path.abspath(os.fspath(path))
    if not os.path.isdir(path):
        raise FileNotFoundError(f"Prebuilt dataset directory not found: '{path}'")

    dataset = datasets.load_from_disk(path)

    if isinstance(dataset, datasets.DatasetDict):
        raise ValueError(
            f"'{path}' contains multiple splits ({list(dataset)}); expected a single "
            "dataset. Point at a split directory instead (e.g. '<root>/train')."
        )

    if validate_column is not None and validate_column not in dataset.column_names:
        raise ValueError(
            f"'{path}' is missing the required column '{validate_column}'. "
            f"Found: {dataset.column_names}."
        )

    return dataset


def save_dataset_to_disk(dataset, output_dir, *, metadata=None, overwrite=False):
    """Materialise a dataset into `output_dir` via `Dataset.save_to_disk`.

    The writing half of the contract, for the builder scripts that produce the
    `<root>/train` + `<root>/validation` pair read back by `load_dataset_from_disk`.

    Args:
        dataset: HuggingFace `Dataset` (or `DatasetDict`) to materialise.
        output_dir: Destination directory.
        metadata: Optional flat mapping of key/value pairs written to
            `<output_dir>/.metadata` for provenance.
        overwrite: Remove an existing `output_dir` first. Without this, an existing
            directory is an error rather than being silently replaced.

    Returns:
        The absolute path that was written.

    Raises:
        FileExistsError: If `output_dir` exists and `overwrite` is False.
    """
    output_dir = os.path.abspath(os.fspath(output_dir))

    if os.path.exists(output_dir):
        if not overwrite:
            raise FileExistsError(
                f"'{output_dir}' already exists. Pass overwrite=True to replace it."
            )
        shutil.rmtree(output_dir)

    dataset.save_to_disk(output_dir)

    if metadata:
        save_metadata(output_dir, **metadata)

    return output_dir
