"""
Shared utilities for alignment training scripts.
"""

import glob
import logging
import os
import sys
from pathlib import Path

import accelerate
import datasets
import torch
import transformers

_REPO_ROOT = Path(__file__).resolve()
while not (_REPO_ROOT / "pyproject.toml").exists() and _REPO_ROOT.parent != _REPO_ROOT:
    _REPO_ROOT = _REPO_ROOT.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from router_aux_loss import (  # noqa: E402
    attach_aux_loss_logging,
    configure_router_aux_loss,
)

from shared.logging import get_logger as get_logger  # noqa: E402
from shared.metadata import save_metadata as save_metadata  # noqa: E402
from shared.prebuilt import PREBUILT_TRAIN_SUBDIR as PREBUILT_TRAIN_SUBDIR  # noqa: E402
from shared.prebuilt import PREBUILT_VAL_SUBDIR as PREBUILT_VAL_SUBDIR  # noqa: E402
from shared.prebuilt import is_prebuilt_dataset as is_prebuilt_dataset  # noqa: E402
from shared.prebuilt import load_dataset_from_disk, resolve_prebuilt_dataset  # noqa: E402
from shared.prebuilt import save_dataset_to_disk as save_dataset_to_disk  # noqa: E402


def setup_distributed_state(logger: logging.Logger):
    """Initialize distributed training state.

    Args:
        logger: Logger instance used to report the process state.

    Returns:
        state: accelerate.PartialState instance.
        master_process: True if this is the main (rank-0) process.
    """
    state = accelerate.PartialState()
    master_process = int(state.process_index) == 0
    if master_process:
        logger.info(str(state))
    return state, master_process


#############################################
# FSDP helpers
#############################################
# FSDP (accelerate's `--use_fsdp`, v1 and v2) changes three things for a trainer
# that was written for DDP:
#
#   1. PLACEMENT. DDP lets each rank load its own full copy straight onto its GPU,
#      which is what `device_map={"": state.device}` does. FSDP shards the model
#      itself and, when `fsdp_cpu_ram_efficient_loading` is on, it expects the
#      parameters to still be movable (it moves them to the `meta` device before
#      `fully_shard` and then broadcasts rank 0's weights). A `device_map` pins
#      them to one GPU and defeats all of that, so every `from_pretrained` in this
#      package goes through `device_map_for()`.
#   2. EXPORT. `Trainer.save_model()` under FSDP only writes weights for
#      `FULL_STATE_DICT`; with `SHARDED_STATE_DICT` it writes nothing at all,
#      which would leave `<checkpoint_dir>/final` an empty shell. See
#      `validate_fsdp_export()`.
#   3. RESUME. A checkpoint written under FSDP (`pytorch_model_fsdp.bin` +
#      optimizer) and one written under DDP (`model.safetensors` + optimizer)
#      are not interchangeable in either direction. See `resolve_checkpoint_path()`.

FSDP_WEIGHTS_NAME = "pytorch_model_fsdp.bin"
FSDP_WEIGHTS_DIR_PREFIX = "pytorch_model_fsdp"
FSDP_FULL_STATE_DICT = "FULL_STATE_DICT"

# Weight files a DDP/plain-transformers checkpoint carries.
HF_WEIGHTS_NAMES = (
    "model.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin",
    "pytorch_model.bin.index.json",
)

# Built once from the FSDP_* environment; see `fsdp_plugin()`.
_ENV_FSDP_PLUGIN = None


def fsdp_plugin(state):
    """The FSDP plugin in use for this run, or None when FSDP is disabled."""
    plugin = getattr(state, "fsdp_plugin", None)
    if plugin is not None:
        return plugin

    global _ENV_FSDP_PLUGIN
    if os.environ.get("ACCELERATE_USE_FSDP", "false").lower() != "true":
        return None

    if _ENV_FSDP_PLUGIN is None:
        from accelerate.utils import FullyShardedDataParallelPlugin

        _ENV_FSDP_PLUGIN = FullyShardedDataParallelPlugin()

    return _ENV_FSDP_PLUGIN


def is_fsdp_enabled(state) -> bool:
    """Whether this accelerate run shards the model with FSDP (v1 or v2)."""
    return fsdp_plugin(state) is not None


def fsdp_version(state):
    """FSDP major version in use (`1` or `2`), or None when FSDP is off."""
    plugin = fsdp_plugin(state)
    return None if plugin is None else plugin.fsdp_version


def fsdp_cpu_ram_efficient_loading(state) -> bool:
    """Whether ranks other than 0 load placeholder weights that need a broadcast."""
    plugin = fsdp_plugin(state)
    return bool(getattr(plugin, "cpu_ram_efficient_loading", False)) if plugin else False


def device_map_for(state):
    """The `device_map` to pass to `from_pretrained` on this process."""
    return None if is_fsdp_enabled(state) else {"": state.device}


def fsdp_state_dict_type(state):
    """Name of the configured FSDP state dict type (e.g. `FULL_STATE_DICT`)."""
    plugin = fsdp_plugin(state)
    if plugin is None:
        return None
    # torch's StateDictType -> "StateDictType.FULL_STATE_DICT"
    return str(plugin.state_dict_type).rsplit(".", 1)[-1]


def validate_fsdp_export(state, logger: logging.Logger):
    """Fail fast when FSDP is configured such that the final export would be empty.

    Args:
        state: accelerate.PartialState instance.
        logger: Logger instance used to report what FSDP will do.

    Raises:
        RuntimeError: If FSDP is enabled with a state dict type that
            `Trainer.save_model()` cannot export.
    """
    plugin = fsdp_plugin(state)
    if plugin is None:
        return

    state_dict_type = fsdp_state_dict_type(state)
    logger.info(
        f"FSDP{fsdp_version(state)} enabled: model and reference weights are sharded by accelerate "
        f"(device_map=None), state_dict_type={state_dict_type}, "
        f"cpu_ram_efficient_loading={getattr(plugin, 'cpu_ram_efficient_loading', None)}, "
        f"reshard_after_forward={getattr(plugin, 'reshard_after_forward', None)}"
    )

    if state_dict_type != FSDP_FULL_STATE_DICT:
        raise RuntimeError(
            f"FSDP is enabled with fsdp_state_dict_type='{state_dict_type}', but this trainer exports "
            f"the finished model with `Trainer.save_model()`, which only writes weights for "
            f"'{FSDP_FULL_STATE_DICT}'. With any other value '<checkpoint_dir>/final' ends up without "
            f"weights. Set `fsdp_state_dict_type: {FSDP_FULL_STATE_DICT}` in the accelerate config "
            f"(see alignment/configs/.fsdp_config.yaml)."
        )


def sanitize_no_split_modules(model, logger=None):
    """Drop `model._no_split_modules` entries that name no class in `model`.

    accelerate derives the FSDP transformer-based auto-wrap policy from
    `model._no_split_modules` when the accelerate config does not name the
    layers to wrap (`fsdp_transformer_layer_cls_to_wrap` /
    `FSDP_TRANSFORMER_CLS_TO_WRAP`).

    A missing entry never matched anything in the wrap policy, so dropping it
    only removes a crash.

    Args:
        model: The `torch.nn.Module` that will be handed to `Accelerator.prepare()`.
        logger: Optional logger; the drop is reported once, at warning level.

    Returns:
        List of class names now in effect, or None if the model has no
        `_no_split_modules` to speak of.
    """
    no_split_modules = getattr(model, "_no_split_modules", None)
    if not no_split_modules:
        return no_split_modules

    present = {type(module).__name__ for module in model.modules()}
    kept = sorted(name for name in no_split_modules if name in present)
    dropped = sorted(name for name in no_split_modules if name not in present)
    if not dropped:
        return kept

    model._no_split_modules = kept
    if logger is not None:
        logger.warning(
            f"{type(model).__name__}._no_split_modules lists {dropped}, which no module of this "
            f"model instantiates (inherited from the multimodal class). Dropped them so the FSDP "
            f"auto-wrap policy resolves; layers wrapped now: {kept or 'none (root module only!)'}. "
            f"Set fsdp_transformer_layer_cls_to_wrap in the accelerate config to override."
        )
    return kept


#############################################
# FSDP2 wrapping for the models TRL shards itself
#############################################
# `Accelerator.prepare()` shards with the transformer auto-wrap policy: one
# `fully_shard()` per decoder layer, then the root (accelerate's
# `fsdp2_prepare_model`). TRL's `prepare_fsdp()` does NOT: in its FSDP2 branch it
# calls `fully_shard(model)` on the ROOT ONLY, for the models it shards itself --
# the DPO/KTO/RLOO/GRPO reference model, the SFT teacher, the SDPO reward
# functions. A single FSDP unit means every forward all-gathers the ENTIRE model
# on every rank, and backward re-all-gathers it. That asymmetry can cause OOM errors.
#
# `install_trl_fsdp_auto_wrap()` restores accelerate's granularity for those
# models by wrapping each `_no_split_modules` child BEFORE TRL wraps the root.

# The untouched `trl.models.utils.prepare_fsdp`, kept so the patch is idempotent.
_TRL_PREPARE_FSDP_ORIGINAL = None


def _fsdp2_wrap_children(model, accelerator) -> int:
    """Shard each auto-wrap child of `model`, leaving the root to the caller.

    Mirrors what accelerate does before wrapping the root in `fsdp2_prepare_model`,
    with the same `fully_shard()` kwargs TRL passes to the root so the two levels
    agree.

    Args:
        model: The `torch.nn.Module` that is about to be handed to `fully_shard()`.
        accelerator: The `accelerate.Accelerator` owning the FSDP plugin.

    Returns:
        Number of child modules turned into their own FSDP unit (0 when FSDP2 is
        not in use or the model names no wrap class).
    """
    from accelerate.utils import get_module_children_bottom_up
    from accelerate.utils.fsdp_utils import (
        get_module_class_from_name,
        get_parameters_from_modules,
    )
    from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard

    plugin = accelerator.state.fsdp_plugin
    if plugin is None or getattr(plugin, "fsdp_version", 1) != 2:
        return 0

    # An explicit `fsdp_transformer_layer_cls_to_wrap` in the accelerate config
    # wins; otherwise this is the list accelerate's `set_auto_wrap_policy()` would
    # derive itself. `sanitize_no_split_modules()` must already have run.
    names = list(
        plugin.transformer_cls_names_to_wrap or getattr(model, "_no_split_modules", None) or []
    )
    layer_classes = []
    for name in names:
        layer_cls = get_module_class_from_name(model, name)
        if layer_cls is None:
            raise ValueError(f"Could not find the transformer layer class {name} in the model.")
        layer_classes.append(layer_cls)
    if not layer_classes:
        return 0

    mesh = getattr(accelerator, "torch_device_mesh", None)
    fsdp2_kwargs = {
        "reshard_after_forward": plugin.reshard_after_forward,
        "offload_policy": plugin.cpu_offload,
        # `fully_shard` does not accept `None` for `mp_policy`.
        "mp_policy": plugin.mixed_precision_policy or MixedPrecisionPolicy(),
        "mesh": mesh[tuple(accelerator.parallelism_config.fsdp_dim_names)]
        if mesh is not None
        else None,
    }
    if plugin.ignored_modules is not None:
        fsdp2_kwargs["ignored_params"] = get_parameters_from_modules(
            plugin.ignored_modules, model, accelerator.device
        )

    wrapped = 0
    # Bottom-up order, root excluded (`[:-1]`): the root stays for TRL.
    for module in get_module_children_bottom_up(model)[:-1]:
        if isinstance(module, tuple(layer_classes)) and not isinstance(module, FSDPModule):
            fully_shard(module, **fsdp2_kwargs)
            wrapped += 1
    return wrapped


def install_trl_fsdp_auto_wrap(logger=None, *, sync_reference_weights: bool = False) -> bool:
    """Give the models TRL shards itself accelerate's per-layer FSDP2 granularity.

    Args:
        logger: Optional logger; the per-model granularity is reported once.
        sync_reference_weights: Use Accelerate to broadcast rank 0's weights when
            preparing a reference model under CPU RAM-efficient FSDP2.

    Returns:
        True when the patch is installed (or was already), False when TRL has no
        `prepare_fsdp` to patch.
    """
    global _TRL_PREPARE_FSDP_ORIGINAL

    try:
        import trl.models.utils as trl_model_utils
    except ImportError:
        return False

    previous = getattr(trl_model_utils, "prepare_fsdp", None)
    if previous is None:
        return False
    if _TRL_PREPARE_FSDP_ORIGINAL is None:
        _TRL_PREPARE_FSDP_ORIGINAL = previous
    original = _TRL_PREPARE_FSDP_ORIGINAL

    def prepare_fsdp(model, accelerator):
        # The wrap classes come from `_no_split_modules`, so an inherited layer
        # name this checkpoint never instantiates has to go first.
        sanitize_no_split_modules(model, logger)
        if sync_reference_weights:
            if fsdp_version(accelerator.state) != 2 or not fsdp_cpu_ram_efficient_loading(
                accelerator.state
            ):
                raise RuntimeError(
                    "Synchronized reference loading requires CPU RAM-efficient FSDP2."
                )
            from accelerate.utils.fsdp_utils import fsdp2_prepare_model

            model = fsdp2_prepare_model(accelerator, model)
            model.eval()
            return model

        wrapped = _fsdp2_wrap_children(model, accelerator)
        if wrapped and logger is not None:
            logger.info(
                f"FSDP2: pre-sharded {wrapped} {type(model).__name__} layer(s) for TRL's "
                f"`prepare_fsdp` (one all-gather per layer instead of one for the whole model)."
            )
        return original(model, accelerator)

    # The trainers hold their own binding, so patch each imported copy, not just
    # the definition. `vars()` rather than `getattr()` keeps this off the lazy
    # module machinery (and is ~1000x faster).
    for module in list(sys.modules.values()):
        namespace = getattr(module, "__dict__", None)
        if namespace is not None:
            bound = namespace.get("prepare_fsdp")
            if bound is original or bound is previous:
                namespace["prepare_fsdp"] = prepare_fsdp
    trl_model_utils.prepare_fsdp = prepare_fsdp
    return True


def is_fsdp_checkpoint(path) -> bool:
    """Whether `path` is a checkpoint written by `Trainer` while FSDP was on."""
    if not path or not os.path.isdir(path):
        return False

    if os.path.isfile(os.path.join(path, FSDP_WEIGHTS_NAME)):
        return True

    return any(
        name.startswith(FSDP_WEIGHTS_DIR_PREFIX)
        for name in os.listdir(path)
        if os.path.isdir(os.path.join(path, name))
    )


def is_hf_checkpoint(path) -> bool:
    """Whether `path` holds plain (DDP-style) transformers weights."""
    if not path or not os.path.isdir(path):
        return False
    return any(os.path.isfile(os.path.join(path, name)) for name in HF_WEIGHTS_NAMES)


#############################################
# Prebuilt datasets
#############################################
# A prebuilt dataset is the `<root>/train` + `<root>/validation` pair produced by
# materialising a `datasets.Dataset` with `Dataset.save_to_disk`, so training jobs
# memory-map Arrow instead of rebuilding from raw shards on every rank. The on-disk
# contract lives in `shared/prebuilt.py`, which the distributed pipeline also uses.


def has_column(dataset, column):
    """Whether `column` is present in `dataset`.

    Accepts a bare `datasets.Dataset` or a `datasets.DatasetDict` (which has no
    `.column_names` of its own); for a `DatasetDict` the column must be present in
    EVERY split.
    """
    if isinstance(dataset, datasets.DatasetDict):
        return all(column in split.column_names for split in dataset.values())
    return column in dataset.column_names


def load_prebuilt_dataset(prebuilt_dataset_dir, logger=None):
    """Memory-map a prebuilt dataset, or return None when none is configured.

    `prebuilt_dataset_dir` is the `<root>/train` + `<root>/validation` pair
    materialised with `Dataset.save_to_disk` -- the same layout the distributed
    pretraining pipeline uses (see `shared/prebuilt.py`). Both splits are read
    straight off disk as memory-mapped Arrow, so no `datasets` build runs on the compute nodes and no
    per-rank worker pool is forked at start-up.

    The on-disk `validation/` split is returned under the `"test"` key, so the
    resulting `DatasetDict` is indistinguishable from the one `split_dataset`
    produces for the raw path and callers never need to know which path ran.

    Nothing is asserted about the columns: a prebuilt dataset may hold raw
    `messages` / `prompt` / `chosen` / `rejected`, or pre-tokenised `input_ids`.
    Each trainer validates what it needs.

    Args:
        prebuilt_dataset_dir: The `<root>` holding train/ and validation/, or
            None/empty for "no prebuilt dataset".
        logger: Optional logger.

    Returns:
        A `datasets.DatasetDict` with `train`/`test` keys, or None when
        `prebuilt_dataset_dir` is not set.

    Raises:
        ValueError: If the path is set but does not hold a prebuilt dataset pair.
            Failing loudly keeps a typo from silently triggering an expensive rebuild
            from the raw shards.
    """
    resolved = resolve_prebuilt_dataset(prebuilt_dataset_dir)
    if resolved is None:
        return None

    train_path, val_path = resolved

    if logger:
        logger.info(f"Loading prebuilt dataset (memory-mapped): {train_path}")

    return datasets.DatasetDict(
        {
            "train": load_dataset_from_disk(train_path),
            "test": load_dataset_from_disk(val_path),
        }
    )


def load_training_dataset(
    train_dirs,
    dataset_type,
    num_proc,
    cache_dir,
    state,
    prebuilt_dataset_dir=None,
    logger=None,
):
    """Collect dataset files from directories/paths and load them into a Dataset.

    Args:
        train_dirs: A string path or list of string paths pointing to dataset
            files or directories containing dataset files. May be None when
            `prebuilt_dataset_dir` is set.
        dataset_type: 'jsonl' or 'parquet'.
        num_proc: Number of processes for dataset loading.
        cache_dir: Optional cache directory.
        state: accelerate.PartialState instance.
        prebuilt_dataset_dir: Optional `<root>` of a prebuilt dataset (see
            `load_prebuilt_dataset`). When set, the raw shards are not touched at all.
        logger: Optional logger.

    Returns:
        A `datasets.Dataset` loaded from the discovered files, or -- when
        `prebuilt_dataset_dir` is used -- a `datasets.DatasetDict` with
        `train`/`test` keys. The `DatasetDict` is already split, so the subsequent
        `split_dataset` call passes it straight through.

    Raises:
        ValueError: If neither `prebuilt_dataset_dir` nor `train_dirs` is given.
    """
    prebuilt = load_prebuilt_dataset(prebuilt_dataset_dir, logger=logger)
    if prebuilt is not None:
        return prebuilt

    if not train_dirs:
        raise ValueError(
            "No training data given. Pass --train_dataset_dir (raw shards) or "
            "--prebuilt_dataset_dir (a dataset materialised with Dataset.save_to_disk)."
        )

    assert dataset_type in ["jsonl", "parquet"], (
        f"Dataset type must be either 'jsonl' or 'parquet', got {dataset_type}."
    )

    if isinstance(train_dirs, str):
        train_dirs = [train_dirs]

    train_dataset_files = []
    for train_dir in train_dirs:
        if os.path.isfile(train_dir) and train_dir.endswith(f".{dataset_type}"):
            train_dataset_files.append(train_dir)
        elif os.path.isdir(train_dir):
            train_dataset_files += glob.glob(f"{train_dir}/*.{dataset_type}")
    train_dataset_files = sorted(train_dataset_files)

    # Ensure all processes are in sync before loading
    state.wait_for_everyone()

    def _load():
        return datasets.load_dataset(
            "json" if dataset_type == "jsonl" else dataset_type,
            data_files=train_dataset_files,
            split="train",
            num_proc=min(len(train_dataset_files), num_proc),
            cache_dir=cache_dir,
        )

    # Building the Arrow cache is the only step here that writes to disk, and on a
    # shared filesystem (multi-node) letting every rank build the SAME cache at the
    # same time is a classic start-up failure: the ranks race to write the same Arrow
    # files. Rank 0 builds it, the barrier waits for that, and the other ranks then
    # read the finished cache.
    if state.is_main_process:
        dataset = _load()
    state.wait_for_everyone()
    if not state.is_main_process:
        dataset = _load()

    return dataset


def split_dataset(dataset, test_size, seed, checkpoint_dir, save_test_set, master_process, state):
    """Optionally split a dataset into train/test sets.

    If test_size is None the dataset is returned unchanged. Otherwise it is
    split and, when save_test_set is True, the test split is written to
    `<checkpoint_dir>/test_set.jsonl` by the master process.

    A `DatasetDict` is already split -- that is what a prebuilt dataset comes back
    as -- and is returned untouched.

    Args:
        dataset: datasets.Dataset to split (or a DatasetDict to pass through).
        test_size: Number or fraction of samples for the test set, or None.
        seed: Random seed for the split.
        checkpoint_dir: Directory where the optional test JSONL is saved.
        save_test_set: Whether to save the test split to disk.
        master_process: True if this is the rank-0 process.
        state: accelerate.PartialState instance.

    Returns:
        The original dataset when test_size is None, or a DatasetDict with
        'train' and 'test' keys.

    Raises:
        ValueError: If an already-split dataset is combined with test_size.
    """
    if isinstance(dataset, datasets.DatasetDict):
        # Already split: a prebuilt dataset defines both splits on disk.
        if test_size is not None:
            raise ValueError(
                "--test_size cannot be combined with --prebuilt_dataset_dir: a prebuilt "
                "dataset already defines its train and validation splits (train/ and "
                "validation/). Drop --test_size."
            )
        return dataset

    if test_size is None:
        return dataset

    dataset = dataset.train_test_split(test_size=test_size, seed=seed)

    if master_process and save_test_set:
        test_file = os.path.join(checkpoint_dir, "test_set.jsonl")
        if not os.path.exists(test_file):
            dataset["test"].to_json(test_file, orient="records", lines=True)

    # Wait for master process to finish saving before other processes continue
    state.wait_for_everyone()

    return dataset


def load_and_shuffle_dataset(args, state, logger):
    """`load_training_dataset` driven by the common trainer flags, then the optional shuffle."""
    dataset = load_training_dataset(
        args.train_dataset_dir,
        args.dataset_type,
        args.num_proc,
        args.cache_dir,
        state,
        prebuilt_dataset_dir=args.prebuilt_dataset_dir,
        logger=logger,
    )

    if args.shuffle_dataset:
        dataset = dataset.shuffle(seed=args.seed)

    return dataset


def split_dataset_from_args(dataset, args, master_process, state):
    """`split_dataset` driven by the common trainer flags."""
    return split_dataset(
        dataset,
        args.test_size,
        args.seed,
        args.checkpoint_dir,
        args.save_test_set,
        master_process,
        state,
    )


def resolve_warmup(args, master_process, logger):
    """Fold the deprecated `--warmup_ratio` into `args.warmup_steps`."""
    # transformers >= 5.x replaced `TrainingArguments.warmup_ratio` with `warmup_steps`.
    if args.warmup_ratio is None:
        return

    if args.warmup_steps:
        raise SystemExit(
            "--warmup_ratio and --warmup_steps are mutually exclusive. "
            "--warmup_ratio is deprecated; pass --warmup_steps instead."
        )
    args.warmup_steps = args.warmup_ratio
    if master_process:
        logger.warning(
            f"--warmup_ratio={args.warmup_ratio} is deprecated (transformers >= 5.x "
            f"removed it). Forwarding as --warmup_steps={args.warmup_ratio}: a float "
            f"in [0, 1) means the same ratio of total steps."
        )


def add_common_trainer_args(parser):
    """Register the flags shared by the SFT, DPO, GRPO and reward trainers."""
    # Dataset
    parser.add_argument(
        "--dataset_type",
        choices=["jsonl", "parquet"],
        default="parquet",
        help="Type of the dataset files. Can be either 'jsonl' or 'parquet'.",
    )
    parser.add_argument(
        "--train_dataset_dir",
        type=str,
        nargs="+",
        default=None,
        help=(
            "Path(s) to the training dataset directory or file. Can be a single "
            "directory/file or a list of directories/files. Required unless "
            "--prebuilt_dataset_dir is set."
        ),
    )
    parser.add_argument(
        "--prebuilt_dataset_dir",
        type=str,
        default=None,
        help=(
            "Path to a dataset already materialised on disk with Dataset.save_to_disk, laid "
            "out as <root>/train and <root>/validation. The Arrow files are memory-mapped, so "
            "no `datasets` build runs on the compute nodes and no per-rank worker pool is "
            "forked. When set, --train_dataset_dir is ignored and --test_size must not be "
            "used: the prebuilt dataset already defines both splits."
        ),
    )
    parser.add_argument(
        "--shuffle_dataset",
        action="store_true",
        help="If set, the dataset will be shuffled before training.",
    )
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument("--num_proc", type=int, default=16)
    parser.add_argument("--test_size", type=int, default=None)
    parser.add_argument(
        "--save_test_set",
        action="store_true",
        help="If set, the test set will be saved to a file in the checkpoint directory.",
    )
    parser.add_argument("--seed", type=int, default=42)

    # Model / checkpoints
    parser.add_argument("--model_name_or_path", type=str, required=True)
    parser.add_argument(
        "--chat_template_path",
        type=str,
        default=None,
        help="Path to the chat template file to use for training.",
    )
    parser.add_argument("--checkpoint_dir", type=str, required=True)
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="Path to a checkpoint to resume training from.",
    )
    parser.add_argument(
        "--ddp_find_unused_parameters",
        action="store_true",
        help="Set the `find_unused_parameters` flag in DDP. Useful when some model parameters are not used during the forward pass.",
    )

    # Training and optimizer
    parser.add_argument("--eval_steps", type=int, default=1000)
    parser.add_argument("--save_steps", type=int, default=1000)
    parser.add_argument("--logging_steps", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.95)
    parser.add_argument("--adam_epsilon", type=float, default=1e-8)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument(
        "--lr_scheduler_type",
        type=str,
        default="linear",
        help="Type of learning rate scheduler to use. Options: 'linear', 'cosine', and all the other types listed here: https://huggingface.co/docs/transformers/main/en/main_classes/optimizer_schedules#transformers.SchedulerType",
    )
    parser.add_argument(
        "--warmup_steps",
        type=float,
        default=0.0,
        help=(
            "Warmup length: an int >= 1 is an exact number of steps, a float in [0, 1) is a "
            "RATIO of total steps. Replaces the removed --warmup_ratio."
        ),
    )
    parser.add_argument(
        "--warmup_ratio",
        type=float,
        default=None,
        help=(
            "DEPRECATED: transformers >= 5.x removed `warmup_ratio` from TrainingArguments. "
            "Kept so existing job scripts still parse; the value is forwarded to "
            "--warmup_steps unchanged, which means the same ratio."
        ),
    )
    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument(
        "--max_steps",
        type=int,
        default=None,
        help="Total number of training steps to perform. If set, overrides num_train_epochs.",
    )

    # Precision / performance
    parser.add_argument(
        "--bf16",
        action="store_true",
        help="Use bfloat16 precision for training. Requires a GPU that supports bfloat16 (e.g., A100)",
    )
    parser.add_argument(
        "--tf32",
        action="store_true",
        help="Use TensorFloat-32 precision for training. Requires a GPU that supports TF32 (e.g., A100)",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Use gradient checkpointing to save memory. This will slow down training but reduce memory usage.",
    )
    parser.add_argument(
        "--attn_implementation",
        type=str,
        default="eager",
        help=(
            "Attention implementation to use: 'eager', 'sdpa', 'flash_attention_2', "
            "'flash_attention_3' or 'flash_attention_4'. Which flash variant works depends "
            "on the installed package - flash-attn-4 only provides 'flash_attention_4' "
            "(it has no v2 API) and wants --bf16 so the dtype is explicit."
        ),
    )

    # Batch sizes
    parser.add_argument("--per_device_train_batch_size", type=int, default=8)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=8)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)

    # Hub / reporting
    parser.add_argument("--hub_token", type=str, default=None)
    parser.add_argument("--hub_model_id", type=str, default=None)
    parser.add_argument(
        "--report_to",
        type=str,
        nargs="+",
        default="none",
        help=(
            "Integrations to report results and logs to (default 'none'). Common values: "
            "'tensorboard', 'wandb', 'codecarbon', 'trackio'. See "
            "https://huggingface.co/docs/transformers/main/en/main_classes/trainer#transformers.TrainingArguments.report_to"
        ),
    )
    parser.add_argument("--wandb_project", type=str, default="Polyglot")


def load_tokenizer(
    model_name_or_path,
    max_length,
    cache_dir,
    chat_template_path=None,
    allow_eos_pad_token=False,
    require_chat_template=True,
):
    """Load a tokenizer, optionally apply a custom chat template, and validate it.

    By default, asserts that the tokenizer has a pad token distinct from the EOS
    token, which is required by the SFT/DPO trainers in this repository. Reward
    modeling can relax that constraint by setting `allow_eos_pad_token=True`.

    Args:
        model_name_or_path: Model identifier or local path.
        max_length: Maximum sequence length (model_max_length).
        cache_dir: Optional cache directory.
        chat_template_path: Path to a Jinja chat template file. Required when
            the tokenizer does not already have a chat_template set, unless
            `require_chat_template` is False.
        allow_eos_pad_token: Whether to allow using EOS as the pad token.
        require_chat_template: Whether a missing chat template is an error. Set it to
            False for data that is not conversational (e.g. plain-text preference
            pairs for reward modeling), where the template is never applied; the
            caller is then responsible for rejecting conversational data itself.

    Returns:
        A configured AutoTokenizer instance.
    """
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_name_or_path,
        model_max_length=max_length,
        cache_dir=cache_dir,
        use_fast=True,
        trust_remote_code=True,
    )

    if tokenizer.chat_template is None and chat_template_path is not None:
        with open(chat_template_path) as f:
            tokenizer.chat_template = f.read()

    if require_chat_template:
        assert tokenizer.chat_template is not None, (
            "Tokenizer does not have a chat template. Please provide a chat template path."
        )

    if tokenizer.pad_token is None:
        assert allow_eos_pad_token and tokenizer.eos_token is not None, (
            "The tokenizer does not have a pad token. Please set a pad token before training."
        )
        tokenizer.pad_token = tokenizer.eos_token

    if not allow_eos_pad_token:
        assert tokenizer.pad_token != tokenizer.eos_token, (
            "The tokenizer's pad token is the same as the eos token. Please set a different pad token before training."
        )

    return tokenizer


def resolve_checkpoint_path(
    resume_from_checkpoint, master_process, logger: logging.Logger, fsdp_enabled=None
):
    """Resolve the most recent checkpoint inside a checkpoint directory.

    Given a path that may point to either an exact checkpoint directory or a
    parent directory containing multiple `checkpoint-<step>` sub-directories,
    returns the path to the latest checkpoint.

    Args:
        resume_from_checkpoint: Path to a checkpoint or a directory of
            checkpoints.
        master_process: True if this is the rank-0 process (controls logging).
        logger: Logger instance used to report the resolved checkpoint path.
        fsdp_enabled: Whether the CURRENT run uses FSDP. Pass it to have the
            checkpoint's on-disk format validated against the backend: an FSDP
            checkpoint (`pytorch_model_fsdp.bin`) and a DDP one
            (`model.safetensors`) are not interchangeable, and the mismatch
            otherwise surfaces only after the model and the dataset are loaded.

    Returns:
        Resolved path to the checkpoint to resume from.

    Raises:
        ValueError: If `fsdp_enabled` is given and the checkpoint was written by
            the other backend.
    """
    checkpoint_path = resume_from_checkpoint

    try:
        checkpoint_dirs = os.listdir(checkpoint_path)
        checkpoint_dirs = [d for d in checkpoint_dirs if d.startswith("checkpoint-")]
        checkpoint_path = os.path.join(
            checkpoint_path,
            sorted(checkpoint_dirs, key=lambda x: int(x.split("-")[-1].split(".")[0]))[-1],
        )
    except Exception:
        # resume_from_checkpoint already points directly to a checkpoint
        pass

    if fsdp_enabled is not None:
        has_fsdp_weights = is_fsdp_checkpoint(checkpoint_path)
        if fsdp_enabled and not has_fsdp_weights:
            if not is_hf_checkpoint(checkpoint_path):
                raise ValueError(
                    f"'{checkpoint_path}' holds no training checkpoint (neither "
                    f"'{FSDP_WEIGHTS_NAME}' nor 'model.safetensors'), so there is nothing to resume "
                    f"from. Unset --resume_from_checkpoint to start from --model_name_or_path."
                )
            raise ValueError(
                f"Cannot resume from '{checkpoint_path}' with FSDP: it is a DDP checkpoint (no "
                f"'{FSDP_WEIGHTS_NAME}'). The Trainer reloads FSDP checkpoints in their own format, "
                f"so a DDP checkpoint cannot be resumed into an FSDP run. Either point "
                f"--resume_from_checkpoint at an FSDP checkpoint of the same run (same "
                f"world size and accelerate config), or start a fresh run by unsetting it."
            )
        if not fsdp_enabled and has_fsdp_weights:
            raise ValueError(
                f"Cannot resume from '{checkpoint_path}': it is an FSDP checkpoint "
                f"('{FSDP_WEIGHTS_NAME}'), but FSDP is not enabled in this run. Launch with the FSDP "
                f"accelerate config, or point --resume_from_checkpoint at a DDP checkpoint."
            )

    if master_process:
        logger.info(f"Resuming training from checkpoint: {checkpoint_path}")

    return checkpoint_path


def _is_cuda_oom(exc: BaseException) -> bool:
    """Whether `exc` is a CUDA out-of-memory failure (possibly wrapped)."""
    oom = getattr(torch, "OutOfMemoryError", None)
    if oom is not None and isinstance(exc, oom):
        return True
    for nested in (exc.__cause__, exc.__context__):
        if oom is not None and isinstance(nested, oom):
            return True
    return "out of memory" in str(exc).lower()


def run_training(
    trainer,
    resume_from_checkpoint,
    checkpoint_dir,
    master_process,
    logger: logging.Logger,
    freeze_router: bool = False,
):
    """Run trainer.train() with a fallback save on error.

    On success the final model is saved to `<checkpoint_dir>/final`.
    On failure the model is saved to `<checkpoint_dir>/last` and the
    exception is logged before re-raising. A CUDA out-of-memory is the exception:
    the export needs a full state dict on the rank-0 GPU, which cannot fit in the
    memory that just ran out, so the save is skipped to keep the real error visible.

    Args:
        trainer: A Hugging Face Trainer (or TRL Trainer) instance.
        resume_from_checkpoint: Checkpoint path to resume from, or None.
        checkpoint_dir: Directory for saving the final / last model.
        master_process: True if this is the rank-0 process (controls logging).
        logger: Logger instance used to report errors and save paths.
        freeze_router: Freeze the MoE router/gate parameters (no effect on dense models).
    """
    master_logger = logger if master_process else None
    model = getattr(trainer, "model", None)

    # Must happen before `trainer.train()`: FSDP builds its auto-wrap policy from
    # `model._no_split_modules` inside `Accelerator.prepare()`, and some
    # text-only checkpoints inherit layer names they do not contain.
    sanitize_no_split_modules(model, master_logger)

    # MoE router policy. TRL has already flipped `output_router_logits` from
    # `args.router_aux_loss_coef`; this installs the memory-efficient
    # implementation, syncs the coefficient the forwards actually read (they use
    # the value cached at `__init__`, not the config), and optionally freezes the
    # routers. It also has to precede `train()`: the optimizer is built there, so
    # a frozen parameter is really absent from it.
    configure_router_aux_loss(
        model,
        getattr(getattr(trainer, "args", None), "router_aux_loss_coef", None),
        master_logger,
        freeze_router=freeze_router,
    )

    # Adds `aux_loss` / `router_drift` to the trainer's own log lines.
    attach_aux_loss_logging(trainer, master_logger)

    try:
        trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    except Exception as e:
        if _is_cuda_oom(e):
            if master_process:
                logger.error(f"Training failed with a CUDA out-of-memory error: {e}")
                logger.warning(
                    f"Skipping the '{os.path.join(checkpoint_dir, 'last')}' export: gathering a "
                    f"full state dict needs more GPU memory than the step that just failed, so it "
                    f"would only raise a second, less informative error."
                )
            raise
        save_path = os.path.join(checkpoint_dir, "last")
        trainer.save_model(save_path)
        if master_process:
            logger.error(f"Training failed with error: {e}")
            logger.info(f"Model saved to 'last' checkpoint at {save_path}")
        raise

    trainer.save_model(os.path.join(checkpoint_dir, "final"))
    shutdown_distributed(master_logger)


def shutdown_distributed(logger=None):
    """Barrier, then tear the process group down before the interpreters exit."""
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return
    try:
        torch.distributed.barrier()
    except Exception as exc:  # noqa: BLE001 - teardown must not mask the run's outcome
        if logger is not None:
            logger.warning(f"Final barrier failed ({exc}); continuing to shutdown.")
    try:
        torch.distributed.destroy_process_group()
    except Exception as exc:  # noqa: BLE001
        if logger is not None:
            logger.warning(f"destroy_process_group failed ({exc}); ignoring.")
