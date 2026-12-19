"""
Alignment utilities test suite.

Tests the helper functions in alignment/utils.py:
  - get_logger
  - setup_distributed_state
  - load_training_dataset
  - split_dataset
  - load_tokenizer
  - resolve_checkpoint_path
  - run_training

Trainer internals, TRL, Transformers model loading, and real datasets loading are
mocked or faked deliberately.

Run with:
    pytest tests/tests_alignment.py

Requirements:
- No GPU required
- No datasets, transformers, accelerate, or trl installation required
"""

# %%
#######################################
# 1. Imports & Setup
#######################################
import argparse
import os
import sys
import tempfile
from types import ModuleType, SimpleNamespace

import pytest

sys.pycache_prefix = os.path.join(tempfile.gettempdir(), "pycache")
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
ALIGNMENT_DIR = os.path.join(REPO_ROOT, "alignment")
if ALIGNMENT_DIR not in sys.path:
    sys.path.insert(0, ALIGNMENT_DIR)


class FakeState:
    def __init__(self, process_index=0):
        self.process_index = process_index
        self.wait_calls = 0

    @property
    def is_main_process(self):
        return self.process_index == 0

    def wait_for_everyone(self):
        self.wait_calls += 1

    def __str__(self):
        return f"FakeState(process_index={self.process_index})"


class FakeAccelerateModule:
    process_index = 0
    last_state = None

    @classmethod
    def PartialState(cls):
        cls.last_state = FakeState(cls.process_index)
        return cls.last_state


class FakeDatasetDict:
    """Stand-in for datasets.DatasetDict; a prebuilt dataset is an instance of this."""


class FakeDatasetsModule:
    last_load_dataset_kwargs = None
    return_value = object()
    DatasetDict = FakeDatasetDict

    @classmethod
    def load_dataset(cls, *args, **kwargs):
        cls.last_load_dataset_kwargs = {"args": args, "kwargs": kwargs}
        return cls.return_value


class FakeAutoTokenizer:
    next_tokenizer = None
    last_from_pretrained_kwargs = None

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        cls.last_from_pretrained_kwargs = {"args": args, "kwargs": kwargs}
        return cls.next_tokenizer


class FakeTransformersModule:
    AutoTokenizer = FakeAutoTokenizer


sys.modules.setdefault("accelerate", FakeAccelerateModule)
sys.modules.setdefault("datasets", FakeDatasetsModule)
sys.modules.setdefault("transformers", FakeTransformersModule)

import utils as alignment_utils  # noqa: E402
from utils import (  # noqa: E402
    add_common_trainer_args,
    get_logger,
    install_trl_fsdp_auto_wrap,
    load_and_shuffle_dataset,
    load_tokenizer,
    load_training_dataset,
    resolve_checkpoint_path,
    resolve_warmup,
    run_training,
    setup_distributed_state,
    split_dataset,
    split_dataset_from_args,
)

# %%
#######################################
# Section 1 - Logging / Distributed State
#######################################


def test_01_getlogger_returns_a_working_logger():
    logger = get_logger("TestAlignment")
    assert logger.name == "TestAlignment"
    logger.info("Logger works.")
    logger.warning("Warning works.")


def test_02_getlogger_is_idempotent():
    logger_a = get_logger("TestAlignment_idem")
    n_handlers = len(logger_a.handlers)
    logger_b = get_logger("TestAlignment_idem")
    assert logger_a is logger_b, "Should return the same Logger instance"
    assert len(logger_b.handlers) == n_handlers, "No new handlers should be added on second call"


def test_03_setupdistributedstate_identifies_master_process():
    FakeAccelerateModule.process_index = 0
    logger = get_logger("TestAlignment_master")
    state, master_process = setup_distributed_state(logger)
    assert state.process_index == 0
    assert master_process is True


def test_04_setupdistributedstate_identifies_worker_process():
    FakeAccelerateModule.process_index = 2
    logger = get_logger("TestAlignment_worker")
    state, master_process = setup_distributed_state(logger)
    assert state.process_index == 2
    assert master_process is False
    FakeAccelerateModule.process_index = 0


def test_trl_reference_uses_rank_zero_broadcast_when_ram_efficient(monkeypatch):
    trl = ModuleType("trl")
    trl.models = ModuleType("trl.models")
    trl.models.utils = ModuleType("trl.models.utils")
    trainer_module = ModuleType("trl.trainer.dpo_trainer")
    fsdp_utils = ModuleType("accelerate.utils.fsdp_utils")
    for module in (trl, trl.models, trl.models.utils, trainer_module, fsdp_utils):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    calls = []

    def trl_prepare(model, accelerator):
        calls.append("trl")
        return model

    def accelerate_prepare(model_accelerator, model):
        assert model_accelerator is accelerator
        calls.append("broadcast")
        return model

    fsdp_utils.fsdp2_prepare_model = accelerate_prepare
    trainer_module.prepare_fsdp = trl.models.utils.prepare_fsdp = trl_prepare
    monkeypatch.setattr(alignment_utils, "_TRL_PREPARE_FSDP_ORIGINAL", None)
    monkeypatch.setattr(alignment_utils, "_fsdp2_wrap_children", lambda *_: calls.append("wrap"))

    plugin = SimpleNamespace(fsdp_version=2, cpu_ram_efficient_loading=False)
    accelerator = SimpleNamespace(state=SimpleNamespace(fsdp_plugin=plugin))
    model = SimpleNamespace(eval=lambda: calls.append("eval"))

    assert install_trl_fsdp_auto_wrap()
    assert trainer_module.prepare_fsdp(model, accelerator) is model
    assert calls == ["wrap", "trl"]

    assert install_trl_fsdp_auto_wrap(sync_reference_weights=True)
    with pytest.raises(RuntimeError, match="requires CPU RAM-efficient FSDP2"):
        trainer_module.prepare_fsdp(model, accelerator)
    plugin.cpu_ram_efficient_loading = True
    assert trainer_module.prepare_fsdp(model, accelerator) is model
    assert calls == ["wrap", "trl", "broadcast", "eval"]


# %%
#######################################
# Section 2 - Dataset Helpers
#######################################


def test_05_loadtrainingdataset_collects_sorted_jsonl_files_and_waits():
    with tempfile.TemporaryDirectory() as tmpdir:
        data_dir = os.path.join(tmpdir, "data")
        os.makedirs(data_dir)
        explicit_file = os.path.join(tmpdir, "explicit.jsonl")
        shard_b = os.path.join(data_dir, "b.jsonl")
        shard_a = os.path.join(data_dir, "a.jsonl")
        ignored_file = os.path.join(data_dir, "ignored.parquet")

        for path in (explicit_file, shard_b, shard_a, ignored_file):
            with open(path, "w") as f:
                f.write("{}\n")

        state = FakeState()
        FakeDatasetsModule.return_value = "loaded-dataset"
        result = load_training_dataset(
            [data_dir, explicit_file, ignored_file],
            "jsonl",
            num_proc=16,
            cache_dir="/tmp/cache",
            state=state,
        )

        expected_files = sorted([shard_a, shard_b, explicit_file])
        call = FakeDatasetsModule.last_load_dataset_kwargs
        assert result == "loaded-dataset"
        # One barrier before the master builds the Arrow cache, one after.
        assert state.wait_calls == 2
        assert call["args"] == ("json",)
        assert call["kwargs"]["data_files"] == expected_files
        assert call["kwargs"]["split"] == "train"
        assert call["kwargs"]["num_proc"] == 3
        assert call["kwargs"]["cache_dir"] == "/tmp/cache"


def test_06_loadtrainingdataset_rejects_unknown_dataset_type():
    state = FakeState()
    try:
        load_training_dataset("/tmp/nowhere", "csv", 1, None, state)
    except AssertionError as exc:
        assert "Dataset type must be either" in str(exc)
    else:
        raise AssertionError("Expected AssertionError for unsupported dataset type")


class FakeTestSplit:
    def __init__(self):
        self.to_json_calls = []

    def to_json(self, path, orient, lines):
        self.to_json_calls.append((path, orient, lines))
        with open(path, "w") as f:
            f.write('{"id": 1}\n')


class FakeSplittableDataset:
    def __init__(self):
        self.train_test_split_calls = []
        self.test = FakeTestSplit()

    def train_test_split(self, test_size, seed):
        self.train_test_split_calls.append((test_size, seed))
        return {"train": "train-split", "test": self.test}


def test_07_splitdataset_returns_original_when_no_test_size():
    dataset = FakeSplittableDataset()
    state = FakeState()
    result = split_dataset(dataset, None, 42, "/tmp/checkpoints", True, True, state)
    assert result is dataset
    assert dataset.train_test_split_calls == []
    assert state.wait_calls == 0


def test_08_splitdataset_saves_test_set_on_master():
    with tempfile.TemporaryDirectory() as tmpdir:
        dataset = FakeSplittableDataset()
        state = FakeState()
        result = split_dataset(dataset, 2, 123, tmpdir, True, True, state)

        test_file = os.path.join(tmpdir, "test_set.jsonl")
        assert result["train"] == "train-split"
        assert result["test"] is dataset.test
        assert dataset.train_test_split_calls == [(2, 123)]
        assert dataset.test.to_json_calls == [(test_file, "records", True)]
        assert os.path.exists(test_file)
        assert state.wait_calls == 1


def test_09_splitdataset_worker_does_not_save_test_set():
    with tempfile.TemporaryDirectory() as tmpdir:
        dataset = FakeSplittableDataset()
        state = FakeState()
        split_dataset(dataset, 0.1, 99, tmpdir, True, False, state)
        assert dataset.test.to_json_calls == []
        assert not os.path.exists(os.path.join(tmpdir, "test_set.jsonl"))
        assert state.wait_calls == 1


# %%
#######################################
# Section 3 - Tokenizer Helper
#######################################


class FakeTokenizer:
    def __init__(self, chat_template="template", pad_token="<pad>", eos_token="<eos>"):
        self.chat_template = chat_template
        self.pad_token = pad_token
        self.eos_token = eos_token


def test_10_loadtokenizer_uses_from_pretrained_options():
    tokenizer = FakeTokenizer()
    FakeAutoTokenizer.next_tokenizer = tokenizer
    result = load_tokenizer("model-name", 4096, "/tmp/cache")

    call = FakeAutoTokenizer.last_from_pretrained_kwargs
    assert result is tokenizer
    assert call["args"] == ("model-name",)
    assert call["kwargs"]["model_max_length"] == 4096
    assert call["kwargs"]["cache_dir"] == "/tmp/cache"
    assert call["kwargs"]["use_fast"] is True
    assert call["kwargs"]["trust_remote_code"] is True


def test_11_loadtokenizer_reads_chat_template_when_missing():
    with tempfile.TemporaryDirectory() as tmpdir:
        template_path = os.path.join(tmpdir, "chat_template.jinja")
        with open(template_path, "w") as f:
            f.write("{{ messages }}")

        tokenizer = FakeTokenizer(chat_template=None)
        FakeAutoTokenizer.next_tokenizer = tokenizer
        result = load_tokenizer("model-name", 2048, None, chat_template_path=template_path)

        assert result.chat_template == "{{ messages }}"


def test_12_loadtokenizer_requires_chat_template_when_missing():
    FakeAutoTokenizer.next_tokenizer = FakeTokenizer(chat_template=None)
    try:
        load_tokenizer("model-name", 2048, None)
    except AssertionError as exc:
        assert "Tokenizer does not have a chat template" in str(exc)
    else:
        raise AssertionError("Expected AssertionError for missing chat template")


def test_13_loadtokenizer_allows_eos_pad_token_when_requested():
    tokenizer = FakeTokenizer(pad_token=None, eos_token="<eos>")
    FakeAutoTokenizer.next_tokenizer = tokenizer
    result = load_tokenizer("model-name", 2048, None, allow_eos_pad_token=True)
    assert result.pad_token == "<eos>"


def test_14_loadtokenizer_requires_pad_token_by_default():
    FakeAutoTokenizer.next_tokenizer = FakeTokenizer(pad_token=None, eos_token="<eos>")
    try:
        load_tokenizer("model-name", 2048, None)
    except AssertionError as exc:
        assert "does not have a pad token" in str(exc)
    else:
        raise AssertionError("Expected AssertionError for missing pad token")


def test_15_loadtokenizer_rejects_pad_equal_to_eos_by_default():
    FakeAutoTokenizer.next_tokenizer = FakeTokenizer(pad_token="<eos>", eos_token="<eos>")
    try:
        load_tokenizer("model-name", 2048, None)
    except AssertionError as exc:
        assert "pad token is the same as the eos token" in str(exc)
    else:
        raise AssertionError("Expected AssertionError for pad_token == eos_token")


# %%
#######################################
# Section 4 - Checkpoint / Training Helpers
#######################################


def test_16_resolvecheckpointpath_returns_latest_checkpoint():
    with tempfile.TemporaryDirectory() as tmpdir:
        os.makedirs(os.path.join(tmpdir, "checkpoint-2"))
        os.makedirs(os.path.join(tmpdir, "checkpoint-10"))
        os.makedirs(os.path.join(tmpdir, "not-a-checkpoint"))

        logger = get_logger("TestAlignment_checkpoint")
        result = resolve_checkpoint_path(tmpdir, True, logger)
        assert result == os.path.join(tmpdir, "checkpoint-10")


def test_17_resolvecheckpointpath_keeps_direct_path():
    direct_path = "/tmp/checkpoint-123"
    logger = get_logger("TestAlignment_checkpoint_direct")
    result = resolve_checkpoint_path(direct_path, False, logger)
    assert result == direct_path


class FakeTrainer:
    def __init__(self, fail=False):
        self.fail = fail
        self.train_calls = []
        self.save_model_calls = []

    def train(self, resume_from_checkpoint=None):
        self.train_calls.append(resume_from_checkpoint)
        if self.fail:
            raise RuntimeError("boom")

    def save_model(self, path):
        self.save_model_calls.append(path)


def test_18_runtraining_trains_and_saves_final_model():
    with tempfile.TemporaryDirectory() as tmpdir:
        trainer = FakeTrainer()
        logger = get_logger("TestAlignment_run_training")
        run_training(trainer, "checkpoint-path", tmpdir, True, logger)

        assert trainer.train_calls == ["checkpoint-path"]
        assert trainer.save_model_calls == [os.path.join(tmpdir, "final")]


def test_19_runtraining_saves_last_model_on_failure_and_reraises():
    with tempfile.TemporaryDirectory() as tmpdir:
        trainer = FakeTrainer(fail=True)
        logger = get_logger("TestAlignment_run_training_fail")

        try:
            run_training(trainer, None, tmpdir, True, logger)
        except RuntimeError as exc:
            assert str(exc) == "boom"
        else:
            raise AssertionError("Expected RuntimeError from failed trainer")

        assert trainer.train_calls == [None]
        assert trainer.save_model_calls == [os.path.join(tmpdir, "last")]


# %%
#######################################
# Section 5 - Shared Trainer Front Matter
#######################################


def _common_parser():
    parser = argparse.ArgumentParser()
    add_common_trainer_args(parser)
    return parser


def test_20_commontrainerargs_parse_with_the_two_required_flags():
    args = _common_parser().parse_args(
        ["--model_name_or_path", "m", "--checkpoint_dir", "c", "--train_dataset_dir", "a", "b"]
    )
    assert args.train_dataset_dir == ["a", "b"]
    assert args.dataset_type == "parquet"
    assert args.warmup_ratio is None and args.warmup_steps == 0.0
    assert args.report_to == "none"
    assert args.shuffle_dataset is False

    for missing in (["--model_name_or_path", "m"], ["--checkpoint_dir", "c"]):
        try:
            _common_parser().parse_args(missing)
        except SystemExit:
            pass
        else:
            raise AssertionError(f"{missing} must not parse without the other required flag")


class FakeLogger:
    def __init__(self):
        self.warnings = []

    def info(self, message):
        pass

    def warning(self, message):
        self.warnings.append(message)


def test_21_resolvewarmup_forwards_the_deprecated_ratio():
    logger = FakeLogger()

    untouched = argparse.Namespace(warmup_ratio=None, warmup_steps=5.0)
    resolve_warmup(untouched, True, logger)
    assert untouched.warmup_steps == 5.0 and logger.warnings == []

    forwarded = argparse.Namespace(warmup_ratio=0.1, warmup_steps=0.0)
    resolve_warmup(forwarded, True, logger)
    assert forwarded.warmup_steps == 0.1
    assert len(logger.warnings) == 1

    # Only the master process warns.
    resolve_warmup(argparse.Namespace(warmup_ratio=0.1, warmup_steps=0.0), False, logger)
    assert len(logger.warnings) == 1

    try:
        resolve_warmup(argparse.Namespace(warmup_ratio=0.1, warmup_steps=10.0), True, logger)
    except SystemExit as exc:
        assert "mutually exclusive" in str(exc)
    else:
        raise AssertionError("--warmup_ratio together with --warmup_steps must exit")


class FakeShuffleable:
    def __init__(self):
        self.shuffle_calls = []

    def shuffle(self, seed):
        self.shuffle_calls.append(seed)
        return self


def test_22_loadandshuffledataset_follows_the_common_flags():
    dataset = FakeShuffleable()
    FakeDatasetsModule.return_value = dataset

    with tempfile.TemporaryDirectory() as tmpdir:
        shard = os.path.join(tmpdir, "a.parquet")
        open(shard, "w").close()
        argv = ["--model_name_or_path", "m", "--checkpoint_dir", "c", "--train_dataset_dir", shard]

        args = _common_parser().parse_args(argv + ["--seed", "7", "--shuffle_dataset"])
        assert load_and_shuffle_dataset(args, FakeState(), FakeLogger()) is dataset
        assert dataset.shuffle_calls == [7]
        assert FakeDatasetsModule.last_load_dataset_kwargs["kwargs"]["data_files"] == [shard]

        args = _common_parser().parse_args(argv)
        load_and_shuffle_dataset(args, FakeState(), FakeLogger())
        assert dataset.shuffle_calls == [7]


def test_23_splitdatasetfromargs_uses_the_common_flags():
    with tempfile.TemporaryDirectory() as tmpdir:
        args = _common_parser().parse_args(
            [
                "--model_name_or_path",
                "m",
                "--checkpoint_dir",
                tmpdir,
                "--test_size",
                "2",
                "--seed",
                "123",
                "--save_test_set",
            ]
        )
        dataset = FakeSplittableDataset()
        state = FakeState()
        result = split_dataset_from_args(dataset, args, True, state)

        assert result["train"] == "train-split"
        assert dataset.train_test_split_calls == [(2, 123)]
        assert os.path.exists(os.path.join(tmpdir, "test_set.jsonl"))
