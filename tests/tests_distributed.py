"""
CPU-only pre-flight test suite for the unified distributed trainer codebase.

Run with:
    pytest tests/tests_distributed.py

All tests use synthetic data and tiny model configs so they complete
in seconds on a standard desktop CPU without any GPU, DDP, FSDP, or SLURM dependency.

Requirements:
- torch
- transformers
- datasets
- numpy
- pyyaml
"""

# %%
#######################################
# 0. Setup for Testing
#######################################
import atexit
import contextlib
import json
import logging
import math
import os
import shutil
import sys
import tempfile

import pytest
import torch
import yaml

sys.pycache_prefix = os.path.join(tempfile.gettempdir(), "pycache")
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
DISTRIBUTED_DIR = os.path.join(REPO_ROOT, "distributed")
if DISTRIBUTED_DIR not in sys.path:
    sys.path.insert(0, DISTRIBUTED_DIR)

GENERATED_BOOTSTRAP_CHECKPOINT_DIR = os.path.join(REPO_ROOT, "checkpoints", "S1", ".step_00000")
GENERATED_BOOTSTRAP_CHECKPOINT_PREEXISTED = os.path.exists(GENERATED_BOOTSTRAP_CHECKPOINT_DIR)


def cleanup_generated_bootstrap_checkpoint():
    """Remove the default bootstrap checkpoint if this test run created it."""
    if GENERATED_BOOTSTRAP_CHECKPOINT_PREEXISTED:
        return
    if os.path.isdir(GENERATED_BOOTSTRAP_CHECKPOINT_DIR):
        shutil.rmtree(GENERATED_BOOTSTRAP_CHECKPOINT_DIR)
        for directory in [
            os.path.dirname(GENERATED_BOOTSTRAP_CHECKPOINT_DIR),
            os.path.dirname(os.path.dirname(GENERATED_BOOTSTRAP_CHECKPOINT_DIR)),
        ]:
            with contextlib.suppress(OSError):
                os.rmdir(directory)


atexit.register(cleanup_generated_bootstrap_checkpoint)


# %%
#######################################
# 1. TrainingArguments & Config Loading
#######################################

from specifications import TrainingArguments  # noqa: E402


def test_training_args_defaults():
    """TrainingArguments can be created with all defaults."""
    args = TrainingArguments()
    assert args.micro_batch_size == 32
    assert args.seed == 1337
    assert args.optimizer_type == "adamw"
    assert args.bf16 is False
    assert args.sanity_check is False
    assert args.eval_only is False
    assert args.fsdp_mixed_precision is True
    assert args.sequence_parallel is False
    assert args.sp_shard is None
    assert args.full_shard is True
    assert args.cpu_offload is False
    assert args.explicit_prefetching is False
    assert args.enable_expert_parallelism is False
    assert args.use_kernels is False
    assert args.max_num_proc_for_dataset_loading == 16
    assert args.prebuilt_dataset_dir is None


def test_training_args_from_yaml():
    """TrainingArguments can be populated directly from a YAML file path."""
    cfg = {
        "micro_batch_size": 8,
        "total_batch_size": 1024,
        "seed": 99,
        "bf16": True,
        "eval_only": True,
        "optimizer_type": "muon_adam",
        "lr_decay_type": "wsd",
    }
    with tempfile.NamedTemporaryFile("w", suffix=".yml", delete=False) as f:
        yaml.dump(cfg, f)
        tmp_path = f.name
    try:
        args = TrainingArguments.from_yaml(tmp_path)
        assert args.micro_batch_size == 8
        assert args.total_batch_size == 1024
        assert args.seed == 99
        assert args.bf16 is True
        assert args.eval_only is True
        assert args.optimizer_type == "muon_adam"
    finally:
        os.unlink(tmp_path)


def test_training_args_to_dict_includes_runtime_fields():
    """TrainingArguments.to_dict serializes both YAML and runtime-populated fields."""
    args = TrainingArguments(micro_batch_size=8, stage_name="S2")
    args.max_position_embeddings = 4096
    args.vocab_size = 32000

    serialized = args.to_dict()

    assert serialized["micro_batch_size"] == 8
    assert serialized["stage_name"] == "S2"
    assert serialized["max_position_embeddings"] == 4096
    assert serialized["vocab_size"] == 32000


def test_training_args_invalid_field():
    """Passing an unknown field should raise TypeError."""
    raised = False
    try:
        TrainingArguments(nonexistent_field=True)
    except TypeError:
        raised = True
    assert raised, "Expected TypeError for unknown field"


def test_training_args_fsdp_override():
    """FSDP-specific fields can be overridden."""
    args = TrainingArguments(
        fsdp_mixed_precision=False,
        sequence_parallel=True,
        sp_shard=4,
        full_shard=False,
        cpu_offload=True,
        explicit_prefetching=True,
    )
    assert args.fsdp_mixed_precision is False
    assert args.sequence_parallel is True
    assert args.sp_shard == 4
    assert args.full_shard is False
    assert args.cpu_offload is True
    assert args.explicit_prefetching is True


def test_sequence_parallel_plans():
    """TP/SP plans reference real modules for every supported architecture."""
    from model_setup import _validate_fp8_sequence_parallel_plan, build_sequence_parallel_plan
    from transformers import (
        LlamaConfig,
        LlamaForCausalLM,
        Qwen3_5ForCausalLM,
        Qwen3_5MoeForCausalLM,
        Qwen3_5MoeTextConfig,
        Qwen3_5TextConfig,
        Qwen3Config,
        Qwen3ForCausalLM,
        Qwen3MoeConfig,
        Qwen3MoeForCausalLM,
    )

    common = {
        "vocab_size": 32,
        "hidden_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
    }
    hybrid = {
        **common,
        "num_hidden_layers": 2,
        "head_dim": 4,
        "linear_key_head_dim": 4,
        "linear_value_head_dim": 4,
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 4,
        "layer_types": ["linear_attention", "full_attention"],
        "attention_dropout": 0.0,
    }
    architectures = [
        (LlamaForCausalLM, LlamaConfig(intermediate_size=32, **common)),
        (Qwen3ForCausalLM, Qwen3Config(intermediate_size=32, head_dim=4, **common)),
        (
            Qwen3MoeForCausalLM,
            Qwen3MoeConfig(
                moe_intermediate_size=8,
                num_experts=2,
                num_experts_per_tok=1,
                head_dim=4,
                **common,
            ),
        ),
        (Qwen3_5ForCausalLM, Qwen3_5TextConfig(intermediate_size=32, **hybrid)),
        (
            Qwen3_5MoeForCausalLM,
            Qwen3_5MoeTextConfig(
                moe_intermediate_size=8,
                shared_expert_intermediate_size=8,
                num_experts=2,
                num_experts_per_tok=1,
                **hybrid,
            ),
        ),
    ]

    with torch.device("meta"):
        for model_class, config in architectures:
            model = model_class(config)
            plan = build_sequence_parallel_plan(model)
            assert set(plan) <= set(dict(model.named_modules()))
            assert not any("mlp.experts" in key for key in plan)
            assert not any("mlp.shared_expert" in key for key in plan)

    class Float8Linear(torch.nn.Linear):
        pass

    with torch.device("meta"):
        model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=32,
                hidden_size=32,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=4,
            )
        )
        model.model.layers[0].mlp.gate_proj = Float8Linear(32, 32, bias=False)
        plan = build_sequence_parallel_plan(model, fp8_enabled=True)
        _validate_fp8_sequence_parallel_plan(model, plan, sp_size=2)
        try:
            _validate_fp8_sequence_parallel_plan(model, plan, sp_size=4)
        except ValueError as error:
            assert "divisible by 16" in str(error)
        else:
            raise AssertionError("Expected invalid local FP8 shard alignment")


# %%
#######################################
# 2. MFU Calculation
#######################################

from mfu import (  # noqa: E402
    PEAK_BF16_FLOPS_BY_HARDWARE,
    PEAK_FP8_FLOPS_BY_HARDWARE,
    MFUContext,
    TrainingPerformanceMetrics,
    _full_attention_macs_per_token,
    _linear_attention_macs_per_token,
    _mlp_macs_per_token,
    calculate_training_metrics,
    create_mfu_context,
)


def test_peak_flops_registry():
    """Known hardware entries exist in the registry."""
    assert "a100" in PEAK_BF16_FLOPS_BY_HARDWARE
    assert "a40" in PEAK_BF16_FLOPS_BY_HARDWARE
    assert PEAK_BF16_FLOPS_BY_HARDWARE["a100"] == 312e12


def test_create_mfu_context():
    """create_mfu_context builds a correct MFUContext from mock args."""
    args = TrainingArguments()
    args.num_hidden_layers = 12
    args.num_attention_heads = 12
    args.head_dim = 64
    args.max_position_embeddings = 512
    ctx = create_mfu_context(args, "a100", num_parameters=125_000_000)
    assert isinstance(ctx, MFUContext)
    assert ctx.peak_flops == 312e12
    assert ctx.num_parameters == 125_000_000
    assert ctx.sequence_length == 512


def test_create_mfu_context_unsupported_hardware():
    """create_mfu_context raises on unknown hardware."""
    args = TrainingArguments()
    args.num_hidden_layers = 12
    args.num_attention_heads = 12
    args.head_dim = 64
    args.max_position_embeddings = 512
    raised = False
    try:
        create_mfu_context(args, "tpu_v5", num_parameters=1)
    except ValueError:
        raised = True
    assert raised, "Expected ValueError for unsupported hardware"


def test_create_mfu_context_fp8_uses_fp8_peak():
    """When fp8_enabled=True and the hardware has an FP8 entry, the FP8 peak is used."""
    args = TrainingArguments()
    args.num_hidden_layers = 12
    args.num_attention_heads = 12
    args.head_dim = 64
    args.max_position_embeddings = 512

    ctx = create_mfu_context(args, "h100", num_parameters=125_000_000, fp8_enabled=True)
    assert ctx.peak_flops == PEAK_FP8_FLOPS_BY_HARDWARE["h100"]
    assert ctx.peak_flops != PEAK_BF16_FLOPS_BY_HARDWARE["h100"]


def test_create_mfu_context_fp8_falls_back_to_bf16():
    """When fp8_enabled=True but the hardware is not in the FP8 table, fall back to BF16."""
    args = TrainingArguments()
    args.num_hidden_layers = 12
    args.num_attention_heads = 12
    args.head_dim = 64
    args.max_position_embeddings = 512

    # A100 has no FP8 entry, so it must fall back to its BF16 peak.
    ctx = create_mfu_context(args, "a100", num_parameters=125_000_000, fp8_enabled=True)
    assert ctx.peak_flops == PEAK_BF16_FLOPS_BY_HARDWARE["a100"]

    # Verify fp8_enabled=False still uses BF16 (existing behaviour).
    ctx_no_fp8 = create_mfu_context(args, "a100", num_parameters=125_000_000)
    assert ctx_no_fp8.peak_flops == PEAK_BF16_FLOPS_BY_HARDWARE["a100"]


def test_calculate_training_metrics():
    """calculate_training_metrics returns sensible values."""
    ctx = MFUContext(
        peak_flops=312e12,
        num_parameters=125_000_000,
        num_hidden_layers=12,
        num_attention_heads=12,
        head_dim=64,
        sequence_length=512,
    )
    metrics = calculate_training_metrics(
        mfu_context=ctx,
        micro_batch_size=4,
        gradient_accumulation_steps=2,
        world_size=1,
        dt=1.0,
    )
    assert isinstance(metrics, TrainingPerformanceMetrics)
    assert metrics.tokens_processed == 4 * 2 * 512 * 1
    assert metrics.global_tokens_per_sec > 0
    assert metrics.tokens_per_sec_per_gpu == metrics.global_tokens_per_sec
    assert metrics.mfu > 0


def test_calculate_training_metrics_rejects_invalid_inputs():
    """Invalid timing must raise."""
    ctx = MFUContext(
        peak_flops=312e12,
        num_parameters=125_000_000,
        num_hidden_layers=12,
        num_attention_heads=12,
        head_dim=64,
        sequence_length=512,
    )
    raised = False
    try:
        calculate_training_metrics(ctx, 4, 2, 1, dt=0.0)
    except ValueError:
        raised = True
    assert raised


def _make_qwen3_5_hybrid_context(**overrides):
    """Helper: build an MFUContext shaped like a Qwen3.5 hybrid model."""
    defaults = {
        "peak_flops": 312e12,
        "num_parameters": 0,
        "num_hidden_layers": 32,
        "num_attention_heads": 30,
        "head_dim": 128,
        "sequence_length": 1024,
        "hidden_size": 3840,
        "vocab_size": 100352,
        "intermediate_size": 11008,
        "num_key_value_heads": 6,
        "linear_num_key_heads": 30,
        "linear_num_value_heads": 30,
        "linear_key_head_dim": 96,
        "linear_value_head_dim": 192,
        "linear_conv_kernel_dim": 4,
        "linear_chunk_size": 256,
    }
    defaults.update(overrides)
    return MFUContext(**defaults)


def test_full_attention_macs_formula():
    """Verify _full_attention_macs_per_token for an MHA config."""
    ctx = MFUContext(
        peak_flops=312e12,
        num_parameters=0,
        num_hidden_layers=4,
        num_attention_heads=12,
        head_dim=128,
        sequence_length=1024,
        hidden_size=1536,
        vocab_size=100352,
        intermediate_size=512,
    )
    d, s, h, head_dim = 1536, 1024, 12, 128
    q_dim = h * head_dim
    expected = 2 * d * q_dim + 2 * d * q_dim + 2 * d * s + 3 * d * 512
    assert _full_attention_macs_per_token(ctx) == expected


def test_full_attention_macs_gqa():
    """GQA: K/V projection cost scales with num_key_value_heads."""
    base = {
        "peak_flops": 312e12,
        "num_parameters": 0,
        "num_hidden_layers": 4,
        "num_attention_heads": 12,
        "head_dim": 128,
        "sequence_length": 1024,
        "hidden_size": 1536,
        "vocab_size": 100352,
        "intermediate_size": 512,
    }
    ctx = MFUContext(num_key_value_heads=4, **base)
    d, s, head_dim = 1536, 1024, 128
    q_dim = 12 * head_dim
    kv_dim = 4 * head_dim
    expected = 2 * d * q_dim + 2 * d * kv_dim + 2 * d * s + 3 * d * 512
    assert _full_attention_macs_per_token(ctx) == expected
    mha_ctx = MFUContext(num_key_value_heads=12, **base)
    assert _full_attention_macs_per_token(ctx) < _full_attention_macs_per_token(mha_ctx)


def test_linear_attention_macs_formula():
    """Verify _linear_attention_macs_per_token matches a hand-derived reference."""
    ctx = _make_qwen3_5_hybrid_context()
    d = 3840
    nk = 30
    nv = 30
    dk = 96
    dv = 192
    k = nk * dk  # 2880
    v = nv * dv  # 5760
    L = 256
    K = 4

    # Replicate the source-of-truth formula in the module under test.
    expected = (
        d * (2 * k + 2 * v + 2 * nv)  # projections
        + K * (2 * k + v)  # conv
        + nv * (2 * L * dk + L * dv + (2 * L * L) // 3)  # intra
        + nv * ((L * dk) // 2 + (L * dv) // 2 + 3 * dk * dv)  # inter
        + nv * (6 * dk + 5 * dv)  # elem_ops
        + d * v  # out_proj
        + 3 * d * 11008  # MLP
    )
    assert _linear_attention_macs_per_token(ctx) == expected


def test_hybrid_linear_attention_mfu():
    """End-to-end MFU for a Qwen3.5-shaped hybrid (full + linear) model."""
    layer_types = tuple(
        "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(32)
    )
    ctx = _make_qwen3_5_hybrid_context(layer_types=layer_types)
    metrics = calculate_training_metrics(ctx, 4, 1, 1, dt=1.0)
    assert metrics.mfu > 0


def test_create_mfu_context_hybrid_fields():
    """create_mfu_context extracts layer_types + linear-attention fields from args."""
    args = TrainingArguments()
    args.num_hidden_layers = 4
    args.num_attention_heads = 12
    args.head_dim = 128
    args.max_position_embeddings = 1024
    args.hidden_size = 1536
    args.vocab_size = 100352
    args.intermediate_size = 512
    args.layer_types = [
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    ]
    args.linear_num_key_heads = 16
    args.linear_num_value_heads = 32
    args.linear_key_head_dim = 128
    args.linear_value_head_dim = 128

    ctx = create_mfu_context(args, "a100", num_parameters=0)

    assert ctx.hidden_size == 1536
    assert ctx.vocab_size == 100352
    assert ctx.layer_types == (
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    )
    assert ctx.linear_num_key_heads == 16
    assert ctx.linear_value_head_dim == 128


def test_mlp_macs_dense_vs_moe():
    """MLP MAC term should reflect *active* compute when MoE fields are set,
    and fall back to the dense intermediate_size otherwise."""
    dense_ctx = _make_qwen3_5_hybrid_context()
    d = 3840
    assert _mlp_macs_per_token(dense_ctx) == 3 * d * 11008

    moe_ctx = _make_qwen3_5_hybrid_context(
        num_experts_per_tok=8,
        moe_intermediate_size=768,
        shared_intermediate_size=2048,
    )
    expected_moe = 3 * d * 768 * 8 + 3 * d * 2048
    assert _mlp_macs_per_token(moe_ctx) == expected_moe
    # MoE branch differs from the dense fallback.
    assert _mlp_macs_per_token(moe_ctx) != _mlp_macs_per_token(dense_ctx)


def test_hybrid_moe_mfu_qwen3_5_like():
    """End-to-end MFU calculation for a Qwen3.5-MoE hybrid config."""
    layer_types = tuple(
        "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(24)
    )
    ctx = _make_qwen3_5_hybrid_context(
        num_hidden_layers=24,
        layer_types=layer_types,
        num_experts_per_tok=8,
        moe_intermediate_size=768,
        shared_intermediate_size=0,
    )
    metrics = calculate_training_metrics(ctx, 2, 1, 1, dt=1.0)
    assert metrics.mfu > 0

    ctx_no_moe = _make_qwen3_5_hybrid_context(
        num_hidden_layers=24,
        layer_types=layer_types,
    )
    metrics_no_moe = calculate_training_metrics(ctx_no_moe, 2, 1, 1, dt=1.0)
    # MoE-active MLP cost differs from the dense MLP cost; the two MFUs must
    # differ unless they happen to coincide, which they shouldn't here.
    assert metrics.mfu != metrics_no_moe.mfu


def test_create_mfu_context_moe_fields():
    """create_mfu_context extracts MoE fields from args."""
    args = TrainingArguments()
    args.num_hidden_layers = 24
    args.num_attention_heads = 12
    args.head_dim = 128
    args.max_position_embeddings = 1024
    args.num_experts_per_tok = 8
    args.moe_intermediate_size = 768
    args.shared_intermediate_size = 2048

    ctx = create_mfu_context(args, "a100", num_parameters=0)

    assert ctx.num_experts_per_tok == 8
    assert ctx.moe_intermediate_size == 768
    assert ctx.shared_intermediate_size == 2048


# %%
#######################################
# 3. Collate Function
#######################################

from data_loading import create_collate_fn  # noqa: E402


def test_collate_fn_generates_and_masks_labels():
    """Collate creates labels from input_ids and masks configured token IDs."""
    collate = create_collate_fn(mask_token_ids=set())
    batch = collate([{"input_ids": torch.tensor([1, 2, 3, 4, 5])}])
    assert "labels" in batch
    assert "input_ids" in batch
    assert torch.equal(batch["labels"], batch["input_ids"])

    pad_id, eos_id = 0, 2
    collate = create_collate_fn(mask_token_ids={pad_id, eos_id})
    examples = [
        {"input_ids": torch.tensor([0, 1, 2, 3, 0])},
        {"input_ids": torch.tensor([4, 5, 0, 6, 7])},
    ]
    batch = collate(examples)
    labels = batch["labels"]
    assert batch["input_ids"].shape == (2, 5)
    assert labels.shape == (2, 5)
    # positions with token 0 or 2 should be -100
    assert labels[0, 0].item() == -100
    assert labels[0, 2].item() == -100
    assert labels[0, 4].item() == -100
    assert labels[1, 2].item() == -100
    # other positions should be unchanged
    assert labels[0, 1].item() == 1
    assert labels[0, 3].item() == 3
    assert labels[1, 0].item() == 4


def test_collate_fn_preserves_existing_labels():
    """If the example already contains labels, the collate fn should trust them."""
    collate = create_collate_fn(mask_token_ids={0})
    existing_labels = torch.tensor([10, 20, 30])
    examples = [{"input_ids": torch.tensor([0, 1, 2]), "labels": existing_labels}]
    batch = collate(examples)
    assert torch.equal(batch["labels"], existing_labels.unsqueeze(0))


# %%
#######################################
# 4. Sanity-Check Dataset & DataLoader
#######################################

from data_loading import (  # noqa: E402
    DataLoaderBundle,
    RandomTokenDataset,
    _load_sanity_check_datasets,
    prepare_dataloaders,
)
from transformers import AutoTokenizer  # noqa: E402

# We use a tiny public tokenizer for tests.
_TINY_TOKENIZER_NAME = "gpt2"
_tokenizer = AutoTokenizer.from_pretrained(_TINY_TOKENIZER_NAME)


def _make_sanity_args(**overrides):
    """Return TrainingArguments configured for sanity-check mode with tiny sizes."""
    defaults = {
        "sanity_check": True,
        "sanity_check_num_samples": 64,
        "micro_batch_size": 4,
        "eval_micro_batch_size": 4,
        "pin_memory": False,
        "num_workers_for_dataloader": 0,
        "prefetch_factor": None,
        "shuffle_dataset": False,
        "additional_mask_token_ids": None,
        "seed": 42,
    }
    defaults.update(overrides)
    args = TrainingArguments(
        **{k: v for k, v in defaults.items() if k in TrainingArguments.__dataclass_fields__}
    )
    # Set runtime fields that would normally be set by model_setup.py
    args.max_position_embeddings = 32
    args.vocab_size = _tokenizer.vocab_size
    return args


def test_load_sanity_check_datasets():
    """_load_sanity_check_datasets returns lazy RandomTokenDatasets with correct sizes."""
    args = _make_sanity_args()
    train_ds, val_ds = _load_sanity_check_datasets(args)

    # Correct types and lengths.
    assert isinstance(train_ds, RandomTokenDataset)
    assert isinstance(val_ds, RandomTokenDataset)
    assert len(train_ds) == 64
    assert len(val_ds) == max(1, int(64 * 0.1))

    # Correct sample shape and keys.
    sample = train_ds[0]
    assert "input_ids" in sample
    assert sample["input_ids"].shape == (32,)
    assert sample["input_ids"].dtype == torch.long

    # All token ids within vocab range.
    assert (sample["input_ids"] >= 0).all()
    assert (sample["input_ids"] < args.vocab_size).all()

    # Deterministic: same index always returns identical data.
    assert torch.equal(train_ds[0]["input_ids"], train_ds[0]["input_ids"])
    assert torch.equal(train_ds[7]["input_ids"], train_ds[7]["input_ids"])

    # Different indices produce different sequences.
    assert not torch.equal(train_ds[0]["input_ids"], train_ds[1]["input_ids"])

    # Train and val seeds are disjoint (val seed = seed + num_samples).
    assert not torch.equal(train_ds[0]["input_ids"], val_ds[0]["input_ids"])

    # Learnable patterns: even-idx samples contain a copy-next run,
    # odd-idx samples contain a repeating bigram.
    even_ids = train_ds[0]["input_ids"]
    diffs = (even_ids[1:] - even_ids[:-1]) % args.vocab_size
    # There must be a contiguous run of at least `pattern_len - 1` ones.
    pattern_len = max(2, int(32 * 0.3))  # matches default pattern_ratio
    ones_run = 0
    max_run = 0
    for d in diffs:
        if d.item() == 1:
            ones_run += 1
            max_run = max(max_run, ones_run)
        else:
            ones_run = 0
    assert max_run >= pattern_len - 1, f"Expected copy-next run >= {pattern_len - 1}, got {max_run}"

    odd_ids = train_ds[1]["input_ids"]
    # Find any window of `pattern_len` elements that alternates between exactly two values.
    found_bigram = False
    for start in range(len(odd_ids) - pattern_len + 1):
        window = odd_ids[start : start + pattern_len]
        unique = torch.unique(window)
        if len(unique) == 2 and all(window[j] == window[j - 2] for j in range(2, len(window))):
            found_bigram = True
            break
    assert found_bigram, "Expected a repeating bigram pattern in odd-idx sample"


def test_prepare_dataloaders_sanity():
    """prepare_dataloaders returns valid train and validation loaders."""
    args = _make_sanity_args()
    bundle = prepare_dataloaders(
        args=args,
        tokenizer=_tokenizer,
        world_size=1,
        rank=0,
    )
    assert isinstance(bundle, DataLoaderBundle)
    assert bundle.num_train_samples == 64
    assert bundle.num_val_samples == max(1, int(64 * 0.1))
    train_batch = next(iter(bundle.train_dataloader))
    assert "input_ids" in train_batch
    assert "labels" in train_batch
    assert train_batch["input_ids"].shape[0] <= args.micro_batch_size
    assert train_batch["input_ids"].shape[1] == 32
    val_batch = next(iter(bundle.val_dataloader))
    assert "input_ids" in val_batch
    assert val_batch["input_ids"].shape[1] == 32


def test_prepare_dataloaders_dp_partitioning_for_sequence_parallelism():
    """SP peers share a DP rank and batch while distinct DP ranks partition samples."""
    args = _make_sanity_args(shuffle_dataset=False, num_workers_for_dataloader=0)
    dp_rank_0 = prepare_dataloaders(args, _tokenizer, world_size=2, rank=0)
    sp_peer = prepare_dataloaders(args, _tokenizer, world_size=2, rank=0)
    dp_rank_1 = prepare_dataloaders(args, _tokenizer, world_size=2, rank=1)

    rank_0_batch = next(iter(dp_rank_0.train_dataloader))["input_ids"]
    peer_batch = next(iter(sp_peer.train_dataloader))["input_ids"]
    rank_1_batch = next(iter(dp_rank_1.train_dataloader))["input_ids"]

    assert torch.equal(rank_0_batch, peer_batch)
    assert not torch.equal(rank_0_batch, rank_1_batch)


def test_prepare_dataloaders_sanity_without_tokenizer_uses_additional_mask_ids():
    """When tokenizer is None, prepare_dataloaders still applies additional_mask_token_ids."""
    probe_args = _make_sanity_args()
    train_ds, _ = _load_sanity_check_datasets(probe_args)
    token_to_mask = int(train_ds[0]["input_ids"][0].item())

    args = _make_sanity_args(additional_mask_token_ids=[token_to_mask])
    bundle = prepare_dataloaders(
        args=args,
        tokenizer=None,
        world_size=1,
        rank=0,
    )

    train_batch = next(iter(bundle.train_dataloader))
    masked_positions = train_batch["input_ids"] == token_to_mask
    assert masked_positions.any(), "Expected at least one occurrence of the extra masked token ID"
    assert torch.all(train_batch["labels"][masked_positions] == -100)


def test_prepare_dataloaders_disable_token_masking():
    """`disable_token_masking` keeps pad/EOS/BOS as targets; extra IDs are still masked."""
    special = {
        token_id
        for token_id in (
            _tokenizer.pad_token_id,
            _tokenizer.eos_token_id,
            _tokenizer.bos_token_id,
        )
        if token_id is not None
    }

    # Default: the tokenizer's special tokens are masked automatically.
    bundle = prepare_dataloaders(_make_sanity_args(), _tokenizer, world_size=1, rank=0)
    assert bundle.mask_token_ids == special

    # Disabled: the special tokens are kept, but explicitly requested IDs still apply.
    extra_id = 1234
    args = _make_sanity_args(disable_token_masking=True, additional_mask_token_ids=[extra_id])
    bundle = prepare_dataloaders(args, _tokenizer, world_size=1, rank=0)
    assert bundle.mask_token_ids == {extra_id}

    # Disabled with no extra IDs: nothing is masked at all.
    args = _make_sanity_args(disable_token_masking=True)
    bundle = prepare_dataloaders(args, _tokenizer, world_size=1, rank=0)
    assert bundle.mask_token_ids == set()
    batch = next(iter(bundle.train_dataloader))
    assert torch.equal(batch["labels"], batch["input_ids"])


def test_dataloader_custom_collate():
    """Custom collate function is respected when passed to prepare_dataloaders."""
    args = _make_sanity_args()
    custom_called = [False]

    def custom_collate(examples):
        custom_called[0] = True
        from transformers import default_data_collator

        return default_data_collator(examples)

    bundle = prepare_dataloaders(
        args=args,
        tokenizer=_tokenizer,
        world_size=1,
        rank=0,
        collate_fn=custom_collate,
    )
    _ = next(iter(bundle.train_dataloader))
    assert custom_called[0], "Custom collate function was not used"


# %%
#######################################
# 5. Model Initialization (CPU)
#######################################

from model_setup import (  # noqa: E402
    ModelInitializationResult,
    _build_model_from_config,
    _compute_active_trainable_params,
    _create_tokenizer,
    _freeze_non_attention_blocks,
    _iter_transformer_blocks,
    _resolve_checkpoint_path,
    prepare_training_components,
)
from transformers import AutoConfig  # noqa: E402


def test_resolve_checkpoint_path_empty_latest_and_direct():
    """Checkpoint resolution handles empty, latest step, and direct paths."""
    assert _resolve_checkpoint_path(None) is None
    assert _resolve_checkpoint_path("") is None
    tmp = tempfile.mkdtemp()
    try:
        for step in [1, 5, 10]:
            os.makedirs(os.path.join(tmp, f"step_{step}"))
        result = _resolve_checkpoint_path(tmp)
        assert result.endswith("step_10")
    finally:
        shutil.rmtree(tmp)

    tmp = tempfile.mkdtemp()
    try:
        result = _resolve_checkpoint_path(tmp)
        # no step_ dirs → falls through to original path
        assert result == tmp
    finally:
        shutil.rmtree(tmp)


def _create_tiny_model_config(tmpdir):
    """Write a minimal GPT-2-like config.json and return its path."""
    config = {
        "architectures": ["GPT2LMHeadModel"],
        "model_type": "gpt2",
        "n_embd": 64,
        "n_head": 2,
        "n_layer": 2,
        "n_positions": 64,
        "vocab_size": 1000,
        "n_inner": 256,
        "activation_function": "gelu_new",
        "bos_token_id": 0,
        "eos_token_id": 0,
    }
    config_path = os.path.join(tmpdir, "config.json")
    with open(config_path, "w") as f:
        json.dump(config, f)
    return tmpdir


def test_build_model_no_config_raises():
    """Missing path_to_model_config raises ValueError."""
    args = TrainingArguments(path_to_model_config=None)
    raised = False
    try:
        _build_model_from_config(args, _tokenizer, torch.float32, master_process=True)
    except ValueError:
        raised = True
    assert raised


def test_prepare_training_components_cpu():
    """Full prepare_training_components pipeline on CPU with a tiny config."""
    tmpdir = tempfile.mkdtemp()
    try:
        config_dir = _create_tiny_model_config(tmpdir)
        args = TrainingArguments(
            path_to_model_config=config_dir,
            tokenizer_name_or_path=_TINY_TOKENIZER_NAME,
            attn_implementation="eager",
            cache_dir=tmpdir,
            checkpoint_dir=tmpdir,
            stage_name="test",
            torch_compile=False,
            use_liger_kernel=False,
            gradient_checkpointing=False,
            mat_mul_precision="highest",
            tf32=False,
            bf16=False,
        )
        result = prepare_training_components(
            args=args,
            device="cpu",
            master_process=True,
        )
        assert isinstance(result, ModelInitializationResult)
        assert result.model is not None
        assert result.tokenizer is not None
        assert result.precision == torch.float32
        assert result.checkpoint_path is None
        assert result.trainable_params > 0
        # Dense model: active params == total params
        assert result.active_trainable_params == result.trainable_params
        # Runtime fields should be populated on args
        assert result.args.max_position_embeddings is not None
        assert result.args.vocab_size is not None
        assert result.args.num_hidden_layers == 2
        assert result.args.num_attention_heads == 2
    finally:
        shutil.rmtree(tmpdir)


def test_prepare_training_components_bf16():
    """prepare_training_components with bf16=True uses bfloat16 precision."""
    tmpdir = tempfile.mkdtemp()
    try:
        config_dir = _create_tiny_model_config(tmpdir)
        args = TrainingArguments(
            path_to_model_config=config_dir,
            tokenizer_name_or_path=_TINY_TOKENIZER_NAME,
            attn_implementation="eager",
            cache_dir=tmpdir,
            checkpoint_dir=tmpdir,
            stage_name="test",
            torch_compile=False,
            use_liger_kernel=False,
            gradient_checkpointing=False,
            mat_mul_precision="highest",
            tf32=False,
            bf16=True,
        )
        result = prepare_training_components(args=args, device="cpu", master_process=True)
        assert result.precision == torch.bfloat16
    finally:
        shutil.rmtree(tmpdir)


def test_create_tokenizer_no_source_from_scratch_returns_none():
    """Scratch training without tokenizer_name_or_path or base_model returns None."""
    args = TrainingArguments(continual_pretraining=False)
    tokenizer = _create_tokenizer(args, master_process=True)
    assert tokenizer is None


def test_create_tokenizer_no_source_continual_raises():
    """Continual pretraining still requires tokenizer_name_or_path or base_model."""
    args = TrainingArguments(continual_pretraining=True)
    raised = False
    try:
        _create_tokenizer(args, master_process=True)
    except ValueError:
        raised = True
    assert raised


def test_prepare_training_components_cpu_without_tokenizer():
    """Scratch training from config works with a null tokenizer and preserves config vocab size."""
    tmpdir = tempfile.mkdtemp()
    try:
        config_dir = _create_tiny_model_config(tmpdir)
        args = TrainingArguments(
            path_to_model_config=config_dir,
            tokenizer_name_or_path=None,
            base_model=None,
            continual_pretraining=False,
            attn_implementation="eager",
            cache_dir=tmpdir,
            checkpoint_dir=tmpdir,
            stage_name="test",
            torch_compile=False,
            use_liger_kernel=False,
            gradient_checkpointing=False,
            mat_mul_precision="highest",
            tf32=False,
            bf16=False,
        )
        result = prepare_training_components(
            args=args,
            device="cpu",
            master_process=True,
        )
        assert isinstance(result, ModelInitializationResult)
        assert result.tokenizer is None
        assert result.args.vocab_size == 1000
        assert result.model.config.vocab_size == 1000
    finally:
        shutil.rmtree(tmpdir)


def test_prepare_training_components_continual_resizes_embeddings_to_tokenizer():
    """Continual pretraining resizes embeddings upward when tokenizer is larger than the base model."""
    from transformers import AutoModelForCausalLM

    tmpdir = tempfile.mkdtemp()
    try:
        base_model_dir = os.path.join(tmpdir, "base_model")
        os.makedirs(base_model_dir, exist_ok=True)
        config_dir = _create_tiny_model_config(base_model_dir)
        base_config = AutoConfig.from_pretrained(config_dir)
        base_model = AutoModelForCausalLM.from_config(base_config, attn_implementation="eager")
        base_model.save_pretrained(base_model_dir)

        tokenizer_dir = os.path.join(tmpdir, "tokenizer")
        tokenizer = AutoTokenizer.from_pretrained(_TINY_TOKENIZER_NAME)
        tokenizer.add_special_tokens({"additional_special_tokens": ["<extra_test_token>"]})
        tokenizer.save_pretrained(tokenizer_dir)

        args = TrainingArguments(
            base_model=base_model_dir,
            tokenizer_name_or_path=tokenizer_dir,
            continual_pretraining=True,
            attn_implementation="eager",
            cache_dir=tmpdir,
            checkpoint_dir=tmpdir,
            stage_name="test",
            torch_compile=False,
            use_liger_kernel=False,
            gradient_checkpointing=False,
            mat_mul_precision="highest",
            tf32=False,
            bf16=False,
        )
        result = prepare_training_components(
            args=args,
            device="cpu",
            master_process=True,
        )

        assert result.tokenizer is not None
        assert result.model.get_input_embeddings().num_embeddings == len(result.tokenizer)
        assert result.args.vocab_size == len(result.tokenizer)
    finally:
        shutil.rmtree(tmpdir)


def test_prepare_training_components_context_extension_linear_rope():
    """Context extension applies linear RoPE scaling and freezes non-attention blocks."""
    from transformers import LlamaConfig, LlamaForCausalLM

    tmpdir = tempfile.mkdtemp()
    try:
        base_model_dir = os.path.join(tmpdir, "base_model")
        os.makedirs(base_model_dir, exist_ok=True)
        base_config = LlamaConfig(
            vocab_size=_tokenizer.vocab_size,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=64,
        )
        LlamaForCausalLM(base_config).save_pretrained(base_model_dir)

        args = TrainingArguments(
            base_model=base_model_dir,
            tokenizer_name_or_path=_TINY_TOKENIZER_NAME,
            continual_pretraining=True,
            new_max_position_embeddings=128,
            attn_implementation="eager",
            cache_dir=tmpdir,
            checkpoint_dir=tmpdir,
            stage_name="test",
            torch_compile=False,
            use_liger_kernel=False,
            gradient_checkpointing=False,
            mat_mul_precision="highest",
            tf32=False,
            bf16=False,
        )
        result = prepare_training_components(args=args, device="cpu", master_process=True)

        assert result.model.config.max_position_embeddings == 128
        assert result.model.config.rope_parameters["rope_type"] == "linear"
        assert result.model.config.rope_parameters["factor"] == 2.0
        assert result.non_attention_frozen is True
        assert result.args.max_position_embeddings == 128
    finally:
        shutil.rmtree(tmpdir)


def test_prepare_training_components_staged_context_extension_accumulates_factor():
    """Staged extension (resume + extend again) multiplies the linear RoPE factor cumulatively."""
    from transformers import LlamaConfig, LlamaForCausalLM

    tmpdir = tempfile.mkdtemp()
    try:
        base_model_dir = os.path.join(tmpdir, "base_model")
        os.makedirs(base_model_dir, exist_ok=True)
        base_config = LlamaConfig(
            vocab_size=_tokenizer.vocab_size,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=64,
        )
        LlamaForCausalLM(base_config).save_pretrained(base_model_dir)

        # Stage 1: 64 -> 128 (factor 2).
        stage1_args = TrainingArguments(
            base_model=base_model_dir,
            tokenizer_name_or_path=_TINY_TOKENIZER_NAME,
            continual_pretraining=True,
            new_max_position_embeddings=128,
            attn_implementation="eager",
            cache_dir=tmpdir,
            checkpoint_dir=tmpdir,
            stage_name="test",
            torch_compile=False,
            use_liger_kernel=False,
            gradient_checkpointing=False,
            mat_mul_precision="highest",
            tf32=False,
            bf16=False,
        )
        stage1 = prepare_training_components(args=stage1_args, device="cpu", master_process=True)
        assert stage1.model.config.rope_parameters["factor"] == 2.0

        # Persist stage-1 weights as a step checkpoint so resume resolves it.
        step_dir = os.path.join(tmpdir, "stage1_ckpt", "step_00001")
        os.makedirs(step_dir, exist_ok=True)
        stage1.model.save_pretrained(step_dir)

        # Stage 2: resume the 128-length checkpoint and extend to 256
        # (ratio 2x, cumulative factor 2 * 2 = 4).
        stage2_args = TrainingArguments(
            resume_from_checkpoint=os.path.dirname(step_dir),
            tokenizer_name_or_path=_TINY_TOKENIZER_NAME,
            continual_pretraining=True,
            new_max_position_embeddings=256,
            attn_implementation="eager",
            cache_dir=tmpdir,
            checkpoint_dir=tmpdir,
            stage_name="test",
            torch_compile=False,
            use_liger_kernel=False,
            gradient_checkpointing=False,
            mat_mul_precision="highest",
            tf32=False,
            bf16=False,
        )
        stage2 = prepare_training_components(args=stage2_args, device="cpu", master_process=True)

        assert stage2.model.config.max_position_embeddings == 256
        assert stage2.model.config.rope_parameters["rope_type"] == "linear"
        assert stage2.model.config.rope_parameters["factor"] == 4.0
    finally:
        shutil.rmtree(tmpdir)


def _make_mock_config(**kwargs):
    """Create a lightweight mock config object for _compute_active_trainable_params tests."""

    class _Cfg:
        pass

    cfg = _Cfg()
    for k, v in kwargs.items():
        setattr(cfg, k, v)
    return cfg


def test_active_params_dense_and_single_expert_models():
    """Dense and single-expert models use all trainable params."""
    cfg = _make_mock_config(hidden_size=2048, num_hidden_layers=24, intermediate_size=5632)
    total = 1_000_000
    assert _compute_active_trainable_params(cfg, total) == total

    single_expert_cfg = _make_mock_config(
        hidden_size=2048,
        num_hidden_layers=24,
        intermediate_size=5632,
        num_experts=1,
        num_experts_per_tok=1,
    )
    assert _compute_active_trainable_params(single_expert_cfg, total) == total


def test_active_params_qwen_moe():
    """
    Qwen2MoE-style: num_experts, moe_intermediate_size, decoder_sparse_step.
    """
    cfg = _make_mock_config(
        hidden_size=2048,
        num_hidden_layers=24,
        intermediate_size=5632,
        num_experts=60,
        num_experts_per_tok=4,
        moe_intermediate_size=1408,
        decoder_sparse_step=1,
    )
    total = 10_000_000
    active = _compute_active_trainable_params(cfg, total)
    # 24 MoE layers, 56 inactive experts each, 3*2048*1408 params per expert
    params_per_expert = 3 * 2048 * 1408
    expected_inactive = 24 * (60 - 4) * params_per_expert
    assert active == total - expected_inactive
    assert active < total


def test_active_params_granite_moe():
    """
    Granite-style: num_local_experts, intermediate_size as per-expert size,
    no moe_intermediate_size, no decoder_sparse_step.
    """
    cfg = _make_mock_config(
        hidden_size=1536,
        num_hidden_layers=40,
        intermediate_size=512,
        num_local_experts=64,
        num_experts_per_tok=6,
    )
    total = 10_000_000
    active = _compute_active_trainable_params(cfg, total)
    params_per_expert = 3 * 1536 * 512
    expected_inactive = 40 * (64 - 6) * params_per_expert
    assert active == total - expected_inactive
    assert active < total


def test_iter_transformer_blocks_returns_layers():
    """_iter_transformer_blocks returns the ModuleList at model.model.layers."""
    import torch.nn as nn

    class _Inner(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(4, 4) for _ in range(3)])

    class _Outer(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _Inner()
            self.config = type("C", (), {"model_type": "fake"})()

    m = _Outer()
    layers = _iter_transformer_blocks(m)
    assert layers is m.model.layers
    assert len(layers) == 3


def test_iter_transformer_blocks_missing_raises():
    """_iter_transformer_blocks raises a clear error when the convention is broken."""
    import torch.nn as nn

    class _Bad(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = type("C", (), {"model_type": "weird"})()

    raised = False
    try:
        _iter_transformer_blocks(_Bad())
    except ValueError as e:
        raised = True
        assert "model.model.layers" in str(e)
    assert raised


def _build_fake_llama_like_model(model_type="llama", with_attention=True):
    """Construct a tiny nn.Module hierarchy that mimics a Llama-style decoder."""
    import torch.nn as nn

    # Class name MUST match an entry in ATTENTION_CLASS_NAMES for the
    # requested family (e.g. 'llama' -> {'LlamaAttention'}).
    class LlamaAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(8, 8, bias=False)
            self.k_proj = nn.Linear(8, 8, bias=False)
            self.v_proj = nn.Linear(8, 8, bias=False)
            self.o_proj = nn.Linear(8, 8, bias=False)

    class _DenseBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Linear(8, 8)
            self.norm = nn.LayerNorm(8)

    class _Layer(nn.Module):
        def __init__(self):
            super().__init__()
            if with_attention:
                self.self_attn = LlamaAttention()
            else:
                self.self_attn = _DenseBlock()
            self.mlp = nn.Linear(8, 16)
            self.input_layernorm = nn.LayerNorm(8)
            self.post_attention_layernorm = nn.LayerNorm(8)

    class _Inner(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(32, 8)
            self.layers = nn.ModuleList([_Layer() for _ in range(2)])
            self.norm = nn.LayerNorm(8)

    class _Outer(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _Inner()
            self.lm_head = nn.Linear(8, 32, bias=False)
            self.config = type("C", (), {"model_type": model_type})()

    return _Outer()


def test_freeze_non_attention_blocks_basic():
    """Attention blocks and per-layer norms (input_layernorm, post_attention_layernorm)
    remain trainable; everything else (MLP, embeddings, final norm, lm_head) is frozen."""
    model = _build_fake_llama_like_model(model_type="llama", with_attention=True)
    trainable_after, frozen_after = _freeze_non_attention_blocks(model, master_process=True)

    # Track which prefixes should stay trainable per-layer.
    trainable_prefixes = ("self_attn", "input_layernorm", "post_attention_layernorm")

    for name, param in model.named_parameters():
        # Per-layer elements (attention + norms): must stay trainable.
        if any(prefix in name for prefix in trainable_prefixes):
            assert param.requires_grad, f"{name} should stay trainable"
        else:
            assert not param.requires_grad, f"{name} should be frozen"

    # Top-level model.norm (outside any decoder layer) must be frozen.
    for name, param in model.named_parameters():
        if "model.norm" in name and "layers" not in name:
            assert not param.requires_grad, f"{name} (final model.norm) should be frozen"

    expected_trainable = sum(
        p.numel()
        for n, p in model.named_parameters()
        if any(prefix in n for prefix in trainable_prefixes)
    )
    expected_frozen = sum(
        p.numel()
        for n, p in model.named_parameters()
        if not any(prefix in n for prefix in trainable_prefixes)
    )
    assert trainable_after == expected_trainable
    assert frozen_after == expected_frozen


def test_freeze_non_attention_blocks_unsupported_model_type_raises():
    """Unsupported model_type values must raise rather than silently freezing."""
    model = _build_fake_llama_like_model(model_type="gpt2", with_attention=True)
    raised = False
    try:
        _freeze_non_attention_blocks(model, master_process=True)
    except ValueError as exc:
        raised = True
        assert "unsupported model_type" in str(exc).lower()
    assert raised


def test_freeze_non_attention_blocks_no_attention_found_raises():
    """Refuse to freeze when no attention blocks are discovered in the model."""
    model = _build_fake_llama_like_model(model_type="llama", with_attention=False)
    raised = False
    try:
        _freeze_non_attention_blocks(model, master_process=True)
    except ValueError as exc:
        raised = True
        assert "attention" in str(exc).lower()
    assert raised


def test_active_params_moe_skips_when_non_attention_frozen():
    """Context-extension freezing must bypass the MoE inactive-expert subtraction.

    When non-attention modules (including MoE experts) are frozen, they are
    already excluded from `trainable_params`. Subtracting them again would
    over-count and could even push the result negative for high-sparsity MoEs.
    """
    cfg = _make_mock_config(
        hidden_size=2048,
        num_hidden_layers=24,
        intermediate_size=5632,
        num_experts=60,
        num_experts_per_tok=4,
        moe_intermediate_size=1408,
        decoder_sparse_step=1,
    )
    total = 10_000_000
    # Without the flag: classic MoE subtraction applies.
    active = _compute_active_trainable_params(cfg, total)
    assert active < total
    # With the flag: pass-through (frozen experts are already excluded upstream).
    active_frozen = _compute_active_trainable_params(cfg, total, non_attention_frozen=True)
    assert active_frozen == total


# %%
#######################################
# 6. Optimizers & LR Schedulers (CPU)
#######################################

from optimizers import (  # noqa: E402
    SingleDeviceMuon,
    SingleDeviceMuonWithAuxAdam,
    adam_update,
    create_lr_scheduler,
    create_optimizer,
    get_muon_momentum,
    zeropower_via_newtonschulz5,
)


def test_muon_momentum_boundaries():
    """Muon momentum ramps from 0.85 → 0.95 in 300 steps."""
    m0 = get_muon_momentum(0)
    m300 = get_muon_momentum(300)
    m600 = get_muon_momentum(600)
    assert abs(m0 - 0.85) < 1e-6
    assert abs(m300 - 0.95) < 1e-6
    assert abs(m600 - 0.95) < 1e-6  # clamped at 1.0 frac


def test_zeropower_newtonschulz():
    """Newton-Schulz iteration runs on CPU with a small 2D matrix."""
    G = torch.randn(8, 8)
    result = zeropower_via_newtonschulz5(G, steps=5)
    assert result.shape == G.shape
    # Should be approximately orthogonal (U @ U^T ≈ I up to scale)
    product = result.float() @ result.float().T
    diag = torch.diag(product)
    assert all(d > 0 for d in diag), "Diagonal elements should be positive"


def test_adam_update():
    """adam_update produces a finite update tensor."""
    grad = torch.randn(16)
    buf1 = torch.zeros(16)
    buf2 = torch.zeros(16)
    update = adam_update(grad, buf1, buf2, step=1, betas=(0.9, 0.95), eps=1e-8)
    assert update.shape == grad.shape
    assert torch.isfinite(update).all()


def test_single_device_muon():
    """SingleDeviceMuon can step on a small 2D parameter (CPU)."""
    param = torch.nn.Parameter(torch.randn(8, 8))
    opt = SingleDeviceMuon([param], lr=0.01)
    param.grad = torch.randn_like(param)
    opt.step()
    # Param should have changed
    assert torch.isfinite(param).all()


def test_single_device_muon_with_aux_adam():
    """SingleDeviceMuonWithAuxAdam handles mixed param groups on CPU."""
    muon_param = torch.nn.Parameter(torch.randn(8, 8))
    adam_param = torch.nn.Parameter(torch.randn(4))
    groups = [
        {"params": [muon_param], "lr": 0.02, "momentum": 0.95, "weight_decay": 0, "use_muon": True},
        {
            "params": [adam_param],
            "lr": 3e-4,
            "betas": (0.9, 0.95),
            "eps": 1e-10,
            "weight_decay": 0,
            "use_muon": False,
        },
    ]
    opt = SingleDeviceMuonWithAuxAdam(groups)
    muon_param.grad = torch.randn_like(muon_param)
    adam_param.grad = torch.randn_like(adam_param)
    opt.step()
    assert torch.isfinite(muon_param).all()
    assert torch.isfinite(adam_param).all()


def test_cosine_lr_scheduler():
    """Cosine LR scheduler warmup → decay → min_lr."""
    args = TrainingArguments(
        max_learning_rate=1e-3,
        min_learning_rate=1e-4,
        warmup_steps=10,
        lr_decay_type="cosine",
        lr_decay_iters_coef=1.0,
        optimizer_type="adamw",
    )
    max_steps = 100
    scheduler = create_lr_scheduler(args, max_steps)

    # Step 0: warmup → lr should be small
    lr0, muon_lr0, stage0 = scheduler(0)
    assert stage0 == "warmup"
    assert lr0 < args.max_learning_rate

    # Step 10 (end of warmup): lr should be at max
    lr10, _, stage10 = scheduler(10)
    # After warmup we are in cosine decay for lr_decay_iters_coef=1.0
    assert stage10 == "cosine_decay"

    # Last step: lr should approach min
    lr_last, _, _ = scheduler(max_steps)
    assert lr_last >= args.min_learning_rate - 1e-9


def test_wsd_lr_scheduler():
    """WSD LR scheduler warmup → stable → decay."""
    args = TrainingArguments(
        max_learning_rate=1e-3,
        min_learning_rate=1e-4,
        warmup_steps=10,
        lr_decay_type="wsd",
        lr_decay_iters_coef=0.1,
        optimizer_type="adamw",
        use_sqrt=False,
    )
    max_steps = 100
    scheduler = create_lr_scheduler(args, max_steps)

    lr0, _, stage0 = scheduler(0)
    assert stage0 == "warmup"

    # Mid training: should be stable
    lr50, _, stage50 = scheduler(50)
    assert stage50 == "stable"
    assert abs(lr50 - args.max_learning_rate) < 1e-9

    # Last step: in decay zone
    lr99, _, stage99 = scheduler(99)
    assert stage99 == "linear_decay"


def test_lr_scheduler_muon_adam():
    """When optimizer_type is muon_adam, scheduler returns a muon LR."""
    args = TrainingArguments(
        max_learning_rate=1e-3,
        min_learning_rate=1e-4,
        muon_learning_rate=0.02,
        warmup_steps=10,
        lr_decay_type="cosine",
        lr_decay_iters_coef=1.0,
        optimizer_type="muon_adam",
    )
    scheduler = create_lr_scheduler(args, max_steps=100)
    adam_lr, muon_lr, _ = scheduler(50)
    assert muon_lr is not None
    assert muon_lr > 0


def test_lr_scheduler_invalid_type():
    """Invalid lr_decay_type raises ValueError."""
    args = TrainingArguments(lr_decay_type="polynomial")
    raised = False
    try:
        create_lr_scheduler(args, max_steps=100)
    except ValueError:
        raised = True
    assert raised


def _make_tiny_model():
    """Return a tiny GPT2 model on CPU for optimizer tests."""
    config = AutoConfig.from_pretrained(
        "gpt2",
        n_embd=64,
        n_head=2,
        n_layer=2,
        n_positions=64,
        vocab_size=1000,
        n_inner=256,
    )
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_config(config, attn_implementation="eager")


def test_create_optimizer_adamw_cpu():
    """create_optimizer with adamw on CPU."""
    model = _make_tiny_model()
    args = TrainingArguments(
        optimizer_type="adamw",
        max_learning_rate=1e-3,
        weight_decay=0.01,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        torch_compile=False,
    )
    optimizer, step_fn, label = create_optimizer(
        model, args, device_type="cpu", master_process=True
    )
    assert label == "AdamW"
    assert optimizer is not None
    assert callable(step_fn)


def _freeze_params_by_name(model, name_substrings):
    """Set requires_grad=False for any param whose name contains one of the substrings."""
    frozen_ids = set()
    for n, p in model.named_parameters():
        if any(s in n for s in name_substrings):
            p.requires_grad = False
            frozen_ids.add(id(p))
    assert frozen_ids, "Test setup error: no params were frozen"
    return frozen_ids


def _collect_optimizer_param_ids(optimizer):
    """Return the set of id()s for every param held by an optimizer."""
    param_ids = set()
    for group in optimizer.param_groups:
        for p in group["params"]:
            param_ids.add(id(p))
    return param_ids


def test_create_optimizer_adamw_excludes_frozen_params():
    """AdamW param groups must skip params with requires_grad=False.

    This makes the VRAM/optimizer-state savings from context-extension
    freezing (`_freeze_non_attention_blocks`) actually materialize.
    """
    model = _make_tiny_model()
    frozen_ids = _freeze_params_by_name(model, ["wte", "wpe"])

    args = TrainingArguments(
        optimizer_type="adamw",
        max_learning_rate=1e-3,
        weight_decay=0.01,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        torch_compile=False,
    )
    optimizer, _, _ = create_optimizer(model, args, device_type="cpu", master_process=True)

    optimizer_ids = _collect_optimizer_param_ids(optimizer)
    assert frozen_ids.isdisjoint(optimizer_ids), (
        "AdamW optimizer must not include frozen (requires_grad=False) parameters"
    )
    assert optimizer_ids, "AdamW optimizer has no trainable params"


def test_create_optimizer_muon_adam_excludes_frozen_params():
    """MuonWithAuxAdam param groups must skip params with requires_grad=False.

    Without this filter, MuonWithAuxAdam.step() would allocate zero-grads for
    every frozen param (see `if p.grad is None: p.grad = torch.zeros_like(p)`),
    defeating the point of freezing them.
    """
    model = _make_tiny_model()
    frozen_ids = _freeze_params_by_name(model, ["wte", "wpe"])

    args = TrainingArguments(
        optimizer_type="muon_adam",
        max_learning_rate=1e-3,
        muon_learning_rate=0.02,
        weight_decay=0.01,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        torch_compile=False,
    )
    optimizer, _, _ = create_optimizer(model, args, device_type="cpu", master_process=True)

    optimizer_ids = _collect_optimizer_param_ids(optimizer)
    assert frozen_ids.isdisjoint(optimizer_ids), (
        "MuonWithAuxAdam must not include frozen (requires_grad=False) parameters"
    )
    assert optimizer_ids, "MuonWithAuxAdam has no trainable params"


# %%
#######################################
# 7. Utility Functions
#######################################

from utils import (  # noqa: E402
    DistributedEnvironment,
    StructuredTrainingLogger,
    checkpoint_already_validated,
    cleanup_log_file,
    compute_training_schedule,
    configure_runtime,
    create_emissions_tracker,
    initialize_wandb,
    load_checkpoint_state,
    parse_cli,
    setup_triton_cache,
)


def test_parse_cli_reads_the_trainer_flags(monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        ["train", "--specs", "s.yaml", "--slurm-job-id", "42", "--hardware", "h100"],
    )
    cli = parse_cli("My description")
    assert (cli.specs, cli.slurm_job_id, cli.hardware) == ("s.yaml", "42", "h100")

    # Every flag is required, and the caller's description is used for --help.
    monkeypatch.setattr(sys, "argv", ["train", "--specs", "s.yaml"])
    with pytest.raises(SystemExit):
        parse_cli("My description")
    monkeypatch.setattr(sys, "argv", ["train", "--help"])
    with pytest.raises(SystemExit):
        parse_cli("My description")
    assert "My description" in capsys.readouterr().out


def test_configure_runtime_quiets_loggers_and_sets_dynamo_limits():
    import torch._dynamo as dynamo

    saved = (dynamo.config.allow_unspec_int_on_nn_module, dynamo.config.recompile_limit)
    names = ("huggingface_hub", "httpx", "liger_kernel")
    saved_levels = {name: logging.getLogger(name).level for name in names}
    try:
        configure_runtime()
        assert logging.getLogger("huggingface_hub").level == logging.ERROR
        assert logging.getLogger("httpx").level == logging.WARNING
        assert logging.getLogger("liger_kernel").level == logging.WARNING
        assert dynamo.config.allow_unspec_int_on_nn_module is True
        assert dynamo.config.recompile_limit == 32
    finally:
        dynamo.config.allow_unspec_int_on_nn_module, dynamo.config.recompile_limit = saved
        for name, level in saved_levels.items():
            logging.getLogger(name).setLevel(level)


def test_setup_triton_cache_uses_explicit_dir_as_is(tmp_path, monkeypatch):
    """An explicit TRITON_CACHE_DIR is used verbatim (no job id appended), plus `rank_<n>`."""
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    setup_triton_cache()

    assert os.environ["TRITON_CACHE_DIR"] == f"{tmp_path}/rank_0"
    assert (tmp_path / "rank_0").is_dir()


def test_setup_triton_cache_default_dir_is_job_scoped(tmp_path, monkeypatch):
    """Without TRITON_CACHE_DIR the default is ./.cache/triton_cache/<job id>/rank_<n>."""
    monkeypatch.chdir(tmp_path)
    # Register TRITON_CACHE_DIR with monkeypatch so the value set by the function is undone.
    monkeypatch.setenv("TRITON_CACHE_DIR", "")
    monkeypatch.delenv("TRITON_CACHE_DIR")
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("LOCAL_RANK", "1")

    setup_triton_cache()

    assert os.environ["TRITON_CACHE_DIR"] == "./.cache/triton_cache/123/rank_1"
    assert (tmp_path / ".cache" / "triton_cache" / "123" / "rank_1").is_dir()


def test_compute_training_schedule_basic():
    """compute_training_schedule returns correct gradient accumulation steps."""
    args = TrainingArguments(
        total_batch_size=1024,
        micro_batch_size=4,
        num_train_epochs=1,
        max_steps=None,
    )
    args.max_position_embeddings = 64
    # tokens_per_step = 4 * 64 * 1 = 256
    # grad_accum = 1024 / 256 = 4
    ga, steps_per_epoch, max_steps = compute_training_schedule(
        args, train_dataloader_length=100, world_size=1
    )
    assert ga == 4
    assert steps_per_epoch == math.ceil(100 / 4)
    assert max_steps == steps_per_epoch


def test_compute_training_schedule_max_steps_override():
    """When max_steps is set, it overrides the epoch-based calculation."""
    args = TrainingArguments(
        total_batch_size=1024,
        micro_batch_size=4,
        num_train_epochs=1,
        max_steps=50,
    )
    args.max_position_embeddings = 64
    ga, steps_per_epoch, max_steps = compute_training_schedule(
        args, train_dataloader_length=100, world_size=1
    )
    assert max_steps == 50


def test_compute_training_schedule_misaligned_raises():
    """total_batch_size not divisible by tokens_per_step raises AssertionError."""
    args = TrainingArguments(
        total_batch_size=1000,
        micro_batch_size=4,
    )
    args.max_position_embeddings = 64
    raised = False
    try:
        compute_training_schedule(args, train_dataloader_length=100, world_size=1)
    except AssertionError:
        raised = True
    assert raised


def test_structured_logger_metadata():
    """StructuredTrainingLogger writes metadata lines."""
    tmpdir = tempfile.mkdtemp()
    try:
        log_path = os.path.join(tmpdir, "train.log")
        logger = StructuredTrainingLogger(log_path)
        logger.log_metadata("hello world")
        logger.log_metadata({"key": "value", "num": 42})

        with open(log_path) as f:
            content = f.read()
        assert "hello world" in content
        assert "key: value" in content
    finally:
        shutil.rmtree(tmpdir)


def test_structured_logger_stats():
    """StructuredTrainingLogger writes JSON stats entries."""
    tmpdir = tempfile.mkdtemp()
    try:
        log_path = os.path.join(tmpdir, "train.log")
        logger = StructuredTrainingLogger(log_path)
        logger.log_stats({"loss": 2.5, "step": 1})
        logger.log_stats({"loss": 2.3, "step": 2})

        with open(log_path) as f:
            lines = f.readlines()
        # Find JSON lines
        json_lines = [line for line in lines if line.strip().startswith("{")]
        assert len(json_lines) == 2
        parsed = json.loads(json_lines[0])
        assert "loss" in parsed
    finally:
        shutil.rmtree(tmpdir)


def test_structured_logger_create_python_logger():
    """StructuredTrainingLogger can create a configured Python logger."""
    logger = StructuredTrainingLogger.create_python_logger("test-distributed-logger")

    assert logger.name == "test-distributed-logger"
    assert logger.getEffectiveLevel() == logging.INFO


def test_structured_logger_invalid_type():
    """Logging with an unsupported type raises ValueError."""
    tmpdir = tempfile.mkdtemp()
    try:
        log_path = os.path.join(tmpdir, "train.log")
        logger = StructuredTrainingLogger(log_path)
        raised = False
        try:
            logger.log("msg", "invalid_type")
        except ValueError:
            raised = True
        assert raised
    finally:
        shutil.rmtree(tmpdir)


def test_cleanup_log_file_truncates():
    """cleanup_log_file truncates log after last validation entry."""
    tmpdir = tempfile.mkdtemp()
    try:
        log_path = os.path.join(tmpdir, "train.log")
        logger = StructuredTrainingLogger(log_path)
        logger.log_stats({"status": "training", "step": 1})
        logger.log_stats({"status": "validation", "step": 2})
        logger.log_stats({"status": "training", "step": 3})  # This should be truncated

        cleanup_log_file(log_path)

        with open(log_path) as f:
            content = f.read()
        assert 'step": 2' in content or 'step":2' in content
        # The step 3 training entry should be gone
        assert 'step": 3' not in content and 'step":3' not in content
    finally:
        shutil.rmtree(tmpdir)


def test_checkpoint_already_validated_no_dir():
    """Returns False when checkpoint dir does not exist."""
    result = checkpoint_already_validated("/nonexistent", "S1", 100, "/nonexistent/log.txt")
    assert result is False


def test_checkpoint_already_validated_positive():
    """Returns True when checkpoint dir and validation entry both exist."""
    tmpdir = tempfile.mkdtemp()
    try:
        # Create checkpoint directory structure
        ckpt_dir = os.path.join(tmpdir, "S1", "step_00100")
        os.makedirs(ckpt_dir)

        # Create log file with validation entry
        log_path = os.path.join(tmpdir, "train.log")
        logger = StructuredTrainingLogger(log_path)
        logger.log_stats({"status": "validation", "step": 100})

        result = checkpoint_already_validated(tmpdir, "S1", 100, log_path)
        assert result is True
    finally:
        shutil.rmtree(tmpdir)


def test_distributed_environment_local_fallback():
    """DistributedEnvironment falls back to single-process mode when no SLURM/torchrun vars are set."""
    saved = {}
    environment_keys = (
        "SLURM_NTASKS",
        "SLURM_PROCID",
        "SLURM_NTASKS_PER_NODE",
        "SLURM_TASKS_PER_NODE",
        "WORLD_SIZE",
        "RANK",
        "LOCAL_RANK",
        "LOCAL_WORLD_SIZE",
    )
    for key in environment_keys:
        if key in os.environ:
            saved[key] = os.environ.pop(key)
    try:
        env = DistributedEnvironment(logging.getLogger("test"))
        assert env.world_size == 1
        assert env.rank == 0
        assert env.local_rank == 0
        assert env.local_world_size == max(torch.cuda.device_count(), 1)
        assert env.master_process is True
        assert env.ddp is False
        assert env.device in ("cpu", "cuda:0")
    finally:
        os.environ.update(saved)


def test_distributed_environment_torchrun_vars():
    """DistributedEnvironment picks up WORLD_SIZE/RANK/LOCAL_RANK when SLURM vars are absent."""
    saved = {}
    environment_keys = (
        "SLURM_NTASKS",
        "SLURM_PROCID",
        "SLURM_NTASKS_PER_NODE",
        "SLURM_TASKS_PER_NODE",
        "WORLD_SIZE",
        "RANK",
        "LOCAL_RANK",
        "LOCAL_WORLD_SIZE",
    )
    for key in environment_keys:
        if key in os.environ:
            saved[key] = os.environ.pop(key)
    # Simulate a single-process torchrun launch (world_size=1).
    os.environ["WORLD_SIZE"] = "1"
    os.environ["RANK"] = "0"
    os.environ["LOCAL_RANK"] = "0"
    os.environ["LOCAL_WORLD_SIZE"] = "8"
    try:
        env = DistributedEnvironment(logging.getLogger("test"))
        assert env.world_size == 1
        assert env.rank == 0
        assert env.local_rank == 0
        assert env.local_world_size == 8
        assert env.ddp is False
    finally:
        for key in ("WORLD_SIZE", "RANK", "LOCAL_RANK", "LOCAL_WORLD_SIZE"):
            os.environ.pop(key, None)
        os.environ.update(saved)


def test_distributed_environment_slurm_local_world_size():
    """DistributedEnvironment parses SLURM's repeated tasks-per-node notation."""
    environment_keys = (
        "SLURM_NTASKS",
        "SLURM_PROCID",
        "SLURM_NTASKS_PER_NODE",
        "SLURM_TASKS_PER_NODE",
        "WORLD_SIZE",
        "RANK",
        "LOCAL_RANK",
        "LOCAL_WORLD_SIZE",
    )
    saved = {key: os.environ.pop(key) for key in environment_keys if key in os.environ}
    os.environ["WORLD_SIZE"] = "1"
    os.environ["RANK"] = "0"
    os.environ["SLURM_TASKS_PER_NODE"] = "8(x2)"
    try:
        env = DistributedEnvironment(logging.getLogger("test"))
        assert env.local_world_size == 8
    finally:
        for key in environment_keys:
            os.environ.pop(key, None)
        os.environ.update(saved)


def test_distributed_environment_seed_everything():
    """seed_everything sets reproducible random state."""
    DistributedEnvironment.seed_everything(42)
    a = torch.randn(3)
    DistributedEnvironment.seed_everything(42)
    b = torch.randn(3)
    assert torch.equal(a, b)


def test_load_checkpoint_state_no_resume():
    """Returns defaults (0, 0, 1) when not resuming from checkpoint."""
    args = TrainingArguments(resume_from_checkpoint=None)
    resume_step, iter_count, epoch = load_checkpoint_state(
        args=args,
        checkpoint_path=None,
        optimizer=None,
    )
    assert resume_step == 0
    assert iter_count == 0
    assert epoch == 1


def test_load_checkpoint_state_resume():
    """Restores optimizer and returns checkpoint state when resuming.

    Also covers the context-extension exemption: an extension stage resumes the weights and the
    training counters from a pre-extension checkpoint, but must skip the optimizer state restore
    because that checkpoint was saved with the full (non-frozen) parameter set, which does not
    match the attention-only parameter set of the extension stage.
    """
    tmpdir = tempfile.mkdtemp()
    try:
        # Create a fake checkpoint
        ckpt_data = {
            "optimizer": {},
            "resume_step": 50,
            "iteration": 200,
            "epoch": 2,
            "config": {},
        }
        torch.save(ckpt_data, os.path.join(tmpdir, "checkpoint.pt"))

        # Minimal optimizer mock with load_state_dict
        class FakeOptimizer:
            def __init__(self, num_params=1):
                self.loaded = False
                self.param_groups = [{"params": list(range(num_params))}]

            def load_state_dict(self, state_dict):
                self.loaded = True

        fake_opt = FakeOptimizer()
        args = TrainingArguments(resume_from_checkpoint="some/path")
        args.begin_new_stage = False

        resume_step, iter_count, epoch = load_checkpoint_state(
            args=args,
            checkpoint_path=tmpdir,
            optimizer=fake_opt,
        )
        assert resume_step == 50
        assert iter_count == 200
        assert epoch == 2
        assert fake_opt.loaded

        # Checkpoint saved by a pre-extension stage: its optimizer holds 4 params, while the
        # context-extension optimizer only holds 1 (the frozen-down attention subset).
        pre_extension_dir = os.path.join(tmpdir, "pre_extension")
        os.makedirs(pre_extension_dir, exist_ok=True)
        torch.save(
            {
                "optimizer": {"param_groups": [{"params": list(range(4))}]},
                "resume_step": 50,
                "iteration": 200,
                "epoch": 2,
                "config": {},
            },
            os.path.join(pre_extension_dir, "checkpoint.pt"),
        )

        extension_args = TrainingArguments(
            resume_from_checkpoint="some/path",
            continual_pretraining=True,
            new_max_position_embeddings=16384,
        )
        extension_args.begin_new_stage = False

        extension_opt = FakeOptimizer(num_params=1)
        resume_step, iter_count, epoch = load_checkpoint_state(
            args=extension_args,
            checkpoint_path=pre_extension_dir,
            optimizer=extension_opt,
        )
        assert not extension_opt.loaded, "context extension must not restore the optimizer state"
        assert (resume_step, iter_count, epoch) == (50, 200, 2)

        # A re-queued job of the *same* extension stage sees a matching parameter set, so its
        # optimizer state is still restored.
        requeue_opt = FakeOptimizer(num_params=4)
        load_checkpoint_state(
            args=extension_args,
            checkpoint_path=pre_extension_dir,
            optimizer=requeue_opt,
        )
        assert requeue_opt.loaded
    finally:
        shutil.rmtree(tmpdir)


def test_load_checkpoint_state_new_stage():
    """Returns defaults (0, 0, 1) when beginning a new stage, but still loads optimizer."""
    tmpdir = tempfile.mkdtemp()
    try:
        ckpt_data = {
            "optimizer": {},
            "resume_step": 50,
            "iteration": 200,
            "epoch": 2,
            "config": {},
        }
        torch.save(ckpt_data, os.path.join(tmpdir, "checkpoint.pt"))

        class FakeOptimizer:
            def __init__(self):
                self.loaded = False

            def load_state_dict(self, state_dict):
                self.loaded = True

        fake_opt = FakeOptimizer()
        args = TrainingArguments(resume_from_checkpoint="some/path")
        args.begin_new_stage = True

        resume_step, iter_count, epoch = load_checkpoint_state(
            args=args,
            checkpoint_path=tmpdir,
            optimizer=fake_opt,
        )
        assert resume_step == 0
        assert iter_count == 0
        assert epoch == 1
        assert fake_opt.loaded
    finally:
        shutil.rmtree(tmpdir)


def test_create_emissions_tracker_offline_mode_uses_offline_tracker():
    """create_emissions_tracker returns an OfflineEmissionsTracker when offline_mode is True."""
    try:
        from codecarbon import OfflineEmissionsTracker  # noqa: F401
    except ImportError:
        return  # codecarbon not installed, skip test
    tmpdir = tempfile.mkdtemp()
    try:
        args = TrainingArguments(
            wandb_project="test-project",
            checkpoint_dir=tmpdir,
            offline_mode=True,
            codecarbon_country_iso_code="DEU",
            codecarbon_region="north rhine-westphalia",
        )
        test_logger = logging.getLogger("tracker-test-offline")
        tracker = create_emissions_tracker(args, test_logger)
        assert isinstance(tracker, OfflineEmissionsTracker)
        tracker.stop()
    finally:
        shutil.rmtree(tmpdir)


def test_create_emissions_tracker_counts_node_local_cpus(monkeypatch):
    """CodeCarbon must see this node's CPUs, not the SLURM job's `NumCPUs` (nodes x cores)."""
    import importlib

    import psutil

    try:
        import codecarbon  # noqa: F401
    except ImportError:
        return  # codecarbon not installed, skip test

    from utils import _use_node_local_cpu_count

    modules = [
        importlib.import_module(name)
        for name in (
            "codecarbon.core.util",
            "codecarbon.core.cpu",
            "codecarbon.external.hardware",
            "codecarbon.emissions_tracker",
        )
    ]
    for module in modules:
        monkeypatch.setattr(module, "count_cpus", lambda: 9216)

    _use_node_local_cpu_count(logging.getLogger("tracker-test-cpus"))

    for module in modules:
        assert module.count_cpus() == psutil.cpu_count(logical=True)


def test_parse_run_compute_emissions_corrects_job_wide_cpu_energy(tmp_path):
    """Legacy CSVs (cpu_count = nodes x 288) have their CPU energy divided before the node scaling."""
    try:
        import pandas as pd
    except ImportError:
        return  # pandas not installed, skip test

    sys.path.insert(0, os.path.join(REPO_ROOT, "tools"))
    try:
        from parse_run import compute_emissions
    finally:
        sys.path.pop(0)

    def write_csv(cpu_count):
        path = tmp_path / f"emissions_{cpu_count}.csv"
        pd.DataFrame(
            [
                {
                    "run_id": "stage",
                    "duration": 3600.0,
                    "cpu_count": cpu_count,
                    "cpu_energy": 32.0,
                    "gpu_energy": 8.0,
                    "ram_energy": 0.0,
                    "energy_consumed": 40.0,
                    "emissions": 20.0,
                }
            ]
        ).to_csv(path, index=False)
        return str(path)

    # Per-node CSV: no correction, scaled by the 4 nodes only.
    per_node = compute_emissions(write_csv(288), num_nodes=4)
    assert per_node["energy_consumed_kwh"] == 160.0

    # Job-wide CSV from 4 nodes: CPU energy 32 / 4 = 8, so (8 + 8) kWh per node, times 4 nodes.
    legacy = compute_emissions(write_csv(4 * 288), num_nodes=4)
    assert legacy["energy_consumed_kwh"] == 64.0
    assert legacy["co2_emissions_kgco2eq"] == 32.0

    # The correction can be switched off.
    assert (
        compute_emissions(write_csv(4 * 288), num_nodes=4, cpus_per_node=0)["energy_consumed_kwh"]
        == 160.0
    )


def test_initialize_wandb_offline_mode_patches_trainer_wandb():
    """initialize_wandb patches trainer.wandb to point at trackio when offline_mode is True."""
    try:
        import trackio  # noqa: F401
    except ImportError:
        return  # trackio not installed, skip test

    import trainer as trainer_module

    original_wandb = trainer_module.wandb
    original_init = trackio.init
    trackio.init = lambda **kwargs: None  # avoid launching a dashboard / writing files
    try:
        args = TrainingArguments(
            wandb_id="run-id",
            wandb_project="test-project",
            offline_mode=True,
        )
        initialize_wandb(args)
        assert trainer_module.wandb is trackio
    finally:
        trackio.init = original_init
        trainer_module.wandb = original_wandb


# %%
#######################################
# 8. Integration: Forward Pass on CPU
#######################################


def test_end_to_end_forward_pass():
    """
    Full integration: config → model → tokenizer → dataset → dataloader →
    collate → forward pass on CPU.
    """
    tmpdir = tempfile.mkdtemp()
    try:
        config_dir = _create_tiny_model_config(tmpdir)
        args = TrainingArguments(
            path_to_model_config=config_dir,
            tokenizer_name_or_path=_TINY_TOKENIZER_NAME,
            attn_implementation="eager",
            cache_dir=tmpdir,
            checkpoint_dir=tmpdir,
            stage_name="test",
            torch_compile=False,
            use_liger_kernel=False,
            gradient_checkpointing=False,
            mat_mul_precision="highest",
            tf32=False,
            bf16=False,
            sanity_check=True,
            sanity_check_num_samples=16,
            micro_batch_size=4,
            eval_micro_batch_size=4,
            pin_memory=False,
            num_workers_for_dataloader=0,
            prefetch_factor=None,
            shuffle_dataset=False,
        )

        # 1. Build model + tokenizer
        result = prepare_training_components(args=args, device="cpu", master_process=True)
        model = result.model
        tokenizer = result.tokenizer
        args = result.args

        # 2. Build dataloaders
        bundle = prepare_dataloaders(args=args, tokenizer=tokenizer, world_size=1, rank=0)

        # 3. Grab a batch
        batch = next(iter(bundle.train_dataloader))
        assert batch["input_ids"].shape[0] <= 4
        assert "labels" in batch

        # 4. Forward pass
        model.eval()
        with torch.no_grad():
            outputs = model(
                input_ids=batch["input_ids"],
                labels=batch["labels"],
            )
        assert hasattr(outputs, "loss")
        assert hasattr(outputs, "logits")
        assert outputs.loss is not None
        assert torch.isfinite(outputs.loss)
        assert outputs.logits.shape[0] == batch["input_ids"].shape[0]
        assert outputs.logits.shape[1] == batch["input_ids"].shape[1]
    finally:
        shutil.rmtree(tmpdir)


def test_end_to_end_backward_pass():
    """
    Forward + backward pass on CPU: verify gradients are computed.
    """
    tmpdir = tempfile.mkdtemp()
    try:
        config_dir = _create_tiny_model_config(tmpdir)
        args = TrainingArguments(
            path_to_model_config=config_dir,
            tokenizer_name_or_path=_TINY_TOKENIZER_NAME,
            attn_implementation="eager",
            cache_dir=tmpdir,
            checkpoint_dir=tmpdir,
            stage_name="test",
            torch_compile=False,
            use_liger_kernel=False,
            gradient_checkpointing=False,
            mat_mul_precision="highest",
            tf32=False,
            bf16=False,
            sanity_check=True,
            sanity_check_num_samples=16,
            micro_batch_size=2,
            eval_micro_batch_size=2,
            pin_memory=False,
            num_workers_for_dataloader=0,
            prefetch_factor=None,
            shuffle_dataset=False,
        )

        result = prepare_training_components(args=args, device="cpu", master_process=True)
        model = result.model
        args = result.args

        bundle = prepare_dataloaders(args=args, tokenizer=result.tokenizer, world_size=1, rank=0)
        batch = next(iter(bundle.train_dataloader))

        model.train()
        outputs = model(input_ids=batch["input_ids"], labels=batch["labels"])
        outputs.loss.backward()

        # At least some parameters should have gradients
        grads_found = sum(
            1 for p in model.parameters() if p.grad is not None and p.grad.abs().sum() > 0
        )
        assert grads_found > 0, "No gradients were computed"
    finally:
        shutil.rmtree(tmpdir)


def test_end_to_end_optimizer_step():
    """
    Forward → backward → optimizer step on CPU.
    """
    tmpdir = tempfile.mkdtemp()
    try:
        config_dir = _create_tiny_model_config(tmpdir)
        args = TrainingArguments(
            path_to_model_config=config_dir,
            tokenizer_name_or_path=_TINY_TOKENIZER_NAME,
            attn_implementation="eager",
            cache_dir=tmpdir,
            checkpoint_dir=tmpdir,
            stage_name="test",
            torch_compile=False,
            use_liger_kernel=False,
            gradient_checkpointing=False,
            mat_mul_precision="highest",
            tf32=False,
            bf16=False,
            sanity_check=True,
            sanity_check_num_samples=16,
            micro_batch_size=2,
            eval_micro_batch_size=2,
            pin_memory=False,
            num_workers_for_dataloader=0,
            prefetch_factor=None,
            shuffle_dataset=False,
            optimizer_type="adamw",
            max_learning_rate=1e-3,
            weight_decay=0.01,
            beta1=0.9,
            beta2=0.95,
            eps=1e-8,
        )

        result = prepare_training_components(args=args, device="cpu", master_process=True)
        model = result.model
        args = result.args

        optimizer, step_fn, label = create_optimizer(
            model, args, device_type="cpu", master_process=True
        )

        bundle = prepare_dataloaders(args=args, tokenizer=result.tokenizer, world_size=1, rank=0)
        batch = next(iter(bundle.train_dataloader))

        # Snapshot weights before step
        first_param = next(model.parameters())
        before = first_param.data.clone()

        model.train()
        outputs = model(input_ids=batch["input_ids"], labels=batch["labels"])
        outputs.loss.backward()
        step_fn(args.max_learning_rate, None, 1)
        optimizer.zero_grad()

        after = first_param.data
        assert not torch.equal(before, after), "Weights should change after optimizer step"
    finally:
        shutil.rmtree(tmpdir)


def test_end_to_end_mfu_with_model():
    """
    Integration: create MFU context from a real model and compute metrics.
    """
    tmpdir = tempfile.mkdtemp()
    try:
        config_dir = _create_tiny_model_config(tmpdir)
        args = TrainingArguments(
            path_to_model_config=config_dir,
            tokenizer_name_or_path=_TINY_TOKENIZER_NAME,
            attn_implementation="eager",
            cache_dir=tmpdir,
            checkpoint_dir=tmpdir,
            stage_name="test",
            torch_compile=False,
            use_liger_kernel=False,
            gradient_checkpointing=False,
            mat_mul_precision="highest",
            tf32=False,
            bf16=False,
        )
        result = prepare_training_components(args=args, device="cpu", master_process=True)
        args = result.args

        ctx = create_mfu_context(args, "a100", num_parameters=result.trainable_params)
        metrics = calculate_training_metrics(
            ctx, micro_batch_size=4, gradient_accumulation_steps=1, world_size=1, dt=0.5
        )
        assert metrics.mfu > 0
        assert metrics.tokens_processed == 4 * 1 * args.max_position_embeddings
    finally:
        shutil.rmtree(tmpdir)


# %%
#######################################
# 9. Trainers (DDPTrainer & FSDPTrainer)
#######################################

from trainer import DDPTrainer, FSDPTrainer  # noqa: E402


class _MockTracker:
    """Minimal stand-in for codecarbon.EmissionsTracker used by the trainers."""

    class _Energy:
        kWh = 0.0

    _total_energy = _Energy()

    def __init__(self):
        self.flushed = False
        self.stopped = False

    def flush(self):
        self.flushed = True

    def stop(self):
        self.stopped = True


def test_ddp_trainer_cpu_two_steps():
    """
    Construct a DDPTrainer on CPU with a tiny model and run 2 steps.
    Verifies the loop completes without error and that model weights change.
    """
    import logging

    tmpdir = tempfile.mkdtemp()
    try:
        config_dir = _create_tiny_model_config(tmpdir)
        args = TrainingArguments(
            path_to_model_config=config_dir,
            tokenizer_name_or_path=_TINY_TOKENIZER_NAME,
            attn_implementation="eager",
            cache_dir=tmpdir,
            torch_compile=False,
            use_liger_kernel=False,
            gradient_checkpointing=False,
            mat_mul_precision="highest",
            tf32=False,
            bf16=False,
            sanity_check=True,
            sanity_check_num_samples=16,
            micro_batch_size=2,
            eval_micro_batch_size=2,
            pin_memory=False,
            num_workers_for_dataloader=0,
            prefetch_factor=None,
            shuffle_dataset=False,
            optimizer_type="adamw",
            max_learning_rate=1e-3,
            weight_decay=0.01,
            beta1=0.9,
            beta2=0.95,
            eps=1e-8,
            max_grad_norm=1.0,
            num_train_epochs=1,
            total_batch_size=128,
            checkpointing_steps=2,
            stage_name="test",
            checkpoint_dir=tmpdir,
            wandb_token=None,
            push_to_hub=False,
            begin_new_stage=True,
            lr_decay_type="cosine",
        )

        result = prepare_training_components(args=args, device="cpu", master_process=True)
        model = result.model
        args = result.args

        optimizer, step_fn, _ = create_optimizer(
            model, args, device_type="cpu", master_process=True
        )

        bundle = prepare_dataloaders(args=args, tokenizer=result.tokenizer, world_size=1, rank=0)

        gradient_accumulation_steps, _, max_steps = compute_training_schedule(
            args,
            len(bundle.train_dataloader),
            world_size=1,
        )
        max_steps = 2  # keep the test fast

        lr_scheduler = create_lr_scheduler(args, max_steps)

        log_file = os.path.join(tmpdir, "test.log")
        file_logger = StructuredTrainingLogger(log_file)
        logger = logging.getLogger("trainer-test-ddp")
        logger.setLevel(logging.WARNING)  # suppress verbose training logs

        mfu_context = create_mfu_context(args, "a100", num_parameters=result.trainable_params)

        # Snapshot weights before training.
        first_param = next(model.parameters())
        before = first_param.data.clone()

        trainer = DDPTrainer(
            args=args,
            model=model,
            raw_model=model,
            tokenizer=result.tokenizer,
            optimizer=optimizer,
            optimizer_step=step_fn,
            lr_scheduler=lr_scheduler,
            train_dataloader=bundle.train_dataloader,
            validation_dataloader=bundle.val_dataloader,
            train_sampler=bundle.train_sampler,
            gradient_accumulation_steps=gradient_accumulation_steps,
            max_steps=max_steps,
            resume_step=0,
            iter_count=0,
            epoch=1,
            device="cpu",
            device_type="cpu",
            ddp=False,
            world_size=1,
            master_process=True,
            precision=torch.float32,
            logger=logger,
            file_logger=file_logger,
            log_file=log_file,
            slurm_job_id="test-000",
            tracker=_MockTracker(),
            mfu_context=mfu_context,
        )
        trainer.train()

        after = first_param.data
        assert not torch.equal(before, after), "Weights should change after training"
    finally:
        shutil.rmtree(tmpdir)


def test_fsdp_trainer_cpu_two_steps():
    """
    Construct a FSDPTrainer on CPU with a tiny model and run 2 steps.
    Verifies the loop completes without error and that model weights change.
    """
    import logging

    tmpdir = tempfile.mkdtemp()
    try:
        config_dir = _create_tiny_model_config(tmpdir)
        args = TrainingArguments(
            path_to_model_config=config_dir,
            tokenizer_name_or_path=_TINY_TOKENIZER_NAME,
            attn_implementation="eager",
            cache_dir=tmpdir,
            torch_compile=False,
            use_liger_kernel=False,
            gradient_checkpointing=False,
            mat_mul_precision="highest",
            tf32=False,
            bf16=False,
            sanity_check=True,
            sanity_check_num_samples=16,
            micro_batch_size=2,
            eval_micro_batch_size=2,
            pin_memory=False,
            num_workers_for_dataloader=0,
            prefetch_factor=None,
            shuffle_dataset=False,
            optimizer_type="adamw",
            max_learning_rate=1e-3,
            weight_decay=0.01,
            beta1=0.9,
            beta2=0.95,
            eps=1e-8,
            max_grad_norm=1.0,
            num_train_epochs=1,
            total_batch_size=128,
            checkpointing_steps=2,
            stage_name="test",
            checkpoint_dir=tmpdir,
            wandb_token=None,
            push_to_hub=False,
            begin_new_stage=True,
            lr_decay_type="cosine",
        )

        result = prepare_training_components(args=args, device="cpu", master_process=True)
        model = result.model
        args = result.args

        optimizer, step_fn, _ = create_optimizer(
            model, args, device_type="cpu", master_process=True
        )

        bundle = prepare_dataloaders(args=args, tokenizer=result.tokenizer, world_size=1, rank=0)

        gradient_accumulation_steps, _, max_steps = compute_training_schedule(
            args,
            len(bundle.train_dataloader),
            world_size=1,
        )
        max_steps = 2  # keep the test fast

        lr_scheduler = create_lr_scheduler(args, max_steps)

        log_file = os.path.join(tmpdir, "test.log")
        file_logger = StructuredTrainingLogger(log_file)
        logger = logging.getLogger("trainer-test-fsdp")
        logger.setLevel(logging.WARNING)  # suppress verbose training logs

        mfu_context = create_mfu_context(args, "a100", num_parameters=result.trainable_params)

        # Snapshot weights before training.
        first_param = next(model.parameters())
        before = first_param.data.clone()

        trainer = FSDPTrainer(
            args=args,
            model=model,
            tokenizer=result.tokenizer,
            optimizer=optimizer,
            optimizer_step=step_fn,
            lr_scheduler=lr_scheduler,
            train_dataloader=bundle.train_dataloader,
            validation_dataloader=bundle.val_dataloader,
            train_sampler=bundle.train_sampler,
            gradient_accumulation_steps=gradient_accumulation_steps,
            max_steps=max_steps,
            resume_step=0,
            iter_count=0,
            epoch=1,
            device="cpu",
            device_type="cpu",
            fsdp=False,
            world_size=1,
            master_process=True,
            precision=torch.float32,
            logger=logger,
            file_logger=file_logger,
            log_file=log_file,
            slurm_job_id="test-000",
            tracker=_MockTracker(),
            mfu_context=mfu_context,
        )
        trainer.train()

        after = first_param.data
        assert not torch.equal(before, after), "Weights should change after training"
    finally:
        shutil.rmtree(tmpdir)


def test_ddp_trainer_eval_only_does_not_train():
    """DDPTrainer eval_only runs validation and exits without changing weights."""
    import logging

    tmpdir = tempfile.mkdtemp()
    try:
        config_dir = _create_tiny_model_config(tmpdir)
        args = TrainingArguments(
            path_to_model_config=config_dir,
            tokenizer_name_or_path=_TINY_TOKENIZER_NAME,
            attn_implementation="eager",
            cache_dir=tmpdir,
            torch_compile=False,
            use_liger_kernel=False,
            gradient_checkpointing=False,
            mat_mul_precision="highest",
            tf32=False,
            bf16=False,
            sanity_check=True,
            sanity_check_num_samples=16,
            micro_batch_size=2,
            eval_micro_batch_size=2,
            eval_only=True,
            pin_memory=False,
            num_workers_for_dataloader=0,
            prefetch_factor=None,
            shuffle_dataset=False,
            optimizer_type="adamw",
            max_learning_rate=1e-3,
            weight_decay=0.01,
            beta1=0.9,
            beta2=0.95,
            eps=1e-8,
            max_grad_norm=1.0,
            num_train_epochs=1,
            total_batch_size=128,
            checkpointing_steps=1,
            stage_name="test",
            checkpoint_dir=tmpdir,
            wandb_token=None,
            push_to_hub=False,
            begin_new_stage=True,
            lr_decay_type="cosine",
        )

        result = prepare_training_components(args=args, device="cpu", master_process=True)
        model = result.model
        args = result.args
        optimizer, step_fn, _ = create_optimizer(
            model, args, device_type="cpu", master_process=True
        )
        bundle = prepare_dataloaders(args=args, tokenizer=result.tokenizer, world_size=1, rank=0)
        gradient_accumulation_steps, _, max_steps = compute_training_schedule(
            args,
            len(bundle.train_dataloader),
            world_size=1,
        )
        lr_scheduler = create_lr_scheduler(args, max_steps)
        log_file = os.path.join(tmpdir, "test.log")
        file_logger = StructuredTrainingLogger(log_file)
        logger = logging.getLogger("trainer-test-ddp-eval-only")
        logger.setLevel(logging.WARNING)
        mfu_context = create_mfu_context(args, "a100", num_parameters=result.trainable_params)
        tracker = _MockTracker()

        before = next(model.parameters()).data.clone()
        trainer = DDPTrainer(
            args=args,
            model=model,
            raw_model=model,
            tokenizer=result.tokenizer,
            optimizer=optimizer,
            optimizer_step=step_fn,
            lr_scheduler=lr_scheduler,
            train_dataloader=bundle.train_dataloader,
            validation_dataloader=bundle.val_dataloader,
            train_sampler=bundle.train_sampler,
            gradient_accumulation_steps=gradient_accumulation_steps,
            max_steps=max_steps,
            resume_step=7,
            iter_count=0,
            epoch=1,
            device="cpu",
            device_type="cpu",
            ddp=False,
            world_size=1,
            master_process=True,
            precision=torch.float32,
            logger=logger,
            file_logger=file_logger,
            log_file=log_file,
            slurm_job_id="test-000",
            tracker=tracker,
            mfu_context=mfu_context,
        )
        trainer.train()

        after = next(model.parameters()).data
        assert torch.equal(before, after), "Weights should not change during eval_only"
        assert tracker.flushed is True
        assert tracker.stopped is True
        with open(log_file) as f:
            content = f.read()
        assert '"status": "validation"' in content
        assert '"step": 7' in content
        assert '"status": "training"' not in content
    finally:
        shutil.rmtree(tmpdir)


def test_fsdp_trainer_eval_only_does_not_train():
    """FSDPTrainer eval_only runs validation and exits without changing weights."""
    import logging

    tmpdir = tempfile.mkdtemp()
    try:
        config_dir = _create_tiny_model_config(tmpdir)
        args = TrainingArguments(
            path_to_model_config=config_dir,
            tokenizer_name_or_path=_TINY_TOKENIZER_NAME,
            attn_implementation="eager",
            cache_dir=tmpdir,
            torch_compile=False,
            use_liger_kernel=False,
            gradient_checkpointing=False,
            mat_mul_precision="highest",
            tf32=False,
            bf16=False,
            sanity_check=True,
            sanity_check_num_samples=16,
            micro_batch_size=2,
            eval_micro_batch_size=2,
            eval_only=True,
            pin_memory=False,
            num_workers_for_dataloader=0,
            prefetch_factor=None,
            shuffle_dataset=False,
            optimizer_type="adamw",
            max_learning_rate=1e-3,
            weight_decay=0.01,
            beta1=0.9,
            beta2=0.95,
            eps=1e-8,
            max_grad_norm=1.0,
            num_train_epochs=1,
            total_batch_size=128,
            checkpointing_steps=1,
            stage_name="test",
            checkpoint_dir=tmpdir,
            wandb_token=None,
            push_to_hub=False,
            begin_new_stage=True,
            lr_decay_type="cosine",
        )

        result = prepare_training_components(args=args, device="cpu", master_process=True)
        model = result.model
        args = result.args
        optimizer, step_fn, _ = create_optimizer(
            model, args, device_type="cpu", master_process=True
        )
        bundle = prepare_dataloaders(args=args, tokenizer=result.tokenizer, world_size=1, rank=0)
        gradient_accumulation_steps, _, max_steps = compute_training_schedule(
            args,
            len(bundle.train_dataloader),
            world_size=1,
        )
        lr_scheduler = create_lr_scheduler(args, max_steps)
        log_file = os.path.join(tmpdir, "test.log")
        file_logger = StructuredTrainingLogger(log_file)
        logger = logging.getLogger("trainer-test-fsdp-eval-only")
        logger.setLevel(logging.WARNING)
        mfu_context = create_mfu_context(args, "a100", num_parameters=result.trainable_params)
        tracker = _MockTracker()

        before = next(model.parameters()).data.clone()
        trainer = FSDPTrainer(
            args=args,
            model=model,
            tokenizer=result.tokenizer,
            optimizer=optimizer,
            optimizer_step=step_fn,
            lr_scheduler=lr_scheduler,
            train_dataloader=bundle.train_dataloader,
            validation_dataloader=bundle.val_dataloader,
            train_sampler=bundle.train_sampler,
            gradient_accumulation_steps=gradient_accumulation_steps,
            max_steps=max_steps,
            resume_step=7,
            iter_count=0,
            epoch=1,
            device="cpu",
            device_type="cpu",
            fsdp=False,
            world_size=1,
            master_process=True,
            precision=torch.float32,
            logger=logger,
            file_logger=file_logger,
            log_file=log_file,
            slurm_job_id="test-000",
            tracker=tracker,
            mfu_context=mfu_context,
        )
        trainer.train()

        after = next(model.parameters()).data
        assert torch.equal(before, after), "Weights should not change during eval_only"
        assert tracker.flushed is True
        assert tracker.stopped is True
        with open(log_file) as f:
            content = f.read()
        assert '"status": "validation"' in content
        assert '"step": 7' in content
        assert '"status": "training"' not in content
    finally:
        shutil.rmtree(tmpdir)


def _find_step_log_line(log_file, status, step):
    """Return the first 0-based line index of a JSON log entry with matching status/step, or -1."""
    with open(log_file) as f:
        lines = f.readlines()
    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped.startswith("{"):
            continue
        try:
            entry = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if entry.get("status") == status and entry.get("step") == step:
            return i
    return -1


def _run_trainer_for_ordering(trainer_cls, tmpdir, **extra_kwargs):
    """Build and run a tiny trainer with checkpointing_steps=2 and max_steps=2."""
    import logging

    config_dir = _create_tiny_model_config(tmpdir)
    args = TrainingArguments(
        path_to_model_config=config_dir,
        tokenizer_name_or_path=_TINY_TOKENIZER_NAME,
        attn_implementation="eager",
        cache_dir=tmpdir,
        torch_compile=False,
        use_liger_kernel=False,
        gradient_checkpointing=False,
        mat_mul_precision="highest",
        tf32=False,
        bf16=False,
        sanity_check=True,
        sanity_check_num_samples=16,
        micro_batch_size=2,
        eval_micro_batch_size=2,
        pin_memory=False,
        num_workers_for_dataloader=0,
        prefetch_factor=None,
        shuffle_dataset=False,
        optimizer_type="adamw",
        max_learning_rate=1e-3,
        weight_decay=0.01,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        max_grad_norm=1.0,
        num_train_epochs=1,
        total_batch_size=128,
        checkpointing_steps=2,
        stage_name="test",
        checkpoint_dir=tmpdir,
        wandb_token=None,
        push_to_hub=False,
        begin_new_stage=True,
        lr_decay_type="cosine",
    )

    result = prepare_training_components(args=args, device="cpu", master_process=True)
    args = result.args
    optimizer, step_fn, _ = create_optimizer(
        result.model, args, device_type="cpu", master_process=True
    )
    bundle = prepare_dataloaders(args=args, tokenizer=result.tokenizer, world_size=1, rank=0)
    gradient_accumulation_steps, _, _ = compute_training_schedule(
        args,
        len(bundle.train_dataloader),
        world_size=1,
    )
    max_steps = 2
    lr_scheduler = create_lr_scheduler(args, max_steps)

    log_file = os.path.join(tmpdir, "test.log")
    file_logger = StructuredTrainingLogger(log_file)
    logger = logging.getLogger(f"trainer-ordering-{trainer_cls.__name__}")
    logger.setLevel(logging.WARNING)
    mfu_context = create_mfu_context(args, "a100", num_parameters=result.trainable_params)

    common_kwargs = {
        "args": args,
        "model": result.model,
        "tokenizer": result.tokenizer,
        "optimizer": optimizer,
        "optimizer_step": step_fn,
        "lr_scheduler": lr_scheduler,
        "train_dataloader": bundle.train_dataloader,
        "validation_dataloader": bundle.val_dataloader,
        "train_sampler": bundle.train_sampler,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "max_steps": max_steps,
        "resume_step": 0,
        "iter_count": 0,
        "epoch": 1,
        "device": "cpu",
        "device_type": "cpu",
        "world_size": 1,
        "master_process": True,
        "precision": torch.float32,
        "logger": logger,
        "file_logger": file_logger,
        "log_file": log_file,
        "slurm_job_id": "test-000",
        "tracker": _MockTracker(),
        "mfu_context": mfu_context,
    }
    common_kwargs.update(extra_kwargs)
    trainer = trainer_cls(**common_kwargs)
    trainer.train()
    return log_file


def test_ddp_trainer_validation_runs_after_training():
    """Validation/checkpoint must be logged AFTER the training step for the same step."""
    tmpdir = tempfile.mkdtemp()
    try:
        import logging

        config_dir = _create_tiny_model_config(tmpdir)
        args = TrainingArguments(
            path_to_model_config=config_dir,
            tokenizer_name_or_path=_TINY_TOKENIZER_NAME,
            attn_implementation="eager",
            cache_dir=tmpdir,
            torch_compile=False,
            use_liger_kernel=False,
            gradient_checkpointing=False,
            mat_mul_precision="highest",
            tf32=False,
            bf16=False,
            sanity_check=True,
            sanity_check_num_samples=16,
            micro_batch_size=2,
            eval_micro_batch_size=2,
            pin_memory=False,
            num_workers_for_dataloader=0,
            prefetch_factor=None,
            shuffle_dataset=False,
            optimizer_type="adamw",
            max_learning_rate=1e-3,
            weight_decay=0.01,
            beta1=0.9,
            beta2=0.95,
            eps=1e-8,
            max_grad_norm=1.0,
            num_train_epochs=1,
            total_batch_size=128,
            checkpointing_steps=2,
            stage_name="test",
            checkpoint_dir=tmpdir,
            wandb_token=None,
            push_to_hub=False,
            begin_new_stage=True,
            lr_decay_type="cosine",
        )
        result = prepare_training_components(args=args, device="cpu", master_process=True)
        args = result.args
        optimizer, step_fn, _ = create_optimizer(
            result.model, args, device_type="cpu", master_process=True
        )
        bundle = prepare_dataloaders(args=args, tokenizer=result.tokenizer, world_size=1, rank=0)
        gradient_accumulation_steps, _, _ = compute_training_schedule(
            args,
            len(bundle.train_dataloader),
            world_size=1,
        )
        max_steps = 2
        lr_scheduler = create_lr_scheduler(args, max_steps)
        log_file = os.path.join(tmpdir, "test.log")
        file_logger = StructuredTrainingLogger(log_file)
        logger = logging.getLogger("trainer-ordering-ddp")
        logger.setLevel(logging.WARNING)
        mfu_context = create_mfu_context(args, "a100", num_parameters=result.trainable_params)
        trainer = DDPTrainer(
            args=args,
            model=result.model,
            raw_model=result.model,
            tokenizer=result.tokenizer,
            optimizer=optimizer,
            optimizer_step=step_fn,
            lr_scheduler=lr_scheduler,
            train_dataloader=bundle.train_dataloader,
            validation_dataloader=bundle.val_dataloader,
            train_sampler=bundle.train_sampler,
            gradient_accumulation_steps=gradient_accumulation_steps,
            max_steps=max_steps,
            resume_step=0,
            iter_count=0,
            epoch=1,
            device="cpu",
            device_type="cpu",
            ddp=False,
            world_size=1,
            master_process=True,
            precision=torch.float32,
            logger=logger,
            file_logger=file_logger,
            log_file=log_file,
            slurm_job_id="test-000",
            tracker=_MockTracker(),
            mfu_context=mfu_context,
        )
        trainer.train()

        train_idx = _find_step_log_line(log_file, "training", 2)
        val_idx = _find_step_log_line(log_file, "validation", 2)
        assert train_idx >= 0, "training step 2 entry not found in log"
        assert val_idx >= 0, "validation step 2 entry not found in log"
        assert train_idx < val_idx, (
            f"validation (line {val_idx}) must be logged AFTER training step 2 (line {train_idx})"
        )
    finally:
        shutil.rmtree(tmpdir)


def test_fsdp_trainer_validation_runs_after_training():
    """FSDP trainer must also log validation/checkpoint AFTER the training step."""
    tmpdir = tempfile.mkdtemp()
    try:
        log_file = _run_trainer_for_ordering(FSDPTrainer, tmpdir, fsdp=False)
        train_idx = _find_step_log_line(log_file, "training", 2)
        val_idx = _find_step_log_line(log_file, "validation", 2)
        assert train_idx >= 0, "training step 2 entry not found in log"
        assert val_idx >= 0, "validation step 2 entry not found in log"
        assert train_idx < val_idx, (
            f"validation (line {val_idx}) must be logged AFTER training step 2 (line {train_idx})"
        )
    finally:
        shutil.rmtree(tmpdir)


# %%
#######################################
# 10. Prebuilt Dataset Utilities
#######################################

if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import data_loading  # noqa: E402
from data_loading import (  # noqa: E402
    discover_dataset_files,
    is_prebuilt_dataset,
    limit_num_proc,
    load_dataset_from_disk,
    resolve_prebuilt_dataset,
)
from prebuilt_dataset import build_prebuilt_dataset  # noqa: E402


def _write_jsonl_shards(directory, prefix, n_files, rows):
    """Write tiny `input_ids` shards so these tests never need real data."""
    os.makedirs(directory, exist_ok=True)
    for i in range(n_files):
        with open(os.path.join(directory, f"{prefix}-{i:05d}.jsonl"), "w") as fh:
            for j in range(rows):
                fh.write(json.dumps({"input_ids": [j, j + 1, j + 2]}) + "\n")
    return directory


def _make_raw_tree(tmpdir):
    """Build a small raw tree: 5 training files (10 rows each) and 2 validation files."""
    train_dir = _write_jsonl_shards(os.path.join(tmpdir, "raw_train"), "train", 5, 10)
    val_dir = _write_jsonl_shards(os.path.join(tmpdir, "raw_val"), "val", 2, 3)
    return train_dir, val_dir


def _build_prebuilt(tmpdir, max_num_proc=8):
    """Materialise a small prebuilt dataset and return its root directory."""
    train_dir, val_dir = _make_raw_tree(tmpdir)
    output_dir = os.path.join(tmpdir, "prebuilt")
    build_prebuilt_dataset(
        train_dataset_dir=[train_dir],
        val_dataset_dir=[val_dir],
        output_dir=output_dir,
        dataset_type="jsonl",
        cache_dir=os.path.join(tmpdir, "cache"),
        # A deliberately absurd request: it must be clamped, not honoured.
        num_proc=1006,
        max_num_proc=max_num_proc,
        shuffle=True,
        seed=1337,
    )
    return output_dir


def test_limit_num_proc_caps_the_worker_count():
    """The build worker count must never exceed the configured maximum."""
    assert limit_num_proc(1006) == 16
    assert limit_num_proc(1006, max_num_proc=8) == 8
    assert limit_num_proc(3, max_num_proc=16) == 3
    # None disables clamping and keeps the one-worker-per-file intent.
    assert limit_num_proc(1006, max_num_proc=None) == 1006
    for invalid in (0, -5):
        try:
            limit_num_proc(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError(f"limit_num_proc({invalid}) must raise ValueError")


def test_discover_dataset_files_from_files_and_directories():
    """Shard discovery accepts files and directories, and fails loudly otherwise."""
    tmpdir = tempfile.mkdtemp()
    try:
        train_dir, val_dir = _make_raw_tree(tmpdir)

        files = discover_dataset_files(train_dir, "jsonl")
        assert len(files) == 5, files
        assert sorted(files) == files, "discovery must be deterministic (sorted)"

        assert len(discover_dataset_files([train_dir, val_dir], "jsonl")) == 7
        assert discover_dataset_files(files[0], "jsonl") == [files[0]]
        assert discover_dataset_files(train_dir, "parquet") == []

        try:
            discover_dataset_files(os.path.join(tmpdir, "missing"), "jsonl")
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("a missing path must raise FileNotFoundError")

        try:
            discover_dataset_files(train_dir, "csv")
        except ValueError:
            pass
        else:
            raise AssertionError("an unsupported dataset_type must raise ValueError")
    finally:
        shutil.rmtree(tmpdir)


def test_build_prebuilt_dataset_writes_and_loads_back():
    """Building materialises both splits and the result can be memory-mapped back."""
    tmpdir = tempfile.mkdtemp()
    try:
        train_dir, val_dir = _make_raw_tree(tmpdir)
        output_dir = os.path.join(tmpdir, "prebuilt")

        result = build_prebuilt_dataset(
            train_dataset_dir=[train_dir],
            val_dataset_dir=[val_dir],
            output_dir=output_dir,
            dataset_type="jsonl",
            cache_dir=os.path.join(tmpdir, "cache"),
            num_proc=1006,  # must be clamped to the shard counts below
            max_num_proc=8,
            shuffle=True,
            seed=1337,
        )

        assert result["num_proc_train"] == 5, result
        assert result["num_proc_validation"] == 2, result
        assert result["num_train_examples"] == 50, result
        assert result["num_validation_examples"] == 6, result

        assert is_prebuilt_dataset(os.path.join(output_dir, "train"))
        assert is_prebuilt_dataset(os.path.join(output_dir, "validation"))
        assert not is_prebuilt_dataset(os.path.join(output_dir, "nope"))
        assert not is_prebuilt_dataset(None)
        assert os.path.isfile(os.path.join(output_dir, ".metadata"))

        train_ds = load_dataset_from_disk(
            os.path.join(output_dir, "train"), validate_column="input_ids"
        )
        assert len(train_ds) == 50
        assert train_ds.column_names == ["input_ids"]
        assert len(load_dataset_from_disk(os.path.join(output_dir, "validation"))) == 6

        # A missing required column must be reported, not silently accepted.
        try:
            load_dataset_from_disk(os.path.join(output_dir, "train"), validate_column="labels")
        except ValueError:
            pass
        else:
            raise AssertionError("a missing validate_column must raise ValueError")

        # Rebuilding without overwrite must refuse rather than clobber.
        try:
            build_prebuilt_dataset(
                train_dataset_dir=[train_dir],
                val_dataset_dir=[val_dir],
                output_dir=output_dir,
                dataset_type="jsonl",
            )
        except FileExistsError:
            pass
        else:
            raise AssertionError("rebuilding must require overwrite=True")
    finally:
        shutil.rmtree(tmpdir)


def test_resolve_prebuilt_dataset_validates_the_configured_path():
    """The configured path is either valid, unset, or an error — nothing is guessed."""
    tmpdir = tempfile.mkdtemp()
    try:
        output_dir = _build_prebuilt(tmpdir)

        assert resolve_prebuilt_dataset(output_dir) == (
            os.path.join(output_dir, "train"),
            os.path.join(output_dir, "validation"),
        )

        # Unset means "build from the raw shards", not "go looking for one".
        assert resolve_prebuilt_dataset(None) is None
        assert resolve_prebuilt_dataset("") is None

        # A configured-but-broken path must fail loudly instead of silently rebuilding.
        for broken in (
            os.path.join(tmpdir, "broken"),
            os.path.join(tmpdir, "raw_train"),
            os.path.join(tmpdir, "prebuilt", "train"),
        ):
            try:
                resolve_prebuilt_dataset(broken)
            except ValueError:
                pass
            else:
                raise AssertionError(f"'{broken}' must raise ValueError")
    finally:
        shutil.rmtree(tmpdir)


def test_load_disk_datasets_uses_prebuilt_or_raw_shards():
    """The trainer memory-maps a configured prebuilt dataset, else reads the raw shards."""
    tmpdir = tempfile.mkdtemp()
    try:
        # The prebuilt dataset holds 50 train / 6 validation examples.
        output_dir = _build_prebuilt(tmpdir)

        # Different shards (8 train / 5 validation examples) are used to tell the two
        # code paths apart: whichever counts come back identify the source that was read.
        other_train = _write_jsonl_shards(os.path.join(tmpdir, "other_train"), "o", 2, 4)
        other_val = _write_jsonl_shards(os.path.join(tmpdir, "other_val"), "ov", 1, 5)

        # Prebuilt: both splits come from the materialised dataset, so the
        # `train_dataset_dir`/`val_dataset_dir` shards are bypassed.
        args_prebuilt = TrainingArguments(
            train_dataset_dir=[other_train],
            val_dataset_dir=[other_val],
            dataset_type="jsonl",
            cache_dir=os.path.join(tmpdir, "cache"),
            prebuilt_dataset_dir=output_dir,
            num_workers_for_dataloader=0,
            prefetch_factor=None,
            pin_memory=False,
            shuffle_dataset=False,
        )
        train_ds, val_ds = data_loading._load_disk_datasets(args_prebuilt)
        assert len(train_ds) == 50, len(train_ds)
        assert len(val_ds) == 6, len(val_ds)

        # Unset: the raw shards are read instead, with the worker count capped.
        args_raw = TrainingArguments(
            train_dataset_dir=[other_train],
            val_dataset_dir=[other_val],
            dataset_type="jsonl",
            cache_dir=os.path.join(tmpdir, "cache_raw"),
            num_workers_for_dataloader=0,
            prefetch_factor=None,
            pin_memory=False,
            shuffle_dataset=False,
        )
        assert args_raw.prebuilt_dataset_dir is None
        raw_train, raw_val = data_loading._load_disk_datasets(args_raw)
        assert len(raw_train) == 8, len(raw_train)
        assert len(raw_val) == 5, len(raw_val)

        # An invalid configured path fails the run rather than silently reading shards.
        args_broken = TrainingArguments(
            train_dataset_dir=[other_train],
            val_dataset_dir=[other_val],
            dataset_type="jsonl",
            prebuilt_dataset_dir=os.path.join(tmpdir, "broken"),
        )
        try:
            data_loading._load_disk_datasets(args_broken)
        except ValueError:
            pass
        else:
            raise AssertionError("an invalid prebuilt_dataset_dir must raise ValueError")
    finally:
        shutil.rmtree(tmpdir)


# %%
#######################################
# 11. Multistage Trackio Logging
#######################################

import sqlite3  # noqa: E402

from utils import _resolve_multistage_group  # noqa: E402


def _create_fake_trackio_db(db_path, runs):
    """
    Create a minimal Trackio project database.

    `runs` is a list of `(run_id, run_name, config, step_min, step_max)`; the runs are laid
    out chronologically in the order given.
    """
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                run_name TEXT NOT NULL,
                step INTEGER NOT NULL,
                metrics TEXT NOT NULL,
                log_id TEXT, space_id TEXT);
            CREATE TABLE configs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                run_name TEXT NOT NULL,
                config TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(run_id));
            """
        )
        for index, (run_id, run_name, config, step_min, step_max) in enumerate(runs, start=1):
            day = f"2026-01-{index:02d}"
            for step in range(step_min, step_max + 1):
                conn.execute(
                    "INSERT INTO metrics (run_id, timestamp, run_name, step, metrics) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (run_id, f"{day}T00:00:{step:02d}+00:00", run_name, step, '{"loss": 1.0}'),
                )
            conn.execute(
                "INSERT INTO configs (run_id, run_name, config, created_at) VALUES (?, ?, ?, ?)",
                (run_id, run_name, json.dumps(config), f"{day}T00:00:00+00:00"),
            )
        conn.commit()
    finally:
        conn.close()


def test_resolve_multistage_group_prefers_wandb_id():
    """The Trackio/W&B group is the `wandb_id` shared by every stage of a run."""
    args = TrainingArguments(wandb_id="Model", wandb_project="P")
    assert _resolve_multistage_group(args) == "Model"
    args = TrainingArguments(wandb_id=None, wandb_project="P")
    assert _resolve_multistage_group(args) == "P"
    args = TrainingArguments(wandb_id=None, wandb_project=None)
    assert _resolve_multistage_group(args) == "default"


def test_initialize_wandb_continues_step_axis_across_stages():
    """initialize_wandb groups the stages of a multistage run and offsets their step axis."""
    try:
        import trackio  # noqa: F401
    except ImportError:
        return  # trackio not installed, skip test

    import trackio
    import trainer as trainer_module

    tmpdir = tempfile.mkdtemp()
    previous_trackio_dir = os.environ.get("TRACKIO_DIR")
    original_trackio_init = trackio.init
    original_step_offset = trainer_module._step_offset
    captured = {}

    def fake_init(**kwargs):
        captured.clear()
        captured.update(kwargs)

    trackio.init = fake_init
    try:
        _create_fake_trackio_db(
            os.path.join(tmpdir, "Model.db"),
            [
                ("id-1", "Model-Stage1", {"wandb_id": "Model", "stage_name": "Stage1"}, 1, 5),
                ("id-2", "Model-Stage2", {"wandb_id": "Model", "stage_name": "Stage2"}, 6, 8),
            ],
        )

        def build_args(stage_name, begin_new_stage):
            return TrainingArguments(
                wandb_id="Model",
                wandb_project="Model",
                stage_name=stage_name,
                begin_new_stage=begin_new_stage,
                offline_mode=True,
                trackio_dir=tmpdir,
                trackio_auto_log_gpu=False,
            )

        # Resuming a stage that already logged rows: same run, same offset as before.
        initialize_wandb(build_args("Stage2", begin_new_stage=False))
        assert trainer_module._step_offset == 5
        assert captured["group"] == "Model"
        assert captured["name"] == "Model-Stage2"
        assert captured["resume"] == "allow"

        # Restarting that stage from scratch: its own run, so the two attempts never share
        # steps (`begin_new_stage` restarts the step counter at 1).
        initialize_wandb(build_args("Stage2", begin_new_stage=True))
        assert trainer_module._step_offset == 5
        assert captured["name"].startswith("Model-Stage2-restart-")
        assert captured["resume"] == "never"

        # A brand-new stage starts after the last stage that logged rows (Stage2 ends at 8).
        initialize_wandb(build_args("Stage3", begin_new_stage=True))
        assert trainer_module._step_offset == 8
        assert captured["name"] == "Model-Stage3"
        assert captured["resume"] == "allow"

        # The tracker sees the global step; the local per-stage counter is unchanged.
        trainer_module._step_offset = 5
        assert trainer_module._tracker_step(1) == 6
        assert trainer_module._tracker_step(3) == 8
    finally:
        trackio.init = original_trackio_init
        trainer_module._step_offset = original_step_offset
        if previous_trackio_dir is None:
            os.environ.pop("TRACKIO_DIR", None)
        else:
            os.environ["TRACKIO_DIR"] = previous_trackio_dir
        shutil.rmtree(tmpdir)


import model_setup as _model_setup_module  # noqa: E402
import trainer as trainer_module  # noqa: E402
from transformers import Qwen3_5MoeTextConfig  # noqa: E402
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (  # noqa: E402
    load_balancing_loss_func as _reference_load_balancing_loss,
)

from shared import router_aux_loss as shared_aux_loss  # noqa: E402


def _reference_aux_loss():
    """transformers' own `load_balancing_loss_func` (whatever was captured before patching)."""
    return shared_aux_loss.get_reference_load_balancing_loss() or _reference_load_balancing_loss


def _tiny_moe_config(**overrides):
    kwargs = {
        "vocab_size": 256,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 16,
        "shared_expert_intermediate_size": 16,
        "max_position_embeddings": 64,
        "layer_types": ["full_attention", "full_attention"],
        "full_attention_interval": 1,
        "output_router_logits": False,
        "router_aux_loss_coef": 0.001,
    }
    kwargs.update(overrides)
    return Qwen3_5MoeTextConfig(**kwargs)


def _tiny_moe_model(**overrides):
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

    torch.manual_seed(0)
    return Qwen3_5MoeForCausalLM(_tiny_moe_config(**overrides))


def _aux_args(coefficient):
    args = TrainingArguments()
    args.router_aux_loss_coef = coefficient
    return args


def test_router_aux_loss_spec_field():
    """`router_aux_loss_coef` defaults to auto-detect and accepts an explicit weight."""
    assert TrainingArguments().router_aux_loss_coef is None
    assert TrainingArguments(router_aux_loss_coef=0.001).router_aux_loss_coef == 0.001
    assert TrainingArguments(router_aux_loss_coef=0.0).router_aux_loss_coef == 0.0
    # and it round-trips through the serialised form used by the specs
    assert TrainingArguments(router_aux_loss_coef=0.001).to_dict()["router_aux_loss_coef"] == 0.001


def test_configure_router_aux_loss_dense_model_is_noop():
    """A dense model must be completely untouched, even with a coefficient set."""
    from transformers import AutoConfig

    config = AutoConfig.for_model(
        "llama",
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    assert shared_aux_loss.moe_configs(type("M", (), {"config": config})()) == []
    # dense models have no `output_router_logits`, so nothing to flip or install
    assert not hasattr(config, "output_router_logits")


def test_configure_router_aux_loss_moe_semantics():
    """None inherits the checkpoint, 0.0 forces it off, > 0 forces it on."""
    # None -> inherit the (disabled) model config
    model = _tiny_moe_model(output_router_logits=False)
    _model_setup_module._configure_router_aux_loss(model, _aux_args(None), False, True)
    assert model.config.output_router_logits is False

    # 0.0 -> forced off even when the checkpoint enabled it
    model = _tiny_moe_model(output_router_logits=True)
    _model_setup_module._configure_router_aux_loss(model, _aux_args(0.0), False, True)
    assert model.config.output_router_logits is False

    # > 0 -> forced on, coefficient pushed to both the config and the module
    model = _tiny_moe_model(output_router_logits=False)
    _model_setup_module._configure_router_aux_loss(model, _aux_args(0.005), False, True)
    assert model.config.output_router_logits is True
    assert model.config.router_aux_loss_coef == 0.005
    assert model.router_aux_loss_coef == 0.005
    assert _model_setup_module._ROUTER_AUX_LOSS_INSTALLED is True


def test_efficient_load_balancing_loss_matches_reference():
    """The chunked implementation reproduces transformers' value and gradient."""
    reference = _reference_aux_loss()

    for mask in (
        None,
        # one sequence of 64 tokens, second half masked
        torch.tensor([[1] * 32 + [0] * 32]),
        # two sequences of 32 tokens, second one mostly masked
        torch.tensor([[1] * 32, [1] * 8 + [0] * 24]),
    ):
        layers = tuple(torch.randn(64, 8, requires_grad=True) for _ in range(3))
        expected = reference(layers, 8, 2, mask)
        expected_grads = torch.autograd.grad(expected, layers)

        mine_layers = tuple(layer.detach().clone().requires_grad_(True) for layer in layers)
        actual = shared_aux_loss.efficient_load_balancing_loss(mine_layers, 8, 2, mask)
        actual_grads = torch.autograd.grad(actual, mine_layers)

        assert actual.requires_grad
        assert abs(actual.item() - expected.item()) / abs(expected.item()) < 1e-5
        scale = max(g.abs().max().item() for g in expected_grads)
        error = max(
            (a - b).abs().max().item() for a, b in zip(expected_grads, actual_grads, strict=False)
        )
        assert error / scale < 1e-4


def test_efficient_load_balancing_loss_edge_cases():
    """`None`/non-tuple input yields 0, and a nested-tensor-free signature is required."""
    loss_fn = shared_aux_loss.efficient_load_balancing_loss
    assert loss_fn(None) == 0
    assert loss_fn([torch.zeros(4, 8)]) == 0
    # a 1-tuple is still a tuple and is computed normally
    value = loss_fn((torch.zeros(16, 8),), 8, 2, None)
    assert isinstance(value, torch.Tensor) and value.item() > 0


def _create_tiny_moe_model_config(tmpdir):
    """Write a tiny Qwen3.5-MoE config.json (2 dense-attention layers, 8 experts)."""
    config = Qwen3_5MoeTextConfig(
        vocab_size=1000,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        max_position_embeddings=64,
        layer_types=["full_attention", "full_attention"],
        full_attention_interval=1,
        attn_output_gate=True,
        output_router_logits=False,
        router_aux_loss_coef=0.001,
    )
    config.architectures = ["Qwen3_5MoeForCausalLM"]
    config.save_pretrained(tmpdir)
    return tmpdir


def test_fsdp_trainer_moe_router_aux_loss():
    """The trainer enables and logs the MoE router auxiliary loss end-to-end."""
    import logging

    tmpdir = tempfile.mkdtemp()
    try:
        config_dir = _create_tiny_moe_model_config(tmpdir)
        args = TrainingArguments(
            path_to_model_config=config_dir,
            tokenizer_name_or_path=_TINY_TOKENIZER_NAME,
            attn_implementation="eager",
            cache_dir=tmpdir,
            torch_compile=False,
            use_liger_kernel=False,
            gradient_checkpointing=False,
            mat_mul_precision="highest",
            tf32=False,
            bf16=False,
            sanity_check=True,
            sanity_check_num_samples=16,
            micro_batch_size=2,
            eval_micro_batch_size=2,
            pin_memory=False,
            num_workers_for_dataloader=0,
            prefetch_factor=None,
            shuffle_dataset=False,
            optimizer_type="adamw",
            max_learning_rate=1e-3,
            weight_decay=0.01,
            beta1=0.9,
            beta2=0.95,
            eps=1e-8,
            max_grad_norm=1.0,
            num_train_epochs=1,
            total_batch_size=128,
            checkpointing_steps=2,
            stage_name="test",
            checkpoint_dir=tmpdir,
            wandb_token=None,
            push_to_hub=False,
            begin_new_stage=True,
            lr_decay_type="cosine",
            router_aux_loss_coef=0.001,
        )

        result = prepare_training_components(args=args, device="cpu", master_process=True)
        model = result.model
        args = result.args

        # `_configure_router_aux_loss` ran inside `prepare_training_components`.
        assert model.config.output_router_logits is True
        assert model.config.router_aux_loss_coef == 0.001
        assert _model_setup_module._ROUTER_AUX_LOSS_INSTALLED is True

        optimizer, step_fn, _ = create_optimizer(
            model, args, device_type="cpu", master_process=True
        )
        bundle = prepare_dataloaders(args=args, tokenizer=result.tokenizer, world_size=1, rank=0)
        gradient_accumulation_steps, _, _ = compute_training_schedule(
            args, len(bundle.train_dataloader), world_size=1
        )
        max_steps = 2
        lr_scheduler = create_lr_scheduler(args, max_steps)

        log_file = os.path.join(tmpdir, "moe-aux.log")
        file_logger = StructuredTrainingLogger(log_file)
        logger = logging.getLogger("trainer-test-moe-aux")
        logger.setLevel(logging.WARNING)

        first_param = next(model.parameters())
        before = first_param.data.clone()

        trainer = FSDPTrainer(
            args=args,
            model=model,
            tokenizer=result.tokenizer,
            optimizer=optimizer,
            optimizer_step=step_fn,
            lr_scheduler=lr_scheduler,
            train_dataloader=bundle.train_dataloader,
            validation_dataloader=bundle.val_dataloader,
            train_sampler=bundle.train_sampler,
            gradient_accumulation_steps=gradient_accumulation_steps,
            max_steps=max_steps,
            resume_step=0,
            iter_count=0,
            epoch=1,
            device="cpu",
            device_type="cpu",
            fsdp=False,
            world_size=1,
            master_process=True,
            precision=torch.float32,
            logger=logger,
            file_logger=file_logger,
            log_file=log_file,
            slurm_job_id="test-moe",
            tracker=_MockTracker(),
            mfu_context=create_mfu_context(args, "a100", num_parameters=result.trainable_params),
        )
        trainer.train()

        assert not torch.equal(before, first_param.data), "Weights should change after training"
        # The trainer hands the last measured aux loss to the logger.
        assert isinstance(trainer_module._pending_aux_loss, float)
        assert trainer_module._pending_aux_loss > 0.0
        with open(log_file) as handle:
            logged = handle.read()
        assert '"aux_loss"' in logged, "aux_loss should be written to the structured log"
    finally:
        trainer_module._pending_aux_loss = None
        shutil.rmtree(tmpdir)


def test_log_training_step_omits_aux_loss_when_disabled():
    """A model without an auxiliary loss must not gain an `aux_loss` metric."""
    import logging
    import types

    tmpdir = tempfile.mkdtemp()
    original_metrics = trainer_module.calculate_training_metrics
    try:
        # The MFU maths is covered elsewhere; stub it so this test only exercises the
        # (de)serialisation of the metrics dict.
        trainer_module.calculate_training_metrics = lambda **kwargs: types.SimpleNamespace(
            global_tokens_per_sec=1.0, tokens_per_sec_per_gpu=1.0, mfu=0.0
        )
        log_file = os.path.join(tmpdir, "no-aux.log")
        file_logger = StructuredTrainingLogger(log_file)
        logger = logging.getLogger("trainer-test-no-aux")
        logger.setLevel(logging.CRITICAL)
        trainer_module._set_pending_aux_loss(None)
        trainer_module._log_training_step(
            logger=logger,
            file_logger=file_logger,
            mfu_context=None,
            completed_steps=1,
            accumulated_loss=torch.tensor(1.0),
            adam_lr=1e-4,
            muon_lr=None,
            current_lr_stage="stable",
            norm=torch.tensor(0.5),
            dt=0.1,
            micro_batch_size=1,
            gradient_accumulation_steps=1,
            world_size=1,
            device="cpu",
            stage_name="test",
            wandb_enabled=False,
        )
        with open(log_file) as handle:
            assert "aux_loss" not in handle.read()

        # ... and it IS reported when the loop measured one.
        trainer_module._set_pending_aux_loss(4.5)
        trainer_module._log_training_step(
            logger=logger,
            file_logger=file_logger,
            mfu_context=None,
            completed_steps=2,
            accumulated_loss=torch.tensor(1.0),
            adam_lr=1e-4,
            muon_lr=None,
            current_lr_stage="stable",
            norm=torch.tensor(0.5),
            dt=0.1,
            micro_batch_size=1,
            gradient_accumulation_steps=1,
            world_size=1,
            device="cpu",
            stage_name="test",
            wandb_enabled=False,
        )
        with open(log_file) as handle:
            assert '"aux_loss": 4.5' in handle.read()
    finally:
        trainer_module.calculate_training_metrics = original_metrics
        trainer_module._set_pending_aux_loss(None)
        shutil.rmtree(tmpdir)
