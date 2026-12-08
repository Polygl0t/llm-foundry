"""MoE router auxiliary (load-balancing) loss policy for the alignment trainers."""

import sys
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve()
while not (_REPO_ROOT / "pyproject.toml").exists() and _REPO_ROOT.parent != _REPO_ROOT:
    _REPO_ROOT = _REPO_ROOT.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from shared import router_aux_loss as shared_aux_loss  # noqa: E402

# Class-name fragments that identify a router ("gate") module. Matches
# `Qwen3_5MoeTopKRouter`, `Qwen3MoeTopKRouter`, `DeepseekV3TopKRouter`,
# `MixtralBlockSparseTop2MLP`-style gates (`...MoEGate`), etc.
ROUTER_CLASS_PATTERNS = ("Router", "MoEGate")


def _reference_function(model):
    """The model's own `load_balancing_loss_func`, or None for dense models."""
    module = sys.modules.get(type(model).__module__)
    if module is None:
        return None
    binding = vars(module).get("load_balancing_loss_func")
    if binding is not None:
        return binding
    # Lazy modules expose the name through `__getattr__` instead of `__dict__`.
    try:
        return getattr(module, "load_balancing_loss_func", None)
    except Exception:  # noqa: BLE001 - harmless if a lazy module cannot resolve it
        return None


def install_efficient_load_balancing_loss(reference, logger=None):
    """
    Bind `efficient_load_balancing_loss` everywhere `reference` was bound.

    Returns:
        List of patched module names.
    """
    # First install wins: a later `reference` may already be the patched function.
    if shared_aux_loss.get_reference_load_balancing_loss() is None:
        shared_aux_loss.set_reference_load_balancing_loss(reference)

    patched = []
    for name, module in list(sys.modules.items()):
        if module is None:
            continue
        try:
            bindings = vars(module)
        except TypeError:  # modules with a custom __dict__ type
            continue
        if bindings.get("load_balancing_loss_func") is reference:
            bindings["load_balancing_loss_func"] = shared_aux_loss.efficient_load_balancing_loss
            patched.append(name)

    if logger is not None:
        logger.info(
            "Router aux loss: installed the memory-efficient `load_balancing_loss_func` in "
            f"{len(patched)} module(s): {', '.join(sorted(patched)) or 'none'}"
        )
    return patched


def estimate_aux_loss_memory(model, max_length):
    """GiB transformers' implementation would allocate at this shape, or None."""
    configs = shared_aux_loss.moe_configs(model)
    if not configs:
        return None
    config = configs[0]
    num_experts = int(
        getattr(config, "num_experts", None) or getattr(config, "num_local_experts", 0) or 0
    )
    top_k = int(getattr(config, "num_experts_per_tok", 0) or 0)
    num_layers = int(getattr(config, "num_hidden_layers", 0) or 0)
    if not (num_experts and top_k and num_layers):
        return None
    gib = 1024**3
    return (
        num_layers * max_length * top_k * num_experts * 8 / gib,
        num_layers * max_length * num_experts * 4 / gib,
        num_layers * max_length * num_experts * 2 / gib,
    )


def find_router_modules(model):
    """`(name, module)` pairs for the expert-selection gates of `model`."""
    return [
        (name, module)
        for name, module in model.named_modules()
        if any(pattern in type(module).__name__ for pattern in ROUTER_CLASS_PATTERNS)
    ]


def freeze_router_modules(model, logger=None):
    """Stop gradient flow into every router/gate parameter.

    Note: This only freezes the router parameters. It does NOT
    preserve the routing *behaviour*.
    """
    frozen = []
    for module_name, module in find_router_modules(model):
        for param_name, param in module.named_parameters(recurse=True):
            param.requires_grad_(False)
            frozen.append(f"{module_name}.{param_name}")
    if logger is not None:
        if frozen:
            logger.info(
                f"Routers FROZEN ({len(frozen)} tensors): {', '.join(frozen)}. The routing "
                "function is preserved bit-for-bit; assignments can still shift because the "
                "hidden states keep training."
            )
        else:
            logger.warning(
                "freeze_router was requested but no router module was found "
                f"(looked for classes matching {ROUTER_CLASS_PATTERNS}); nothing was frozen."
            )
    return frozen


def configure_router_aux_loss(model, coef, logger=None, freeze_router=False):
    """Apply the router policy for this run and report what was done.

    Args:
        model: the model `Trainer` will train (policy model for DPO).
        coef: the requested auxiliary-loss coefficient. `None` means "inherit
            whatever the model config says" (the trainers that do not expose the
            knob must not have their config rewritten); `0`/`0.0` disables it.
        logger: logger for the decision (rank 0 only, in practice).
        freeze_router: also freeze the router/gate parameters.

    Returns:
        Dict with `enabled`, `coefficient`, `frozen`, `patched_modules`, `memory_gib`.

    Raises:
        RuntimeError: when `coef > 0` but the model exposes no
            `load_balancing_loss_func` to replace.
    """
    requested = coef
    coef = 0.0 if coef is None else float(coef)
    moe_configs = shared_aux_loss.moe_configs(model)
    status = {
        "enabled": None if requested is None else False,
        "coefficient": coef,
        "frozen": [],
        "patched_modules": [],
        "memory_gib": None,
        "is_moe": bool(moe_configs),
    }

    if freeze_router:
        status["frozen"] = freeze_router_modules(model, logger)

    if requested is None:
        # No opinion: leave `output_router_logits` / `router_aux_loss_coef` exactly
        # as the checkpoint left them (e.g. the GRPO and reward trainers).
        if logger is not None and moe_configs:
            logger.info(
                "Router aux loss: not configured for this trainer, inheriting the model "
                f"config (output_router_logits={getattr(moe_configs[0], 'output_router_logits', None)})."
            )
        return status

    if not moe_configs:
        if coef and logger is not None:
            logger.warning(
                f"router_aux_loss_coef={coef} was requested but the model has no "
                "Mixture-of-Experts layers; ignoring it."
            )
        return status

    if coef <= 0.0:
        for config in moe_configs:
            config.output_router_logits = False
            config.router_aux_loss_coef = 0.0
        _set_model_coef(model, 0.0)
        if logger is not None:
            logger.info(
                "Router aux loss disabled (coefficient 0). Routers stay trainable and are "
                "driven by the LM loss alone -- the configuration with the worst measured "
                "expert balance; pass --router_aux_loss_coef 0.001 to keep them guarded."
            )
        return status

    reference = _reference_function(model)
    if reference is None:
        raise RuntimeError(
            f"router_aux_loss_coef={coef} but {type(model).__name__} exposes no "
            "`load_balancing_loss_func`, so transformers' memory-hungry implementation cannot "
            "be replaced. Refusing to start: at long sequence lengths it needs ~1 MiB per "
            "token (80 GiB for one 131k-token sequence). Set --router_aux_loss_coef 0.0 to "
            "train without the auxiliary loss."
        )

    status["patched_modules"] = install_efficient_load_balancing_loss(reference, logger)

    for config in moe_configs:
        config.output_router_logits = True
        config.router_aux_loss_coef = coef
    # The forwards read the value cached on the model at __init__
    # (`model.router_aux_loss_coef`), not the config, so TRL setting the config
    # after loading is not enough.
    _set_model_coef(model, coef)

    status["enabled"] = True
    status["memory_gib"] = estimate_aux_loss_memory(model, _max_length_of(model) or 0)

    if logger is not None:
        config = moe_configs[0]
        num_experts = int(
            getattr(config, "num_experts", None) or getattr(config, "num_local_experts", 0) or 0
        )
        top_k = int(getattr(config, "num_experts_per_tok", 0) or 0)
        logger.info(
            f"Router aux loss ENABLED (coefficient={coef:g}) over {num_experts} experts, "
            f"top-{top_k}, using the memory-efficient implementation "
            f"({len(status['patched_modules'])} module(s) patched). Target aux_loss ~= top_k "
            f"= {top_k:g}; it approaches {num_experts} if routing collapses."
        )
        if status["frozen"]:
            logger.info(
                "Routers are frozen and the auxiliary loss is still enabled: the term no longer "
                "moves the routers, but it still reaches the experts/attention through the "
                "router's input. That is a deliberate 'balanced usage under a fixed router' "
                "policy; it costs the retained router logits."
            )
    return status


def _set_model_coef(model, coef):
    """Push `coef` into every object that caches `router_aux_loss_coef`."""
    for candidate in (model, getattr(model, "base_model", None), getattr(model, "model", None)):
        if candidate is not None and hasattr(candidate, "router_aux_loss_coef"):
            candidate.router_aux_loss_coef = coef


def _max_length_of(model):
    for candidate in (model, getattr(model, "base_model", None), getattr(model, "model", None)):
        config = getattr(candidate, "config", None)
        if config is None:
            continue
        for cfg in (config, getattr(config, "text_config", None)):
            max_length = getattr(cfg, "max_position_embeddings", None) if cfg is not None else None
            if max_length:
                return int(max_length)
    return None


def _local(tensor):
    """The local shard of a (possibly DTensor) tensor."""
    to_local = getattr(tensor, "to_local", None)
    return to_local() if callable(to_local) else tensor


def snapshot_router(model):
    """Detached copy of the router parameters, for `router_drift()`."""
    return {
        name: _local(param.detach()).float().clone()
        for name, param in model.named_parameters()
        if any(pattern in name for pattern in ROUTER_CLASS_PATTERNS)
        or "router" in name.lower()
        or ".gate.weight" in name
    }


def router_drift(model, snapshot):
    """Relative change of each router tensor since `snapshot` (max over tensors)."""
    if not snapshot:
        return None
    drifts = []
    for name, param in model.named_parameters():
        baseline = snapshot.get(name)
        if baseline is None:
            continue
        current = _local(param.detach()).float()
        if current.shape != baseline.shape:
            continue
        reference_norm = baseline.norm()
        if reference_norm == 0:
            continue
        drifts.append(float((current - baseline).norm() / reference_norm))
    return max(drifts) if drifts else None


def attach_aux_loss_logging(trainer, logger, drift_every=1):
    """Add `aux_loss` and `router_drift` to the trainer's own log lines."""
    model = getattr(trainer, "model", None)
    if model is None:
        return None

    state = {"total": 0.0, "count": 0, "drift": None}
    baseline = {"tensors": None}
    log_calls = {"n": 0}

    original_forward = model.forward

    def forward_with_aux(*args, **kwargs):
        outputs = original_forward(*args, **kwargs)
        aux = getattr(outputs, "aux_loss", None)
        if isinstance(aux, torch.Tensor):
            state["total"] += float(aux.detach())
            state["count"] += 1
        return outputs

    model.forward = forward_with_aux

    original_log = trainer.log

    def log_with_aux(logs, *args, **kwargs):
        if getattr(model, "training", True) and state["count"]:
            logs["aux_loss"] = round(state["total"] / state["count"], 6)
            state["total"], state["count"] = 0.0, 0
        if drift_every and (log_calls["n"] + 1) % drift_every == 0:
            if baseline["tensors"] is None:
                baseline["tensors"] = snapshot_router(model)
                if logger is not None and baseline["tensors"]:
                    logger.info(
                        f"Router drift baseline: {len(baseline['tensors'])} tensor(s) taken at "
                        "the first log line (after sharding, so the shapes are stable)."
                    )
            drift = router_drift(model, baseline["tensors"])
            if drift is None and baseline["tensors"]:
                # Names or shapes changed under us (e.g. a re-shard): re-take next call
                # instead of reporting nothing for the rest of the run.
                baseline["tensors"] = None
                if logger is not None:
                    logger.warning(
                        "router_drift could not be computed (router tensors changed shape); "
                        "re-baselining on the next log line."
                    )
            if drift is not None:
                logs["router_drift"] = round(drift, 6)
                state["drift"] = drift
        log_calls["n"] += 1
        return original_log(logs, *args, **kwargs)

    trainer.log = log_with_aux
    if logger is not None and find_router_modules(model):
        logger.info(
            "Router drift tracking on; `aux_loss` and `router_drift` (relative change since "
            "the first logged step) will appear in the logs."
        )
    return state
