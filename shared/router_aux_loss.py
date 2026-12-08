"""Memory-efficient MoE router auxiliary (load-balancing) loss, shared by `alignment` and `distributed`."""

import torch

# Rows of routing logits handled per softmax chunk by the efficient aux loss.
AUX_LOSS_ROW_CHUNK = 1 << 16

# transformers' own `load_balancing_loss_func`, kept so the efficient version can
# delegate unusual input layouts back to it. Set by the installers via the setter below.
_ORIGINAL_LOAD_BALANCING_LOSS = None


def get_reference_load_balancing_loss():
    """transformers' `load_balancing_loss_func` captured at install time, or None."""
    return _ORIGINAL_LOAD_BALANCING_LOSS


def set_reference_load_balancing_loss(reference):
    """Record transformers' own `load_balancing_loss_func` for the fallback paths."""
    global _ORIGINAL_LOAD_BALANCING_LOSS
    _ORIGINAL_LOAD_BALANCING_LOSS = reference


def moe_configs(model):
    """Config objects of `model` that actually describe a Mixture-of-Experts model."""
    config = getattr(model, "config", None)
    if config is None:
        return []

    found = []
    for candidate in (config, getattr(config, "text_config", None)):
        if candidate is None or any(candidate is seen for seen in found):
            continue
        num_experts = (
            getattr(candidate, "num_experts", None)
            or getattr(candidate, "num_local_experts", None)
            or 0
        )
        if num_experts > 1:
            found.append(candidate)
    return found


class EfficientLoadBalancingLoss(torch.autograd.Function):
    """
    Switch-Transformer load-balancing loss without the `one_hot` blow-up.

    `transformers.load_balancing_loss_func` builds `one_hot(selected, num_experts)`
    of shape `(num_layers * batch * seq, top_k, num_experts)` in int64 and then
    casts it to float32. This can lead to OOM errors for large models or long sequences.

    The loss only needs two statistics, both additive over layers and rows:

        assignments[e] = number of top-k slots that picked expert `e`
        prob_sum[e]    = summed routing probability of expert `e`

        loss = num_experts * sum_e (assignments[e]/M) * (prob_sum[e]/M)

    with `M` the number of routing rows (optionally mask-weighted). It is
    therefore computed one layer at a time, in row chunks, and never
    concatenates the per-layer logits. `assignments` is piecewise constant in the
    logits (it comes from an argmax), so the backward pass has a closed form and
    nothing has to be retained for it:

        d loss / d logit[n, j] = (num_experts * m[n] / M) * p[n, j] * (f[j] - <f, p[n]>)

    with `f[e] = assignments[e]/M`, `p[n]` the routing distribution of row `n`
    and `m[n]` its weight (1 without an attention mask). Verified against the
    reference: loss to 4e-8 relative, gradient to 2e-10 absolute (fp32); through
    Liger's `lce_forward` in bf16 the total loss matches to 7e-8 relative and
    `aux_loss` bit-for-bit.

    NOTE: does not support double backward (`create_graph=True`).
    """

    @staticmethod
    def forward(ctx, num_experts, top_k, row_weights, *layer_logits):
        # NOTE: the per-layer logits are passed as VARARGS, not as one tuple. A tuple
        # input to `Function.apply` is not tracked by autograd, which silently produced
        # a non-differentiable loss.
        device = layer_logits[0].device
        assignments = torch.zeros(num_experts, device=device, dtype=torch.float32)
        prob_sum = torch.zeros(num_experts, device=device, dtype=torch.float32)

        with torch.no_grad():
            for logits in layer_logits:
                for start in range(0, logits.shape[0], AUX_LOSS_ROW_CHUNK):
                    stop = min(start + AUX_LOSS_ROW_CHUNK, logits.shape[0])
                    probs = torch.softmax(logits[start:stop].float(), dim=-1)
                    selected = torch.topk(probs, top_k, dim=-1).indices.reshape(-1)
                    if row_weights is None:
                        assignments += torch.bincount(selected, minlength=num_experts).to(
                            torch.float32
                        )
                        prob_sum += probs.sum(dim=0)
                    else:
                        weights = row_weights[start:stop].float()
                        assignments += torch.bincount(
                            selected,
                            weights=weights.unsqueeze(-1).expand(-1, top_k).reshape(-1),
                            minlength=num_experts,
                        )
                        prob_sum += (probs * weights.unsqueeze(-1)).sum(dim=0)
                    del probs, selected

            if row_weights is None:
                total = float(sum(logits.shape[0] for logits in layer_logits))
            else:
                # The same mask applies to every layer.
                total = float(row_weights.sum()) * len(layer_logits)

        fractions = assignments / total
        probabilities = prob_sum / total
        loss = (fractions * probabilities).sum() * num_experts

        ctx.save_for_backward(*layer_logits)
        ctx.fractions = fractions.detach()
        ctx.num_experts = num_experts
        ctx.total = total
        ctx.row_weights = None if row_weights is None else row_weights.detach()
        ctx.needs_grad = tuple(logits.requires_grad for logits in layer_logits)
        return loss

    @staticmethod
    def backward(ctx, grad_output):
        fractions = ctx.fractions
        scale = grad_output.to(torch.float32) * (ctx.num_experts / ctx.total)
        grads = []
        for index, logits in enumerate(ctx.saved_tensors):
            if not ctx.needs_grad[index]:
                grads.append(None)
                continue
            grad = torch.empty_like(logits)
            for start in range(0, logits.shape[0], AUX_LOSS_ROW_CHUNK):
                stop = min(start + AUX_LOSS_ROW_CHUNK, logits.shape[0])
                probs = torch.softmax(logits[start:stop].float(), dim=-1)
                expected = (probs * fractions).sum(dim=-1, keepdim=True)
                update = probs * (fractions - expected) * scale
                if ctx.row_weights is not None:
                    update = update * ctx.row_weights[start:stop].float().unsqueeze(-1)
                grad[start:stop] = update.to(logits.dtype)
            grads.append(grad)
        # One `None` each for num_experts, top_k and row_weights.
        return (None, None, None, *grads)


def efficient_load_balancing_loss(gate_logits, num_experts=None, top_k=2, attention_mask=None):
    """Drop-in replacement for `transformers...modeling_*.load_balancing_loss_func`."""
    if gate_logits is None or not isinstance(gate_logits, tuple):
        return 0

    if num_experts is None:
        num_experts = gate_logits[0].shape[-1]
    num_experts = int(num_experts)
    top_k = int(top_k)

    # transformers only supports 2-D `(batch * seq, num_experts)` logits here (its
    # attention-mask branch derives everything from that shape).
    if any(logits.dim() != 2 for logits in gate_logits):
        if _ORIGINAL_LOAD_BALANCING_LOSS is None:
            raise RuntimeError(
                "Expected `router_logits` to be 2-D (batch*seq, num_experts) but got shape "
                f"{tuple(gate_logits[0].shape)} and no reference implementation is available."
            )
        return _ORIGINAL_LOAD_BALANCING_LOSS(gate_logits, num_experts, top_k, attention_mask)

    row_weights = None
    if attention_mask is not None:
        if attention_mask.dim() != 2 or attention_mask.numel() != gate_logits[0].shape[0]:
            if _ORIGINAL_LOAD_BALANCING_LOSS is None:
                raise RuntimeError(
                    "`attention_mask` does not match the router logits "
                    f"(shape {tuple(attention_mask.shape)}, {gate_logits[0].shape[0]} rows) and no "
                    "reference implementation is available."
                )
            return _ORIGINAL_LOAD_BALANCING_LOSS(gate_logits, num_experts, top_k, attention_mask)
        row_weights = attention_mask.reshape(-1)

    return EfficientLoadBalancingLoss.apply(num_experts, top_k, row_weights, *gate_logits)
