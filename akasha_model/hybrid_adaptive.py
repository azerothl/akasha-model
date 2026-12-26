"""Per-request early exit with compacted refinement and fail-closed exhaustion."""

import math
from dataclasses import dataclass
from time import perf_counter

import torch


@dataclass(frozen=True)
class Policy:
    signal: str
    threshold: float
    limit: int = 2
    milliseconds: float = 1000.0

    def __post_init__(self):
        if self.signal not in ("margin", "entropy", "conflict", "combined"):
            raise ValueError("unknown signal")
        if (
            self.limit not in (1, 2, 4)
            or not 0 <= self.threshold <= 1
            or not 0 <= self.milliseconds < math.inf
        ):
            raise ValueError("invalid budget")


def uncertainty(p, conflict, signal, option_counts=None):
    """Normalize each field by its valid options, not the padded batch width."""
    top = p.topk(2, -1).values
    margin = 1 - (top[:, :, 0] - top[:, :, 1]).amin(1)
    entropy = -(p * p.clamp_min(1e-12).log()).sum(-1)
    if option_counts is None:
        entropy = entropy / math.log(p.size(-1))
    else:
        entropy = entropy / option_counts.to(p.dtype).clamp_min(2).log()
    entropy = entropy.amax(1)
    return {
        "margin": margin,
        "entropy": entropy,
        "conflict": conflict.float(),
        "combined": torch.maximum(margin, conflict.float()),
    }[signal]


@torch.inference_mode()
def adaptive(model, b, fields, policy, temperatures, conflicts, clock=perf_counter):
    """Contiguous equal-size request blocks. Use independent calls for different sizes.

    conflicts receives probabilities in canonical order. Never pass labels.
    Returned abstention mask is mandatory even if logits are confident.
    """
    start = clock()
    if model.training or model.variant not in ("v2", "v4"):
        raise ValueError("requires an evaluation model with refinement")
    maximum = 2 if model.variant == "v4" else model.depth
    if policy.limit > maximum or fields < 1 or len(b["input_ids"]) % fields:
        raise ValueError("invalid depth or request layout")
    ids = b["links"]
    device = ids.device
    rows = torch.arange(len(ids), device=device)
    if ((ids >= 0) & (ids // fields != rows[:, None] // fields)).any():
        raise ValueError("cross-request links")
    n = len(ids) // fields
    active = torch.arange(n, device=device)
    result = torch.zeros_like(b["marker_mask"], dtype=torch.float32)
    passes = torch.zeros(n, device=device, dtype=torch.long)
    abstain = torch.ones(n, device=device, dtype=torch.bool)
    history = []
    x = None
    for step in range(policy.limit):
        if (clock() - start) * 1000 >= policy.milliseconds:
            break
        idx = (active[:, None] * fields + torch.arange(fields, device=device)).flatten()
        local = {k: b[k][idx] for k in ("marker_mask", "qtype", "option_order", "keys") if k in b}
        remap = rows[idx, None] - torch.arange(len(idx), device=device)[:, None]
        local["links"] = torch.where(ids[idx] < 0, -1, ids[idx] - remap)
        if x is None:
            x = model.encode(b)
        if model.variant == "v2" or step == 0:
            x = model.exchange(x, local, step)
        logits = model.base.scorer(x).squeeze(-1).float()
        if model.variant == "v4" and step == 1:
            logits = logits + 0.2 * model.generator(x, local)[0]
        logits = logits / temperatures[step][local["qtype"]][:, None]
        logits = logits.masked_fill(~local["marker_mask"], -1e4)
        passes[active] += 1
        finite = torch.isfinite(logits).reshape(len(active), -1).all(1)
        logits = logits.nan_to_num()
        result[idx] = logits
        p = (
            torch.zeros_like(logits)
            .scatter(1, local["option_order"], logits.softmax(-1))
            .view(len(active), fields, -1)
        )
        winner = p.argmax(-1)
        cycle = torch.zeros_like(finite)
        if len(history) >= 2:
            cycle = ((winner == history[-2]) & (winner != history[-1])).any(1)
        history.append(winner)
        option_counts = local["marker_mask"].sum(-1).view(len(active), fields)
        risk = uncertainty(p, conflicts(p), policy.signal, option_counts)
        done = (risk <= policy.threshold) & finite & ~cycle
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()
        if (clock() - start) * 1000 >= policy.milliseconds:
            break
        abstain[active[done]] = False
        keep = ~done & finite & ~cycle
        if not keep.any() or step + 1 == policy.limit:
            break
        active = active[keep]
        x = x.reshape(len(keep), fields, *x.shape[1:])[keep].flatten(0, 1)
        history = [h[keep] for h in history]
    return result, passes, abstain
