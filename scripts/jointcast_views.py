"""Label-preserving old/current views. Pair only dossiers within one split."""

from copy import deepcopy

import torch

from akasha_model.history_fusion import trigrams


def reverse_keys(x):
    if isinstance(x, dict):
        return {k: reverse_keys(v) for k, v in reversed(x.items())}
    if isinstance(x, list):
        return [reverse_keys(v) for v in x]
    return x


def distract(row, other, view):
    """Retain the complete current record. The obsolete evidence is context only."""
    if row["workflow"] != other["workflow"]:
        raise ValueError("incompatible workflows")
    out = deepcopy(row)
    c, old = out["context"], other["context"]
    if view == "order":
        out["context"] = reverse_keys(c)
        return out
    if view not in ("before", "after", "shift", "noise"):
        raise ValueError(view)
    marker = {
        "before": "archived",
        "after": "outdated",
        "shift": "obsolete_copy",
        "noise": "log_ref",
    }[view]
    noise = "R-804-A / queue 94 / 02:23 UTC"
    if "thread" in c:
        msg = c["thread"][-1]
        previous = noise if view == "noise" else old["thread"][-1]["text"]
        prefix = f"[{marker}] {previous}"
        current = "[active] " + msg["text"]
        msg["text"] = prefix + " " + current if view == "before" else current + " " + prefix
    else:
        key = next(k for k in ("invoice", "alert", "trace_summary") if k in c)
        c[key][marker] = noise if view == "noise" else deepcopy(old[key])
    if view in ("after", "shift"):
        out["context"] = reverse_keys(c)
    return out


def variants(rows, view):
    # Deterministic cyclic partner from the same workflow with a different target.
    def labels(row):
        return tuple(q["label"] for q in row["questions"])

    groups = {}
    for row in rows:
        groups.setdefault(row["workflow"], []).append(row)
    position = dict.fromkeys(groups, 0)
    for row in rows:
        name = row["workflow"]
        group, i = groups[name], position[name]
        position[name] += 1
        other = next(
            (
                group[(i + j) % len(group)]
                for j in range(1, len(group))
                if labels(group[(i + j) % len(group)]) != labels(row)
            ),
            None,
        )
        if other is None:
            raise ValueError("no conflicting dossier")
        yield distract(row, other, view)


def augmented(rows):
    from history_fit import inputs

    return torch.stack(
        [
            torch.tensor(
                [trigrams(t) for t in inputs(list(variants(rows, view)))], device="cuda"
            ).view(-1, 3, 384)
            for view in ("before", "after")
        ]
    )
