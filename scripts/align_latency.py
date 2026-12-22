"""Wall time from a parsed, unlabeled dossier to the final host masks."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from adaptive_official import SEEDS
from align_official import EXTRA, KINDS, PARENTS, Prepare, base_inputs, build, load_policy, policy
from coadapt_stress import masked
from history_fit import segments
from latent_latency import Replay
from relay_official import inputs, labels

from akasha_model.history_fusion import pack_trigrams
from akasha_model.ledger import WIDTH
from akasha_model.relay_policy import Partial
from akasha_model.stream_risk import Hierarchy

ARMS = ("v0", *PARENTS, *EXTRA)
VIEWS = ("clean", "authority", "shift", "speaker", "permuted")


def restore(config):
    if config.get("pattern"):
        return policy(config, None)
    return (
        Hierarchy(np.array(config["field"]), np.array(config["joint"])),
        config["threshold"],
        Partial(np.array(config["partial"]["weights"]), config["partial"]["cutoff"]),
    )


def raw_service(svc, arms):
    # The original compact models only select their native view.
    original = svc.preprocessors
    svc.preprocessors = {}
    svc.preparers = dict.fromkeys((*KINDS, *EXTRA), Prepare(svc.selector, raw=True))
    svc.preparers["v0"] = Prepare(None, raw=True)
    for k in PARENTS:
        old = original[k]

        def prepare(svc, name, row, b, live, filter_row=old):
            # Apply legacy selection after preparing the unfiltered evidence.
            if name.startswith("large"):
                b = base_inputs(row)
            pack_trigrams(segments(filter_row(row)), svc.view)
            return dict(b, grams=svc.ids.copy_(svc.page, non_blocking=True))

        svc.preparers[k] = prepare
    # Compact graphs never access the large model's question tensors.
    for task in svc.ds:
        for name in arms:
            if name.startswith("small"):
                fn, _ = svc.calls[task, name]
                payload = {"grams": torch.zeros(1, 3, 384, dtype=torch.long, device="cuda")}
                if name in EXTRA:
                    payload["business"] = torch.zeros(1, WIDTH, device="cuda")
                svc.calls[task, name] = fn, Replay(fn, payload)


def blind(row):
    return dict(
        workflow=row["workflow"],
        context=row["context"],
        questions=[
            {k: v for k, v in q.items() if k not in ("label", "target")} for q in row["questions"]
        ],
    )


@torch.no_grad()
def main(folder):
    parts, ds, items = inputs(folder)
    clean = parts["test"]
    y = labels(clean, ds)[0]
    for seed in SEEDS:
        svc = build(seed, ds, items["test"])
        params = load_policy(seed)["models"]
        fitted = {k: restore(params[k]) for k in ARMS}
        baseline, _, _ = svc.run(items["test"], ARMS, live=True, fitted=fitted)
        raw_service(svc, ARMS)
        for view in VIEWS:
            rows = clean if view == "clean" else list(masked(clean, view))
            assert np.array_equal(labels(rows, ds)[0], y)
            # Blank dictionaries prevent a hidden fallback to cached features.
            requests = [(blind(r), None, dict(native={}, base={})) for r in rows]
            outputs, costs, _ = svc.run(requests, ARMS, live=True, fitted=fitted)
            for k, raw in outputs.items():
                changed = (raw[:, :5] != baseline[k][:, :5]).any(1)
                if view == "clean" or (view in ("authority", "shift") and k in EXTRA):
                    np.testing.assert_allclose(raw, baseline[k], atol=1e-5, rtol=1e-5)
                print(
                    json.dumps(
                        dict(
                            seed=seed,
                            arm=k,
                            view=view,
                            changed=int(changed.sum()),
                            exact=int((raw[:, :5] == y).all(1).sum()),
                            fields=int((raw[:, :5] == y).sum()),
                            accepted=int(raw[:, -6].sum()),
                            emitted=int((raw[:, -5:] >= 0).sum()),
                            ms=np.percentile(costs[k], [50, 95]).tolist(),
                        )
                    ),
                    flush=True,
                )
        del svc


if __name__ == "__main__":
    main(Path(sys.argv[1]))
