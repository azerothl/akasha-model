"""Frozen GPU comparison of selective transfer, residuals and held-out risk."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from adaptive_official import SEEDS
from relay_official import checked, dispatch, field_report, inputs, labels, replay, service
from repair_fit import PATCHES, PROJECTIONS, STUDENTS, Repaired, held_data
from repair_folds import ROOT
from stream_official import calibration_inputs, evaluate, paired_intervals

from akasha_model.relay_policy import Gain, Partial, partial_certificate
from akasha_model.repair_risk import adapt

NEW = (*STUDENTS, *PATCHES, *PROJECTIONS, "proxy")
BASE = ("v0", "plain", "fix", "soft", *NEW)
ARMS = (*BASE, "soft_open")
PAIRS = (
    ("continued_project", "continued"),
    ("project", "soft_open"),
    ("fix", "v0"),
    ("soft", "v0"),
    ("select", "continued"),
    ("verified", "select"),
    ("latent", "soft_open"),
    ("stack", "soft_open"),
    ("select_stack", "select"),
    ("verified_stack", "verified"),
    ("verified", "continued"),
    *((k, b) for k in NEW for b in ("soft", "fix", "v0")),
)


@torch.no_grad()
def held_sets(seed, rows, ds):
    held = held_data(seed, rows)
    y, domain = labels(rows, ds)
    result = {}
    for i, origin in enumerate(("scale", "compact"), start=1):
        output = torch.empty(len(rows), 11, device="cuda")
        for task, d in ds.items():
            idx = held[task][0]
            p = held[task][i].softmax(1)
            mass, pred = p.max(1)
            choice = d.options[pred]
            marg = (p[:, :, None] * (d.options[None] == choice[:, None])).sum(1)
            output[idx] = torch.cat((choice.float(), mass[:, None], marg), 1)
        raw = output.cpu().numpy()
        correct = raw[:, :5] == y
        result[origin] = (*calibration_inputs(raw), domain, correct)
        print(
            json.dumps(
                dict(
                    seed=seed,
                    held=origin,
                    n=len(rows),
                    hits=int(correct.all(1).sum()),
                    fields=int(correct.sum()),
                )
            ),
            flush=True,
        )
    return result


def single_field(seed, name, sets):
    # A separate diagnostic returns only the most reliable field in each dossier.
    train, risk, test = sets
    estimator = Partial.fit(*train)

    def highest(data):
        p = estimator.predict(*data[:3])
        use = np.arange(p.shape[1]) == p.argmax(1)[:, None]
        return np.where(use, p, 0)

    cutoff, bounds = partial_certificate(highest(risk), risk[3])
    selected = highest(test) >= cutoff
    print(
        json.dumps(
            dict(
                seed=seed,
                single=name,
                cutoff=cutoff,
                bounds=bounds,
                accepted=int(selected.sum()),
                errors=int((selected & ~test[3]).sum()),
            )
        ),
        flush=True,
    )


def qualify(
    seed, svc, items, parts, records, *, cascade=True, extra_policy=None, large_arms=("fix",)
):
    if cascade:
        outputs, _, _ = svc.run(items["cal"], BASE)
        y, d = labels(parts["cal"], svc.ds)
        gate = Gain.fit(outputs["soft"], outputs["fix"], d, y, False)
        dispatch(svc, {"soft_open": gate})
    held = held_sets(seed, parts["train"], svc.ds)
    sets = {k: [] for k in svc.experiment.arms}
    for split in ("cal", "risk", "test"):
        pred, cost, routes = checked(svc, items[split], check=split == "test")
        y, domain = labels(parts[split], svc.ds)
        for k, out in pred.items():
            sets[k].append((*calibration_inputs(out), domain, out[:, :5] == y))

    def measure(arm, tag, series, hierarchy=None, model=None):
        hits, state = evaluate(seed, tag, series, cost[arm], routes[arm], hierarchy=hierarchy)
        state["partial"] = field_report(seed, tag, series, model=model)
        return hits, state

    params = {}
    for k, data in sets.items():
        hits, params[k] = measure(k, k, data)
        records[k].append(hits)
        if k in ("v0", "plain", "soft_open"):
            continue
        train = held["scale" if k in large_arms else "compact"]
        cross = (train, *data[1:])
        _, params[k] = measure(k, "held_" + k, cross)
        single_field(seed, k, cross)
        if k != "proxy":
            hierarchy, partial, weights = adapt(train, data[0])
            print(json.dumps(dict(seed=seed, blend=k, weights=weights)), flush=True)
            _, params[k] = measure(k, "adapt_" + k, data, hierarchy, partial)
        if extra_policy is not None:
            params[k] = extra_policy(seed, k, train, data, measure, params[k])
        if k == "proxy":
            # The proxy and its calibration use only training labels. Preserve
            # the official 100-case result, then run a separate 200-case audit.
            extra = tuple(np.concatenate((a, b)) for a, b in zip(*data[:2], strict=True))
            expanded = (train, extra, data[-1])
            measure(k, "expanded", expanded)
            single_field(seed, "expanded", expanded)
    return dict(
        tasks=list(svc.ds),
        models=params,
        gates=dict(
            soft_open=dict(weights=gate.weights.tolist(), threshold=gate.threshold, capped=False)
        )
        if cascade
        else {},
    )


@torch.no_grad()
def main(folder, frozen):
    parts, ds, items = inputs(folder)
    records = {k: [] for k in ARMS}
    for seed in SEEDS:
        path = ROOT / f"policy-{seed}.json"
        candidates = {k: Repaired(seed, k, ds) for k in ("soft", *NEW)}
        svc = service(seed, ds, items["test"], base=BASE, arms=ARMS, candidates=candidates)
        if frozen:
            replay(seed, svc, items, parts, json.loads(path.read_text(encoding="utf8")))
        else:
            state = qualify(seed, svc, items, parts, records)
            path.write_text(json.dumps(state), encoding="utf8")
        del svc
    if not frozen:
        paired_intervals(records, PAIRS, ds, parts["test"])


if __name__ == "__main__":
    main(Path(sys.argv[1]), "--replay" in sys.argv[2:])
