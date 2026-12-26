"""Frozen feature transfer to four disjoint chronological test cohorts."""

from functools import partial

from adaptive_official import SEEDS
from branch_native import ROOT
from branch_roll import adaptive
from cascade_bpi import baseline, fit
from foresight_data import PAYMENTS
from foresight_data import ROOT as PREVIOUS
from foresight_roll import ORIGINS, frozen
from latent_fit import load
from refeed_roll import predictors
from scaleup_fit import trained
from scaleup_transfer import datasets, evaluate, features
from stream_data import archive
from stream_transfer import travel_cuts

from akasha_model.branch import NativeNCM, greedy


def variants(seed):
    for origin in ORIGINS:
        net = trained(seed, origin).requires_grad_(False)
        roll = frozen(seed, origin)
        if origin == "scale":
            yield "greedy", net, predictors(origin, seed, roll)["greedy"]
        else:
            yield "short", net, roll.first
        yield origin + "_adaptive", net, adaptive(seed, origin, roll)
        state = load(ROOT / f"native-{origin}-{seed}.pt")
        native = NativeNCM(origin, len(state["tasks"])).cuda()
        native.load_state_dict(state["model"])
        native.eval().requires_grad_(False)
        if origin == "scale":
            yield (
                "direct",
                native.encoder,
                partial(greedy, native.first, bank=state["bank"], codes=state["codes"]),
            )
        else:
            yield "light", native.encoder, native.first


def main(model_factory=variants, directory=ROOT):
    payments = archive(PREVIOUS / "payments.xes.gz", PAYMENTS)
    sources = dict(datasets((("payments", payments, travel_cuts(), 3),)))
    for seed in SEEDS:
        models = list(model_factory(seed))
        results = {}
        for name, (data, phrases, pairs, ids, onehot, e5) in sources.items():
            dest = directory / name
            dest.mkdir(exist_ok=True)
            print("domain", name, seed, flush=True)
            tables = [
                ("v0", baseline(phrases, seed), None),
                ("onehot", onehot, None),
                ("e5", e5, None),
            ]
            tables.extend((tag, net(ids), fn) for tag, net, fn in models)
            for tag, table, forecast in tables:
                prob = fit(seed, tag, table, data, pairs, directory=dest, forecast=forecast)
                results.setdefault(tag, {})[name] = [
                    features(prob[i], data[i], pairs) for i in (1, 2, 3)
                ]
        for tag, domains in results.items():
            evaluate(seed, tag, domains, directory=directory)


if __name__ == "__main__":
    main()
