"""Measure free-running future pairs and supervised transfer of frozen encoders."""

import json
import sys
from pathlib import Path

import torch
from adaptive_official import SEEDS, decoders, partitions
from branch_official import Direct
from branch_transfer import main as transfer
from cascade_data import CUTS
from foresight_data import forecast_at, traces
from foresight_roll import domains, frozen, pack
from refeed_roll import predictors
from relay_fit import KINDS, ROOT, Compact
from scaleup_fit import trained

from akasha_model.history_fusion import trigrams


def compacts(seed, ds):
    light = Direct(seed, "compact", ds).net
    yield "light", light.encoder, light.first
    for kind in KINDS:
        net = Compact(seed, kind, ds).model.net
        yield kind, net.encoder, net.first


@torch.no_grad()
def audit(ds, models=compacts, *, decoder=None):
    _, _, train_y, bank, targets = next(domains())
    held = []
    for events in traces("loans"):
        if len(events) >= 6 and CUTS[3] <= events[5][0] and events[5][0] + 48 * 3600 < CUTS[4]:
            row = forecast_at(events, events[5][0], CUTS[4])
            if row:
                held.append(row)
    ids, x, y = pack(held, targets)
    if decoder is not None:
        paths = train_y[(train_y >= 0).all(1)].unique(dim=0)
        seen = (y[:, None] == paths).all(-1).any(1)
        print(json.dumps(dict(support=len(paths), represented=int(seen.sum()))))
    grams = torch.tensor([trigrams(t, 64) for t in targets], device="cuda")
    for seed in SEEDS:
        reference = trained(seed, "scale"), frozen(seed, "scale").first
        for tag, encoder, first in (("greedy", *reference), *models(seed, ds)):
            codes = encoder(grams)
            seq = encoder(ids)[x]
            if hasattr(first, "horizons"):
                logits = first.horizons(seq) @ bank.T
                choice = logits.argmax(-1) if decoder is None else decoder(logits, paths)
                matches = choice == y
            elif decoder is not None:
                continue
            else:
                pred = []
                for _ in range(3):
                    choice = (first(seq) @ bank.T).argmax(-1)
                    pred.append(choice)
                    seq = torch.cat((seq[:, 1:], codes[choice, None]), 1)
                matches = torch.stack(pred, 1) == y
            outputs = [(tag, matches)]
            if decoder is None and getattr(first, "transition", None) is not None:
                outputs.append((tag + "_beam", first.decode(seq, bank) == y))
            for label, correct in outputs:
                print(
                    json.dumps(
                        dict(
                            seed=seed,
                            rollout=label,
                            n=(y != -1).sum(0).tolist(),
                            hits=correct.sum(0).tolist(),
                            complete=int(correct.all(1).sum()),
                        )
                    ),
                    flush=True,
                )


def main(folder, models=compacts, directory=ROOT):
    ds = decoders(partitions(folder)["train"])
    audit(ds, models)

    def variants(seed):
        roll = frozen(seed, "scale")
        yield (
            "greedy",
            trained(seed, "scale").requires_grad_(False),
            predictors("scale", seed, roll)["greedy"],
        )
        yield from models(seed, ds)

    transfer(variants, directory)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
