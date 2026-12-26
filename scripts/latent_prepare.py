"""Cache frozen features and matched V0 weights. Test labels never enter the encoder."""

import sys
from pathlib import Path

import torch
from coherent_fit import SEEDS, attach, cache, chunks, read, source_model, train_v0
from coherent_shift import shift

from akasha_model.latent_joint import evidence

OUT = Path("runs/latent")


def augment(rows, tag):
    return [
        dict(
            r,
            context={
                **r["context"],
                tag: {
                    "sequence": i,
                    "origin": "offline archive" if tag == "record" else "backup copy",
                },
            },
        )
        for i, r in enumerate(rows)
    ]


def inputs(b):
    return {k: v for k, v in b.items() if k not in ("label", "target", "valid", "valid_mask")}


def partitions(folder):
    train, cal, risk, test = read(folder)
    return dict(
        train=train,
        aug=augment(train, "record"),
        cal=cal,
        risk=risk,
        test=test,
        shift=list(shift(train)),
        noise=augment(test, "metadata"),
    )


def main(folder):
    OUT.mkdir(exist_ok=True, parents=True)
    parts = partitions(folder)
    baseline = chunks(parts["train"], 4, 2)
    batches = {k: attach(chunks(rows, 8, 1), rows, 8, 1) for k, rows in parts.items()}
    for seed in SEEDS:
        v = train_v0(baseline, seed)
        m = source_model(seed)
        for k, bs in batches.items():
            with torch.no_grad():
                states = [evidence(m, inputs(b)) for b in bs]
                p, z, c = [torch.cat(items) for items in zip(*states, strict=True)]
                if k == "test":
                    reference = torch.cat(
                        [
                            torch.nn.functional.pad(
                                m.filter(inputs(b))[0].softmax(-1),
                                (0, 5 - b["marker_mask"].size(1)),
                            )
                            for b in bs
                        ]
                    ).reshape_as(p)
                    print(
                        seed,
                        "shared error",
                        float((p - reference).abs().max()),
                        int((p.argmax(-1) != reference.argmax(-1)).sum()),
                        flush=True,
                    )
                data = dict(p=p, z=z, c=c)
                if k not in ("train", "aug"):
                    v.set_temperature(torch.ones(3))
                    data["v0"] = cache(v, batches["cal"], bs)["p"]
                torch.save(data, OUT / f"{k}-{seed}.pt")
        torch.save(v.state_dict(), OUT / f"v0-{seed}.pt")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
