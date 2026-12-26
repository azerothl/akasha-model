"""Frozen interventions on clean dossiers. Never refit on the ablation outcomes."""

import json
import sys
from pathlib import Path

import torch
from adaptive_official import SEEDS, components, decoders, partitions
from align_fit import ROOT, Candidate
from align_official import Business
from delta_fit import contexts, heads
from jointcast_report import records
from suffix_fit import restore

from akasha_model.ledger import FOCUS, features


def score(mixed, task, read, grams, prior, x):
    return mixed.adjust(task, mixed(task, read, grams, prior)[0], x)


@torch.no_grad()
def main(folder):
    parts = partitions(folder)
    ds = decoders(parts["train"])
    rows = parts["test"]
    state = torch.load(ROOT / "readouts.pt", map_location="cuda", weights_only=True)
    observed = records(ROOT / "official.txt")
    for seed in SEEDS:
        _, _, _, old, _ = components(seed)
        inputs = contexts(seed, "test", parts, ds, restore(seed, ds), old["weight"])
        readers = heads(seed, ds)
        for base in ("large", "small"):
            parent = Candidate(seed, base + "_map", ds)
            mixed = Business(parent, state["mix"])
            for index, task in enumerate(ds):
                ids, _, grams, prior = inputs[task]
                read = readers[task]["plain"]
                x = torch.tensor([features(rows[i]["context"]) for i in ids], device="cuda")
                truth = torch.tensor(
                    [[q["label"] for q in rows[i]["questions"]] for i in ids], device="cuda"
                )

                original = score(mixed, task, read, grams, prior, x)
                outputs = {"full": original}
                if task in FOCUS:
                    outputs["only"] = x @ state["mix"][task]
                for mode in ("zero", "rotate"):

                    def hook(module, arguments, future, ablation=mode):
                        return torch.zeros_like(future) if ablation == "zero" else future.roll(1, 0)

                    handle = parent.model.register_forward_hook(hook)
                    try:
                        outputs[mode] = score(mixed, task, read, grams, prior, x)
                    finally:
                        handle.remove()
                reference = next(
                    r
                    for r in observed
                    if r.get("model") == base + "_mix"
                    and r["seed"] == seed
                    and r["workflow"] == index
                )
                for mode, logits in outputs.items():
                    choice = logits.argmax(1)
                    correct = read.options[choice] == truth
                    exact = int(correct.all(1).sum())
                    fields = int(correct.sum())
                    if mode == "full":
                        assert (exact, fields) == (reference["exact"], reference["fields"])
                    print(
                        json.dumps(
                            dict(
                                seed=seed,
                                arm=base,
                                workflow=task,
                                mode=mode,
                                n=len(ids),
                                exact=exact,
                                fields=fields,
                                changed=int((choice != original.argmax(1)).sum()),
                            )
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
