"""Check consecutive natural turns with a held-out Taskmaster-2 domain."""

import json
import sys
from pathlib import Path

import numpy as np
from bridge_data import ROOT
from bridge_language import chat_key, clean_chats, load_language
from route_fit import read

from akasha_model.dialogue import Dialogue
from akasha_model.turns import Speaker, indices


def conversations(domain):
    import pyarrow.parquet as pq

    data = pq.read_table(ROOT / domain / "0000.parquet", columns=["utterances"])
    for row in data.to_pylist():
        msgs = []
        for i, m in enumerate(row["utterances"]):
            if m["index"] != i:
                raise ValueError("non-contiguous utterance positions")
            role = {"USER": "customer", "ASSISTANT": "agent"}[m["speaker"]]
            msgs.append(dict(text=m["text"], role=role))
        if msgs:
            yield dict(context=dict(thread=msgs))


def thread_tokens(msgs):
    # Union across turns avoids introducing dependencies on a random permutation.
    return sorted({v for m in msgs for v in indices(m["text"])})


class SourceSelector:
    def __init__(self, paired, adapted, gate):
        self.paired = paired
        self.adapted = adapted
        self.gate = gate

    def resolve(self, messages):
        use = self.gate.confidence(thread_tokens(messages)) >= 0.5
        return (self.adapted if use else self.paired).resolve(messages)


def audit(model, rows):
    n = correct = full = last = adjacent = matched = threads = 0
    for r in rows:
        msgs = r["context"]["thread"]
        masked = [dict(text=m["text"], role="unknown", timestamp=i) for i, m in enumerate(msgs)]
        actual = [m["role"] for m in msgs]
        pred = [m["role"] for m in model.resolve(masked[::-1])]
        n += len(pred)
        correct += sum(a == b for a, b in zip(actual, pred, strict=True))
        full += int(actual == pred)
        repeat = [i for i in range(1, len(actual)) if actual[i] == actual[i - 1]]
        threads += int(bool(repeat))
        adjacent += len(repeat)
        matched += sum(pred[i] == actual[i] for i in repeat)

        def customer(roles):
            return max((i for i, v in enumerate(roles) if v == "customer"), default=None)

        last += int(customer(pred) == customer(actual))
    return dict(
        n=len(rows),
        turns=n,
        correct=correct,
        complete=full,
        last=last,
        repeated=adjacent,
        threads=threads,
        matched=matched,
    )


def main(folder):
    train, _, _, test = read(folder)
    hotel = list(conversations("hotels"))
    held = list(conversations("food-ordering"))
    seen = {chat_key(r) for r in hotel}
    assert not any(chat_key(r) in seen for r in held)
    paired = load_language().dialogue
    train = [r for r in train if "thread" in r["context"]]
    english = [r for r in test if "thread" in r["context"]]
    pt_train, _, pt = clean_chats()
    mixed = [*hotel, *train]
    speaker = Speaker.fit(
        [
            (indices(m["text"]), m["role"] == "customer")
            for r in mixed
            for m in r["context"]["thread"]
        ]
    )
    adapted = Dialogue.fit(speaker, mixed)
    gate = Speaker.fit(
        [
            (thread_tokens(r["context"]["thread"]), label)
            for group, label in [(hotel, True), (train, False), (pt_train, False)]
            for r in group
        ]
    )
    routed = SourceSelector(paired, adapted, gate)
    np.savez(
        ROOT / "speaker.npz",
        gate=gate.weights,
        speaker=adapted.speaker.weights,
        start=adapted.start,
        step=adapted.step,
    )
    for k, data in (("orders", held), ("official", english), ("pt", pt)):
        for mode, model in (("paired", paired), ("hotels", adapted), ("routed", routed)):
            print(
                json.dumps(dict(source=k, arm=mode, train_hotels=len(hotel), **audit(model, data))),
                flush=True,
            )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
