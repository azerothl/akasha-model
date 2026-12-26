"""Hidden roles on unmodified and interrupted conversations, plus independent sender labels."""

import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from adaptive_official import SEEDS
from align_latency import restore
from bridge_audit import run
from bridge_language import chat_key, clean_chats, load_language, translations
from bridge_speakers import audit
from dispatch_latency import shuffled
from relay_official import inputs
from stride_data import ROOT, french, switches
from stride_official import build, load_policy, policy

from akasha_model.ledger import SUPPORT
from akasha_model.locale_support import Language
from akasha_model.turn_edge import EdgeDialogue, fit_edges
from akasha_model.turns import Speaker, indices


def interrupted(rows, seed):
    rng = random.Random(seed)
    for r in rows:
        thread = r["context"]["thread"]
        available = [i for i, m in enumerate(thread) if len(m["text"].split()) >= 6]
        if not available:
            continue
        i = rng.choice(available)
        m = thread[i]
        words = m["text"].split()
        cut = rng.randrange(2, len(words) - 1)
        pieces = [dict(m, text=" ".join(v)) for v in (words[:cut], words[cut:])]
        msgs = thread[:i] + pieces + thread[i + 1 :]
        yield dict(r, context=dict(r["context"], thread=msgs))


def train(rows):
    mixed = rows + list(interrupted(rows, 739))
    speaker = Speaker.fit(
        [
            (indices(m["text"]), m["role"] == "customer")
            for r in mixed
            for m in r["context"]["thread"]
        ]
    )
    model = EdgeDialogue.fit(speaker, mixed)
    pairs = []
    for r in mixed:
        msgs = r["context"]["thread"]
        pairs.extend(
            (a["text"], b["text"], a["role"] == b["role"])
            for a, b in zip(msgs, msgs[1:], strict=False)
        )
    model.edge = fit_edges(pairs + list(switches("drones_es")))
    np.savez(
        ROOT / "edges.npz",
        speaker=speaker.weights,
        start=model.start,
        step=model.step,
        edge=model.edge,
    )
    return model


def sender_check(model, base):
    sample = list(switches("impresion3d_es"))
    truth = np.array([z for _, _, z in sample])
    pred = np.array([model.continuation(a, b) >= 0.5 for a, b, _ in sample])

    def original(a, b):
        left, right = base.resolve([dict(text=t, role="unknown") for t in (a, b)])
        return left["role"] == right["role"]

    for k, out in (("original", np.array([original(a, b) for a, b, _ in sample])), ("edges", pred)):
        print(
            json.dumps(
                dict(
                    author=k,
                    n=len(truth),
                    repeated=int(truth.sum()),
                    hits=int((out == truth).sum()),
                    matched=int((out & truth).sum()),
                    switch=int((~out & ~truth).sum()),
                    balanced=float((out[truth].mean() + (~out[~truth]).mean()) / 2),
                )
            ),
            flush=True,
        )


def support(rows):
    return [r for r in rows if r["workflow"] == SUPPORT]


class TaggedSupport:
    """Experimental language fallback. Never change the untagged decision path."""

    def __init__(self, parent, language):
        self.parent, self.language = parent, language

    def __call__(self, svc, name, row, b, live):
        if row["workflow"] != SUPPORT or row.get("locale") not in ("es", "pt"):
            return self.parent(svc, "targeted", row, b, live)
        prep = self.parent.big.old
        _, x = self.language(row, prep.selector.editions)
        prep.view[:] = x
        return "head", dict(business=prep.gpu.copy_(prep.page, non_blocking=True))


def main(folder):
    parts, ds, items = inputs(folder)
    lang = load_language()
    views = {k: translations(parts, k) for k in ("es", "pt")}
    pt, _, held = clean_chats()
    fr = list(french("fr6"))
    seen = {chat_key(r) for r in fr}
    check = []
    for k in ("fr7", "fr8"):
        for r in french(k):
            key = chat_key(r)
            if key not in seen:
                check.append(r)
                seen.add(key)
    trainrows = (
        fr + pt + support(parts["train"]) + sum((support(v["train"]) for v in views.values()), [])
    )
    model = train(trainrows)
    sender_check(model, lang.dialogue)
    sources = {
        "fr": check,
        "pt": held,
        **{k + "_aligned": support(v["test"]) for k, v in views.items()},
    }
    for source, rows in sources.items():
        for view, data in (("original", rows), ("cut", list(interrupted(rows, 163)))):
            for mode, dialogue in (("base", lang.dialogue), ("edges", model)):
                print(
                    json.dumps(dict(source=source, mode=mode, split=view, **audit(dialogue, data))),
                    flush=True,
                )
    with torch.no_grad():
        seed = SEEDS[0]
        svc = build(seed, ds, items["test"], parts["train"])
        configs = load_policy(seed)["models"]
        fitted = {k: policy(c, restore(c) if k == "v0" else None) for k, c in configs.items()}
        prep = svc.preparers["linked"].big
        prep.raw = prep.old.raw = True
        svc.preparers["tagged"] = TaggedSupport(
            svc.preparers["targeted"], Language(lang.weights, model, lang.topic_weight)
        )
        svc.experiment.base = (*svc.experiment.base, "tagged")
        # This is the same historical head on translated requests. Its frozen
        # abstention policy still rejects every case. No new risk authorization.
        fitted["tagged"] = fitted["specialized"]
        for key, view in views.items():
            rows = support(view["test"])
            for name, data in (("clean", rows), ("cut", list(interrupted(rows, 163)))):
                for mode, dialogue in (("base", lang.dialogue), ("edges", model)):
                    prep.language = Language(lang.weights, dialogue, lang.topic_weight)
                    prefix = "_".join((key, name, mode))
                    arms = ("linked", "specialized", "tagged")
                    ref = run(svc, seed, data, prefix, fitted, arms)
                    result = run(
                        svc, seed, list(shuffled(data)), prefix + "_hidden", fitted, arms, ref
                    )

                    if mode == "edges":
                        for out in (ref, result):
                            np.testing.assert_allclose(
                                out["tagged"], out["specialized"], atol=1e-5, rtol=1e-5
                            )
                            assert (out["tagged"][:, -6] == 0).all() and (
                                out["tagged"][:, -5:] < 0
                            ).all()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
