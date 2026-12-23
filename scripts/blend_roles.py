"""Independent frozen speaker checks, including natural repetitions in another domain."""

import json
from collections import defaultdict

import numpy as np
from blend_data import records
from bridge_data import ROOT
from bridge_language import chat_key, load_language
from bridge_speakers import SourceSelector, audit, conversations

from akasha_model.dialogue import Dialogue
from akasha_model.turns import Speaker


def dialogues(key):
    for row in records(key, "utterances"):
        msgs = []
        for i, m in enumerate(row["utterances"]):
            if m["index"] != i:
                raise ValueError("non-contiguous utterance positions")
            role = {"USER": "customer", "ASSISTANT": "agent"}[m["speaker"]]
            msgs.append(dict(text=m["text"], role=role))
        if msgs:
            yield dict(context=dict(thread=msgs))


def languages():
    groups = defaultdict(list)
    for k in ("extra", "assistant"):
        data = records(
            k,
            "message_id",
            "parent_id",
            "lang",
            "role",
            "deleted",
            "synthetic",
            "text",
            "message_tree_id",
        )
        # A tree contributes at most one path. Sibling answers are not consecutive turns.
        valid = {
            m["message_id"]: m
            for m in data
            if m["lang"] in ("fr", "es", "pt-BR")
            and not m["deleted"]
            and not m["synthetic"]
            and m["text"]
            and m["role"] in ("prompter", "assistant")
        }
        trees = {}
        for m in valid.values():
            path = [m]
            while path[-1]["parent_id"] in valid:
                parent = valid[path[-1]["parent_id"]]
                if parent["lang"] != m["lang"] or len(path) >= 128:
                    break
                path.append(parent)
            key = m["message_tree_id"]
            if (
                path[-1]["parent_id"] is None
                and len(path) >= 2
                and len(path) > len(trees.get(key, ()))
            ):
                trees[key] = path
        for path in trees.values():
            msgs = [
                dict(text=m["text"], role="customer" if m["role"] == "prompter" else "agent")
                for m in reversed(path)
            ]
            groups[path[0]["lang"]].append(dict(context=dict(thread=msgs)))
    return groups


def main():
    seen = {chat_key(r) for r in conversations("hotels")}
    paired = load_language().dialogue
    with np.load(ROOT / "speaker.npz", allow_pickle=False) as p:
        adapted = Dialogue(Speaker(p["speaker"]), p["start"], p["step"])
        routed = SourceSelector(paired, adapted, Speaker(p["gate"]))
    for source, rows in {"flights": dialogues("flights"), **languages()}.items():
        kept = []
        for r in rows:
            key = chat_key(r)
            if key not in seen:
                seen.add(key)
                kept.append(r)
        for k, model in (("paired", paired), ("adapted", adapted), ("routed", routed)):
            print(json.dumps(dict(source=source, arm=k, **audit(model, kept))), flush=True)


if __name__ == "__main__":
    main()
