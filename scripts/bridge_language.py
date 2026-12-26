"""Check translation lineage, learn speaker identity and fit multilingual support evidence."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from bridge_data import ROOT, translated
from route_fit import read

from akasha_model.dialogue import Dialogue
from akasha_model.ledger import GROUPS, SUPPORT
from akasha_model.locale_support import Language, fit_encoder
from akasha_model.turns import Speaker, indices

MAP = {
    k: i
    for i, group in enumerate(
        (
            "create_account login_issue logout_request reset_password change_password update_profile delete_account recover_username",
            "check_invoice update_payment_method report_payment_failure request_receipt dispute_charge check_billing_cycle request_payment_plan",
            "track_order check_order_status check_shipping_cost change_shipping_address report_delivery_issue",
            "request_refund return_item exchange_item",
            "report_bug troubleshoot_issue request_software_update reset_device connect_device recover_data resolve_crash improve_performance configure_settings",
        )
    )
    for k in group.split()
}


def lines(path):
    with path.open(encoding="utf-8-sig") as f:
        yield from map(json.loads, f)


def canonical(text):
    return " ".join(text.casefold().split())


def translations(parts, lang):
    result = {}
    for file, splits in (("train", ("train", "cal", "risk")), ("test", ("test",))):
        data = list(lines(ROOT / "paired" / f"{file}.{lang}.jsonl"))
        index = {t["id"]: t for t in data}
        assert len(data) == len(index) == sum(len(parts[s]) for s in splits)
        ties = 0
        for split in splits:
            result[split] = []
            for r in parts[split]:
                v, m = translated(r, index.pop(r["id"]), lang)
                result[split].append(v)
                ties += m
        assert not index
        print(lang, file, "ties", ties, flush=True)

    def contexts(rows):
        return {json.dumps(r["context"], sort_keys=True, ensure_ascii=False) for r in rows}

    held = [r for split in ("cal", "risk", "test") for r in result[split]]
    if not contexts(result["train"]).isdisjoint(contexts(held)):
        raise ValueError("translated training context overlaps a held cohort")
    return result


def brazil(split):
    for record in lines(ROOT / "chat" / f"{split}.jsonl"):
        yield dict(
            context=dict(
                thread=[dict(role=m["role"], text=m["content"]) for m in record["messages"]]
            )
        )


def sid(split):
    with (ROOT / "sid" / f"{split}.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["label"] in MAP:
                yield r["text"], MAP[r["label"]], r["language"]


def chat_key(r):
    return tuple(canonical(m["text"]) for m in r["context"]["thread"])


def clean_chats():
    seen = set()
    for split in ("train", "validation", "test"):
        kept = []
        for r in brazil(split):
            key = chat_key(r)
            if key and key not in seen:
                kept.append(r)
                seen.add(key)
        yield kept


def sid_train():
    # Keep one occurrence per normalized utterance, and cap per language and class.
    seen = set()
    counts = Counter()
    for text, topic, lang in sid("train"):
        key = canonical(text)
        if key and key not in seen and counts[topic, lang] < 550:
            seen.add(key)
            counts[topic, lang] += 1
            yield text, topic, lang


def fit(parts):
    views = [parts, *[translations(parts, lang) for lang in ("es", "pt")]]
    texts, targets, threads = [], [], []
    for aligned in zip(*(v["train"] for v in views), strict=True):
        if aligned[0]["workflow"] != SUPPORT:
            continue

        def client(r):
            return [m["text"] for m in r["context"]["thread"] if m["role"] == "customer"]

        ref = client(aligned[0])
        for r in aligned:
            threads.append(r)
            actual = client(r)
            for s, t in zip([*ref, " ".join(ref)], [*actual, " ".join(actual)], strict=True):
                texts.append(t)
                targets.append([bool(g.search(s.casefold())) for g in GROUPS])
    chats, _, _ = clean_chats()
    threads.extend(chats)
    train = list(sid_train())
    print("utterances", len(texts), "sid", len(train), "chats", len(chats), flush=True)
    speaker = Speaker.fit(
        [
            (indices(m["text"]), m["role"] == "customer")
            for r in threads
            for m in r["context"]["thread"]
        ]
    )
    dialogue = Dialogue.fit(speaker, threads)
    w = fit_encoder(texts, targets, [r[0] for r in train], [r[1] for r in train])
    assert np.isfinite(w).all()
    np.savez(
        ROOT / "encoder.npz", w=w, speaker=speaker.weights, start=dialogue.start, step=dialogue.step
    )


def load_language():
    with np.load(ROOT / "encoder.npz", allow_pickle=False) as z:
        return Language(z["w"], Dialogue(Speaker(z["speaker"]), z["start"], z["step"]))


def evaluate():
    model = load_language()
    seen = {canonical(t) for t, _, _ in sid("train")}
    seen.update(canonical(t) for t, _, _ in sid("val"))
    counts = Counter()
    for text, y, lang in sid("test"):
        key = canonical(text)
        if key in seen:
            continue
        seen.add(key)
        counts[lang, "n"] += 1
        counts[lang, "correct"] += int(model.predict(text)[1].argmax() == y)
    print("unseen SID", sorted(counts.items()))
    _, _, held = clean_chats()
    for name, predict in (("lexical", False), ("sequence", True)):
        correct = n = complete = 0
        for r in held:
            msgs = r["context"]["thread"]
            blind = [dict(m, role="unknown", timestamp=i) for i, m in enumerate(msgs)]
            if predict:
                roles = [m["role"] for m in model.dialogue.resolve(blind[::-1])]
            else:
                roles = [
                    "customer"
                    if model.dialogue.speaker.confidence(indices(m["text"])) >= 0.5
                    else "agent"
                    for m in blind
                ]
            matches = [m["role"] == v for m, v in zip(msgs, roles, strict=True)]
            correct += sum(matches)
            n += len(matches)
            complete += all(matches)
        print(name, len(held), complete, n, correct)


if __name__ == "__main__":
    parts = dict(zip(("train", "cal", "risk", "test"), read(Path(sys.argv[1])), strict=True))
    fit(parts)
    evaluate()
