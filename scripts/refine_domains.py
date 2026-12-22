"""Fresh CLINC workflow banks for routing and disjoint risk calibration."""

import torch
from episode_data import attach, chunks, clinc, inputs, pack_text, row, splits

from akasha_model.latent_joint import evidence

# Each digit string encodes operation, write, scheduled, monetary, personal.
GROUPS = {
    "phone": {
        "find_phone": "00001",
        "make_call": "11001",
        "text": "11001",
        "share_location": "11001",
    },
    "kitchen": {
        "recipe": "30000",
        "cook_time": "30000",
        "ingredients_list": "30000",
        "ingredient_substitution": "30000",
    },
    "tasks": {
        "todo_list": "00001",
        "todo_list_update": "21001",
        "reminder": "11101",
        "reminder_update": "21101",
    },
    "cards": {
        "card_declined": "00001",
        "new_card": "11001",
        "pin_change": "21001",
        "replacement_card_duration": "30000",
    },
    "music": {
        "what_song": "00000",
        "play_music": "11001",
        "next_song": "21001",
        "update_playlist": "21001",
    },
    "clock": {"date": "00100", "time": "00100", "alarm": "11101", "timer": "11101"},
    "banking": {
        "transactions": "00001",
        "transfer": "11011",
        "freeze_account": "21001",
        "routing": "30000",
    },
    "settings": {
        "what_is_your_name": "00000",
        "change_ai_name": "21001",
        "change_language": "21001",
        "reset_settings": "21001",
    },
}


def extra():
    rows, aux = splits()
    seen = {r["context"]["utterance"].casefold() for group in rows.values() for r in group}
    seen.update(s.casefold() for s, _ in aux)
    raw = {k: clinc(k) for k in ("train", "validation")}
    output = []
    for domain, mapping in GROUPS.items():
        support, query = [], []
        for intent, label in mapping.items():
            for split, n, dest in (("train", 4, support), ("validation", 20, query)):
                count = 0
                for text, k in raw[split]:
                    if k == intent and text.casefold() not in seen:
                        dest.append(row(text, domain, int(label[0]), label[1:]))
                        seen.add(text.casefold())
                        count += 1
                        if count == n:
                            break
                if count != n:
                    raise ValueError(f"Too few distinct examples for {intent}")
        output.append((support, query))
    return output


@torch.no_grad()
def encode(model, rows):
    ids = pack_text(r["context"]["utterance"] for r in rows).cuda()
    y = torch.tensor([[q["label"] for q in r["questions"]] for r in rows], device="cuda")
    batches = attach(chunks(rows, 8, 1), rows, 8, 1)
    parts = [evidence(model, inputs(b)) for b in batches]
    return (
        ids,
        y,
        {k: torch.cat(t) for k, t in zip(("p", "z", "c"), zip(*parts, strict=True), strict=True)},
    )
