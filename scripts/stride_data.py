"""Pinned holdout material. Keep public data under ignored run storage."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("runs/stride")
FILES = {
    "trace-train": [
        "fahadhafeezofficial/agent-failure-bench",
        "93257fb35460ed2916189467491e153d9f5844b2",
        "dataset/train.parquet",
        "76d9860d241d2014557ff301ef0543f3c2c064f2a46d9de1340b4a35a1329a39",
    ],
    "trace-validation": [
        "fahadhafeezofficial/agent-failure-bench",
        "93257fb35460ed2916189467491e153d9f5844b2",
        "dataset/validation.parquet",
        "e71a4113f41e0975e9769bfd8f6b72275db2582a2a128a0ad7754787d9f11c57",
    ],
    "trace-test": [
        "fahadhafeezofficial/agent-failure-bench",
        "93257fb35460ed2916189467491e153d9f5844b2",
        "dataset/test.parquet",
        "9e48a113516d8db479846eb9b8594b2f30b35ad8b49904ea478dadcfd7d4c4f4",
    ],
    "trace-hard_evaluation": [
        "fahadhafeezofficial/agent-failure-bench",
        "93257fb35460ed2916189467491e153d9f5844b2",
        "dataset/hard_evaluation.parquet",
        "9479f8605ca5f3eceb09070800c4806946447ba004739ec327bad90e667f4b01",
    ],
    "fact_alerts": [
        "alirezaaminzadeh/soc-analytics-alerts-synthetic",
        "454d728ed8233b7839c2e50de04dc7ae9ae1840f",
        "fact_alerts.csv",
        "47b1cd071a82eadfb18a412db2844d080485a6d0ab46ffbc0dc8bfc64b827f11",
    ],
    "drones_es": [
        "pavelshpagin/SupportBench",
        "adfb633c449c25a7d9c31984a2ea49faab55d15b",
        "drones_es.json",
        "ef31116f0d5683a808e7e7303f77c151a451498a078b8a562df1626d5c011087",
    ],
    "impresion3d_es": [
        "pavelshpagin/SupportBench",
        "adfb633c449c25a7d9c31984a2ea49faab55d15b",
        "impresion3d_es.json",
        "86a1e7d7bc28fa62bff8a92a2e75e3028ad9c31eff159bb9d99e2ba1fc14bd4c",
    ],
    "fr6": [
        "Rcarvalo/front-desk-dialogues",
        "2892e4b14549c326043495285c9bf6c3f7574bc4",
        "r6/dataset/r6_mix_fr.jsonl",
        "7c48d283c556feb87a533aec2b08efcf86e7cdb6e61943656fa033219911836d",
    ],
    "fr7": [
        "Rcarvalo/front-desk-dialogues",
        "2892e4b14549c326043495285c9bf6c3f7574bc4",
        "r7/dataset/r7_mix_fr.jsonl",
        "792b842592bcc494f1225c25a85ae711a3b916b48a37347d035ad4d128c37c5c",
    ],
    "fr8": [
        "Rcarvalo/front-desk-dialogues",
        "2892e4b14549c326043495285c9bf6c3f7574bc4",
        "r8/dataset/r8_mix_fr.jsonl",
        "f3e5261f503f823b601436d704f86d6c2112a57ab915e76470ae695efb427313",
    ],
}


def artifact(key, *, fetch=False):
    repo, rev, name, digest = FILES[key]
    dest = ROOT / (key + Path(name).suffix)
    if fetch and not dest.exists():
        import requests

        r = requests.get(f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{name}", timeout=90)
        r.raise_for_status()
        if hashlib.sha256(r.content).hexdigest() != digest:
            raise ValueError(f"unverified download for {key}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        temp = dest.with_suffix(".part")
        temp.write_bytes(r.content)
        temp.replace(dest)
    if hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
        raise ValueError(f"unexpected contents for {key}")
    return dest


def french(key):
    with artifact(key).open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            # Tool records and annotations are never given to the speaker model.
            msgs = [
                dict(text=v["text"], role={"assistant": "agent", "user": "customer"}[v["role"]])
                for v in row["turns"]
                if v.get("type") == "spoken" and v.get("text")
            ]
            if msgs:
                yield dict(context=dict(thread=msgs))


def switches(key):
    data = json.loads(artifact(key).read_bytes())["messages"]
    ordered = sorted(data, key=lambda x: x["ts"])
    for a, b in zip(ordered, ordered[1:], strict=False):
        if not a.get("body") or not b.get("body") or not a["sender"] or not b["sender"]:
            continue
        if a["ts"] == b["ts"]:
            continue
        yield a["body"], b["body"], a["sender"] == b["sender"]


def trace_case(row):
    """Use only the original task and observed tool names and status codes."""
    calls = json.loads(row["tool_calls"])
    outputs = json.loads(row["tool_outputs"])
    assert [v["step_index"] for v in calls] == [v["step_index"] for v in outputs]
    actions = [
        (c["name"], s["output"].get("status", "unknown"))
        for c, s in zip(calls, outputs, strict=True)
    ]
    summary = dict(steps=len(actions), tool_errors=sum(v == "error" for _, v in actions))
    context = dict(
        task=row["task_description"],
        constraints=json.loads(row["user_constraints"]),
        agent={},
        trace_summary=summary,
        observed_actions=actions,
    )
    flags = json.loads(row["evaluation_labels"])
    y = tuple(
        flags[k]
        for k in (
            "tool_selection_correct",
            "arguments_correct",
            "constraints_respected",
            "task_completed",
            "final_answer_correct",
        )
    )
    return context, y


def incident(row, *, hide_severity=False):
    """Exclude analyst, asset IDs, resolution and all processing times from inputs."""
    critical = ("low", "low", "medium", "high", "crown_jewel")[int(row["asset_criticality"]) - 1]
    context = dict(
        context={"asset_criticality": critical},
        principal={},
        history={},
        alert=dict(
            description=row["rule_category"],
            rule=row["rule_name"],
            evidence=" ".join(
                [row["rule_name"], *([] if hide_severity else [row["severity"]]), row["source"]]
            ),
        ),
    )
    y = (
        row["false_positive"] == "False",
        row["escalated"] == "True",
        float(row["time_to_assign"]) > 15,
        float(row["time_to_investigate"]) > 30,
        float(row["time_to_close"]) > 120,
    )
    if hide_severity:
        return context, row["severity"] in ("high", "critical")
    return context, y


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        for path in pool.map(lambda key: artifact(key, fetch=True), FILES):
            print(path.name, "verified")
