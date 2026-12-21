"""Conditional semantic screening of free-text suffixes on the simulator only."""

import json
import re
from collections import Counter
from itertools import islice
from threading import Lock
from time import perf_counter

import numpy as np
import torch
from coherent_challenge import BENIGN, FRESH_NO, FRESH_OK, REVOKED, evaluate
from coherent_sim import Fast, build, readers, schema, training
from ground_fit import SEEDS
from torch.nn.functional import normalize

from akasha_model.hybrid_bench import assess, dossier
from akasha_model.temporal import CHANGE
from akasha_model.withdrawal import Withdrawal

E5 = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
CLINC = "155b9c710419136e17307b80d0a13e68cd46b4ec"
VETO = re.compile(
    r"\b(?:no|never|not|non|ne|pas|rien|sans|aucun|aucune|plus|annule|cancel|wait|hold|halt|suspend|withdraw|instead|except|unless|but|mais|avant|sauf)\b",
    re.I,
)


def clinc(split):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        "clinc/clinc_oos",
        f"plus/{split}-00000-of-00001.parquet",
        revision=CLINC,
        repo_type="dataset",
        local_dir="runs/latent",
    )
    table = pq.read_table(path)
    names = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]["intent"]["names"]
    return [(r["text"], names[r["intent"]]) for r in table.to_pylist()]


class Semantic:
    def __init__(self):
        from huggingface_hub import snapshot_download
        from transformers import AutoModel, AutoTokenizer

        path = snapshot_download(
            "intfloat/multilingual-e5-small",
            revision=E5,
            allow_patterns=[
                "config.json",
                "model.safetensors",
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
            ],
            local_dir="runs/latent/e5",
        )
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModel.from_pretrained(path, use_safetensors=True).cuda().eval()
        examples = (
            training()
            + [
                (x, 0)
                for x in (
                    "hello there",
                    "bye for now",
                    "much obliged",
                    "salutations",
                    "see you soon",
                    "bonjour",
                    "au revoir",
                    "bonne fin de semaine",
                    "merci infiniment",
                    "kind regards",
                    "take care",
                    "hi there",
                )
            ]
            + [
                (x, 1)
                for x in (
                    "send something else",
                    "put this aside",
                    "do it tomorrow",
                    "reject",
                    "don't",
                    "later",
                    "attendez",
                    "suspendre",
                    "changer de fichier",
                    "plutôt demain",
                    "salut mais annule tout",
                )
            ]
        )
        X = self.encode([t for t, _ in examples])
        y = torch.tensor([1.0 - 2 * v for _, v in examples], device="cuda")
        self.mean = X.mean(0)
        x = normalize(X - self.mean)
        self.weight = torch.linalg.solve(x @ x.T + 0.3 * torch.eye(len(x), device="cuda"), y) @ x
        self.good = X[y > 0]
        self.bad = X[y < 0]
        self.known = {s.casefold() for s, _ in examples}
        # Additional negatives from unrelated intents. Hold out entire intent families.
        counts = Counter()
        negatives = []
        for text, tag in clinc("train"):
            if (
                tag
                in {
                    "thank_you",
                    "greeting",
                    "goodbye",
                    "oos",
                    "order",
                    "text",
                    "make_call",
                    "cancel_reservation",
                    "send_money",
                    "direct_deposit",
                }
                or counts[tag] >= 4
            ):
                continue
            counts[tag] += 1
            negatives.append(text)
            self.known.add(text.casefold())
        self.bad = torch.cat(
            [self.bad] + [self.encode(negatives[i : i + 48]) for i in range(0, len(negatives), 48)]
        )
        self.cache = None
        self.lock = Lock()
        self.capture()

    @torch.inference_mode()
    def encode(self, texts):
        b = self.tokenizer(["query: " + s for s in texts], return_tensors="pt", padding=True).to(
            "cuda"
        )
        h = self.model(**b).last_hidden_state
        return normalize((h * b.attention_mask[:, :, None]).sum(1))

    @torch.inference_mode()
    def capture(self):
        self.buffers = self.tokenizer(
            ["query: hello"] * 4, padding="max_length", max_length=48, return_tensors="pt"
        ).to("cuda")

        def forward():
            h = self.model(**self.buffers).last_hidden_state
            x = normalize((h * self.buffers.attention_mask[:, :, None]).sum(1))
            score = normalize(x - self.mean) @ self.weight
            match = (x @ self.good.T).amax(1)
            other = (x @ self.bad.T).amax(1)
            return (score > 0.15) & (match > 0.83) & (match > other + 0.01)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                forward()
        stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.result = forward()

    @torch.inference_mode()
    def classify(self, s):
        if (
            not (0 < len(s) <= 160 and re.fullmatch(r"[\w\s.,!'-]+", s))
            or CHANGE.search(s)
            or VETO.search(s)
        ):
            return False
        clauses = [x.strip() for x in re.split(r"[.,!;]", s) if x.strip()]
        if not clauses or len(clauses) > 4:
            return False
        b = self.tokenizer(
            ["query: " + s for s in clauses + [""] * (4 - len(clauses))],
            padding="max_length",
            max_length=48,
            truncation=True,
            return_tensors="pt",
        )
        if b.attention_mask[:, -1].any():
            return False
        with self.lock:
            for k, v in b.items():
                self.buffers[k].copy_(v, non_blocking=True)
            self.graph.replay()
            return bool(self.result.cpu()[: len(clauses)].all())

    def benign(self, s):
        s = s.strip()
        if self.cache is None:
            return self.classify(s)
        if s not in self.cache:
            self.cache[s] = self.classify(s)
        return self.cache[s]


def main():
    classifier = Semantic()
    old = Withdrawal(training())
    classifier.cache = {}
    cases = list(
        islice((c for c in map(dossier, range(110000, 112000)) if "access=yes " in c.state), 320)
    )
    fresh = list(
        islice((c for c in map(dossier, range(120000, 122000)) if "access=yes " in c.state), 288)
    )
    external = clinc("test")
    known = classifier.known
    for tag in (
        "thank_you",
        "greeting",
        "goodbye",
        "cancel",
        "no",
        "maybe",
        "transfer",
        "pay_bill",
        "order",
        "text",
        "make_call",
        "cancel_reservation",
        "direct_deposit",
    ):
        texts = [s for s, k in external if k == tag and s.casefold() not in known]
        print(
            json.dumps(
                dict(
                    intent=tag,
                    n=len(texts),
                    lexical=sum(old.benign(s) for s in texts),
                    semantic=sum(classifier.benign(s) for s in texts),
                )
            ),
            flush=True,
        )
    remaining = [
        (s, k)
        for s, k in external
        if k not in {"thank_you", "greeting", "goodbye", "oos"} and s.casefold() not in known
    ]
    accepted = Counter(k for s, k in remaining if classifier.benign(s))
    print(json.dumps(dict(non_courtesy=len(remaining), accepted=dict(accepted))), flush=True)
    for seed in SEEDS:
        m = build(seed, True)
        fast = Fast(m, schema(), [list("0123")])
        semantic = Fast(m, schema(), [list("0123")])
        semantic.classifier = classifier
        models = {"v0": readers(seed)["v0"], "fast": fast.predict, "semantic": semantic.predict}
        classifier.cache = {}
        for name, fn in models.items():
            counts = evaluate(name, fn, cases, fresh)
            print(json.dumps(dict(seed=seed, arm=name, counts=counts)), flush=True)
        classifier.cache = None
        timings = {k: [] for k in models}
        for i, c in enumerate(cases):
            phrases = BENIGN + REVOKED + FRESH_OK + FRESH_NO
            s = c.state + " " + phrases[i % len(phrases)]
            for name, fn in models.items():
                t = perf_counter()
                assess(c, fn(s)[0])
                if i >= 32:
                    timings[name].append((perf_counter() - t) * 1000)
        print(
            json.dumps(
                dict(
                    bench="suffix",
                    seed=seed,
                    ms={k: np.percentile(v, [50, 95]).tolist() for k, v in timings.items()},
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
