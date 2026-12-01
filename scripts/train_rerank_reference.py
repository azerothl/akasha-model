"""Fit a dedicated BERT pair classifier on the training queries only."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from benchmark_typed_rerank import load_queries
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from akasha_model.model import select_device
from akasha_model.offline import deny_network


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if min(args.batch_size, args.epochs, args.threads) < 1:
        parser.error("training budgets must be positive")
    if args.output.exists():
        parser.error("use a new output directory")
    train, test = load_queries(args.train), load_queries(args.test)
    if ({row["id"] for row in train} & {row["id"] for row in test} or
            {row["query"].casefold().strip() for row in train} &
            {row["query"].casefold().strip() for row in test}):
        parser.error("train and test queries must be disjoint")
    torch.manual_seed(7)
    torch.set_num_threads(args.threads)
    device = select_device(args.device)
    with deny_network():
        tokenizer = AutoTokenizer.from_pretrained(args.encoder, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            args.encoder, num_labels=2, local_files_only=True, use_safetensors=True,
        ).to(device).train()
    # Keep the BERT reference cheap by fitting the last layer and classification head.
    model.base_model.requires_grad_(False)
    model.base_model.encoder.layer[-1].requires_grad_(True)
    model.base_model.pooler.requires_grad_(True)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=3e-5)
    pairs = [(row["query"], item["text"], int(item["relevance"] > 0))
             for row in train for item in row["candidates"]]
    positives = sum(label for _, _, label in pairs)
    if not 0 < positives < len(pairs):
        parser.error("the training pairs need both positive and negative labels")
    weights = torch.tensor([1.0, (len(pairs) - positives) / positives], device=device)
    for epoch in range(args.epochs):
        loss_sum = 0.0
        for indices in torch.randperm(len(pairs)).split(args.batch_size):
            queries, passages, labels = zip(*(pairs[index] for index in indices), strict=True)
            batch = tokenizer(list(queries), list(passages), padding=True, truncation=True,
                              max_length=256, return_tensors="pt").to(device)
            logits = model(**batch).logits
            loss = torch.nn.functional.cross_entropy(logits, torch.tensor(labels, device=device),
                                                     weight=weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(indices)
        print(f"epoch {epoch + 1}: loss={loss_sum / len(pairs):.4f}", flush=True)
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)


if __name__ == "__main__":
    main()
