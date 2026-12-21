"""Evaluate the frozen joint checkpoint on fresh positions and unassisted play."""

import json
import random
from pathlib import Path

import chess
import chess.engine
import data
import numpy as np
import torch
from eval import STOCKFISH, evaluate, load
from train import heldout_accuracy

from akasha_model.hybrid_vision import RoutedController


def heldout(seed=3197, count=64):
    rng = random.Random(seed)
    frames, labels, first = [], [], []
    with chess.engine.SimpleEngine.popen_uci(STOCKFISH) as engine:
        while sum(first) < count:
            board = chess.Board()
            for _ in range(rng.randrange(8, 50)):
                if board.is_game_over():
                    break
                board.push(rng.choice(list(board.legal_moves)))
            if board.is_game_over():
                continue
            teacher = engine.play(board, chess.engine.Limit(depth=6)).move
            states = data.walk(board, [teacher.uci()], (rng.randrange(8), rng.randrange(8)))
            for i, (cursor, holding, key) in enumerate(states):
                frames.append(data.observation(board, cursor, holding))
                labels.append(key)
                first.append(i == 0)
    return np.stack(frames), np.array(labels), np.array(first)


if __name__ == "__main__":
    checkpoint = Path(__file__).resolve().parents[1] / "checkpoints/joint-imitation.pt"
    base = load(checkpoint, "cpu")
    routed = RoutedController(actions=12, width=base.width, rank=base.rank)
    routed.load_state_dict(base.state_dict())
    held = heldout()
    for mode, model in (("direct", base), ("routed", routed)):
        accuracy = heldout_accuracy(model, held, torch.device("cpu"))
        print(json.dumps(dict(mode=mode, heldout=accuracy, keys=len(held[1]))), flush=True)
        result = evaluate(
            model, games=4, device="cpu", quick=True, sample=True, seed=3197, measure_cpl=True
        )
        print(json.dumps(dict(mode=mode, play=result)), flush=True)
