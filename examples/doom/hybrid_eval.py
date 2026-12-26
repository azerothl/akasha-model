"""Unassisted, unpaced comparison including the random-policy control."""

import json
from pathlib import Path

import numpy as np
import torch
import vizdoom as vzd
from audit import TICS_PER_ACTION, action_vector_for_game, analyse, enemy_observation, make_game
from train_ppo import shaped_reward

from akasha_model.hybrid_vision import RoutedController
from akasha_model.vision import DoomScorerV2, observation, observation_tensor


@torch.inference_mode()
def play(checkpoint, mode, seed):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cls = RoutedController if mode == "routed" else DoomScorerV2
    model = cls(actions=12, width=payload["width"], rank=payload["rank"]).eval()
    model.load_state_dict(payload["model"])
    ids = torch.tensor(payload["doom_option_ids"])
    names = tuple(payload["actions"][i] for i in ids)
    game = make_game(seed, "deadly_corridor")
    torch.manual_seed(seed)
    previous = None
    raw = bonus = 0.0
    try:
        game.new_episode()
        while not game.is_episode_finished():
            state = game.get_state()
            frame = np.ascontiguousarray(state.screen_buffer)
            obs = observation_tensor([observation(frame, previous)], torch.device("cpu"))
            logits = model(obs, ids)[0]
            key = (
                int(torch.randint(7, ()))
                if mode == "random"
                else int(torch.multinomial(logits[0].softmax(0), 1))
            )
            before = enemy_observation(state)
            raw += float(
                game.make_action(action_vector_for_game(key, names, game), TICS_PER_ACTION)
            )
            after = None if game.is_episode_finished() else enemy_observation(game.get_state())
            bonus += shaped_reward(before, after, names[key]) + 0.002 * (
                names[key] == "move forward"
            )
            previous = frame
        goal = game.get_game_variable(vzd.GameVariable.ARMOR) > 0 or (
            game.get_game_variable(vzd.GameVariable.HEALTH) > 0 and game.get_episode_time() < 2100
        )
        return dict(
            mode=mode,
            seed=seed,
            raw=raw,
            shaped=raw + bonus,
            kills=game.get_game_variable(vzd.GameVariable.KILLCOUNT),
            goal=goal,
        )
    finally:
        game.close()


if __name__ == "__main__":
    checkpoint = Path(__file__).resolve().parents[1] / "checkpoints/joint-imitation.pt"
    for mode in ("direct", "routed", "random"):
        for seed in range(1702, 1712):
            print(json.dumps(play(checkpoint, mode, seed)), flush=True)
        if mode != "random":
            print(
                json.dumps(
                    dict(
                        mode=mode,
                        audit=analyse(
                            checkpoint, 300, 1702, 32, torch.device("cpu"), routed=mode == "routed"
                        ),
                    )
                ),
                flush=True,
            )
