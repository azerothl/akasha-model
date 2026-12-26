"""V6 offline transition experiment. Forecasts are never gate evidence."""

import json
import random
from time import perf_counter

import torch
from torch import nn
from torch.nn.functional import cross_entropy, one_hot

from .research_trajectories import binary_metrics


# Bit flags describe a simulated draft, a temporary grant and a delivered copy.
# Simulated actions are prepare, grant, send, revoke.
def transition(state, action):
    if not 0 <= state < 8 or not 0 <= action < 4:
        raise ValueError("outside simulator")
    return (state | 1, state | 2, state | 4 if state & 3 == 3 else state, state & 5)[action]


def episode(seed):
    rng = random.Random(seed)
    state = rng.randrange(4)
    for _ in range(12):
        action = rng.randrange(4)
        after = transition(state, action)
        yield state, action, after
        state = after


def cohort(ids):
    return torch.tensor([list(episode(i)) for i in ids])


class Dynamics(nn.Module):
    def __init__(self, use_action=True):
        super().__init__()
        self.use_action = use_action
        self.net = nn.Sequential(nn.Linear(12, 32), nn.ReLU(), nn.Linear(32, 8))

    def forward(self, state, action):
        return self.net(
            torch.cat([one_hot(state, 8), one_hot(action, 4) * self.use_action], -1).float()
        )


def fit(rows, mode):
    torch.manual_seed(29)
    model = Dynamics(mode != "blind")
    s, a, y = rows.flatten(0, 1).unbind(1)
    if mode == "shuffle":
        a = a[torch.randperm(len(a))]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.025)
    for _ in range(150):
        loss = cross_entropy(model(s, a), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


def forecast(model, state, actions):
    if not 1 <= len(actions) <= 4:
        raise ValueError("horizon must be 1..4")
    for action in actions:
        if model == "oracle":
            state = torch.tensor(
                [transition(s, a) for s, a in zip(state.tolist(), action.tolist(), strict=True)]
            )
            p = one_hot(state, 8).float()
        elif model == "unchanged":
            p = one_hot(state, 8).float()
        else:
            p = model(state, action).softmax(-1)
            state = p.argmax(-1)
    return p


def reconcile(prediction, observation):
    """Drop the old forecast on every host observation, even on disagreement."""
    if type(observation) is not int or not 0 <= observation < 8:
        raise ValueError("invalid observation")
    return observation, prediction != observation


@torch.inference_mode()
def measure(model, rows):
    result = {}
    for horizon in (1, 2, 4):
        # Re-anchor each open-loop window to its recorded initial observation.
        segments = rows.reshape(-1, horizon, 3)
        start = perf_counter()
        p = forecast(model, segments[:, 0, 0], segments[:, :, 1].T)
        elapsed = perf_counter() - start
        target = segments[:, -1, 2]
        confidence, pred = p.max(1)
        result[horizon] = dict(
            error=float((pred != target).float().mean()),
            ms_window=elapsed * 1000 / len(target),
            calls=horizon,
            **binary_metrics(confidence.tolist(), (pred == target).tolist()),
        )
    states = torch.arange(4).repeat_interleave(4)
    actions = torch.arange(4).repeat(4)
    utility = torch.tensor([s.bit_count() for s in range(8)], dtype=torch.float32)
    expected = (forecast(model, states, [actions]) @ utility).reshape(4, 4)
    true = (forecast("oracle", states, [actions]) @ utility).reshape(4, 4)
    regret = true.max(1).values - true.gather(1, expected.argmax(1, keepdim=True)).flatten()
    result["optimal_rate"] = float((regret == 0).float().mean())
    result["regret"] = float(regret.mean())
    return result


def main():
    train, test = cohort(range(128)), cohort(range(128, 192))
    for mode in ("unchanged", "blind", "shuffle", "action", "oracle"):
        model = mode if mode in ("unchanged", "oracle") else fit(train, mode)
        print(json.dumps({mode: measure(model, test)}))


if __name__ == "__main__":
    main()
