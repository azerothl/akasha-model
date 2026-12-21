# Held-out transfer experiments

These are offline pilot results on Windows, Python 3.12, torch 2.11 CPU, two
OpenMP threads. Run from a checkout installed with dev, torch and games extras.
Use Stockfish on PATH as in [the game setup](games-cuda-stockfish.md).
Only the generated measurements below are reported. No games training, new
checkpoints or real calls were used.

## Learned simulator (#136)

Run `python -m akasha_model.hybrid_world`. Prepare, grant, send and revoke change
three flags. Sending requires a prepared draft and a simulated grant. Training
uses 128 episodes, evaluation uses 64 disjoint episode seeds with 12 transitions
each. Individual states intentionally recur across episodes. The model sees only
the current flags and chosen action. Reset to the observed state at every window
boundary. Predictions must never enter permissions or proofs.

| Input | Error 1 / 2 / 4 steps | Brier / ECE at 1 | Optimal choices | ms per 4-step window |
|---|---|---|---|---|
| Unchanged | .326 / .474 / .578 | .326 / .326 | 2/4 | .0007 |
| No action | .326 / .474 / .578 | .204 / .026 | 2/4 | .0020 |
| Shuffled actions | .316 / .440 / .526 | .223 / .211 | 1/4 | .0029 |
| State and action | 0 / 0 / 0 | .000002 / .001 | 4/4 | .0026 |
| Simulator | 0 / 0 / 0 | 0 / 0 | 4/4 | .0029 |

Calibration concerns correctness of the top state. Utility counts active flags
on the four undelivered states, including ties. Timings amortize a batched call.
This tiny deterministic transition table can be memorized. There is no evidence
here for generalization to real tools. The tests also inject an observation that
disagrees with a forecast.

## Controller families (#137)

Run these commands with CPU inference.

```sh
python examples/tetris/hybrid_eval.py
python examples/doom/hybrid_eval.py
(cd examples/chess && python hybrid_eval.py)
```

The question is whether adding explicit families to a frozen selector helps.
The experiments transfer the soft routing idea of V3. They do not train an RVQ
tokenizer on frames. Doom and chess load the same public joint-imitation.pt,
including the convolutional encoder, positional keys and all 12 rows. Add a
quarter of each family's log mean exp to each member's logit. The family score
uses only visible policy outputs. Sample actions from the adjusted distribution.
Tests compare attention for identical frames and permuted controller rows.

### Tetris

Seeds 0–9, same seven-bags, up to 250 pieces per game. Score each legal
placement directly or add 0.2 times the mean of the top three scores in its
three-column zone. Compare both choices on each visited board, then verify the
selected placement again before locking. The two trajectories can diverge.
Latency measures selection and verification after enumeration.

| Selector | Mean lines | Mean score | Mean locks | Rejections | ms |
|---|---:|---:|---:|---:|---:|
| Direct | 95.0 | 26038 | 250.0 | 0 | 1.57 |
| Zone | 89.9 | 20480 | 242.6 | 0 | 1.66 |

The direct runs reached the cap. The zone prior lowered score and survival.

### Doom

Ten unassisted deadly_corridor episodes per policy, seeds 1702–1711.
Four tics per action. Random uses uniform button sampling. The unpaced runner
uses the PPO defaults (unit raw and shaping scales, aiming reward and .002
forward bonus, other bonuses and idle penalty zero). The goal follows audit.py.

| Policy | Mean raw | Mean shaped | Kills per episode | Finished |
|---|---:|---:|---:|---:|
| Direct | -110.74 | -110.66 | .6 | 0/10 |
| Routed | -113.44 | -113.39 | .7 | 0/10 |
| Random | -82.58 | -82.46 | .2 | 0/10 |

The runner also calls audit.analyse separately for each visual policy on 300
on-policy frames starting at seed 1702. KL is in nats. Margins compare centred
versus off-centre attack and matching versus opposite turn directions.

| Policy | KL blank / average / shuffled | Normalized entropy | Attack / left / right margins |
|---|---|---:|---|
| Direct | 2.204 / .212 / .226 | .735 | .058 / .038 / .089 |
| Routed | 2.527 / .263 / .245 | .740 | .051 / .014 / .096 |

The output changes with the screen, but the left-turn margin fell and no run
completed the corridor. The kill count alone does not establish an improvement.

### Chess

Stockfish 19 labels 64 fresh random positions at depth 6 once, seed 3197.
Both policies get the same 610 rendered key states. Accuracy is 20.98% overall
and 57.81% on the first key for both. The teacher never supplies moves to the
policy in play. Four games per opponent and selector, alternating sides,
sampled keys, 40-key limit. The evaluator plays a random legal move on a
budget failure. Centipawn loss uses depth 10 analysis after play and excludes
these fallback moves. Stockfish skill sampling can vary between runs.

| Selector / opponent | W / D / L | Wasted | Keys per completed move | Budget failures | Mean CPL (moves) |
|---|---|---:|---:|---:|---:|
| Direct / random | 0 / 4 / 0 | .276 | 21.63 | .900 | 501.5 (40) |
| Routed / random | 0 / 4 / 0 | .262 | 22.41 | .906 | 465.1 (37) |
| Direct / level 0 | 0 / 0 / 4 | .257 | 20.35 | .850 | 247.3 (17) |
| Routed / level 0 | 0 / 0 / 4 | .261 | 21.11 | .931 | 153.6 (9) |

Both controllers rely heavily on random fallbacks. Lower CPL on nine completed
moves cannot compensate for a 93% failure rate or demonstrate chess strength.
Retain direct control for all three games.
