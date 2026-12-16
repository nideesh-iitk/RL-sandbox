# RL Sandbox — Beacon Run

A small reinforcement-learning workbench built to train a real neural policy on an original procedural navigation game, then measure it on separate maps. No GPU, remote API, downloaded model or PyTorch is needed.

## Quick start

Requires Python 3.10+ and NumPy. From this directory:

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m rlsandbox.train --output runs/my-run --episodes 8000 --eval-every 200
```

Open `runs/my-run/dashboard.html` directly in a browser. It contains the actual validation curve, independent benchmark results, and playable traces from held-out episodes. Each run also saves `best.npz`, `latest.npz`, and `report.json`.

To train several candidates automatically, choose a winner on validation, and evaluate only that winner:

```sh
python -m rlsandbox.autotrain --output runs/my-sweep --seeds 7 19 31 --shaping 0.1 0.2
```

The sweep is bounded by the episode budget **per candidate**, with early stopping. It saves all candidates and a selection record. The single-run command evaluates its own selected checkpoint. Use `--skip-final` during development; freeze the run before invoking `python -m rlsandbox.inspect_model finalize runs/my-run`. Once a test set has informed development, treat it as development data and define a fresh, versioned test set before further final claims.

### Play the game

```sh
python -m rlsandbox.inspect_model play --checkpoint runs/candidate/best.npz --seed 8123456
python -m rlsandbox.inspect_model play --human
```

`@` = agent, `G` = beacon, `#` = wall, `!` = trap. Human controls: W/A/S/D, Q to quit.

## Game and training

- 7 × 7 grid; random start, goal, walls, and traps; every generated map has a safe path.
- Four actions; reaching the beacon earns +1, hitting a trap earns −1, blocked moves cost −0.15, ordinary moves cost −0.035, and timeout at 40 steps costs −0.3.
- The observation includes relative goal position, neighboring hazards, and a local 7 × 7 view centered on the agent. No shortest path is provided to the model.
- The network has a 64-unit hidden layer, four Q outputs, and a learned policy using Double DQN, experience replay, target network, Adam, Huber loss, and epsilon-greedy exploration.
- A configurable potential-based shaping reward uses Manhattan goal displacement during training only. The displayed evaluation reward always uses the game's actual unshaped reward.
- Validation checks occur periodically; best checkpoint is chosen by win rate, then average raw reward. The default target is 90% validation wins on three consecutive checkpoints, not a guarantee. The trainer stops at a fixed budget if it fails to meet the target.

## Benchmark protocol

| Split | Map seeds | Difficulty | Purpose |
|---|---|---|---|
| Training | 0–999999, sampled | Normal | Learn parameters |
| Validation | 1000000–1000063 | Normal | Checkpoint selection, early stopping |
| Final test | 4000000–4000127 | Normal | Final evaluation |
| Stress | 5000000–5000127 | Hard | More walls and traps |

Random baseline and a hand-written greedy navigation policy play the same maps. Metrics are win, trap and timeout rates, average reward, average steps and shortest-safe-path efficiency among successful episodes. Wilson confidence intervals summarize map-to-map uncertainty, not across-training-seed variability.

The included pilot preceded the final configuration and used separate pilot test ranges (2000000–2000127 and 3000000–3000127); its learned policy lost to the greedy strategy. The candidate uses a training reward shaping option, faster update frequency and a lower learning rate. Pilot artifacts are preserved for comparison; the new final benchmark does not reuse the pilot test seeds.

## Project organization

- `env.py`: environment, observations, transitions, procedural generation.
- `agent.py`: NumPy neural network, learning, replay, checkpoints.
- `evaluate.py`: frozen maps, baselines, metrics and replays.
- `train.py`: training/evaluation schedule, checkpoint selection, reports.
- `autotrain.py`: bounded multi-candidate search with validation-only selection.
- `inspect_model.py`: checkpoint evaluation and play.
- `dashboard.py`: offline experiment visualization.
- `tests/`: deterministic environment, learning updates, checkpoint restoration, eval separation and accounting.

## Extending it

The agent accepts any fixed-size numeric observation and discrete action count. A new game must supply a seeded reset, observation, step returning reward and terminal status, and a task-specific success metric. The existing trainer and evaluator are presently wired to Beacon Run; create a task adapter for another game before using them. Continuous-control games would need a different agent algorithm. This version is not a general-purpose LLM fine-tuning platform.

Checkpoint files contain weights for inference, not replay/optimizer state; exact interrupted-run resumption is not implemented. Fixed seeds improve reproducibility, but floating-point differences across machines may change outcomes. This is a local tool: no remote jobs, cloud persistence, or GPU management.

## Included experiment result

Two development candidates were compared using validation only. Seed 7 with shaping coefficient 0.1 won selection (56/64 validation wins at episode 7600). Seed 19 with coefficient 0.2 reached 54/64 validation wins. The selected training run completed 8000 episodes and 108402 environment interactions; the training target did not trigger early stopping.

| Policy | Final test (128 maps) | Hard stress (128 maps) |
|---|---:|---:|
| Selected DQN | 105/128 (82.0%) | 88/128 (68.8%) |
| Random | 8/128 (6.2%) | 7/128 (5.5%) |
| Greedy | 115/128 (89.8%) | 92/128 (71.9%) |

**Status:** genuine learning compared with random play, not a champion against the heuristic. The initial pilot (53.1% test wins on old seeds) is not a paired comparison against the new test maps. The final model is selected using validation only; the smoke test of the sweep used a tiny unrelated run and exercised the final evaluation code before the chosen policy was evaluated. Do not treat the included final benchmark as a fresh untouched set for future tuning.

Open `runs/candidate/dashboard.html` to inspect the selected checkpoint. The selection record is `runs/selection.json`; the challenger was never evaluated against the final benchmark. All nine supplied unit tests and a two-candidate end-to-end sweep smoke test passed.
