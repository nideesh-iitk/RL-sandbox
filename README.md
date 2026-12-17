# RL Sandbox

Local reinforcement learning laboratory: define a game, specify training and evaluation budgets, train neural policies, select on validation, compare on an isolated benchmark and refuse regressions. The original v0.1 implementation remains accessible through Git history.

## Quick start

Python 3.10+, NumPy; no GPU or external API required.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m rlsandbox.experiment train runs/beacon-demo --task beacon --episodes 8000 --eval-every 200
python -m rlsandbox.experiment finalize runs/beacon-demo --incumbent models/beacon-v01.npz
python -m rlsandbox.report runs/beacon-demo
```

Open `runs/beacon-demo/dashboard.html` in a browser. It uses actual recorded episodes and validation measurements. Choose a fresh directory for each run. The training command **never** evaluates the final splits; the finalize command evaluates one frozen checkpoint, then refuses to repeat the finalization in the same run directory.

## Games

- **Beacon Run:** 7×7 procedural navigation; reach a beacon, avoid traps and walls.
- **Orbital Catch:** move left/right, collect falling supplies, avoid falling debris. The game is deterministic given its seed regardless of player actions.

The task adapter defines fixed observation and action sizes, a seeded environment factory, heuristic baseline, action names and optional reward potential. New games implement this contract. The trainer, evaluator, campaign runner and dashboard remain the same.

## Budgeted automated search

```sh
python -m rlsandbox.campaign examples/orbital_campaign.json runs/campaign
```

The JSON specification declares candidate hyperparameters and the maximum total episode budget. The runner rejects oversubscribed budgets and duplicate configurations, trains candidates, chooses using validation win rate (then mean raw return), and finalizes exactly one winner. The final gate compares paired map outcomes against an incumbent or the task heuristic; it requires a positive lower bound on the normal-map paired bootstrap confidence interval and no observed hard-map win-rate regression. A rejected candidate never overwrites the incumbent.

## Resume exactly

```sh
python -m rlsandbox.experiment train runs/resumable --task orbital --episodes 3000 --pause-at 1000
python -m rlsandbox.experiment resume runs/resumable
python -m rlsandbox.experiment finalize runs/resumable
```

Checkpoints are atomically written at evaluation/pause boundaries and contain weights, target network, optimizer moments, replay memory, random-generator states, best weights, configuration and training position. In-memory partial episodes since the latest boundary are not saved. Reproducibility is demonstrated by a test comparing paused/resumed and uninterrupted weights, replay and history exactly in the same runtime. The inference-only `best.npz` is exported automatically; full state is local in `training.npz`.

## Play

```sh
python -m rlsandbox.play --task beacon --checkpoint models/beacon-v01.npz
python -m rlsandbox.play --task orbital --checkpoint models/orbital-v02.npz
python -m rlsandbox.play --task orbital
```

## Evaluation policy

A benchmark manifest identifies task/version, train seed range, and disjoint validation, final and hard-map splits. Its SHA-256 fingerprint is stored in each run. The training reward may include potential shaping; reported returns are always raw environment rewards. Final evaluation records per-map outcomes, Wilson win intervals, paired differences, bootstrap intervals and replays. Confidence intervals quantify map variation, not variation across independently trained seeds.

**Do not reuse a final benchmark as untouched evidence after looking at it during development.** The v0.2 benchmarks have already been opened for the recorded experiments. Define a fresh version and use a new holdout before making further final claims. The default is reproducible v0.2, not a secret test set. A promotion decision is an experiment result, not automatic model deployment.

## Verified v0.2 results

All policies in each row played identical sets of 256 maps. The new Beacon model was compared to the v0.1 weights on fresh v0.2 maps, not compared across unrelated test sets.

| Task / model | Normal | Hard |
|---|---:|---:|
| Beacon v0.1 incumbent | 83.2% | 67.6% |
| Beacon v0.2 candidate | 82.0% | 67.6% |
| Beacon heuristic | 86.3% | 72.7% |
| Orbital DQN | 89.5% | 71.1% |
| Orbital random | 6.6% | 2.7% |
| Orbital heuristic | 100% | 100% |

The gate rejected both candidates against their comparison policies. Beacon v0.1 is retained as incumbent; Orbital v0.2 is a demonstrably trained experimental model, not a champion. The longer Beacon training did not improve paired outcomes.

- `models/`: selected inference checkpoints (including earlier versions).
- `benchmarks/`: versioned manifests.
- `results/`: training curves, evaluation summaries, and individual map outcomes.
- `rlsandbox/`: reusable task adapters, NumPy Double DQN, experiment manager, campaign and visualization.
- `tests/`: original and reusable workflow regression tests.

### Optional safety filter and curriculum

The v0.3 trainer can restrict actions to those not visibly blocked or immediately dangerous. It applies the same mask to exploration, greedy inference and Double-DQN action selection. This is a **hybrid policy**, not unsupervised discovery of safety. Final reports separately evaluate the unfiltered learned network and a filtered random strategy to help distinguish the filter's contribution. Enable through `--safety-filter`. The optional `--curriculum` starts with easy maps, progresses to normal maps, and mixes harder maps later, using only training seeds. Training includes neither validation nor final maps.

When a candidate uses filtering, deployment must use the matching policy adapter; raw weights alone do not reproduce filtered behavior. The previous plain DQN interface remains available for v0.1 reproducibility.

## Current limitations

Discrete action space and fixed numeric observations; no continuous control, external game integration or LLM fine-tuning. Evaluation seed manifests are public. Campaign search has an episode budget rather than a time/GPU budget and is sequential. Full checkpoint files remain in run directories and are not committed by default. No autonomous background compute is scheduled.

A further experimental reward option, `--shaping-mode path` (Beacon only), uses a shortest-safe-path distance **during training** as privileged potential-based feedback. Inference does not access that oracle; the action filter uses only visible neighboring cells. Compare this explicitly with the visible-goal reward, not as an unassisted reward-only agent.

## Verified v0.3 experiment

Compared two hybrid Beacon training schedules on **one new 128-map validation split**. Visible-goal shaping plus curriculum scored 81.25%; training-only path shaping scored 76.56%. Only the first candidate was evaluated on fresh v0.3 normal and hard sets (384 maps each).

| Policy | Normal | Hard |
|---|---:|---:|
| Retained v0.1 incumbent | 82.8% | 69.5% |
| v0.3 filtered DQN | 80.2% | 69.5% |
| Same v0.3 weights without filter | 56.2% | 38.3% |
| Random with filter | 27.1% | 32.0% |
| Greedy heuristic | 84.4% | 71.9% |

The new policy learns substantially beyond the filtered random policy, but the filter itself also contributes to success. **Rejected** against the current incumbent: paired normal difference −2.6 percentage points, 95% map-bootstrap interval −7.6 to +2.1 points. No claim of improvement is made. The unsuccessful path-shaped candidate was not tested on v0.3 final maps. Its validation results and weights are preserved.

Play the experimental hybrid policy with:
```sh
python -m rlsandbox.play --task beacon --checkpoint models/beacon-v03-filtered.npz --safety-filter
```

## Champion registry

```sh
python -m rlsandbox.registry seed runs/champions beacon models/beacon-v01.npz
python -m rlsandbox.registry status runs/champions beacon
# Give the printed champion bundle directory to finalize --incumbent.
python -m rlsandbox.registry promote runs/champions runs/my-completed-candidate
```

The registry stores immutable weight+policy bundles and an atomically updated champion pointer; filtering configuration is part of bundle identity. Promotion checks that the candidate weights have not changed and the evaluated incumbent is still the current champion. Rejections leave the champion unchanged. Explicit initial seeding is not evidence of superiority. The registry is local and intended for single-writer use.

Campaigns can automatically use and update a champion registry:
```sh
python -m rlsandbox.campaign my-fresh-campaign.json runs/new-campaign --registry runs/champions
```
Seed the relevant task before running this command and use a fresh final benchmark manifest in the campaign file. The registry tracks final seed ranges already used for promotion decisions and refuses overlapping final maps. This is a local single-writer ledger, not a globally enforced hidden benchmark service.

### Visit memory and symmetry (experimental)

The `beacon-memory` task has the same procedural game and reward transitions but a larger observation vector including clipped visit counts around the player. It also has a memory-aware heuristic, so it is not an unfair comparison to a forgetful heuristic. The original Beacon model can be evaluated on the same maps via an explicit observation-prefix projection, but such cross-task comparisons cannot promote an incompatible registry bundle.

`--symmetry-augmentation` randomly rotates sampled Beacon transitions by quarter turns during learning, including the relative goal, adjacent action features, local grid, visit history and chosen action. It uses observed transitions only. The mask is recomputed consistently on rotated next observations. No change is made to raw evaluation rewards.

New full training checkpoints record the learning-code fingerprint and NumPy version; exact resume rejects a changed implementation/version. Older v0.2/v0.3 states lack that provenance metadata.

Reproduce a recorded evaluation using the published weights and manifest:
```sh
python -m rlsandbox.verify models/beacon-v03-filtered.npz benchmarks/v03-beacon.json --safety-filter --split test
```
This is a verification run on a known benchmark, not independent new test evidence.

## Verified v0.4: visit-memory agent

Both v0.4 candidates used the same game, visit-memory observation, safety filtering, and training-only shortest-path shaping. The rotated candidate tied the unaugmented run at 95.8% normal validation wins and won the raw-return tie-break. It used 142,883 interactions compared with 190,237 for the other run, but the seeds and budgets differed, so this is **not a controlled causal measure of augmentation speedup**.

Final benchmark (256 normal and 256 hard maps, disjoint from prior benchmarks):

| Policy | Normal | Hard |
|---|---:|---:|
| v0.1 original policy, observation-prefix projection | 82.0% | 66.4% |
| v0.4 visit-memory hybrid DQN | 91.4% | 77.3% |
| v0.4 weights, filter disabled | 55.1% | 39.1% |
| Random with filter | 31.6% | 31.2% |
| Memory-aware heuristic | 99.2% | 96.5% |

Paired improvement over the original model: +9.4 percentage points normal (95% map-bootstrap interval +4.7 to +14.5); +10.9 points hard (+4.7 to +17.2). This passes the comparison gate against the old model, **not against the stronger memory-aware heuristic**. The task observation changed, so the v0.4 model is retained in its own policy family; it did not replace the old Beacon registry champion.

Play or reproduce the result:
```sh
python -m rlsandbox.play --task beacon-memory --checkpoint models/beacon-memory-v04.npz --safety-filter
python -m rlsandbox.verify models/beacon-memory-v04.npz benchmarks/v04-memory.json --safety-filter
```
Download the standalone HTML files in `results/dashboards/` and open locally to inspect real replays. GitHub renders HTML source rather than executing it.

### Robust validation

`--robust-validation` selects using the minimum normal/hard validation win rate (then normal win rate and raw return), with both difficulties derived strictly from validation seed maps. The target stopping condition uses this minimum as well. This option is being investigated to improve hard-map generalization.

The GitHub Actions workflow runs the unit suite on Python 3.10 and 3.12; local regression results are available in the experiment records.

## Verified v0.5 — promoted robust visit-memory model

The robust-selection candidate used the same visit-memory task, filtering, path-potential rewards and rotational replay augmentation, plus mixed-difficulty curriculum and checkpoint selection using both normal and hard validation performance.

A **new** 384-map normal test and 384-map hard benchmark compared it against the frozen v0.4 model with its original filtering configuration.

| Policy | Normal | Hard |
|---|---:|---:|
| Previous v0.4 incumbent | 87.5% | 76.0% |
| New v0.5 hybrid DQN | 94.5% | 85.2% |
| v0.5 weights without filter | 59.1% | 39.8% |
| Random with filter | 30.2% | 30.2% |
| Memory-aware heuristic | 99.5% | 96.9% |

Paired improvement over the v0.4 policy: +7.0 percentage points normal (95% map-bootstrap interval +3.6 to +10.4), +9.1 points hard (+4.7 to +13.3). **The registry promoted v0.5 within the same task family.** The old model is retained and the promotion evidence is in `results/v05-promotion.json`. This is not a controlled attribution study, and neither model beats the stronger heuristic. Do not reuse the v0.5 final maps as an independent new benchmark.

```sh
python -m rlsandbox.play --task beacon-memory --checkpoint models/beacon-memory-v05.npz --safety-filter
python -m rlsandbox.verify models/beacon-memory-v05.npz benchmarks/v05-memory.json --safety-filter
```

`models/index.json` specifies task, filtering, SHA-256 and status for each checkpoint. `models/champions.json` identifies retained champions. The HTML dashboard in `results/dashboards/beacon-memory-v05.html` can be downloaded and opened in a browser.

### Interaction budgets

Pass `--interaction-budget N` to cap environment actions during training. The trainer stops before starting an episode that could exceed the budget, so it may leave up to one episode's worth of unused budget; evaluation interactions are separate. Campaign specs can optionally define `max_interactions` as a hard upper bound across candidates, in addition to `max_episodes`.

All 24 local unit/integration tests passed. The GitHub workflow was committed but no workflow run had yet been observed; local results are not a claim of successful hosted CI.

### Continue learning from a champion

A new candidate can initialize from a compatible published model or registry bundle:
```sh
python -m rlsandbox.experiment train runs/fine-tune --task beacon-memory --hidden 96 --warm-start models/beacon-memory-v05.npz --safety-filter --robust-validation --symmetry-augmentation --shaping-mode path --epsilon-start 0.2 --epsilon-end 0.02 --lr 0.00015 --hard-mix 0.6 --episodes 5000 --interaction-budget 100000
```

Use a **fresh manifest** for a new promotion claim (pass `--benchmark fresh-manifest.json` to the CLI, pass a Benchmark to `train()` programmatically, or provide a manifest in a campaign JSON spec). The simple CLI above uses the default already-opened reproducibility benchmark. In a registry-backed campaign spec, set `"warm_start": true` to initialize each candidate from the current champion. Warm-start copies compatible weights and resets the optimizer/replay intentionally; it does not pretend to be exact interrupted-run resumption. The source weight hash is recorded. Exploration start/end/decay and the proportion of hard training maps are configurable, so fine-tuning need not begin again with 100% random exploration.

## Verified v0.6 — train from champion and promote again

A new candidate warm-started from v0.5, reduced exploration and learning rate, and trained on a 60% hard-map mixture. The fixed budget was 5,000 episodes / 100,000 environment interactions. It stopped early at 3,250 episodes and 33,041 interactions when the minimum of normal and hard validation win rates reached at least 92% at three consecutive checks. The selected checkpoint (episode 3,000) had 96.9% normal and 95.3% hard validation wins.

Fresh v0.6 benchmark: 384 test maps and 384 hard maps.

| Policy | Normal | Hard |
|---|---:|---:|
| v0.5 incumbent | 95.8% | 87.8% |
| **v0.6 champion** | **97.9%** | **89.8%** |
| v0.6 filter disabled | 69.5% | 45.6% |
| Filtered random | 28.1% | 28.6% |
| Memory-aware heuristic | 99.0% | 96.4% |

Paired normal gain +2.1 percentage points (95% map-bootstrap interval +0.3 to +4.2); hard gain +2.1 points (interval −1.0 to +5.5). The hard gain is not statistically established, but the configured gate requires only no observed hard regression and statistically positive normal improvement. The candidate was **promoted** by that gate. The heuristics remain stronger; the result is not evidence that filtering, warm start or hard mixing individually caused the improvement. Independent training-seed uncertainty remains unmeasured.

The public model index now points to v0.6 for the visit-memory task. All earlier versions remain available.
```sh
python -m rlsandbox.play --task beacon-memory --checkpoint models/beacon-memory-v06.npz --safety-filter
python -m rlsandbox.verify models/beacon-memory-v06.npz benchmarks/v06-memory.json --safety-filter
```

The latest local suite has 26 passing tests, including warm-start campaigns with registry rejection and benchmark-reuse guards.

To run a new automated campaign from the latest champion after cloning:
```sh
python -m rlsandbox.registry seed runs/champions beacon-memory models/beacon-memory-v06.npz --safety-filter
python -m rlsandbox.campaign examples/beacon_memory_champion_campaign.json runs/v07-search --registry runs/champions
```
The example specifies four candidates, at most 20,000 total episodes and 400,000 training interactions, and a new benchmark not run during the v0.6 development. Treat it as consumed after its final evaluation. It is a public reproducibility manifest, not a secret holdout.

## v0.7 — chess

Chess is now supported by a specialized variable-action trainer, full legal-move engine, full-board self-play experiment, and focused KQK endgame curriculum. See [CHESS.md](CHESS.md) for training commands, saved models, independent evaluation results, offline game replays and current limitations. The endgame model reached 93.8% checkmates against random defense and 84.4% against deliberate defensive play on fresh sets; full-board play is still weak. No Elo is claimed.

## v0.8 — research-driven policy/value self-play

A separate AlphaZero-inspired chess track learns the search policy and
game outcome directly from automatically generated self-play, using
PUCT MCTS, replay, and separate color-swapped frozen arenas.
No expert move labels, material rewards, or engine evaluations.
See [SELFPLAY.md](SELFPLAY.md) and [CHESS.md](CHESS.md).
