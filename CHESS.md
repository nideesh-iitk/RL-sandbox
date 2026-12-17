# Chess RL laboratory

Chess support uses a dependency-free rules core and a specialized chess trainer, because the legal action set varies by position. The existing navigation-game DQN/campaign remains unchanged. Standard chess is supported for play and self-play; the **first focused training curriculum is KQK (king and queen versus king)**, not a trained grandmaster engine.

## Play

From the repository root:

```sh
python -m rlsandbox.chess.play --checkpoint models/chess/full-v01.npz
python -m rlsandbox.chess.play --checkpoint models/chess/kqk-v02.npz --model-type residual --mode kqk --watch
python -m rlsandbox.chess.play --checkpoint models/chess/kqk-v02.npz --model-type residual --mode kqk
```

Enter moves in UCI format (e.g. `e2e4`, `e7e8q` for promotion). Type `moves` to list legal moves or `q` to quit. In KQK mode the human controls the defending king by default. Supply `--fen` to start from a valid position and `--seed` for a different seeded endgame.

## Training and evaluation

### Full chess self-play

```sh
python -m rlsandbox.chess.experiment selfplay runs/full-chess --games 40 --limit 60
```

Both colors use the same trainable scalar model. Each move is scored by a neural network using the resulting board's hand-designed numeric features, including material, king position and mobility. Legal candidate afterstates are scored in a batch, then a move is selected with epsilon exploration. The full-game experiment trains on discounted terminal outcome and final material feedback from actual self-play games; it is an exploratory Monte Carlo approach, **not AlphaZero or a strong search engine**.

The training starts from short seeded random openings, and evaluation uses different fixed openings, both colors, versus random and a greedy heuristic. A game reaching the cap is a draw (not a material-adjudicated win). Evaluation material differential is auxiliary evidence, not Elo.

### KQK curriculum

```sh
python -m rlsandbox.chess.endgame_v2 runs/mate-training --episodes 900
python -m rlsandbox.chess.endgame_v2 runs/mate-training --finalize
```

This is an afterstate Double-DQN model with replay and a target network. It learns residual values over a transparent queen-confinement heuristic, receives training-only potential shaping, and progresses from easier mating positions to general KQK positions. The same immediate-mate and visible-queen-danger filters are used in the fixed-prior comparison. The model is not learning entirely from scratch. It has no tablebase, expert move labels, Stockfish, or external chess-data download.

The default benchmark has already been evaluated for the included model; it is for reproducing results, not independent new promotion evidence.

### Automated multi-candidate campaign with a fresh benchmark

```sh
python -m rlsandbox.chess.campaign examples/chess_endgame_campaign.json runs/chess-next --incumbent models/chess/kqk-v02.npz
```

The spec declares three candidate seeds, a total 2,700-episode cap, and disjoint new validation/test/stress positions. Only the validation-selected candidate opens the test maps, and it compares against the incumbent on paired positions. The decision reports whether the normal-set paired bootstrap lower bound is positive and the defensive-set observed win rate has not regressed. It does not overwrite model weights. The example has not been run. Treat its final seeds as consumed after opening them; create a new manifest for further independent decisions.

## Results

### Full chess (40 self-play games, 2,368 training plies)

32 held-out games in each pairing (16 openings × both colors), with a 60-ply cap after the opening.

| Policy/opponent | Wins | Draws | Losses | Mean material difference |
|---|---:|---:|---:|---:|
| Untrained vs random | 2 | 29 | 1 | +6.71 |
| Trained vs random | 3 | 29 | 0 | +10.75 |
| Untrained vs heuristic | 0 | 8 | 24 | −29.70 |
| Trained vs heuristic | 0 | 15 | 17 | −19.13 |
| Heuristic vs random | 18 | 14 | 0 | +32.05 |

This is limited evidence of improvement; the model remains much weaker than the heuristic and the sample is too small for an Elo claim. Most games hit the cap.

### KQK residual model (900 training episodes)

128 independent test positions against random defense, 128 independent stress positions against deliberate defensive play. The first pure DQN pilot won zero defensive validation games and was not taken to final testing. The residual run selected its 800-episode checkpoint on validation.

| Attacker | Random defender | Defensive defender |
|---|---:|---:|
| Random | 2.3% | 0% |
| Fixed prior + same filter | 92.2% | 73.4% |
| Trained residual DQN | **93.8%** | **84.4%** |

Against the identical untrained prior, the paired normal difference is +1.6 percentage points (95% map-bootstrap interval −4.7 to +7.8), and defensive difference is +10.9 points (+1.6 to +20.3). Defensive improvement is supported; normal gain is uncertain. The candidate has **not passed the normal-primary promotion gate**. The prior and failed model checkpoints are retained. The separate evolutionary policy-search candidate improved defensive validation but regressed on its independent normal set (79.7% against 88.3% for its fixed prior), so it was rejected.

## Artifacts

- `models/chess/`: full game model, endgame models, and model status index.
- `results/chess/`: complete evaluation records, actual legal moves, training curves, paired comparisons.
- `benchmarks/chess/`: frozen benchmark seed manifests.
- `results/dashboards/chess-full-v01.html`, `chess-endgame-v02.html`: download and open offline, with recorded game playback.
- `examples/chess_endgame_campaign.json`: next bounded automated campaign.

## Rules and limitations

Tested legal move generation against standard initial-position perft depths 1–3 (20 / 400 / 8,902) and Kiwipete depths 1–3 (48 / 2,039 / 97,862), plus castling, en passant (including pinned captures), underpromotion, checkmate, stalemate, repetition and insufficient-material cases. Every recorded game move was independently replayed through the checked legal-move API before publication.

The custom engine does not validate every possible malformed FEN or fully implement tournament procedures; the sandbox automatically claims available threefold and 50-move draws and uses common insufficient-material detection. No Chess960. No transposition table/search tree, external engine or Elo calibration yet. The chess-specific models use a different variable-action afterstate architecture, so they are not interchangeable with Beacon weights or the generic champion registry. The next milestones are longer self-play, tactical curricula, policy/value networks with search, standard external-engine matches and controlled multi-seed evidence.

## Policy/value self-play (v0.8, experimental)

Research-inspired successor to the scalar afterstate learner. Both colors
use exactly the same randomly initialized policy/value network; the only
training targets are MCTS visit distributions and game-rule outcomes.
A separate frozen arena opponent is never updated during a match.

```sh
OPENBLAS_NUM_THREADS=1 python -m rlsandbox.chess.selfplay runs/az-new \
  --rounds 3 --games 24 --simulations 32 --eval-simulations 32 \
  --full-limit 100 --end-limit 60 --pairs 6 --updates 100
```

The default curriculum mixes standard starting boards (one game in four)
with legal queen/rook-and-king endgames. `--full-only` disables the curriculum
for a strict standard-start-only experiment. `--close-curriculum` restricts
the attacking king's starting distance in the endgame subset, without
evaluating or labeling moves. Capped games train policy only; they do not
invent draw labels for the value head. Arena caps are neutral scores and
reported separately from rule draws.

Use `--checkpoint <file>` to warm start a new campaign, with a fresh replay
buffer and restored Adam moments if the checkpoint contains them.
`--incumbent <file>` optionally freezes a different opponent. Change
`--eval-seed` for a new arena manifest; do not reuse an already inspected
manifest as independent evidence. Every run requires a new output directory.
It preserves candidate checkpoints, all game traces, loss history, frozen
opening manifests, and promotion decisions. The model continues training
even if a candidate is rejected; recovery is by explicit checkpoint.

To play an experimental checkpoint:

```sh
python -m rlsandbox.chess.play --model-type selfplay \
  --checkpoint models/chess/selfplay-pilot.npz --simulations 64
```

See [SELFPLAY.md](SELFPLAY.md) for design, evidence, limitations, and papers.
