# Chess policy/value self-play research track

## What is actually implemented

This is an original small NumPy implementation of the search-and-learn
loop described in AlphaZero, **not** a reproduction of its performance or
network. Input comprises side-to-move-relative occupancy planes, castling
rights, en passant, halfmove clock and current repetition count.
A shared tanh MLP outputs a value in [-1,1] and factorized source,
destination and promotion logits, summed for each legal move only.
The policy target is normalized root visit count. PUCT chooses tree
branches using the learned prior and negated child value; backups alternate
sign on each ply. Root Dirichlet noise and early stochastic move selection
apply only during training. The replay loss combines legal-policy
cross-entropy and mean squared outcome error with a small L2 penalty.
Adam optimizes both heads. There are no chess-engine evaluations,
expert data, handcrafted material scores, or tablebase targets.

Both sides are the same model in self-play. A bounded generation collects
complete games before updating the network. True draws provide zero value;
truncations have missing value labels and are excluded from that loss.
Arena games swap candidate and incumbent colors on identical starts, use
identical search budgets, and disable exploration noise. Each generation
has a different frozen start manifest generated before training; starting
FENs are disjoint from training starts, but transposed/intermediate boards
and symmetric positions can overlap. This is not a claim of fully
independent board distributions. The initial candidate is generated from
a random seed. All weights and optimizer states are preserved locally
inside the run directory; lightweight repository exports contain weights
only and can warm-start with fresh Adam state.

The experimental deployment gate requires candidate mean score >= 55%,
a positive paired one-sided sign-test result at nominal 5%, and positive
full-chess score; this is an exploratory per-generation gate, not a
multiplicity-controlled confirmatory test. Opening pairs rather than
individual games are the sign-test units. No chess Elo is inferred.
Repeated tuning or multiple campaigns require new reserved evaluation
sets and a confirmatory evaluation before any strength claim.

## Research references

- David Silver et al., *Mastering the game of Go without human knowledge*,
  Nature 550, 354–359 (2017). https://doi.org/10.1038/nature24270
  Motivates policy/value targets obtained via self-play search and outcomes.
- David Silver et al., *A general reinforcement learning algorithm that
  masters chess, shogi, and Go through self-play*, Science 362, 1140–1144
  (2018). https://doi.org/10.1126/science.aar6404 ;
  preprint https://arxiv.org/abs/1712.01815 .
  Motivates chess rules-only training, PUCT and policy/value learning.
  Our mixed starting distribution, compact factorized policy, smaller
  search, no past-board stack, and value masking of capped games are
  deliberate differences. The ordinary board-only run is available.
- Ivo Danihelka, Arthur Guez, Julian Schrittwieser, David Silver,
  *Policy improvement by planning with Gumbel*, ICLR (2022).
  https://openreview.net/forum?id=bERaNdoegnO .
  Explains why few-simulation PUCT can struggle to improve policies when
  root actions are not visited. Gumbel sampling/sequential halving is
  a plausible follow-up, **not implemented or experimentally validated here**.

## Next milestones

Increase decisive games, use stronger search and compare equal-budget
PUCT against Gumbel sequential halving. Introduce a more expressive
residual convolutional policy/value architecture, batched leaf evaluation,
parallel actors, and longer standard-start games. Collect independently
verified traces and compare fixed checkpoints at equal search budgets.
Do not substitute endgame curriculum results for full-chess strength.

## First executed campaigns (seed 71, then warm start seed 73)

Two bounded campaigns ran on CPU, first with 16 simulations per move,
then 32. The second campaign warm-started round 2, with a fresh replay
buffer and the initial seed-71 model as incumbent. It also used closer
attacker-king starts for the training-only curriculum.

| Campaign | Training games | Training plies | Checkmates | Rule draws | Caps | Known outcome labels |
|---|---:|---:|---:|---:|---:|---:|
| Pilot | 32 | 1,313 | 2 | 12 | 18 | 281 |
| Deeper | 72 | 3,763 | 8 | 29 | 35 | 1,183 |

The pilot had arena scores 46.9% and 50.0%; the deeper campaign had 50.0%,
47.9%, and 47.9%. Endgame paired scores were neutral in all five rounds.
**None passed promotion.** The scores are against the untrained neural
model with the same search budget, not Stockfish. These are weak models
with only 10 checkmates in training; there is no demonstrated increase
in chess strength. The raw evidence nevertheless shows a functioning
self-play, search, training and evaluation loop.

All 208 training/arena games and 10,851 recorded moves were replayed
through the checked rules API and matched their reported outcomes.
This is not independent engine validation. The full repository regression
suite passed 43 tests. Models for all five rounds and the frozen initial
reference are in `models/chess/selfplay-*.npz` (weights-only exports).
The final candidate is `selfplay-deeper.npz`, not a promoted champion.

Reports and frozen arena manifests:
```sh
python -m rlsandbox.chess.verify_selfplay results/chess/selfplay/pilot.json benchmarks/chess/selfplay/pilot.json
python -m rlsandbox.chess.verify_selfplay results/chess/selfplay/deeper.json benchmarks/chess/selfplay/deeper.json
```

The initial pilot config predates the optional full-only/warm-start CLI
flags; absent flags had their default behavior. See the report configs
for exact seed, game count, update count and search budgets.
