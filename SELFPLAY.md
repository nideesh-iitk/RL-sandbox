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

## Experimental position-dependent piece priority

The optional `--piece-priority` flag groups legal moves by source square.
Every search iteration selects a piece using the best searched continuation
and a PUCT exploration bonus, then selects a move within that group.
A piece's estimate changes as its moves are visited. The initial group
prior uses the maximum individual move prior, normalized across pieces.
This reduces the direct advantage of having many legal moves, but it
does not hard-code material values or guarantee optimal play.

The separate `--discount .99` option discounts value backups by ply and
uses the same discounted outcome targets during self-play training.
Faster wins have larger positive returns, and longer losses are less
negative. Defaults preserve the original algorithm; the experimental
search is available in both selfplay and play commands.

On the exposed replay fixture (32 mate-in-two, 16 pawn and 16 queen
mate-in-one positions), grouped/discounted search scored 24/64 at
32 simulations and 50/64 at 512 versus conventional search's 17/64 and
48/64. On a new frozen fixture, the same comparisons were 24/64 vs 17/64
and 51/64 vs 48/64. At 8192 simulations on the new 32 mate-in-two
positions, grouped search scored 30/32 and ordinary search 28/32.
Discount alone tied ordinary search at that budget. These are tactical
diagnostics with the same fixed large MCP checkpoint, not Elo estimates.

The new fixture was frozen before inference, with three-piece layouts
excluded under geometric symmetry and color reversal against the
recorded games and previously exposed fixtures; the four-piece pawn
fixtures were generated with a fresh seed and horizontal mirror filtering
against the previous pawn fixture. Four-piece positions were not screened
against every past game. All 64 targets were verified by the BFS mate
probe. The 8192-budget subset includes only the mate-in-two positions.

A 12-game warm-start training round with piece groups and discount .99
at 128 simulations yielded 134 known value labels, two decisive games,
five rule draws, and five caps. The 8-game arena at matching search settings
scored 62.5% against the parent (paired p=.5), insufficient for promotion.
The exported candidate scored 24/64 and 48/64 on the reused new fixture
at 32 and 512, respectively, so its weights have no demonstrated tactical
gain over the original checkpoint with the same search settings.

Run the ablation:
```sh
python -m rlsandbox.chess.dynamic_piece_eval path/to/large-mcp-checkpoint.npz report.json --fixture benchmarks/chess/tactical/dynamic-piece-frozen.json
```
The candidate checkpoint is a weights-only export. Run reports and
per-position root piece scores are under `results/chess/`.

The reference weights-only export is `models/chess/selfplay-mcp-large.npz`.
Its parameter arrays match the optimizer-containing large MCP checkpoint
(SHA-256 `89a0780199efa4032ccc18c088dbcf9f37f463d19860f0061465bacfc5f5c3f2`).
The new three-piece fixture seed was 613041 and the pawn fixture seed
357254 (horizontal symmetry enabled). The subsequent training run had
zero overlap with the frozen three-piece starts under the layout key.

## Exact search-evaluation cache (opt-in)

The position-vector audit found that high cosine similarity does not preserve
immediate mating opportunities: in its 254-board matched endgame test, the
trained embedding's nearest-neighbor label agreed on only 123 boards. Therefore
approximate neighbors are not used for move targets, value backups or search
result reuse.

Instead, enable an exact, bounded in-memory cache in normal self-play or play:

```sh
OPENBLAS_NUM_THREADS=1 python -m rlsandbox.chess.selfplay runs/cache-training \
  --checkpoint models/chess/selfplay-mcp-large.npz --cache-entries 12000
python -m rlsandbox.chess.play --model-type selfplay \
  --checkpoint models/chess/selfplay-mcp-large.npz --cache-entries 12000
```

The legal-move cache keys the complete board, side to move, castling rights
and raw en passant square. The neural-prediction cache additionally includes
the halfmove clock, repetition count and exact ordered legal actions.
Fullmove number does not affect either computation. LRU eviction bounds each
cache by entries, not bytes. Predictions belong to an independent frozen
model snapshot; training creates a new snapshot every round and separate
candidate/incumbent snapshots for the arena. Search still evaluates terminal
conditions from the actual path history and recomputes PUCT, visit counts,
root noise and backups. No approximate targets, search-tree sharing or
persistent outcome cache. Set the entry count to zero (default) to disable.

The performance benchmark compares paired identical self-play starts and
random seeds over repeated cold-cache runs. It hashes each full game trace
and training sample, and rejects any mismatch.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m rlsandbox.chess.cache_benchmark \
  models/chess/selfplay-mcp-large.npz results/my-new-cache-bench.json \
  --games 12 --simulations 64 --limit 40 --trials 3
```

A separate two-round paired training smoke test used identical initial
weights, seeds, training budgets and arena manifests. The report and every
parameter/Adam array matched bit-for-bit with and without caching in this
runtime. Both scored 50% in the tiny arenas; neither promoted a candidate.
This validates execution equivalence, not strength improvement. See
`results/chess/cache-training-equivalence.json`. All 52 regression tests
passed locally.

Measured on Python 3.12.16 / NumPy 2.3.5, single-threaded BLAS, 12 games
(323 actual plies per trial), 64 simulations per move, three alternating-order
trials: median uncached 6.247 s, cached 5.550 s (1.126x throughput; 11.2%
less elapsed time). Each trial avoided 8,210 legal-move computations and
5,606 model predictions, with zero trace/sample hash mismatches. The
12,000-entry capacities were reached and exercised LRU eviction. Timing
depends on board distribution, budget, model and hardware; no GPU or
persistent database benefit is claimed. Detailed results:
`results/chess/cache-benchmark.json`.

## Exact terminal-proof search (experimental, opt-in)

`--proof-search` extends the existing PUCT and piece-priority paths with
exact win/draw/loss (WDL) propagation from terminal rule adjudications.
A node is a proven win if any child is a proven loss for the opponent.
It is a proven draw/loss only when all children have exact proofs and
the maximum negated child WDL is zero/minus one. Unknown neural estimates
never become proofs. Solved branches are skipped while exploring unknown
alternatives; on a proven root, search stops and the policy is restricted to
proven optimal moves. An unresolved root excludes proven-losing moves;
if all visited choices lose, it falls back to legal priors on alternatives.
This changes policy targets intentionally, not merely computational cost.
The proof is local to that history-specific search tree. Neither the
persistent vector store nor the exact prediction cache stores these
proofs. WDL does not guarantee the shortest mate; discount affects ordinary
statistical backups, not WDL validity.

```sh
OPENBLAS_NUM_THREADS=1 python -m rlsandbox.chess.selfplay runs/proof-new \
  --checkpoint models/chess/selfplay-mcp-large.npz --proof-search \
  --cache-entries 12000 --piece-priority --discount .99
python -m rlsandbox.chess.play --model-type selfplay \
  --checkpoint models/chess/selfplay-mcp-large.npz --proof-search --cache-entries 12000
```

### Frozen tactical comparison

48 three-piece positions (12 per queen/rook and mate-one/mate-two stratum)
were frozen with seed 902733 before inference. The generator excluded 5,403
known layouts under geometric and color symmetry, using historical tactical
fixtures, four recorded repository self-play reports, the preceding cache
training smoke test and the saved vector-neighbor audit. The local smoke
report and audit are referenced by hash; they are not required to evaluate
the committed fixture. Not every historical training trajectory was available,
so this is a narrow new fixture, not a fully independent global chess test.
All forced-mate targets are verified by breadth-first minimax using the
sandbox rules (not an external chess engine).

| Cap | Plain PUCT hits | Proof PUCT hits | Plain simulations | Proof simulations |
|---:|---:|---:|---:|---:|
| 32 | 21/48 | 22/48 | 1,536 | 1,186 |
| 128 | 31/48 | 32/48 | 6,144 | 3,332 |
| 512 | 39/48 | 39/48 | 24,576 | 7,769 |

Both modes use the same frozen large checkpoint, discount .99, cold exact
cache (4,096 entries), and maximum budget. At 512 simulations, the proof
mode used 68.4% fewer simulations with unchanged tactical accuracy, and
14.0% less measured wall time (1.866 vs 1.605 s on this CPU, single-threaded
BLAS; one pass). The grouped-search ablation scored 21/23, 33/33 and
39/39 at 32, 128 and 512 respectively (plain/proof); at 512 it used 8,482
instead of 24,576 simulations. Modest low-budget hit changes are descriptive,
not a statistically established strength gain. Proof propagation was
optimized after the initial pass; all 576 chosen moves, hits, proof outcomes
and simulation counts matched exactly on the repeated fixture.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m rlsandbox.chess.proof_benchmark evaluate \
  models/chess/selfplay-mcp-large.npz benchmarks/chess/tactical/proof-frozen.json \
  results/new-proof-results.json --budgets 32 128 512
```

Raw results in `results/chess/proof-benchmark.json` use a compact columns
format, with fixture index resolving full FEN, group and target. All 57
regression tests passed locally.

### Executed proof-search training round

A 16-game warm start from the large MCP reference used grouped search,
proof propagation, discount .99 and a 12,000-entry exact cache; 64
simulations per move and 80 updates. Four full-chess and four endgame
opening pairs were frozen before training (16 arena games, color swapped).
Training produced two checkmates, 14 caps and only 27 known outcome labels.
The candidate scored 46.875% overall (50% full chess, 43.75% endgames);
paired sign-test p=1.0, so it was **rejected**. Replaying the exact run
after the propagation optimization reproduced every training and arena
record, parameter and Adam array. The checked game replay validated all
32 games and 1,530 moves. This is one consumed exploratory arena; it
cannot demonstrate a playing-strength improvement.

Reports: `results/chess/proof-training.json` and
`benchmarks/chess/tactical/proof-arena.json`.
The rejected candidate is preserved as a weights-only export at
`models/chess/selfplay-proof-experimental.npz`. The reference was not
replaced. Full optimizer state is not included in the GitHub export.
