"""Run a fixed search budget on every position in a frozen mate fixture."""
import argparse
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path
from time import monotonic

import numpy as np

from .rules import Game, Position
from .selfplay import Network, search


def initialize(checkpoint, simulations):
    global network, budget
    network = Network.load(checkpoint)
    budget = simulations


def evaluate(row):
    game = Game(Position.from_fen(row["fen"]))
    start = monotonic()
    moves, visits = search(network, game, np.random.default_rng(0), budget)
    chosen = moves[int(np.argmax(visits))].uci()
    return dict(fen=row["fen"], move=chosen, hit=chosen in row["forced"],
                seconds=monotonic() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--fixture", type=Path, default=Path("benchmarks/chess/tactical/fresh-two.json"))
    parser.add_argument("--simulations", type=int, default=131072)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if min(args.simulations, args.workers) < 1:
        parser.error("workers and simulations must be positive")
    rows = json.loads(args.fixture.read_text())
    start = monotonic()
    with Pool(args.workers, initialize, (args.checkpoint, args.simulations)) as pool:
        records = pool.map(evaluate, rows, chunksize=1)
    print(json.dumps(dict(simulations=args.simulations, workers=args.workers,
                          checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                          fixture_sha256=hashlib.sha256(args.fixture.read_bytes()).hexdigest(),
                          wall_seconds=monotonic()-start, hits=sum(r["hit"] for r in records),
                          records=records), indent=2))


if __name__ == "__main__":
    main()
