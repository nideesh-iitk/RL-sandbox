"""Score saved policies against the exposed 256-position forced-mate fixture."""
import argparse
import json
from pathlib import Path
import numpy as np
from .rules import Game, Position
from .selfplay import Network, search


def evaluate(checkpoint, manifest, simulations):
    network = Network.load(checkpoint)
    rng = np.random.default_rng(0)
    records = []
    for row in manifest:
        for fen, forced, immediate in zip(row["b"], row["forced"], row["mate1"], strict=True):
            moves, visits = search(network, Game(Position.from_fen(fen)), rng, simulations)
            chosen = moves[int(np.argmax(visits))].uci()
            records.append(dict(fen=fen, move=chosen, forced=chosen in forced,
                                immediate=chosen in immediate, stratum=row["key"]))
    return dict(checkpoint=str(checkpoint), simulations=simulations,
                hits=sum(r["forced"] for r in records), records=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+")
    parser.add_argument("--simulations", type=int, default=32)
    args = parser.parse_args()
    path = Path("benchmarks/chess/tactical/replay.jsonl")
    manifest = [json.loads(line) for line in path.read_text().splitlines()]
    print(json.dumps([evaluate(p, manifest, args.simulations) for p in args.checkpoints]))


if __name__ == "__main__":
    main()
