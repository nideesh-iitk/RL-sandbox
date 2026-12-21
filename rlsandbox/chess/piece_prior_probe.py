"""Compare fixed moving-piece prior multipliers on two tactical fixtures."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .rules import Game, Position, QUEEN, PAWN, KING
from .selfplay import Network, search


class PiecePrior:
    def __init__(self, model, queen_factor):
        self.model = model
        self.factor = queen_factor

    def predict(self, position, moves, repetitions):
        prior, value = self.model.predict(position, moves, repetitions)
        weights = np.array([self.factor if abs(position.board[m.src]) == QUEEN else 1.
                            for m in moves])
        weighted = prior * weights
        return weighted / weighted.sum(), value


def pawn_fixture(seed=617433, exclude=(), symmetry=False):
    rng = np.random.default_rng(seed)
    counts = Counter()
    def key(p):
        if symmetry:
            return min(p.board, tuple(p.board[i ^ 7] for i in range(64)))
        return p.fen()
    seen = {key(p) for p in exclude}
    rows = []
    while len(rows) < 32:
        board = [0] * 64
        squares = [int(rng.integers(56, 64)), int(rng.integers(32, 64)),
                   int(rng.integers(64)), int(rng.integers(48, 56))]
        if len(set(squares)) != 4:
            continue
        for square, piece in zip(squares, (-KING, KING, QUEEN, PAWN)):
            board[square] = piece
        pos = Position(tuple(board), 1, "")
        if pos.in_check(-1) or pos.in_check() or key(pos) in seen:
            continue
        seen.add(key(pos))
        mates = [m for m in pos.legal() if (child := pos.push(m)).in_check() and not child.legal()]
        pieces = {pos.board[m.src] for m in mates}
        if len(pieces) != 1:
            continue
        piece = pieces.pop()
        if piece not in (PAWN, QUEEN) or counts[piece] >= 16:
            continue
        counts[piece] += 1
        rows.append(dict(fen=pos.fen(), forced=[m.uci() for m in mates],
                         group="pawn" if piece == PAWN else "queen"))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    args = parser.parse_args()
    model = Network.load(args.checkpoint)
    rows = json.loads(Path("benchmarks/chess/tactical/fresh-two.json").read_text())
    rows = [dict(r, group="mate-two") for r in rows] + pawn_fixture()
    for row in rows:
        p = Position.from_fen(row["fen"])
        row["choices"] = {}
        for factor in (.5, 1., 2.):
            moves, visits = search(PiecePrior(model, factor), Game(p), np.random.default_rng(0), 32)
            row["choices"][str(factor)] = moves[int(np.argmax(visits))].uci()
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
