"""Build diagnostic position memory from training traces only.

Never ingests arena games. Capped games contribute positions, not outcomes.
Use a frozen checkpoint to embed all positions in a consistent space.
"""
import argparse
import json
from pathlib import Path
from .rules import Game, Position
from .selfplay import Network
from .position_memory import PositionMemory

def verified_positions(record):
    game = Game(Position.from_fen(record["fen"]))
    positions = []
    for move in record["moves"]:
        if game.outcome() is not None:
            raise ValueError("Move after terminal position")
        p = game.position
        positions.append((p, game.history[p.repetition_key()]))
        game.play(move)
    if (game.outcome() or "cap") != record["outcome"]:
        raise ValueError("Recorded outcome does not match replay")
    p = game.position
    positions.append((p, game.history[p.repetition_key()]))
    return positions

def ingest(memory, report):
    # Validate every training trace before writing any positions.
    games = [verified_positions(record)
             for round_ in report["rounds"] for record in round_["training"]]
    count = 0
    for positions in games:
        for p, rep in positions:
            memory.add(p, rep)
            count += 1
    return {"games": len(games), "position_observations": count,
            "encoder": memory.identity}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("database")
    parser.add_argument("reports", nargs="+")
    args = parser.parse_args()
    with PositionMemory(args.database, Network.load(args.checkpoint)) as memory:
        for path in args.reports:
            result = ingest(memory, json.loads(Path(path).read_text()))
            print(json.dumps(dict(result, report=path)))

if __name__ == "__main__":
    main()
