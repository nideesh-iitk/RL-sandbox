"""Import CC0 Lichess evaluation positions into a separate external memory.

Source: https://huggingface.co/datasets/Lichess/chess-position-evaluations
Optional dependency: datasets. No external labels enter pure self-play.
"""
import argparse
import json
from .rules import Position
from .selfplay import Network
from .position_memory import PositionMemory

def import_rows(memory, rows, limit=10000, min_depth=20, scan_limit=100000):
    if limit < 1 or scan_limit < 1 or min_depth < 1:
        raise ValueError("Budgets and minimum depth must be positive")
    from itertools import islice
    accepted = scanned = invalid = 0
    seen = set()
    for row in islice(rows, scan_limit):
        scanned += 1
        if int(row["depth"]) < min_depth:
            continue
        fen = row["fen"].strip()
        if len(fen.split()) == 4:
            fen += " 0 1"
        try:
            p = Position.from_fen(fen)
            if p.in_check(-p.turn) or p.outcome() is not None:
                raise ValueError("Invalid or terminal position")
        except ValueError:
            invalid += 1
            continue
        key = p.fen()
        if key in seen:
            continue
        seen.add(key)
        memory.add(p, 1)
        accepted += 1
        if accepted >= limit:
            break
    return {"accepted_unique_in_run": accepted, "scanned": scanned,
            "invalid_or_terminal": invalid, "encoder": memory.identity,
            "source": "Lichess/chess-position-evaluations",
            "license": "CC0-1.0", "min_depth": min_depth,
            "assumed_halfmove": 0, "assumed_repetitions": 1,
            "labels_imported": False}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("external_database", help="Separate from pure self-play memory")
    p.add_argument("--revision", required=True, help="Pinned Hugging Face dataset commit")
    p.add_argument("--limit", type=int, default=10000)
    p.add_argument("--scan-limit", type=int, default=100000)
    p.add_argument("--min-depth", type=int, default=20)
    args = p.parse_args()
    from datasets import load_dataset
    rows = load_dataset("Lichess/chess-position-evaluations", split="train",
                        streaming=True, revision=args.revision)
    with PositionMemory(args.external_database, Network.load(args.checkpoint)) as memory:
        result = import_rows(memory, rows, args.limit, args.min_depth, args.scan_limit)
    print(json.dumps(dict(result, revision=args.revision), indent=2))

if __name__ == "__main__":
    main()
