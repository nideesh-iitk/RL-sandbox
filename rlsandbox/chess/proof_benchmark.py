"""Freeze and evaluate fresh tactical positions for exact WDL proof search.

Labels are generated from chess rules, independently of neural predictions.
Only a frozen fixture is accepted by the inference command. The test is
three-piece tactics, not an Elo benchmark.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .fresh_tactics import layout, immediate, forced_two
from .mate_probe import winning_moves
from .rules import Game, Position, QUEEN, ROOK
from .selfplay import Network, curriculum_position, search
from .search_cache import CachedNetwork


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze(output, seed, per_group, reports, fixture_paths, audit_path=None):
    used = set()
    sources = {}
    for path in fixture_paths:
        path = Path(path)
        sources[str(path)] = sha(path)
        if path.suffix == ".jsonl":
            fens = [fen for line in path.read_text().splitlines()
                    for fen in json.loads(line)["b"]]
        else:
            fens = [row["fen"] for row in json.loads(path.read_text())]
        used.update(layout(Position.from_fen(f)) for f in fens)
    for path in reports:
        path = Path(path)
        sources[str(path)] = sha(path)
        for rd in json.loads(path.read_text())["rounds"]:
            for record in rd["training"] + rd["arena"]["games"]:
                g = Game(Position.from_fen(record["fen"]))
                for index in range(len(record["moves"])+1):
                    if sum(bool(v) for v in g.position.board) == 3:
                        used.add(layout(g.position))
                    if index < len(record["moves"]):
                        g.play(record["moves"][index])
    if audit_path:
        path = Path(audit_path)
        sources[str(path)] = sha(path)
        used.update(layout(Position.from_fen(r["fen"]))
                    for r in json.loads(path.read_text())["rows"])
    excluded = len(used)
    rng = np.random.default_rng(seed)
    rows, counts = [], Counter()
    for _ in range(100000):
        p = curriculum_position(rng, close=True)
        piece = next(v for v in p.board if abs(v) in (ROOK, QUEEN))
        key = layout(p)
        if piece*p.turn < 0 or key in used:
            continue
        tier = 1 if immediate(p) else 2
        group = ("queen" if abs(piece) == QUEEN else "rook") + f"-mate-{tier}"
        if counts[group] >= per_group:
            continue
        if tier == 2 and not forced_two(p):
            continue
        # Independent breadth-first minimax labeling checks the actual
        # auto-draw rules and every defender response, not just checks.
        moves = sorted(m.uci() for m in winning_moves(p, 2*tier-1))
        if not moves:
            continue
        if tier == 2 and winning_moves(p, 1):
            raise AssertionError("mate-two position also has mate in one")
        rows.append(dict(fen=p.fen(), group=group, depth=2*tier-1, forced=moves))
        used.add(key)
        counts[group] += 1
        if len(rows) == 4*per_group:
            break
    if len(rows) != 4*per_group:
        raise RuntimeError("fixture budget exhausted")
    result = dict(seed=seed, per_group=per_group, excluded_layouts=excluded,
                  exclusion_sources=sources, rows=rows)
    with open(output, "x") as f:
        json.dump(result, f, indent=2)
    return result


def evaluate(checkpoint, fixture, output, budgets, grouped_modes=(False, True)):
    rows = json.loads(Path(fixture).read_text())["rows"]
    # Fail if the frozen fixture is malformed or its target is not exact.
    for row in rows:
        p = Position.from_fen(row["fen"])
        if sorted(m.uci() for m in winning_moves(p, row["depth"])) != row["forced"]:
            raise ValueError("fixture labels do not match rules")
    network = Network.load(checkpoint)
    records = []
    for budget in budgets:
        for grouped in grouped_modes:
            for row in rows:
                # Same checkpoint, cold exact cache, search cap and seed.
                # Alternate order across boards to reduce timing order bias.
                for proof in ((False, True) if len(records)//2 % 2 == 0 else (True, False)):
                    cache = CachedNetwork(network, 4096)
                    game = Game(Position.from_fen(row["fen"]))
                    stats = {}
                    start = perf_counter()
                    moves, pi = search(cache, game, np.random.default_rng(0), budget,
                                       piece_priority=grouped, discount=.99,
                                       proof_search=proof, diagnostics=stats)
                    seconds = perf_counter() - start
                    chosen = moves[int(np.argmax(pi))].uci()
                    records.append(dict(fen=row["fen"], group=row["group"], budget=budget,
                                        piece_priority=grouped, proof_search=proof,
                                        chosen=chosen, hit=chosen in row["forced"],
                                        proven=stats.get("proof"),
                                        simulations_used=stats.get("simulations_used", budget),
                                        seconds=seconds))
            for proof in (False, True):
                selected = [r for r in records if r["budget"]==budget and
                            r["piece_priority"]==grouped and r["proof_search"]==proof]
                print(budget, grouped, proof, sum(r["hit"] for r in selected),
                      "/", len(selected), "sims", sum(r["simulations_used"] for r in selected),
                      flush=True)
    # Compact row-oriented report; the fixture hash resolves FEN and group.
    indexes = {row["fen"]: i for i, row in enumerate(rows)}
    columns = ["fixture_index", "budget", "piece_priority", "proof_search",
               "chosen", "hit", "proven", "simulations_used", "seconds"]
    result = dict(checkpoint_sha256=sha(checkpoint), fixture_sha256=sha(fixture),
                  discount=.99, cache_entries=4096, columns=columns,
                  records=[[indexes[r["fen"]]] + [r[key] for key in columns[1:]]
                           for r in records])
    with open(output, "x") as f:
        json.dump(result, f, separators=(",", ":"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("output")
    f.add_argument("--seed", type=int, required=True)
    f.add_argument("--per-group", type=int, default=12)
    f.add_argument("--reports", nargs="*", default=[])
    f.add_argument("--fixtures", nargs="*", default=[])
    f.add_argument("--audit")
    e = sub.add_parser("evaluate")
    e.add_argument("checkpoint")
    e.add_argument("fixture")
    e.add_argument("output")
    e.add_argument("--budgets", nargs="+", default=[32,128,512], type=int)
    args = parser.parse_args()
    if args.mode == "freeze":
        if args.per_group < 1:
            parser.error("per-group must be positive")
        freeze(args.output, args.seed, args.per_group, args.reports, args.fixtures, args.audit)
    else:
        evaluate(args.checkpoint, args.fixture, args.output, args.budgets)


if __name__ == "__main__":
    main()
