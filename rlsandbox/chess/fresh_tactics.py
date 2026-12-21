"""Freeze unseen three-piece mate-in-two layouts and replay a chosen checkpoint."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
from .rules import Position, Game
from .selfplay import curriculum_position, Network, search


def layout(p):
    pieces = sorted((abs(v), i % 8, i // 8, v*p.turn > 0)
                    for i,v in enumerate(p.board) if v)
    return min(tuple(sorted((v, (7-x if a else x), (7-y if b else y), own)
                            for v,i,j,own in pieces
                            for x,y in [(j,i) if swap else (i,j)]))
               for swap in (0,1) for a in (0,1) for b in (0,1))


def immediate(p):
    return any(q.in_check() and not q.legal() for m in p.legal() for q in [p.push(m)])


def forced_two(p):
    result = []
    for move in p.legal():
        child = p.push(move)
        replies = child.legal()
        if replies and all(immediate(child.push(r)) for r in replies):
            result.append(move.uci())
    return result


def freeze(reports, seed=741209, exclude=()):
    used = {layout(p) for p in exclude}
    for line in Path("benchmarks/chess/tactical/replay.jsonl").read_text().splitlines():
        used.update(layout(Position.from_fen(f)) for f in json.loads(line)["b"])
    for path in reports:
        for rd in json.loads(path.read_text())["rounds"]:
            for game in rd["training"] + rd["arena"]["games"]:
                p = Position.from_fen(game["fen"])
                for move in [None] + game["moves"]:
                    if move:
                        from .rules import Move
                        p = p.push(Move.parse(move))
                    if sum(bool(v) for v in p.board)==3:
                        used.add(layout(p))
    rng = np.random.default_rng(seed)
    counts = Counter()
    rows = []
    while len(rows)<32:
        p = curriculum_position(rng, close=True)
        piece = next(v for v in p.board if abs(v) in (4,5))
        if piece*p.turn<0 or counts[abs(piece)]>=16 or layout(p) in used or immediate(p):
            continue
        used.add(layout(p))
        moves = forced_two(p)
        if moves:
            counts[abs(piece)] += 1
            rows.append(dict(fen=p.fen(), forced=moves))
    return rows


def score(rows, path):
    net = Network.load(path)
    picks = []
    for row in rows:
        moves, visits = search(net, Game(Position.from_fen(row["fen"])), np.random.default_rng(0),32)
        picks.append(moves[int(np.argmax(visits))].uci())
    return picks
