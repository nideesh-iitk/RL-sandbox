"""Breadth-first forced-mate benchmark for fresh queen endgames."""
from collections import deque
import json
import numpy as np
from .rules import Game, Position
from .selfplay import Network, search


def winning_moves(position, depth=3):
    """Find all moves forcing mate within depth plies. Fresh history assumed."""
    if depth < 1:
        raise ValueError("depth must be positive")
    game = Game(position)
    queue = deque([(game, 0)])
    nodes = []
    attacker = "white" if position.turn == 1 else "black"
    while queue:
        game, level = queue.popleft()
        moves = game.position.legal()
        outcome = game.outcome(moves)
        children = {}
        if outcome is None and level < depth:
            for move in moves:
                child = Game(game.position)
                child.history = game.history.copy()
                child.play(move, checked=False)
                children[move] = len(nodes) + len(queue) + 1
                queue.append((child, level + 1))
        nodes.append((outcome == attacker, children, level))
    wins = [False] * len(nodes)
    for i in reversed(range(len(nodes))):
        terminal_win, children, level = nodes[i]
        if children:
            combine = any if level % 2 == 0 else all
            wins[i] = combine(wins[j] for j in children.values())
        else:
            wins[i] = terminal_win
    return {move for move, child in nodes[0][1].items() if wins[child]}


def main():
    fixtures = ["7k/8/5KQ1/8/8/8/8/8 w - - 0 1",
                "k7/8/1QK5/8/8/8/8/8 w - - 0 1",
                "8/8/8/8/8/5kq1/8/7K b - - 0 1",
                "7k/8/5K2/8/4Q3/8/8/8 w - - 0 1"]
    models = {name: Network.load(f"models/chess/selfplay-{name}.npz")
              for name in ("initial", "deeper")}
    for fen in fixtures:
        p = Position.from_fen(fen)
        solutions = winning_moves(p)
        choices = {}
        for name, net in models.items():
            moves, visits = search(net, Game(p), np.random.default_rng(0), 32)
            move = moves[int(np.argmax(visits))]
            choices[name] = [move.uci(), move in solutions]
        print(json.dumps(dict(fen=fen, forced=sorted(m.uci() for m in solutions), choices=choices)))


if __name__ == "__main__":
    main()
