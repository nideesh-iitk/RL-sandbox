import unittest
import numpy as np

from rlsandbox.chess.rules import Position, Game
from rlsandbox.chess.selfplay import Node, update_proof, proof_policy, search, Network, play_game
from rlsandbox.chess.search_cache import CachedNetwork


class Uniform:
    def predict(self, p, moves, rep):
        return np.full(len(moves), 1 / len(moves)), 0.


class ProofSearchTests(unittest.TestCase):
    def test_proof_minimax_and_unknown(self):
        node = Node(children={"a": Node(proof=1), "b": Node()})
        update_proof(node)
        self.assertIsNone(node.proof)
        node.children["b"].proof = 0
        update_proof(node)
        self.assertEqual(node.proof, 0)
        node.children["b"].proof = -1
        update_proof(node)
        self.assertEqual(node.proof, 1)
        node.children["b"].proof = 1
        update_proof(node)
        self.assertEqual(node.proof, -1)

    def test_policy_excludes_proven_losses_and_uses_known_win(self):
        node = Node(children={"a": Node(prior=.5, proof=1),
                              "b": Node(prior=.5)})
        np.testing.assert_array_equal(proof_policy(node, ["a", "b"], np.array([1., 0.])), [0, 1])
        node.children["b"].proof = -1
        update_proof(node)
        np.testing.assert_array_equal(proof_policy(node, ["a", "b"], np.array([99., 1.])), [0, 1])

    def test_mate_proof_stops_early_and_is_color_relative(self):
        for fen in ("7k/8/5KQ1/8/8/8/8/8 w - - 0 1",
                    "8/8/8/8/8/5kq1/8/7K b - - 0 1"):
            game = Game(Position.from_fen(fen))
            for grouped in (False, True):
                stats = {}
                moves, pi = search(Uniform(), game, np.random.default_rng(8), 128,
                                   proof_search=True, piece_priority=grouped,
                                   discount=.99, diagnostics=stats)
                self.assertEqual(stats["proof"], 1)
                self.assertLess(stats["simulations_used"], 128)
                self.assertAlmostEqual(float(pi.sum()), 1.)
                self.assertEqual(game.position.push(moves[int(np.argmax(pi))]).outcome(),
                                 "white" if game.position.turn == 1 else "black")
                self.assertEqual(sum(game.history.values()), 1)

    def test_path_repetition_draw_is_not_a_cached_win(self):
        game = Game(Position.from_fen())
        # Every first move reaches a position previously seen twice. The
        # rule history, not the model, proves a draw at every child.
        for move in game.position.legal():
            game.history[game.position.push(move).repetition_key()] = 2
        model = CachedNetwork(Network(3, 8), 100)
        stats = {}
        moves, pi = search(model, game, np.random.default_rng(4), 100,
                           proof_search=True, diagnostics=stats)
        self.assertEqual(stats["proof"], 0)
        self.assertEqual(stats["simulations_used"], len(moves))
        self.assertTrue(all(x == 0 for x in stats["move_proofs"].values()))
        other = {}
        search(model, Game(game.position), np.random.default_rng(4), 1,
               proof_search=True, diagnostics=other)
        self.assertIsNone(other["proof"])

    def test_cached_proof_search_and_selfplay_agree(self):
        model = Network(2, 8)
        cache = CachedNetwork(model, 500)
        p = Position.from_fen("7k/8/5KQ1/8/8/8/8/8 w - - 0 1")
        samples, trace = play_game(model, model, p, np.random.default_rng(3), 64, 8,
                                   True, proof_search=True)
        other, trace2 = play_game(cache, cache, p, np.random.default_rng(3), 64, 8,
                                  True, proof_search=True)
        self.assertEqual(trace, trace2)
        self.assertEqual(len(samples), len(other))
        for a, b in zip(samples, other):
            for x, y in zip(a[:3], b[:3]):
                np.testing.assert_array_equal(x, y)
            self.assertEqual(a[3], b[3])
