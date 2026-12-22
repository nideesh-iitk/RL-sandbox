import unittest
from dataclasses import replace

import numpy as np

from rlsandbox.chess.rules import Game, Position
from rlsandbox.chess.selfplay import Network, search, play_game
from rlsandbox.chess.search_cache import CachedNetwork


class SearchCacheTests(unittest.TestCase):
    def setUp(self):
        self.model = Network(6, 12)
        self.p = Position.from_fen()

    def test_exact_inference_and_key_isolation(self):
        cache = CachedNetwork(self.model, 20)
        for p, rep in [(self.p, 1), (self.p, 2),
                       (replace(self.p, halfmove=98), 1),
                       (replace(self.p, castle=""), 1),
                       (replace(self.p, ep=20), 1)]:
            moves = p.legal()
            self.assertEqual(tuple(moves), cache.legal(p))
            for order in (moves, moves[::-1]):
                expected = self.model.predict(p, order, rep)
                obtained = cache.predict(p, order, rep)
                np.testing.assert_array_equal(expected[0], obtained[0])
                self.assertEqual(expected[1], obtained[1])
                obtained[0][:] = 0
                np.testing.assert_array_equal(cache.predict(p, order, rep)[0], expected[0])
        self.assertEqual(cache.stats()["prediction"]["misses"], 10)

    def test_snapshot_and_eviction(self):
        cache = CachedNetwork(self.model, 1)
        moves = self.p.legal()
        prior, value = cache.predict(self.p, moves, 1)
        self.model.params["vb"][:] = 3
        p2 = self.p.push(moves[0])
        cache.predict(p2, p2.legal(), 1)
        new_prior, new_value = cache.predict(self.p, moves, 1)
        np.testing.assert_array_equal(prior, new_prior)
        self.assertEqual(value, new_value)
        self.assertNotEqual(value, CachedNetwork(self.model, 1).predict(self.p, moves, 1)[1])
        self.assertEqual(cache.stats()["prediction"]["evictions"], 2)

    def test_repeated_search_same_visits_and_no_history_reuse(self):
        cache = CachedNetwork(self.model, 250)
        for piece in (False, True):
            for explore in (False, True):
                game = Game(self.p)
                options = dict(piece_priority=piece, discount=.99)
                raw = search(self.model, game, np.random.default_rng(8), 32, explore, **options)
                for _ in range(2):
                    cached = search(cache, game, np.random.default_rng(8), 32, explore, **options)
                    self.assertEqual(raw[0], cached[0])
                    np.testing.assert_array_equal(raw[1], cached[1])
                game.history[self.p.repetition_key()] = 3
                with self.assertRaises(ValueError):
                    search(cache, game, np.random.default_rng(8), 32)
        self.assertGreater(cache.stats()["legal"]["hits"], 0)
        self.assertGreater(cache.stats()["prediction"]["hits"], 0)

    def test_selfplay_same_samples_and_trace(self):
        cache = CachedNetwork(self.model, 200)
        args = (self.p, np.random.default_rng(9), 8, 8, True)
        samples, trace = play_game(self.model, self.model, *args)
        cached_samples, cached_trace = play_game(cache, cache, self.p,
                                               np.random.default_rng(9), 8, 8, True)
        self.assertEqual(trace, cached_trace)
        for x, y in zip(samples, cached_samples):
            for a, b in zip(x[:3], y[:3]):
                np.testing.assert_array_equal(a, b)
            self.assertEqual(x[3], y[3])
