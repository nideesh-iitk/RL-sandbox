import tempfile
import unittest
from pathlib import Path
import numpy as np

from rlsandbox.chess.rules import Game, Position, WHITE, BLACK, Move
from rlsandbox.chess.selfplay import (Network, encode, actions, search, play_game,
                                      terminal_value, openings, position_key,
                                      curriculum_position, arena)


class SelfPlayTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)
        self.net = Network(5, 12)

    def test_legal_mask_promotions_and_color(self):
        p = Position.from_fen("7k/P7/8/8/8/8/8/7K w - - 0 1")
        q = Position.from_fen("7k/8/8/8/8/8/p7/7K b - - 0 1")
        np.testing.assert_array_equal(encode(p, 1), encode(q, 1))
        a = actions(p, p.legal())
        self.assertEqual(len(a), len(set(map(tuple,a))))
        pi, v = self.net.predict(p,p.legal(),1)
        self.assertAlmostEqual(float(pi.sum()),1,places=6)
        self.assertTrue(np.all(pi>0))
        self.assertLessEqual(abs(v),1)

    def test_search_and_terminal_perspective(self):
        p = Position.from_fen("7k/8/5KQ1/8/8/8/8/8 w - - 0 1")
        class Uniform:
            def predict(self,p,moves,rep):
                return np.full(len(moves),1/len(moves)), 0.
        g=Game(p)
        moves, pi = search(Uniform(),g,self.rng,100)
        self.assertEqual(p.push(moves[int(np.argmax(pi))]).outcome(),"white")
        self.assertEqual(g.position,p)
        self.assertEqual(sum(g.history.values()),1)
        self.assertEqual(terminal_value("white",WHITE),1)
        self.assertEqual(terminal_value("white",BLACK),-1)

    def test_dynamic_piece_search_and_discount(self):
        class Uniform:
            def predict(self,p,moves,rep):
                return np.full(len(moves),1/len(moves)), 0.
        game = Game(Position.from_fen("7k/8/5KQ1/8/8/8/8/8 w - - 0 1"))
        stats = {}
        moves, pi = search(Uniform(),game,self.rng,128,
                           piece_priority=True,discount=.99,diagnostics=stats)
        self.assertAlmostEqual(float(pi.sum()),1.,places=6)
        self.assertEqual(sum(p["visits"] for p in stats["pieces"]),128)
        self.assertEqual({p["square"] for p in stats["pieces"]},
                         {m.uci()[:2] for m in moves})
        self.assertEqual(game.position.push(moves[int(np.argmax(pi))]).outcome(),"white")
        with self.assertRaises(ValueError):
            search(Uniform(),game,self.rng,10,discount=0)
        samples, trace = play_game(Uniform(),Uniform(),game.position,self.rng,128,1,
                                   True,piece_priority=True,discount=.99)
        if trace["outcome"] == "white":
            self.assertAlmostEqual(samples[0][-1],.99)
        else:
            self.assertIsNone(samples[0][-1])

    def test_training_and_checkpoint(self):
        p = Position.from_fen()
        a = actions(p,p.legal())
        x = encode(p,1)
        target = np.zeros(len(a),np.float32); target[0]=1
        before = self.net.forward(x,a)
        for _ in range(15):
            self.net.train_batch([(x,a,target,1.)],lr=.01)
        after=self.net.forward(x,a)
        self.assertGreater(after[1][0],before[1][0])
        self.assertGreater(after[2],before[2])
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"model.npz"
            self.net.save(path)
            other=Network.load(path)
            np.testing.assert_array_equal(after[1],other.forward(x,a)[1])
            self.assertEqual(other.step,self.net.step)
            self.net.train_batch([(x,a,target,1.)])
            other.train_batch([(x,a,target,1.)])
            np.testing.assert_array_equal(other.params["w"],self.net.params["w"])

    def test_cap_missing_value_and_valid_game(self):
        samples, trace=play_game(self.net,self.net,Position.from_fen(),self.rng,3,3,True)
        self.assertEqual(trace["outcome"],"cap")
        self.assertTrue(all(s[-1] is None for s in samples))
        self.assertIsNone(self.net.train_batch(samples)["value_loss"])
        g=Game(Position.from_fen(trace["fen"]))
        for m in trace["moves"]:g.play(m)
        self.assertIsNone(g.outcome())

    def test_manifest_and_arena(self):
        first=openings(123,2,set()); used={position_key(p) for _,p in first}
        second=openings(123,2,used)
        self.assertFalse(used & {position_key(p) for _,p in second})
        for _ in range(30):
            p=curriculum_position(self.rng)
            self.assertFalse(p.in_check(-p.turn))
            self.assertIsNone(p.outcome())
        result=arena(self.net,self.net,first,7,2,2,2)
        self.assertEqual(result["score"],.5)
        self.assertFalse(result["promoted"])
        self.assertEqual(len(result["games"]),8)


if __name__=="__main__":
    unittest.main()
