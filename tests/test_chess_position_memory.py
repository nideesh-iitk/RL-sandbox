import tempfile
import unittest
from pathlib import Path
import numpy as np
from rlsandbox.chess.rules import Position
from rlsandbox.chess.selfplay import Network
from rlsandbox.chess.position_memory import PositionMemory

class PositionMemoryTests(unittest.TestCase):
    def test_persistence_and_retrieval(self):
        model = Network(seed=42)
        p = Position.from_fen()
        q = p.push(p.legal()[0])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "memory.sqlite"
            with PositionMemory(path, model) as memory:
                memory.add(p)
                memory.add(p)
                memory.add(q)
                self.assertAlmostEqual(float(np.linalg.norm(memory.embedding(p, 1))), 1., places=5)
            with PositionMemory(path, model) as memory:
                hits = memory.nearest(p, k=10, exclude_self=False)
                self.assertEqual(len(hits), 2)
                self.assertEqual(hits[0]["fen"], p.fen())
                self.assertAlmostEqual(hits[0]["similarity"], 1., places=5)
                self.assertEqual(memory.nearest(p)[0]["fen"], q.fen())
            with PositionMemory(path, Network(seed=43)) as memory:
                self.assertEqual(memory.nearest(p), [])

    def test_encoder_mutation_rejected(self):
        model = Network(seed=42)
        with PositionMemory(":memory:", model) as memory:
            model.params["b"][0] += 1
            with self.assertRaises(ValueError):
                memory.add(Position.from_fen())

if __name__ == "__main__":
    unittest.main()
