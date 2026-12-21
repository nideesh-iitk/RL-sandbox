import unittest
from rlsandbox.chess.rules import Position
from rlsandbox.chess.selfplay import Network
from rlsandbox.chess.position_memory import PositionMemory
from rlsandbox.chess.ingest_memory import ingest

class IngestionTests(unittest.TestCase):
    def test_training_only(self):
        p = Position.from_fen()
        record = {"fen": p.fen(), "moves": ["e2e4", "e7e5"], "outcome": "cap"}
        report = {"rounds": [{"training": [record], "arena": {"games": [
            {"fen": p.fen(), "moves": ["d2d4"], "outcome": "cap"}]}}]}
        with PositionMemory(":memory:", Network()) as memory:
            result = ingest(memory, report)
            self.assertEqual(result["position_observations"], 3)
            hits = memory.nearest(p, k=10, exclude_self=False)
            self.assertEqual(len(hits), 3)
            self.assertNotIn(p.play("d2d4").fen(), [h["fen"] for h in hits])

    def test_invalid_trace_writes_nothing(self):
        p = Position.from_fen()
        good = {"fen": p.fen(), "moves": ["e2e4"], "outcome": "cap"}
        bad = dict(good, outcome="white")
        with PositionMemory(":memory:", Network()) as memory:
            with self.assertRaises(ValueError):
                ingest(memory, {"rounds": [{"training": [good, bad]}]})
            self.assertEqual(memory.nearest(p), [])

if __name__ == "__main__":
    unittest.main()
