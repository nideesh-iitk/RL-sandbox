import unittest,tempfile
from pathlib import Path
import numpy as np
from rlsandbox.chess.rules import *
from rlsandbox.chess.learn import candidates,ChessDQN,FEATURES,heuristic_move
from rlsandbox.chess.experiment import endgame,play_endgame,VALIDATION,TEST,STRESS

class ChessRules(unittest.TestCase):
    def test_perft(self):
        p=Position.from_fen()
        self.assertEqual([perft(p,i) for i in (1,2,3)],[20,400,8902])
        p=Position.from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
        self.assertEqual([perft(p,i) for i in (1,2,3)],[48,2039,97862])
    def test_fools_mate(self):
        g=Game()
        for m in ("f2f3","e7e5","g2g4","d8h4"):g.play(m)
        self.assertEqual(g.outcome(),"black")
    def test_stalemate(self):
        p=Position.from_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
        self.assertEqual(p.outcome(),"draw");self.assertFalse(p.in_check())
    def test_en_passant_and_pin(self):
        p=Position.from_fen("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1")
        q=p.play("e5d6");self.assertEqual(q.board[square("d5")],0)
        p=Position.from_fen("k3r3/8/8/3pP3/8/8/8/4K3 w - d6 0 1")
        self.assertNotIn(Move.parse("e5d6"),p.legal())
    def test_castling(self):
        p=Position.from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
        q=p.play("e1g1");self.assertEqual(q.board[square("f1")],ROOK);self.assertEqual(q.castle,"kq")
        p=Position.from_fen("r3kr1r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
        self.assertNotIn(Move.parse("e1g1"),p.legal())
    def test_promotion(self):
        p=Position.from_fen("7k/P7/8/8/8/8/8/7K w - - 0 1")
        self.assertEqual({m.promotion for m in p.legal() if m.src==square("a7")},{QUEEN,ROOK,BISHOP,KNIGHT})
        self.assertEqual(p.play("a7a8n").board[square("a8")],KNIGHT)
    def test_repetition_and_material(self):
        g=Game()
        for m in ("g1f3","g8f6","f3g1","f6g8")*2:g.play(m)
        self.assertEqual(g.outcome(),"draw")
        self.assertTrue(Position.from_fen("7k/8/8/8/8/8/8/K7 w - - 0 1").insufficient())
    def test_fen_roundtrip(self):
        self.assertEqual(Position.from_fen().fen(),START_FEN)
        self.assertEqual(Position.from_fen().play("e2e4").fen(),"rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1")
    def test_chess_model(self):
        p=endgame(5);moves,_,x=candidates(p)
        self.assertEqual(x.shape,(len(moves),FEATURES));self.assertTrue(np.isfinite(x).all())
        a=ChessDQN(seed=5);idx=a.act(x)
        self.assertIn(moves[idx],p.legal())
        for _ in range(32):a.remember(x[idx],1,x,False)
        self.assertTrue(np.isfinite(a.learn()))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"model.npz";a.save(path);q=ChessDQN.load(path)
            np.testing.assert_array_equal(a.net.forward(x)[0],q.net.forward(x)[0])
    def test_heldout_and_legal_trace(self):
        self.assertFalse(set(VALIDATION)&set(TEST));self.assertFalse(set(TEST)&set(STRESS))
        r=play_endgame(heuristic_move,123,"defensive",trace=True)
        p=Position.from_fen(r["fen"]);g=Game(p)
        for m in r["moves"]:g.play(m)
        self.assertEqual(p.turn,WHITE if r["side"]=="white" else BLACK)

if __name__=="__main__":unittest.main()

class ChessCurriculumTests(unittest.TestCase):
    def test_residual_and_search_legal(self):
        from rlsandbox.chess.endgame_v2 import actions,ResidualDQN,model_policy,DIM
        from rlsandbox.chess.policy_search import policy
        for seed in range(8):
            p=endgame(seed)
            m,x=actions(p)
            self.assertEqual(x.shape,(len(m),DIM))
            self.assertIn(model_policy(ResidualDQN(1))(p,np.random.default_rng(seed)),p.legal())
            self.assertIn(policy(np.zeros(DIM))(p,np.random.default_rng(seed)),p.legal())

    def test_chess_campaign_separation(self):
        from rlsandbox.chess.campaign import run
        from rlsandbox.chess.endgame_v2 import validate_splits
        with self.assertRaises(ValueError):validate_splits([100_001],[100_001],[100_002])
        with tempfile.TemporaryDirectory() as tmp:
            spec={"candidate_seeds":[1,2],"episodes_per_candidate":1,"max_episodes":1,"benchmark":{"validation":[2000010],"test":[2000011],"stress":[2000012]}}
            out=Path(tmp)/"campaign"
            with self.assertRaises(ValueError):run(out,spec)
            self.assertFalse(out.exists())
            spec["max_episodes"]=2;a=run(out,spec)
            self.assertIn("promotion",a)
            reports=[__import__("json").loads(p.read_text()) for p in out.glob("candidate-*/report.json")]
            self.assertEqual(sum(bool(r["final"]) for r in reports),1)
