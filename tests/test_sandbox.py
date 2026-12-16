import tempfile
import unittest
from pathlib import Path
import numpy as np
from rlsandbox.env import BeaconRun, ACTIONS
from rlsandbox.agent import DQN
from rlsandbox.evaluate import SPLITS, run_eval, greedy_policy, random_policy

class EnvironmentTests(unittest.TestCase):
    def test_determinism_and_reachability(self):
        for difficulty in ("easy","normal","hard"):
            for seed in range(30):
                a,b=BeaconRun(seed,difficulty),BeaconRun(seed,difficulty)
                self.assertEqual(a.render(),b.render())
                np.testing.assert_array_equal(a.observe(),b.observe())
                self.assertEqual(a.observe().shape,(a.obs_dim,))
                self.assertGreaterEqual(a.distance(a.start),3)
                self.assertLessEqual(a.distance(a.start),18)
                self.assertFalse(a.walls & a.traps)
    def test_wall_collision(self):
        e=BeaconRun(0); e.pos=(0,0)
        _,r,done,_=e.step(0)
        self.assertEqual(e.pos,(0,0))
        self.assertEqual(r,-.15)
        self.assertFalse(done)
    def test_terminal_rewards(self):
        for outcome in ("win","trap","timeout"):
            e=BeaconRun(0); e.pos=(3,3); e.walls=set(); e.traps=set(); e.goal=(0,0)
            if outcome=="win": e.goal=(3,4)
            elif outcome=="trap": e.traps={(3,4)}
            else: e.steps=e.max_steps-1
            _,r,done,info=e.step(1)
            self.assertTrue(done)
            self.assertEqual(info["outcome"],outcome)
            self.assertAlmostEqual(r,{"win":1,"trap":-1,"timeout":-.3}[outcome])
            with self.assertRaises(RuntimeError): e.step(1)
    def test_invalid_action(self):
        with self.assertRaises(ValueError): BeaconRun(0).step(99)

class AgentTests(unittest.TestCase):
    def test_update_and_roundtrip(self):
        agent=DQN(BeaconRun.obs_dim,4,seed=11)
        e=BeaconRun(0)
        x=e.observe()
        old=agent.net.p[-1].copy()
        for _ in range(64): agent.remember(x,2,1,x,True)
        loss=agent.learn()
        self.assertTrue(np.isfinite(loss))
        self.assertNotEqual(agent.net.p[-1][2],old[2])
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"model.npz"
            agent.save(p)
            restored=DQN.load(p)
            np.testing.assert_array_equal(agent.net.forward(x)[0],restored.net.forward(x)[0])
    def test_target_is_independent(self):
        model=DQN(BeaconRun.obs_dim,4)
        model.net.p[0][0,0]+=1
        self.assertNotEqual(model.net.p[0][0,0],model.target.p[0][0,0])
        model.sync()
        np.testing.assert_array_equal(model.net.p[0],model.target.p[0])

class EvalTests(unittest.TestCase):
    def test_splits_disjoint(self):
        keys=list(SPLITS)
        for i,s in enumerate(keys):
            self.assertTrue(all(seed>=1_000_000 for seed in SPLITS[s]))
            for t in keys[i+1:]: self.assertFalse(set(SPLITS[s]) & set(SPLITS[t]))
    def test_evaluation_accounting(self):
        results=run_eval(random_policy(),SPLITS["test"][:8],replay_count=2)
        self.assertAlmostEqual(results["win_rate"]+results["trap_rate"]+results["timeout_rate"],1)
        self.assertEqual(len(results["replays"]),2)
        self.assertEqual(results,run_eval(random_policy(),SPLITS["test"][:8],replay_count=2))
        self.assertTrue(0<=results["win_ci95"][0]<=results["win_rate"]<=results["win_ci95"][1]<=1)
    def test_eval_does_not_mutate_model(self):
        model=DQN(BeaconRun.obs_dim,4)
        before=[p.copy() for p in model.net.p]
        run_eval(model.act,SPLITS["validation"][:4])
        self.assertEqual(model.count,0)
        for a,b in zip(before,model.net.p): np.testing.assert_array_equal(a,b)

if __name__=="__main__": unittest.main()
