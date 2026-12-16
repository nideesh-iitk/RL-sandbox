import json,tempfile,unittest
from pathlib import Path
import numpy as np
from rlsandbox.tasks import get_task,TASKS,OrbitalCatch
from rlsandbox.benchmark import Benchmark,default_benchmark,evaluate,paired_delta
from rlsandbox.experiment import Config,train,finalize
from rlsandbox.agent import DQN

def small_bench(task):
    return Benchmark(task.key,task.version,"unit-test",0,100,(101,102),(103,104),(105,106))

class TasksTests(unittest.TestCase):
    def test_contract_seeded(self):
        for task in TASKS.values():
            for difficulty in ("normal","hard"):
                a=task.make(24,difficulty); b=task.make(24,difficulty)
                for step in range(a.max_steps):
                    x=a.observe(); self.assertEqual(x.shape,(task.observation_dim,))
                    np.testing.assert_array_equal(x,b.observe())
                    self.assertTrue(np.isfinite(x).all())
                    act=step%task.actions
                    aa=a.step(act); bb=b.step(act)
                    np.testing.assert_array_equal(aa[0],bb[0]); self.assertEqual(aa[1:],bb[1:])
                    if aa[2]: break
                self.assertTrue(aa[2])
                with self.assertRaises(RuntimeError): a.step(0)
    def test_orbital_landing(self):
        e=OrbitalCatch(5); e.pos=3; e.items=[(3,e.height-1,1)]
        _,r,d,_=e.step(1)
        self.assertEqual(e.caught,1); self.assertFalse(d); self.assertGreater(r,0)
        e.items=[(3,e.height-1,-1)]
        _,r,d,i=e.step(1)
        self.assertTrue(d); self.assertEqual(i["outcome"],"trap"); self.assertLess(r,0)
    def test_benchmark_manifest(self):
        task=get_task("beacon"); b=default_benchmark(task)
        self.assertEqual(b.fingerprint,Benchmark.from_dict(b.serialize()).fingerprint)
        with self.assertRaises(ValueError): Benchmark("beacon",1,"x",0,10,(1,),(11,),(12,))
        with self.assertRaises(ValueError): Benchmark("beacon",1,"x",0,10,(10,),(10,),(12,))
    def test_pairing(self):
        a={"per_episode":[{"seed":1,"outcome":"win"},{"seed":2,"outcome":"trap"}]}
        b={"per_episode":[{"seed":1,"outcome":"trap"},{"seed":2,"outcome":"trap"}]}
        self.assertEqual(paired_delta(a,b)["delta_win_rate"],.5)
        with self.assertRaises(ValueError): paired_delta(a,{"per_episode":b["per_episode"][::-1]})
    def test_eval_preserves_weights(self):
        t=get_task("orbital"); a=DQN(t.observation_dim,t.actions,capacity=64)
        before=[p.copy() for p in a.net.p]
        result=evaluate(t,a.act,(89,90),replay_count=1)
        self.assertEqual(sum(result["outcomes"].values()),2)
        self.assertEqual(len(result["replays"]),1)
        for x,y in zip(before,a.net.p): np.testing.assert_array_equal(x,y)

class ResumeTests(unittest.TestCase):
    def test_pause_resume_matches_uninterrupted(self):
        task=get_task("orbital")
        cfg=Config(task=task.key,episodes=6,eval_every=2,patience=100,capacity=64,batch=8,warmup=8,hidden=8,target_every=10)
        bench=small_bench(task)
        with tempfile.TemporaryDirectory() as tmp:
            a,b=Path(tmp)/"a",Path(tmp)/"b"
            full=train(a,cfg,bench)
            paused=train(b,cfg,bench,pause_at=3)
            self.assertEqual(paused["status"],"paused")
            self.assertEqual(paused["episode"],3)
            resumed=train(b,resume=True)
            self.assertEqual(full["history"],resumed["history"])
            self.assertEqual(full["steps"],resumed["steps"])
            x,xs=DQN.load_training(a/"training.npz"); y,ys=DQN.load_training(b/"training.npz")
            for px,py in zip(x.net.p,y.net.p): np.testing.assert_array_equal(px,py)
            for px,py in zip(x.net.m,y.net.m): np.testing.assert_array_equal(px,py)
            for px,py in zip(x.target.p,y.target.p): np.testing.assert_array_equal(px,py)
            for k in ("x","nx","a","r","done"): np.testing.assert_array_equal(getattr(x,k),getattr(y,k))
            self.assertEqual(x.rng.bit_generator.state,y.rng.bit_generator.state)
            report=finalize(b)
            self.assertEqual(report["benchmark_hash"],bench.fingerprint)
            self.assertIn("accepted",report["promotion"])
            with self.assertRaises(FileExistsError): finalize(b)
            with self.assertRaises(ValueError): train(b,resume=True)

if __name__=="__main__": unittest.main()

class CampaignTests(unittest.TestCase):
    def test_budget_and_one_finalist(self):
        from rlsandbox.campaign import campaign
        task=get_task("orbital")
        spec={"base":{"task":"orbital","episodes":1,"eval_every":1,"capacity":64,"hidden":8,"batch":8},
              "grid":{"seed":[1,2]},"max_episodes":1,"benchmark":small_bench(task).serialize()}
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/"campaign"
            with self.assertRaises(ValueError): campaign(output,spec)
            self.assertFalse(output.exists())
            spec["max_episodes"]=2
            campaign(output,spec)
            record=json.loads((output/"selection.json").read_text())
            self.assertEqual(len(record["candidates"]),2)
            self.assertEqual(len(list(output.glob("*/final.json"))),1)
            self.assertLessEqual(record["total_episodes"],2)

class RobustValidationTests(unittest.TestCase):
    def test_robust_checkpoint_scores(self):
        task=get_task("orbital")
        cfg=Config(task=task.key,episodes=2,eval_every=1,patience=100,capacity=64,batch=8,warmup=8,hidden=8,robust_validation=True)
        with tempfile.TemporaryDirectory() as tmp:
            state=train(Path(tmp)/"run",cfg,small_bench(task))
            for point in state["history"]:
                self.assertEqual(point["selection_score"],min(point["win_rate"],point["hard_win_rate"]))
            expected=max(state["history"],key=lambda p:(p["selection_score"],p["win_rate"],p["mean_return"]))
            self.assertEqual(state["best"],expected)

class InteractionBudgetTests(unittest.TestCase):
    def test_budget_is_hard_cap(self):
        task=get_task("orbital")
        cfg=Config(task=task.key,episodes=20,eval_every=20,patience=100,capacity=64,batch=8,warmup=8,hidden=8,interaction_budget=60)
        with tempfile.TemporaryDirectory() as tmp:
            state=train(Path(tmp)/"run",cfg,small_bench(task))
            self.assertLessEqual(state["steps"],60)
            self.assertEqual(state["status"],"complete")
            self.assertEqual(state["stop_reason"],"interaction_budget")
            self.assertEqual(state["history"][-1]["episode"],state["episode"])

class WarmStartTests(unittest.TestCase):
    def test_warm_start_init(self):
        task=get_task("orbital")
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); weights=root/"warm.npz"; source=DQN(task.observation_dim,task.actions,seed=5,hidden=8);source.save(weights)
            cfg=Config(task=task.key,episodes=1,eval_every=1,capacity=64,batch=8,hidden=8,interaction_budget=1)
            state=train(root/"run",cfg,small_bench(task),warm_start=weights)
            self.assertEqual(state["episode"],0);self.assertEqual(state["steps"],0)
            model,metadata=DQN.load_training(root/"run"/"training.npz")
            self.assertEqual(model.count,0);self.assertEqual(model.net.t,0)
            self.assertIsNotNone(metadata["warm_start_sha256"])
            for a,b in zip(model.net.p,source.net.p): np.testing.assert_array_equal(a,b)

    def test_registry_warmstart_campaign(self):
        from rlsandbox.campaign import campaign
        from rlsandbox.registry import seed,sha
        task=get_task("orbital")
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);weights=root/"initial.npz";DQN(task.observation_dim,task.actions,seed=2,hidden=8).save(weights)
            reg=root/"registry";seed(reg,task.key,weights)
            spec={"base":{"task":task.key,"episodes":1,"eval_every":1,"hidden":8,"capacity":64,"batch":8,"interaction_budget":45},
                  "grid":{"seed":[1,2]},"max_episodes":2,"max_interactions":90,"warm_start":True,"benchmark":small_bench(task).serialize()}
            out=root/"campaign";report=campaign(out,spec,registry=reg)
            self.assertEqual(report["warm_start_sha256"],sha(weights))
            self.assertEqual(report["incumbent_sha256"],sha(weights))
            self.assertTrue((out/"promotion.json").exists())
            with self.assertRaises(ValueError): campaign(root/"repeat",spec,registry=reg)
