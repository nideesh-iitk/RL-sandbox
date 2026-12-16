import tempfile,unittest,json
from pathlib import Path
from rlsandbox.registry import seed,champion,promote,load_bundle,sha
from rlsandbox.agent import DQN
from rlsandbox.tasks import get_task
from rlsandbox.benchmark import default_benchmark

class RegistryTests(unittest.TestCase):
    def test_rejection_stale_and_promotion(self):
        task=get_task("beacon")
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp); old=d/"old.npz"; DQN(task.observation_dim,task.actions,seed=1).save(old)
            run=d/"run";run.mkdir(); newer=run/"best.npz"; DQN(task.observation_dim,task.actions,seed=2).save(newer)
            registry=d/"registry"; first=seed(registry,task.key,old)
            with self.assertRaises(ValueError): seed(registry,task.key,old)
            benchmark=default_benchmark(task)
            report={"task":task.key,"benchmark":benchmark.serialize(),"benchmark_hash":benchmark.fingerprint,"checkpoint_sha256":sha(newer),
                    "incumbent_sha256":sha(old),"incumbent_safety_filter":False,"config":{"safety_filter":True},"promotion":{"accepted":False}}
            path=run/"final.json";path.write_text(json.dumps(report))
            self.assertFalse(promote(registry,run)["promoted"]);self.assertEqual(champion(registry,task.key),first)
            report["incumbent_sha256"]="stale";path.write_text(json.dumps(report))
            with self.assertRaises(ValueError): promote(registry,run)
            report["incumbent_sha256"]=sha(old);report["promotion"]["accepted"]=True;path.write_text(json.dumps(report))
            with self.assertRaises(ValueError): promote(registry,run)
            from dataclasses import replace
            fresh=replace(benchmark,version="synthetic-fresh",test=tuple(x+9000 for x in benchmark.test),stress=tuple(x+9000 for x in benchmark.stress))
            report["benchmark"]=fresh.serialize();report["benchmark_hash"]=fresh.fingerprint;path.write_text(json.dumps(report))
            result=promote(registry,run);self.assertTrue(result["promoted"])
            meta,_=load_bundle(champion(registry,task.key));self.assertTrue(meta["safety_filter"])
            self.assertEqual(meta["weights_sha256"],sha(newer));self.assertTrue(first.exists())
