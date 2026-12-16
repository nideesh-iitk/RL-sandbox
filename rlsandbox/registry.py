"""Versioned policy bundles and conservative champion promotion."""
import argparse,json,hashlib,os,shutil
from pathlib import Path
from .agent import DQN
from .tasks import get_task,allowed_actions

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_json(path,value):
    path=Path(path);tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False));os.replace(tmp,path)

def load_bundle(path):
    path=Path(path)
    meta=json.loads((path/"policy.json").read_text())
    task=get_task(meta["task"])
    if meta["task_version"]!=task.version or sha(path/"weights.npz")!=meta["weights_sha256"]:
        raise ValueError("Bundle integrity or task version mismatch")
    model=DQN.load(path/"weights.npz")
    if model.obs_dim!=task.observation_dim or model.actions!=task.actions: raise ValueError("Bundle observation/action mismatch")
    policy=(lambda obs:model.act(obs,mask=allowed_actions(task,obs))) if meta["safety_filter"] else model.act
    return meta,policy

def create_bundle(registry,task_key,weights,safety_filter=False):
    task=get_task(task_key); weights=Path(weights)
    model=DQN.load(weights)
    if model.obs_dim!=task.observation_dim or model.actions!=task.actions: raise ValueError("Model incompatible with task")
    meta={"task":task.key,"task_version":task.version,"weights_sha256":sha(weights),"safety_filter":bool(safety_filter)}
    identity=hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()
    task_dir=Path(registry)/task.key
    path=task_dir/"bundles"/identity
    if not path.exists():
        path.mkdir(parents=True,exist_ok=False)
        shutil.copyfile(weights,path/"weights.npz");write_json(path/"policy.json",meta)
    load_bundle(path)
    return identity,path

def champion(registry,task_key):
    directory=Path(registry)/task_key
    pointer=directory/"champion.json"
    if not pointer.exists(): return None
    meta=json.loads(pointer.read_text())
    if len(meta["bundle_id"])!=64 or not all(c in "0123456789abcdef" for c in meta["bundle_id"]): raise ValueError("Invalid registry pointer")
    path=directory/"bundles"/meta["bundle_id"]
    load_bundle(path)
    return path

def seed(registry,task,weights,safety_filter=False):
    """Explicit first incumbent; does not claim benchmark superiority."""
    if champion(registry,task) is not None: raise ValueError("Champion already exists")
    identity,path=create_bundle(registry,task,weights,safety_filter)
    write_json(Path(registry)/task/"champion.json",{"bundle_id":identity,"reason":"explicit_initial_incumbent"})
    return path

def promote(registry,run):
    from .benchmark import Benchmark
    run=Path(run); report=json.loads((run/"final.json").read_text())
    if report.get("incumbent_projection"): raise ValueError("Cross-task comparison cannot promote this registry champion")
    task=report["task"]; manifest=Benchmark.from_dict(report["benchmark"])
    if manifest.task!=task or manifest.fingerprint!=report["benchmark_hash"]: raise ValueError("Invalid benchmark manifest")
    current=champion(registry,task)
    if current is None: raise ValueError("Seed an explicit initial champion before promotion")
    old,_=load_bundle(current)
    if report.get("incumbent_sha256")!=old["weights_sha256"] or report.get("incumbent_safety_filter",False)!=old["safety_filter"]:
        raise ValueError("Candidate was not evaluated against the current champion policy")
    if report["checkpoint_sha256"]!=sha(run/"best.npz"): raise ValueError("Candidate weights changed after finalization")
    task_dir=Path(registry)/task
    ledger=task_dir/"evaluated_benchmarks.json"
    evaluations=json.loads(ledger.read_text()) if ledger.exists() else {}
    new_seeds=set(manifest.test)|set(manifest.stress)
    if manifest.fingerprint in evaluations or any(new_seeds.intersection(entry.get("final_seeds",[])) for entry in evaluations.values()):
        raise ValueError("This benchmark overlaps previous registry final evaluations; use fresh seeds")
    gate=report["promotion"]
    evaluations[manifest.fingerprint]={"candidate":report["checkpoint_sha256"],"accepted":bool(gate["accepted"]),"final_seeds":sorted(new_seeds)}
    write_json(ledger,evaluations)
    if not gate["accepted"]: return {"promoted":False,"reason":"evaluation_gate_rejected","champion":current.name}
    identity,path=create_bundle(registry,task,run/"best.npz",report["config"]["safety_filter"])
    write_json(Path(registry)/task/"champion.json",{"bundle_id":identity,"reason":"paired_evaluation_gate","previous":current.name,"benchmark_hash":manifest.fingerprint})
    return {"promoted":True,"champion":identity,"previous":current.name}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="cmd",required=True)
    a=sub.add_parser("seed");a.add_argument("registry");a.add_argument("task");a.add_argument("weights");a.add_argument("--safety-filter",action="store_true")
    b=sub.add_parser("promote");b.add_argument("registry");b.add_argument("run")
    c=sub.add_parser("status");c.add_argument("registry");c.add_argument("task")
    args=p.parse_args()
    if args.cmd=="seed": print(seed(args.registry,args.task,args.weights,args.safety_filter))
    elif args.cmd=="promote": print(json.dumps(promote(args.registry,args.run),indent=2))
    else: print(champion(args.registry,args.task))
