"""Budgeted experiment campaigns from a JSON spec; final evaluation of one winner."""
import argparse,json,itertools
from pathlib import Path
from .experiment import Config,train,finalize,atomic_json
from .tasks import get_task
from .benchmark import Benchmark,default_benchmark

ALLOWED_GRID=("seed","shaping","lr","hidden","gamma","update_every","target_every","safety_filter","curriculum","shaping_mode","symmetry_augmentation","epsilon_start","epsilon_end","epsilon_decay_fraction","hard_mix")

def campaign(output,spec,incumbent=None,registry=None):
    base=Config(**spec.get("base",{}))
    grid=spec.get("grid",{})
    if set(grid)-set(ALLOWED_GRID): raise ValueError("Grid can vary only learning hyperparameters")
    if any(not isinstance(v,list) or not v for v in grid.values()): raise ValueError("Grid dimensions must be nonempty lists")
    candidates=[]
    for values in itertools.product(*(grid[k] for k in grid)):
        config=Config(**{**base.__dict__,**dict(zip(grid,values))})
        candidates.append(config)
    if len(set(candidates))!=len(candidates): raise ValueError("Duplicate candidate configurations")
    budget=spec["max_episodes"]
    if not isinstance(budget,int) or budget<sum(c.episodes for c in candidates): raise ValueError("Campaign exceeds total episode budget")
    task=get_task(base.task)
    max_steps=task.make(0,"normal").max_steps
    maximum_interactions=sum(min(c.episodes*max_steps,c.interaction_budget if c.interaction_budget is not None else c.episodes*max_steps) for c in candidates)
    if "max_interactions" in spec and (not isinstance(spec["max_interactions"],int) or maximum_interactions>spec["max_interactions"]): raise ValueError("Campaign exceeds total interaction budget")
    benchmark=Benchmark.from_dict(spec["benchmark"]) if "benchmark" in spec else default_benchmark(task)
    if registry is not None:
        from .registry import champion
        if incumbent is not None: raise ValueError("Use either incumbent or registry, not both")
        incumbent=champion(registry,base.task)
        if incumbent is None: raise ValueError("Seed the registry first")
        ledger=Path(registry)/base.task/"evaluated_benchmarks.json"
        if ledger.exists():
            previous=json.loads(ledger.read_text())
            new_seeds=set(benchmark.test)|set(benchmark.stress)
            if benchmark.fingerprint in previous or any(new_seeds.intersection(e.get("final_seeds",[])) for e in previous.values()):
                raise ValueError("Registry benchmark already used; supply fresh final seeds")
    warm_start=incumbent if spec.get("warm_start",False) else None
    if spec.get("warm_start",False) and incumbent is None: raise ValueError("Warm-start campaign requires an incumbent")
    directory=Path(output); directory.mkdir(parents=True,exist_ok=False)
    atomic_json(directory/"spec.json",{**spec,"benchmark":benchmark.serialize()})
    entries=[]
    for i,c in enumerate(candidates):
        name=f"candidate-{i:03d}"
        state=train(directory/name,c,benchmark,warm_start=warm_start)
        entries.append({"run":name,"config":c.__dict__,"best":state["best"],"episodes_completed":state["episode"],"steps":state["steps"]})
        atomic_json(directory/"candidates.json",entries)
    winner=max(entries,key=lambda x:(x["best"].get("selection_score",x["best"]["win_rate"]),x["best"]["win_rate"],x["best"]["mean_return"]))
    atomic_json(directory/"selection.json",{"winner":winner,"candidates":entries,"criterion":"minimum validation win rate across difficulties when robust validation enabled, then normal win rate and mean unshaped return","max_episodes":budget,
                                            "total_episodes":sum(e["episodes_completed"] for e in entries),"max_interactions":spec.get("max_interactions"),"total_interactions":sum(e["steps"] for e in entries)})
    report=finalize(directory/winner["run"],incumbent,spec.get("minimum_gain",0.))
    if registry is not None:
        from .registry import promote
        atomic_json(directory/"promotion.json",promote(registry,directory/winner["run"]))
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("spec"); p.add_argument("output"); p.add_argument("--incumbent"); p.add_argument("--registry")
    a=p.parse_args(); campaign(a.output,json.loads(Path(a.spec).read_text()),a.incumbent,a.registry)
