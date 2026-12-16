"""Budgeted experiment campaigns from a JSON spec; final evaluation of one winner."""
import argparse,json,itertools
from pathlib import Path
from .experiment import Config,train,finalize,atomic_json
from .tasks import get_task
from .benchmark import Benchmark,default_benchmark

ALLOWED_GRID=("seed","shaping","lr","hidden","gamma","update_every","target_every","safety_filter","curriculum","shaping_mode")

def campaign(output,spec,incumbent=None):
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
    benchmark=Benchmark.from_dict(spec["benchmark"]) if "benchmark" in spec else default_benchmark(task)
    directory=Path(output); directory.mkdir(parents=True,exist_ok=False)
    atomic_json(directory/"spec.json",{**spec,"benchmark":benchmark.serialize()})
    entries=[]
    for i,c in enumerate(candidates):
        name=f"candidate-{i:03d}"
        state=train(directory/name,c,benchmark)
        entries.append({"run":name,"config":c.__dict__,"best":state["best"],"episodes_completed":state["episode"],"steps":state["steps"]})
        atomic_json(directory/"candidates.json",entries)
    winner=max(entries,key=lambda x:(x["best"]["win_rate"],x["best"]["mean_return"]))
    atomic_json(directory/"selection.json",{"winner":winner,"candidates":entries,"criterion":"validation win rate then mean unshaped return","max_episodes":budget,
                                            "total_episodes":sum(e["episodes_completed"] for e in entries)})
    return finalize(directory/winner["run"],incumbent,spec.get("minimum_gain",0.))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("spec"); p.add_argument("output"); p.add_argument("--incumbent")
    a=p.parse_args(); campaign(a.output,json.loads(Path(a.spec).read_text()),a.incumbent)
