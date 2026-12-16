"""Immutable benchmark manifests and game-agnostic evaluation."""
from dataclasses import dataclass, asdict
from collections import Counter
import json, hashlib, math
from pathlib import Path
import numpy as np

@dataclass(frozen=True)
class Benchmark:
    task: str
    task_version: int
    version: str
    train_low: int
    train_high: int # exclusive
    validation: tuple[int,...]
    test: tuple[int,...]
    stress: tuple[int,...]
    def __post_init__(self):
        splits=(self.validation,self.test,self.stress)
        if self.train_low>=self.train_high or self.train_low<0: raise ValueError("Invalid training range")
        for s in splits:
            if not s or len(s)!=len(set(s)) or any(x<0 or self.train_low<=x<self.train_high for x in s):
                raise ValueError("Empty, duplicate or overlapping evaluation seeds")
        if sum(map(len,splits))!=len(set().union(*splits)): raise ValueError("Overlapping evaluation splits")
    def serialize(self): return asdict(self)
    @property
    def fingerprint(self):
        return hashlib.sha256(json.dumps(self.serialize(),sort_keys=True,separators=(",",":")).encode()).hexdigest()
    @classmethod
    def from_dict(cls,d):
        return cls(**{**d,**{key:tuple(d[key]) for key in ("validation","test","stress")}})

def default_benchmark(task):
    # New benchmark generation after v0.1. Different games have independent manifests.
    offset={"beacon":10_000_000,"orbital":20_000_000,"beacon-memory":40_000_000}[task.key]
    return Benchmark(task.key,task.version,"v0.2",0,1_000_000,tuple(range(offset,offset+96)),tuple(range(offset+1000,offset+1256)),tuple(range(offset+2000,offset+2256)))

def wilson(wins,n):
    p=wins/n; z=1.96; den=1+z*z/n
    c=(p+z*z/(2*n))/den; h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [max(0,c-h),min(1,c+h)]

def evaluate(task,policy,seeds,difficulty="normal",replay_count=0):
    if not seeds: raise ValueError("No evaluation seeds")
    outcomes=Counter(); episodes=[]; replays=[]
    for i,seed in enumerate(seeds):
        env=task.make(seed,difficulty)
        obs=env.observe(); total=0.; frames=[env.render()] if i<replay_count else None
        for steps in range(1,env.max_steps+1):
            action=policy(obs)
            obs,reward,done,info=env.step(action)
            total+=reward
            if frames is not None: frames.append(env.render())
            if done: break
        else: raise RuntimeError("Task failed to terminate inside max_steps")
        outcome=info["outcome"]
        outcomes[outcome]+=1
        episodes.append({"seed":seed,"outcome":outcome,"return":total,"steps":steps})
        if frames is not None: replays.append({"seed":seed,"outcome":outcome,"frames":frames,"return":total})
    n=len(episodes); wins=outcomes["win"]
    return {"episodes":n,"wins":wins,"win_rate":wins/n,"win_ci95":wilson(wins,n),"outcomes":dict(outcomes),
            "mean_return":float(np.mean([x["return"] for x in episodes])),"mean_steps":float(np.mean([x["steps"] for x in episodes])),
            "per_episode":episodes,"replays":replays}

def compare(task,policy,seeds,difficulty="normal"):
    rng=np.random.default_rng(42)
    return {name:evaluate(task,p,seeds,difficulty,8 if name=="trained" else 0)
            for name,p in (("trained",policy),("random",lambda obs:int(rng.integers(task.actions))),("heuristic",task.heuristic))}

def paired_delta(candidate,baseline,seed=1234,resamples=2000):
    """Paired bootstrap interval across common maps, not independent training seeds."""
    a,b=candidate["per_episode"],baseline["per_episode"]
    if [x["seed"] for x in a]!=[x["seed"] for x in b]: raise ValueError("Unpaired eval sets")
    diff=np.array([int(x["outcome"]=="win")-int(y["outcome"]=="win") for x,y in zip(a,b)],dtype=float)
    rng=np.random.default_rng(seed)
    estimates=diff[rng.integers(len(diff),size=(resamples,len(diff)))].mean(axis=1)
    return {"delta_win_rate":float(diff.mean()),"paired_bootstrap_ci95":np.quantile(estimates,[.025,.975]).tolist()}
