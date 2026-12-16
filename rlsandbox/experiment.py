"""Reusable, resumable RL experiments. Validation and final evaluation are separate commands."""
import argparse,json,os,time,hashlib
from pathlib import Path
from dataclasses import dataclass,asdict
import numpy as np
from .agent import DQN
from .tasks import get_task,TASKS,allowed_actions,path_potential,augment_beacon
from .benchmark import Benchmark,default_benchmark,evaluate,compare,paired_delta

@dataclass(frozen=True)
class Config:
    task: str="beacon"
    seed: int=7
    episodes: int=8000
    eval_every: int=200
    target: float=.90
    patience: int=3
    shaping: float=.1
    lr: float=.0005
    gamma: float=.97
    hidden: int=64
    capacity: int=20000
    batch: int=64
    update_every: int=2
    target_every: int=400
    warmup: int=256
    safety_filter: bool=False
    curriculum: bool=False
    shaping_mode: str="visible"
    symmetry_augmentation: bool=False
    robust_validation: bool=False
    interaction_budget: int|None=None
    epsilon_start: float=1.
    epsilon_end: float=.05
    epsilon_decay_fraction: float=.7
    hard_mix: float=0.
    def __post_init__(self):
        get_task(self.task)
        if not 0<=self.epsilon_end<=self.epsilon_start<=1 or not 0<self.epsilon_decay_fraction<=1 or not 0<=self.hard_mix<=1: raise ValueError("Invalid exploration or hard-map mix")
        if self.interaction_budget is not None and self.interaction_budget<1: raise ValueError("Interaction budget must be positive")
        if self.symmetry_augmentation and self.task not in ("beacon","beacon-memory"): raise ValueError("Rotation symmetry is unsupported for this task")
        if self.shaping_mode not in ("visible","path") or (self.shaping_mode=="path" and self.task not in ("beacon","beacon-memory")): raise ValueError("Unsupported shaping mode")
        if min(self.episodes,self.eval_every,self.patience,self.hidden,self.capacity,self.batch,self.update_every,self.target_every)<1 or self.warmup<0 or self.seed<0: raise ValueError("Invalid integer configuration")
        if self.batch>self.capacity or not 0<=self.target<=1 or not 0<self.gamma<=1 or self.lr<=0 or self.shaping<0 or not np.isfinite([self.target,self.gamma,self.lr,self.shaping]).all(): raise ValueError("Invalid learning configuration")

def atomic_json(path,value):
    path=Path(path); temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(value,indent=2,allow_nan=False))
    os.replace(temp,path)

def export_weights(path,weights):
    path=Path(path); temp=path.with_suffix(".tmp")
    with temp.open("wb") as f: np.savez_compressed(f,*weights)
    os.replace(temp,path)

def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def code_fingerprint():
    root=Path(__file__).parent
    h=hashlib.sha256()
    for name in ("agent.py","env.py","tasks.py","benchmark.py","experiment.py"):
        h.update(name.encode());h.update((root/name).read_bytes())
    return h.hexdigest()

def policy_for(task,model,config):
    return (lambda obs:model.act(obs,mask=allowed_actions(task,obs))) if config.safety_filter else model.act

def train(directory,config=None,benchmark=None,resume=False,pause_at=None,warm_start=None):
    directory=Path(directory)
    if resume:
        if config is not None or benchmark is not None or warm_start is not None: raise ValueError("Resume uses stored configuration and benchmark")
        if (directory/"final.json").exists(): raise ValueError("Finalized run cannot continue training")
        model,state=DQN.load_training(directory/"training.npz")
        config=Config(**state["config"]); benchmark=Benchmark.from_dict(state["benchmark"])
        if state.get("code_fingerprint",code_fingerprint())!=code_fingerprint(): raise ValueError("Training implementation changed; start a new experiment")
        if state.get("numpy_version",np.__version__)!=np.__version__: raise ValueError("NumPy version changed; exact resume not guaranteed")
        if state["status"]=="complete": raise ValueError("Run has already completed; start a new experiment")
        best_weights=state.pop("_best_weights")
        export_weights(directory/"best.npz",best_weights)
        rng=np.random.default_rng(); rng.bit_generator.state=state["sampler_rng"]
    else:
        config=config or Config()
        task=get_task(config.task); benchmark=benchmark or default_benchmark(task)
        if benchmark.task!=task.key or benchmark.task_version!=task.version: raise ValueError("Benchmark task mismatch")
        source_hash=None
        model=DQN(task.observation_dim,task.actions,config.seed,config.hidden,config.capacity)
        if warm_start is not None:
            source=Path(warm_start)
            if source.is_dir():
                from .registry import load_bundle
                meta,_=load_bundle(source)
                if meta["task"]!=task.key: raise ValueError("Warm-start task mismatch")
                source=source/"weights.npz"
            previous=DQN.load(source)
            if previous.obs_dim!=task.observation_dim or previous.actions!=task.actions or previous.hidden!=config.hidden: raise ValueError("Warm-start dimensions do not match config")
            # Reset optimizer/replay deliberately; full exact resume is a separate operation.
            model.net.p=[p.copy() for p in previous.net.p];model.sync()
            source_hash=digest(source)
        directory.mkdir(parents=True,exist_ok=False)
        rng=np.random.default_rng(config.seed)
        state=dict(config=asdict(config),warm_start_sha256=source_hash,code_fingerprint=code_fingerprint(),numpy_version=np.__version__,benchmark=benchmark.serialize(),benchmark_hash=benchmark.fingerprint,episode=0,steps=0,streak=0,history=[],best=None,status="running")
        best_weights=[p.copy() for p in model.net.p]
    task=get_task(config.task)
    if state["benchmark_hash"]!=benchmark.fingerprint or benchmark.task_version!=task.version: raise ValueError("Manifest mismatch")
    if pause_at is not None and not state["episode"]<pause_at<=config.episodes: raise ValueError("Pause boundary outside remaining budget")
    policy=policy_for(task,model,config)
    mask_fn=(lambda obs:allowed_actions(task,obs)) if config.safety_filter else None
    augment_fn=(lambda x,a,nx,rng:augment_beacon(task,x,a,nx,rng)) if config.symmetry_augmentation else None
    def check():
        nonlocal best_weights
        stats=evaluate(task,policy,benchmark.validation)
        point={k:v for k,v in stats.items() if k not in ("per_episode","replays")}
        point.update(episode=state["episode"],steps=state["steps"])
        if config.robust_validation:
            hard=evaluate(task,model.act if not config.safety_filter else policy,benchmark.validation,"hard")
            point["hard_win_rate"]=hard["win_rate"]
            point["hard_mean_return"]=hard["mean_return"]
            point["selection_score"]=min(point["win_rate"],hard["win_rate"])
        state["history"].append(point)
        criteria=lambda p:(p.get("selection_score",p["win_rate"]),p["win_rate"],p["mean_return"])
        if state["best"] is None or criteria(point)>criteria(state["best"]):
            state["best"]=point
            best_weights=[p.copy() for p in model.net.p]
        print(f'{task.key} episode {state["episode"]} steps {state["steps"]} validation {point["win_rate"]:.1%}',flush=True)
        return point
    def persist():
        state["sampler_rng"]=rng.bit_generator.state
        model.save_training(directory/"training.npz",state,best_weights)
        export_weights(directory/"best.npz",best_weights)
        atomic_json(directory/"progress.json",state)
    if not state["history"]:
        check(); persist()
    end=pause_at if pause_at is not None else config.episodes
    for episode in range(state["episode"]+1,end+1):
        difficulty="normal"
        if config.curriculum:
            fraction=episode/config.episodes
            # Ensure the schedule is reproducible on resume; no validation/test map enters training.
            if fraction<=.15: difficulty="easy"
            elif fraction>.65 and rng.random()<.25: difficulty="hard"
        if difficulty=="normal" and config.hard_mix and rng.random()<config.hard_mix: difficulty="hard"
        env=task.make(int(rng.integers(benchmark.train_low,benchmark.train_high)),difficulty)
        if config.interaction_budget is not None and config.interaction_budget-state["steps"]<env.max_steps:
            # Do not start an episode that could exceed the budget. Never truncate a game
            # or save an ambiguous mid-episode state.
            if state["history"][-1]["episode"]!=state["episode"]: check()
            state["status"]="complete";state["stop_reason"]="interaction_budget";persist();break
        potential=path_potential(task,env) if config.shaping_mode=="path" else task.potential
        obs=env.observe(); epsilon=max(config.epsilon_end,config.epsilon_start-(config.epsilon_start-config.epsilon_end)*(episode-1)/max(1,config.episodes*config.epsilon_decay_fraction))
        for _ in range(env.max_steps):
            a=model.act(obs,epsilon,mask=mask_fn(obs) if mask_fn else None)
            phi=potential(obs)
            nxt,r,done,_=env.step(a)
            phi_next=0. if done else potential(nxt)
            model.remember(obs,a,r+config.shaping*(config.gamma*phi_next-phi),nxt,done)
            state["steps"]+=1
            if state["steps"]>=config.warmup and state["steps"]%config.update_every==0: model.learn(batch=config.batch,gamma=config.gamma,lr=config.lr,mask_fn=mask_fn,augment_fn=augment_fn)
            if state["steps"]%config.target_every==0: model.sync()
            obs=nxt
            if done: break
        else: raise RuntimeError("Task failed to terminate")
        state["episode"]=episode
        scheduled=episode%config.eval_every==0 or episode==config.episodes
        if scheduled:
            result=check()
            state["streak"]=state["streak"]+1 if result.get("selection_score",result["win_rate"])>=config.target else 0
            if state["streak"]>=config.patience:
                state["status"]="complete"; state["stop_reason"]="validation_target"
            elif episode>=config.episodes:
                state["status"]="complete"; state["stop_reason"]="budget"
            persist()
        if state["status"]=="complete": break
    if state["status"]!="complete":
        state["status"]="paused"; persist()
    return state

def finalize(directory,baseline_checkpoint=None,minimum_gain=0.):
    if not np.isfinite(minimum_gain) or not -1<=minimum_gain<=1: raise ValueError("Invalid promotion margin")
    directory=Path(directory)
    if (directory/"final.json").exists(): raise FileExistsError("Run already finalized")
    _,state=DQN.load_training(directory/"training.npz")
    if state["status"]!="complete": raise ValueError("Complete training before finalizing")
    benchmark=Benchmark.from_dict(state["benchmark"])
    config=Config(**state["config"]); task=get_task(config.task)
    if benchmark.fingerprint!=state["benchmark_hash"] or benchmark.task_version!=task.version: raise ValueError("Manifest mismatch")
    export_weights(directory/"best.npz",state["_best_weights"])
    candidate=DQN.load(directory/"best.npz")
    incumbent_meta=None
    if baseline_checkpoint is not None:
        if Path(baseline_checkpoint).is_dir():
            from .registry import load_bundle
            incumbent_meta,incumbent=load_bundle(baseline_checkpoint)
            if incumbent_meta["task"]!=task.key: raise ValueError("Incompatible incumbent task")
        else:
            model=DQN.load(baseline_checkpoint)
            if model.obs_dim==task.observation_dim and model.actions==task.actions:
                incumbent=model.act
                projection=None
            elif task.key=="beacon-memory" and model.obs_dim==get_task("beacon").observation_dim and model.actions==task.actions:
                incumbent=lambda obs:model.act(obs[:model.obs_dim])
                projection="beacon-memory to beacon v1 prefix"
            else: raise ValueError("Incompatible incumbent")
            incumbent_meta={"weights_sha256":digest(baseline_checkpoint),"safety_filter":False,"projection":projection}
    else: incumbent=None
    report={"task":task.key,"code_fingerprint":state.get("code_fingerprint"),"benchmark":benchmark.serialize(),"benchmark_hash":benchmark.fingerprint,
            "checkpoint_sha256":digest(directory/"best.npz"),"best_validation":state["best"],"splits":{}}
    policy=policy_for(task,candidate,config)
    report["config"]=asdict(config)
    report["warm_start_sha256"]=state.get("warm_start_sha256")
    for name,difficulty in [("test","normal"),("stress","hard")]:
        results=compare(task,policy,getattr(benchmark,name),difficulty)
        if config.safety_filter:
            rng=np.random.default_rng(42)
            results["filtered_random"]=evaluate(task,lambda obs:int(rng.choice(np.flatnonzero(allowed_actions(task,obs)))),getattr(benchmark,name),difficulty)
            results["unfiltered_model"]=evaluate(task,candidate.act,getattr(benchmark,name),difficulty)
        if incumbent is not None: results["incumbent"]=evaluate(task,incumbent,getattr(benchmark,name),difficulty)
        paired=paired_delta(results["trained"],results["incumbent"] if incumbent is not None else results["heuristic"])
        report["splits"][name]={"results":results,"comparison":paired}
    # Conservative promotion gate; test improvement must clear a margin and stress must not regress.
    report["promotion"]={"against":"incumbent" if incumbent is not None else "heuristic","minimum_gain":minimum_gain,
        "accepted":bool(report["splits"]["test"]["comparison"]["paired_bootstrap_ci95"][0]>minimum_gain
            and report["splits"]["stress"]["comparison"]["delta_win_rate"]>=0)}
    if incumbent_meta is not None:
        report["incumbent_sha256"]=incumbent_meta["weights_sha256"]
        report["incumbent_safety_filter"]=incumbent_meta["safety_filter"]
        if incumbent_meta.get("projection"): report["incumbent_projection"]=incumbent_meta["projection"]
    atomic_json(directory/"final.json",report)
    for split,r in report["splits"].items():
        print(split, {k:round(v["win_rate"],3) for k,v in r["results"].items()},r["comparison"],flush=True)
    print("promotion",report["promotion"],flush=True)
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    new=sub.add_parser("train"); new.add_argument("directory"); new.add_argument("--task",choices=TASKS,default="beacon")
    for name,typ,default in [("episodes",int,8000),("seed",int,7),("eval_every",int,200),("target",float,.9),("patience",int,3),("shaping",float,.1),("lr",float,.0005),("hidden",int,64),("capacity",int,20000),("pause_at",int,None)]:
        new.add_argument("--"+name.replace("_","-"),type=typ,default=default)
    re=sub.add_parser("resume"); re.add_argument("directory"); re.add_argument("--pause-at",type=int)
    fin=sub.add_parser("finalize"); fin.add_argument("directory"); fin.add_argument("--incumbent"); fin.add_argument("--minimum-gain",type=float,default=0.)
    new.add_argument("--safety-filter",action="store_true"); new.add_argument("--curriculum",action="store_true"); new.add_argument("--shaping-mode",choices=["visible","path"],default="visible")
    new.add_argument("--benchmark",help="Path to a versioned benchmark JSON manifest"); new.add_argument("--warm-start"); new.add_argument("--epsilon-start",type=float,default=1.); new.add_argument("--epsilon-end",type=float,default=.05); new.add_argument("--epsilon-decay-fraction",type=float,default=.7); new.add_argument("--hard-mix",type=float,default=0.)
    new.add_argument("--symmetry-augmentation",action="store_true"); new.add_argument("--robust-validation",action="store_true"); new.add_argument("--interaction-budget",type=int)
    args=vars(p.parse_args()); command=args.pop("command"); directory=args.pop("directory")
    if command=="train":
        pause=args.pop("pause_at");warm=args.pop("warm_start");manifest=args.pop("benchmark")
        benchmark=Benchmark.from_dict(json.loads(Path(manifest).read_text())) if manifest else None
        train(directory,Config(**args),benchmark,pause_at=pause,warm_start=warm)
    elif command=="resume": train(directory,resume=True,**args)
    else: finalize(directory,args["incumbent"],args["minimum_gain"])

if __name__=="__main__": main()
