"""Train automatically, select by validation and report independent test performance."""
import argparse, json, time
from pathlib import Path
import numpy as np
from .env import BeaconRun
from .agent import DQN
from .evaluate import SPLITS,run_eval,random_policy,greedy_policy

def train(output, episodes=8000, eval_every=100, seed=7, target=.90, patience=3, shaping=.10, skip_final=False):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    if any((output / name).exists() for name in ("best.npz","latest.npz","report.json")):
        raise FileExistsError("Output already contains a run; choose a new directory.")
    if episodes<1 or eval_every<1 or patience<1 or not 0<=target<=1 or shaping<0: raise ValueError("Invalid training configuration")
    model=DQN(BeaconRun.obs_dim,BeaconRun.n_actions,seed)
    rng=np.random.default_rng(seed)
    history=[]
    best=(-1,float("-inf"))
    streak=steps=0
    begin=time.monotonic()
    validation=run_eval(model.act,SPLITS["validation"])
    def checkpoint(ep, metrics):
        nonlocal best
        row=dict(episode=ep,steps=steps,**{k:v for k,v in metrics.items() if k!="replays"})
        history.append(row)
        score=(metrics["win_rate"],metrics["mean_return"])
        model.save(output/"latest.npz")
        if score>best:
            best=score
            model.save(output/"best.npz")
        print(f"episode {ep:4d} | steps {steps:6d} | validation win {metrics['win_rate']:.1%} | return {metrics['mean_return']:.3f}",flush=True)
    checkpoint(0,validation)
    for ep in range(1,episodes+1):
        env=BeaconRun(int(rng.integers(0,1_000_000)))
        obs=env.observe()
        epsilon=max(.05,1-.95*(ep-1)/max(1,episodes*.7))
        while True:
            action=model.act(obs,epsilon)
            nxt,r,done,_=env.step(action)
            # Potential-based reward shaping using only visible goal displacement.
            # Terminal state potential is zero. Evals always use raw game rewards.
            phi=-float(np.abs(obs[:2]).sum())*BeaconRun.size
            phi_next=0.0 if done else -float(np.abs(nxt[:2]).sum())*BeaconRun.size
            model.remember(obs,action,r+shaping*(.97*phi_next-phi),nxt,done)
            steps+=1
            if steps>=256 and steps%2==0: model.learn(lr=.0005)
            if steps%400==0: model.sync()
            obs=nxt
            if done: break
        if ep%eval_every==0 or ep==episodes:
            v=run_eval(model.act,SPLITS["validation"])
            checkpoint(ep,v)
            streak=streak+1 if v["win_rate"]>=target else 0
            if streak>=patience: break
    chosen=DQN.load(output/"best.npz")
    evaluation={}
    for split,difficulty in ([] if skip_final else [("test","normal"),("stress","hard")]):
        evaluation[split]={}
        for name,policy in [("trained",chosen.act),("random",random_policy()),("greedy",greedy_policy)]:
            evaluation[split][name]=run_eval(policy,SPLITS[split],difficulty,replay_count=12 if name=="trained" else 0)
    report=dict(config=dict(seed=seed,shaping=shaping,learning_rate=.0005,update_frequency=2,episode_budget=episodes,eval_every=eval_every,target=target,patience=patience,training_seed_range=[0,999999],validation_seeds=list(SPLITS["validation"]),test_seeds=list(SPLITS["test"]),stress_seeds=list(SPLITS["stress"])),episodes_completed=ep,steps=steps,seconds=round(time.monotonic()-begin,2),stop_reason="validation_target" if streak>=patience else "budget",best_validation=best[0],history=history,evaluation=evaluation)
    (output/"report.json").write_text(json.dumps(report,indent=2))
    from .dashboard import build_dashboard
    if not skip_final: build_dashboard(report,output/"dashboard.html")
    print(json.dumps({s:{k:round(v["win_rate"],3) for k,v in g.items()} for s,g in evaluation.items()},indent=2))
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",default="runs/demo"); p.add_argument("--episodes",type=int,default=8000)
    p.add_argument("--eval-every",type=int,default=100); p.add_argument("--seed",type=int,default=7)
    p.add_argument("--target",type=float,default=.90); p.add_argument("--patience",type=int,default=3)
    p.add_argument("--shaping",type=float,default=.10); p.add_argument("--skip-final",action="store_true",help="Development run: validation only")
    args=p.parse_args()
    train(**vars(args))

if __name__=="__main__": main()
