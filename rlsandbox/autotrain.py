"""Budgeted multi-run search. Choose one candidate on validation and test it once."""
import argparse,json
from pathlib import Path
from .train import train
from .inspect_model import finalize

def sweep(output,episodes=8000,seeds=(7,19,31),shaping=(.10,),target=.90,eval_every=200):
    base=Path(output)
    base.mkdir(parents=True,exist_ok=False)
    candidates=[]
    for seed in seeds:
        for coefficient in shaping:
            run=base/f"seed-{seed}_shape-{coefficient:g}"
            report=train(run,episodes=episodes,eval_every=eval_every,seed=seed,shaping=coefficient,target=target,skip_final=True)
            best=max(report["history"],key=lambda x:(x["win_rate"],x["mean_return"]))
            candidates.append({"run":str(run),"seed":seed,"shaping":coefficient,"validation_win_rate":best["win_rate"],"validation_return":best["mean_return"]})
    winner=max(candidates,key=lambda c:(c["validation_win_rate"],c["validation_return"]))
    selection=dict(candidates=candidates,winner=winner,criterion="validation win rate, then mean raw return")
    (base/"selection.json").write_text(json.dumps(selection,indent=2))
    finalize(winner["run"])
    return selection

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",default="runs/sweep")
    p.add_argument("--episodes",type=int,default=8000)
    p.add_argument("--seeds",type=int,nargs="+",default=[7,19,31])
    p.add_argument("--shaping",type=float,nargs="+",default=[.10])
    p.add_argument("--target",type=float,default=.90)
    p.add_argument("--eval-every",type=int,default=200)
    args=p.parse_args()
    sweep(**vars(args))
