"""Re-evaluate a frozen inference artifact against an explicit benchmark manifest.

This is reproducibility verification, not a new untouched final evaluation.
"""
import argparse,json
from pathlib import Path
from .agent import DQN
from .benchmark import Benchmark,compare
from .tasks import get_task,allowed_actions

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint");p.add_argument("manifest");p.add_argument("--safety-filter",action="store_true")
    p.add_argument("--split",choices=["test","stress","validation"],default="test")
    a=p.parse_args();b=Benchmark.from_dict(json.loads(Path(a.manifest).read_text()))
    task=get_task(b.task)
    if b.task_version!=task.version: raise ValueError("Task version mismatch")
    model=DQN.load(a.checkpoint)
    if model.obs_dim!=task.observation_dim or model.actions!=task.actions: raise ValueError("Incompatible checkpoint")
    policy=(lambda obs:model.act(obs,mask=allowed_actions(task,obs))) if a.safety_filter else model.act
    results=compare(task,policy,getattr(b,a.split),"hard" if a.split=="stress" else "normal")
    print(json.dumps({name:{"wins":m["wins"],"episodes":m["episodes"],"win_rate":m["win_rate"],"mean_return":m["mean_return"]} for name,m in results.items()},indent=2))
if __name__=="__main__": main()
