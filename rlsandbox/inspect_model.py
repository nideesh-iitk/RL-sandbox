"""Evaluate a frozen checkpoint on the fixed splits, or watch it play one map."""
import argparse,json,time
from pathlib import Path
from .agent import DQN
from .env import BeaconRun,NAMES
from .evaluate import run_eval,SPLITS,random_policy,greedy_policy
from .dashboard import build_dashboard

def finalize(run):
    directory=Path(run)
    path=directory/"report.json"
    report=json.loads(path.read_text())
    if report["evaluation"]:
        raise SystemExit("This run already has final evaluations; refusing to overwrite them.")
    if report["config"]["test_seeds"]!=list(SPLITS["test"]) or report["config"]["stress_seeds"]!=list(SPLITS["stress"]):
        raise SystemExit("Run uses a different benchmark version.")
    agent=DQN.load(directory/"best.npz")
    for split,difficulty in [("test","normal"),("stress","hard")]:
        report["evaluation"][split]={}
        for name,policy in [("trained",agent.act),("random",random_policy()),("greedy",greedy_policy)]:
            report["evaluation"][split][name]=run_eval(policy,SPLITS[split],difficulty,replay_count=12 if name=="trained" else 0)
    path.write_text(json.dumps(report,indent=2))
    build_dashboard(report,directory/"dashboard.html")
    for s,group in report["evaluation"].items():
        for p,m in group.items(): print(f"{s:7} {p:8} win={m['win_rate']:.1%}, return={m['mean_return']:.3f}")

def play(checkpoint,seed,difficulty,delay,human=False):
    env=BeaconRun(seed,difficulty)
    agent=None if human else DQN.load(checkpoint)
    total=0
    while env.outcome=="playing":
        print(f"\nStep {env.steps}\n{env.render()}",flush=True)
        if human:
            raw=input("w/a/s/d or q: ").lower().strip()
            if raw=="q": return
            if raw not in ("w","d","s","a"): continue
            a=("w","d","s","a").index(raw)
        else:
            a=agent.act(env.observe())
            print("Agent action:",NAMES[a]); time.sleep(delay)
        _,r,_,_=env.step(a); total+=r
    print(f"\n{env.render()}\n{env.outcome} | steps {env.steps} | reward {total:.3f}")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    f=sub.add_parser("finalize"); f.add_argument("run")
    p=sub.add_parser("play"); p.add_argument("--checkpoint",default="runs/candidate/best.npz"); p.add_argument("--seed",type=int,default=8123456); p.add_argument("--difficulty",choices=["easy","normal","hard"],default="normal"); p.add_argument("--delay",type=float,default=.2); p.add_argument("--human",action="store_true")
    args=parser.parse_args()
    if args.command=="finalize": finalize(args.run)
    else: play(args.checkpoint,args.seed,args.difficulty,args.delay,args.human)
