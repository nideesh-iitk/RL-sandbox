"""Bounded endgame DQN campaign; selection uses defensive validation only."""
import argparse,json
from pathlib import Path
from .endgame_v2 import train,finalize,validate_splits

def run(output,spec,incumbent=None):
    seeds=spec["candidate_seeds"];episodes=spec["episodes_per_candidate"];budget=spec["max_episodes"]
    if not seeds or len(set(seeds))!=len(seeds) or episodes<1 or len(seeds)*episodes>budget:raise ValueError("Invalid campaign budget or seeds")
    b=spec["benchmark"];validate_splits(b["validation"],b["test"],b["stress"])
    root=Path(output);root.mkdir(parents=True,exist_ok=False)
    (root/"spec.json").write_text(json.dumps(spec,indent=2))
    candidates=[]
    for seed in seeds:
        dest=root/f"candidate-{seed}";train(dest,episodes,seed,b["validation"],b["test"],b["stress"])
        r=json.loads((dest/"report.json").read_text())
        best=max(r["history"],key=lambda x:(x["win_rate"],-(x["mean_mate_turns"] or 999)))
        candidates.append({"run":dest.name,"best":best})
    selected=max(candidates,key=lambda c:(c["best"]["win_rate"],-(c["best"]["mean_mate_turns"] or 999)))
    (root/"selection.json").write_text(json.dumps({"candidates":candidates,"winner":selected,"criterion":"defensive validation win rate then average successful mate turns"},indent=2))
    report=finalize(root/selected["run"],incumbent)
    (root/"decision.json").write_text(json.dumps({"promotion":report["promotion"],"candidate":str(root/selected["run"]/"best.npz"),"preserved_incumbent":str(incumbent) if incumbent else None},indent=2))
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("spec");p.add_argument("output");p.add_argument("--incumbent");a=p.parse_args()
    run(a.output,json.loads(Path(a.spec).read_text()),a.incumbent)
