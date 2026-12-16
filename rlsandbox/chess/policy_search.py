"""Reward-driven evolutionary policy search for KQK; no move labels or solver."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from .endgame_v2 import actions,prior,DIM
from .experiment import play_endgame,evaluate
from .rules import *
VAL=tuple(range(800_000,800_048))
TEST=tuple(range(900_000,900_128))
STRESS=tuple(range(1_000_000,1_000_128))
# Select meaningful geometric features rather than move-specific lookups.
ACTIVE=np.array([6,7,9,10,26,27,29,30,31,40,41,42,43,44,45,46,47,48,49])

def policy(weights):
    weights=np.asarray(weights,np.float32)
    def move(p,rng):
        m,x=actions(p)
        if x[:,12].any():return m[int(np.argmax(x[:,12]))]
        safe=np.flatnonzero((x[:,13]==0)&(x[:,28]==0)&(x[:,32]==0))
        if not len(safe):safe=np.arange(len(x))
        return m[int(safe[np.argmax(prior(x)[safe]+x[safe]@weights)])]
    return move

def score(records):
    # Win dominates; efficient checkmates break ties, draws and timeouts receive no win credit.
    return float(np.mean([1-.005*r["turns"] if r["outcome"]=="win" else -.25 for r in records]))

def train(out,generations=12,population=5,seed=23):
    if generations<1 or population<2:raise ValueError("Invalid search budget")
    out=Path(out);out.mkdir(parents=True,exist_ok=False);rng=np.random.default_rng(seed)
    champion=np.zeros(DIM,np.float32);best=champion.copy();best_score=(-1,-999);history=[];games=0
    def validate(gen):
        nonlocal best,best_score
        z=evaluate(policy(champion),VAL,"defensive")
        row={k:v for k,v in z.items() if k!="games_data"};row.update(generation=gen,training_games=games)
        history.append(row);criterion=(z["win_rate"],-(z["mean_mate_turns"] or 999))
        if criterion>best_score:best=champion.copy();best_score=criterion;np.savez_compressed(out/"best.npz",weights=best)
        print("generation",gen,"training games",games,"validation",z["win_rate"],flush=True)
    validate(0)
    for gen in range(1,generations+1):
        seeds=tuple(map(int,rng.choice(100_000,24,replace=False)))
        strengths=["defensive" if i%2 else "random" for i in range(len(seeds))]
        variants=[champion.copy()]
        for _ in range(population-1):
            w=champion.copy()
            w[ACTIVE]+=rng.normal(0,.18*(1-.6*gen/generations),size=len(ACTIVE)).astype(np.float32)
            variants.append(w)
        candidates=[]
        for w in variants:
            p=policy(w);records=[play_endgame(p,s,d) for s,d in zip(seeds,strengths)]
            candidates.append((score(records),w));games+=len(records)
        champion=max(candidates,key=lambda t:t[0])[1]
        if gen%2==0 or gen==generations:validate(gen)
    np.savez_compressed(out/"latest.npz",weights=champion)
    (out/"report.json").write_text(json.dumps({"task":"chess-kqk-policy-search","generations":generations,"population":population,"seed":seed,"training_games":games,"history":history,"validation_seeds":list(VAL),"test_seeds":list(TEST),"stress_seeds":list(STRESS),"final":{}},indent=2))

def finalize(out):
    out=Path(out);p=out/"report.json";r=json.loads(p.read_text())
    if r["final"]:raise ValueError("Already finalized")
    if r["test_seeds"]!=list(TEST) or r["stress_seeds"]!=list(STRESS):raise ValueError("Benchmark mismatch")
    with np.load(out/"best.npz",allow_pickle=False) as file:w=file["weights"]
    for split,seeds,d in (("test",TEST,"random"),("stress",STRESS,"defensive")):
        r["final"][split]={name:evaluate(f,seeds,d) for name,f in (("trained",policy(w)),("prior",policy(np.zeros(DIM,np.float32))))}
        print(split,{k:v["win_rate"] for k,v in r["final"][split].items()},flush=True)
    r["checkpoint_sha256"]=hashlib.sha256((out/"best.npz").read_bytes()).hexdigest();p.write_text(json.dumps(r,indent=2));return r

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output");p.add_argument("--generations",type=int,default=12);p.add_argument("--population",type=int,default=5);p.add_argument("--seed",type=int,default=23);p.add_argument("--finalize",action="store_true");a=p.parse_args()
    if a.finalize:finalize(a.output)
    else:train(a.output,a.generations,a.population,a.seed)
