"""Frozen evaluation splits; these seeds never enter the training sampler."""
from collections import Counter
from typing import Callable
import math
import numpy as np
from .env import BeaconRun

SPLITS={"validation": tuple(range(1_000_000,1_000_064)),
        "test": tuple(range(4_000_000,4_000_128)),
        "stress": tuple(range(5_000_000,5_000_128))}

def run_eval(policy, seeds, difficulty="normal", replay_count=0, env_factory=BeaconRun):
    outcomes=Counter()
    returns=[]; lengths=[]; efficiencies=[]; replays=[]
    for i,seed in enumerate(seeds):
        env=env_factory(seed,difficulty)
        start_distance=env.distance(env.start)
        state=env.observe()
        trace=[list(env.pos)]
        total=0
        while True:
            action=policy(state)
            state,reward,done,info=env.step(action)
            trace.append(list(env.pos))
            total+=reward
            if done: break
        outcomes[info["outcome"]]+=1
        returns.append(total)
        lengths.append(env.steps)
        if env.outcome=="win": efficiencies.append(start_distance/env.steps)
        if i<replay_count:
            replays.append(dict(seed=seed,size=env.size,start=env.start,goal=env.goal,walls=sorted(env.walls),traps=sorted(env.traps),trace=trace,outcome=env.outcome, episode_return=round(total,3)))
    n=len(returns)
    p=outcomes["win"]/n
    z=1.96; den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return dict(episodes=n,wins=outcomes["win"],win_rate=p,win_ci95=[max(0,center-half),min(1,center+half)],trap_rate=outcomes["trap"]/n,timeout_rate=outcomes["timeout"]/n,mean_return=float(np.mean(returns)),mean_steps=float(np.mean(lengths)),mean_winning_efficiency=float(np.mean(efficiencies)) if efficiencies else None,replays=replays)

def random_policy(seed=42):
    rng=np.random.default_rng(seed)
    return lambda obs: int(rng.integers(4))

def greedy_policy(obs):
    # Visible immediate hazards and relative goal only; no shortest-path search.
    dr,dc=obs[:2]
    scores=np.array([-dr,dc,dr,-dc])
    for a in range(4):
        wall,trap,goal=obs[2+3*a:5+3*a]
        scores[a]+=3*goal-10*(wall+trap)
    return int(np.argmax(scores))
