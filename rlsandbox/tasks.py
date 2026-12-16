"""Versioned task adapters. New games implement this contract, not a new trainer."""
from dataclasses import dataclass
from typing import Callable, Protocol
import numpy as np
from .env import BeaconRun
from .evaluate import greedy_policy

class Environment(Protocol):
    max_steps: int
    def observe(self) -> np.ndarray: ...
    def step(self, action: int) -> tuple: ...
    def render(self) -> str: ...

@dataclass(frozen=True)
class Task:
    key: str
    version: int
    observation_dim: int
    actions: int
    make: Callable[[int,str],Environment]
    heuristic: Callable[[np.ndarray],int]
    potential: Callable[[np.ndarray],float]
    action_names: tuple[str,...]

class OrbitalCatch:
    """Intercept falling supplies before they land; avoid incoming debris."""
    width=7
    height=5
    max_steps=45
    n_actions=3
    # Position, collected fraction, time left; grid of supplies and debris.
    obs_dim=3+2*width*height
    def __init__(self,seed,difficulty="normal"):
        if difficulty not in ("easy","normal","hard"): raise ValueError("Unknown difficulty")
        self.seed=int(seed); self.difficulty=difficulty
        rng=np.random.default_rng(seed)
        self.pos=int(rng.integers(self.width)); self.steps=0; self.caught=0; self.outcome="playing"
        self.target=5 if difficulty=="hard" else 4
        # Generate the entire schedule independently of the player's actions.
        self.schedule={}
        for t in range(1,self.max_steps-self.height+2,3):
            col=int(rng.integers(self.width))
            items=[(col,0,1)]
            if difficulty!="easy" and rng.random() < (.95 if difficulty=="hard" else .65):
                other=int(rng.choice([c for c in range(self.width) if c!=col]))
                items.append((other,0,-1))
            self.schedule[t]=items
        self.items=[]
    def observe(self):
        arr=np.zeros((self.height,self.width,2),np.float32)
        for col,row,kind in self.items: arr[row,col,0 if kind==1 else 1]=1
        return np.concatenate((np.array([self.pos/(self.width-1),self.caught/self.target,1-self.steps/self.max_steps],dtype=np.float32),arr.ravel()))
    def step(self,action):
        if self.outcome!="playing": raise RuntimeError("Episode finished")
        if not isinstance(action,(int,np.integer)) or not 0<=action<3: raise ValueError("Invalid action")
        self.pos=int(np.clip(self.pos+action-1,0,self.width-1))
        self.steps+=1
        reward=-.01
        # Moving occurs before landing. A landing on the same column is a catch.
        remaining=[]
        for col,row,kind in self.items:
            row+=1
            if row>=self.height:
                if col==self.pos:
                    if kind==-1: self.outcome="trap"; reward-=1.
                    else: self.caught+=1; reward+=.25
                elif kind==1: reward-=.03
            else: remaining.append((col,row,kind))
        self.items=remaining+self.schedule.get(self.steps,[])
        if self.outcome=="playing" and self.caught>=self.target:
            self.outcome="win"; reward+=1
        elif self.outcome=="playing" and self.steps>=self.max_steps:
            self.outcome="timeout"; reward-=.3
        return self.observe(),float(reward),self.outcome!="playing",{"outcome":self.outcome}
    def render(self):
        grid=[["." for _ in range(self.width)] for _ in range(self.height)]
        for c,r,k in self.items: grid[r][c]="+" if k==1 else "!"
        return "\n".join("".join(row) for row in grid)+"\n"+"".join("@" if c==self.pos else "." for c in range(self.width))+f"   {self.caught}/{self.target}"

def orbital_heuristic(obs):
    pos=round(float(obs[0])*(OrbitalCatch.width-1))
    grid=obs[3:].reshape(OrbitalCatch.height,OrbitalCatch.width,2)
    choices=np.clip(pos+np.array([-1,0,1]),0,OrbitalCatch.width-1)
    # Target the lowest visible reachable supply; avoid debris due to land immediately.
    target=pos
    supplies=np.argwhere(grid[:,:,0]>0)
    for row,col in sorted(supplies,key=lambda rc:-rc[0]):
        if abs(int(col)-pos)<=OrbitalCatch.height-int(row):
            target=int(col); break
    score=-np.abs(choices-target).astype(float)-.01*np.abs(choices-pos)
    score-=10*grid[-1,choices,1]
    return int(np.argmax(score))

def beacon_potential(obs):
    return -float(np.abs(obs[:2]).sum())*BeaconRun.size

TASKS={
 "beacon":Task("beacon",1,BeaconRun.obs_dim,4,BeaconRun,greedy_policy,beacon_potential,("up","right","down","left")),
 "orbital":Task("orbital",1,OrbitalCatch.obs_dim,3,OrbitalCatch,orbital_heuristic,lambda obs: float(obs[1]),("left","stay","right")),
}

def get_task(key):
    if key not in TASKS: raise ValueError(f"Unknown task: {key}; available: {', '.join(TASKS)}")
    return TASKS[key]


def action_mask(task,obs):
    """Visible, immediate game constraints only; no path oracle or future RNG."""
    if task.key=="beacon":
        obs=np.asarray(obs)
        features=obs[...,2:14].reshape(*obs.shape[:-1],4,3)
        return ~(features[...,:2]>0).any(axis=-1)
    if task.key=="orbital":
        obs=np.asarray(obs)
        pos=np.rint(obs[...,0]*(OrbitalCatch.width-1)).astype(int)
        grid=obs[...,3:].reshape(*obs.shape[:-1],OrbitalCatch.height,OrbitalCatch.width,2)
        choices=np.clip(pos[...,None]+np.array([-1,0,1]),0,OrbitalCatch.width-1)
        return np.take_along_axis(grid[...,-1,:,1],choices,axis=-1)==0
    raise ValueError("No action filter for task")

def allowed_actions(task,obs):
    mask=action_mask(task,obs)
    return np.where(mask.any(axis=-1,keepdims=True),mask,True)


def path_potential(task,env):
    """Training-only dense distance potential. Never exposed in inference observation."""
    if task.key!="beacon": raise ValueError("Path shaping is defined only for Beacon Run")
    from collections import deque
    distances={env.goal:0}; queue=deque([env.goal])
    while queue:
        r,c=queue.popleft()
        for dr,dc in ((-1,0),(1,0),(0,-1),(0,1)):
            p=(r+dr,c+dc)
            if env.in_bounds(p) and p not in env.walls and p not in env.traps and p not in distances:
                distances[p]=distances[(r,c)]+1; queue.append(p)
    return lambda obs:-float(distances.get(env.pos,env.size*env.size))
