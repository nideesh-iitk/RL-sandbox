"""Original Beacon Run game. All maps are generated deterministically from seeds."""
from collections import deque
import numpy as np

ACTIONS = ((-1,0),(0,1),(1,0),(0,-1))
NAMES = ("up","right","down","left")

class BeaconRun:
    size = 7
    max_steps = 40
    n_actions = 4
    obs_dim = 2 + 12 + 3*size*size
    def __init__(self, seed: int, difficulty="normal"):
        self.seed = int(seed)
        self.difficulty = difficulty
        self.reset()
    def reset(self):
        rng = np.random.default_rng(self.seed)
        cells = [(r,c) for r in range(self.size) for c in range(self.size)]
        if self.difficulty not in ("normal","hard","easy"):
            raise ValueError("Unknown difficulty")
        nw, nt = {"easy":(0,0),"normal":(5,4),"hard":(9,7)}[self.difficulty]
        while True:
            idx = rng.permutation(len(cells))
            self.start,self.goal = cells[idx[0]],cells[idx[1]]
            self.walls = {cells[i] for i in idx[2:2+nw]}
            self.traps = {cells[i] for i in idx[2+nw:2+nw+nt]}
            if 3 <= self.distance(self.start) <= 18:
                break
        self.pos = self.start
        self.steps = 0
        self.outcome = "playing"
        return self.observe()
    def distance(self, start):
        q = deque([(start,0)])
        seen = {start}
        while q:
            p,d = q.popleft()
            if p == self.goal: return d
            for dr,dc in ACTIONS:
                nxt=(p[0]+dr,p[1]+dc)
                if self.in_bounds(nxt) and nxt not in self.walls and nxt not in self.traps and nxt not in seen:
                    seen.add(nxt); q.append((nxt,d+1))
        return 999
    def in_bounds(self,p):
        return 0 <= p[0] < self.size and 0 <= p[1] < self.size
    def observe(self):
        r,c=self.pos
        features=[(self.goal[0]-r)/self.size,(self.goal[1]-c)/self.size]
        for dr,dc in ACTIONS:
            p=(r+dr,c+dc)
            features += [float(not self.in_bounds(p) or p in self.walls),float(p in self.traps),float(p == self.goal)]
        # Agent-centered visible map; out-of-bounds are walls. No shortest-path oracle.
        for dr in range(-3,4):
            for dc in range(-3,4):
                p=(r+dr,c+dc)
                features += [float(not self.in_bounds(p) or p in self.walls),float(p in self.traps),float(p == self.goal)]
        return np.asarray(features,dtype=np.float32)
    def step(self, action):
        if self.outcome != "playing": raise RuntimeError("Episode finished")
        if not isinstance(action,(int,np.integer)) or not 0 <= action < 4: raise ValueError("Invalid action")
        dr,dc=ACTIONS[action]
        p=(self.pos[0]+dr,self.pos[1]+dc)
        self.steps += 1
        reward=-0.035
        if not self.in_bounds(p) or p in self.walls:
            reward=-0.15
        else:
            self.pos=p
            if p in self.traps:
                reward=-1.0; self.outcome="trap"
            elif p == self.goal:
                reward=1.0; self.outcome="win"
        if self.outcome=="playing" and self.steps >= self.max_steps:
            self.outcome="timeout"
            reward=-0.3
        return self.observe(), reward, self.outcome != "playing", {"outcome":self.outcome}
    def render(self):
        return "\n".join("".join("@" if (r,c)==self.pos else "G" if (r,c)==self.goal else "#" if (r,c) in self.walls else "!" if (r,c) in self.traps else "." for c in range(self.size)) for r in range(self.size))
