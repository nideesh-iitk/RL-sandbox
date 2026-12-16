"""KQK curriculum with an explicit confinement prior and learned residual Q values."""
import argparse,json,hashlib
from pathlib import Path
from collections import deque
import numpy as np
from .rules import *
from .learn import features,defender_move,random_move,distance,edge
from .experiment import endgame,play_endgame,evaluate,MAX_TURNS,winner
from ..agent import Network

DIM=50
VAL=tuple(range(500_000,500_048))
TEST=tuple(range(600_000,600_128))
STRESS=tuple(range(700_000,700_128))

def enhanced(p,side):
    x=features(p,side);b=p.board;k=b.index(side*KING);d=b.index(-side*KING)
    q=next((i for i,v in enumerate(b) if v==side*QUEEN),None)
    if q is None: extra=[1.,0.,0.,0.,0.,0.,0.,0.,0.,0.]
    else:
        df=d%8-q%8;dr=d//8-q//8
        width=(q%8 if df<0 else 7-q%8) if df else 7
        height=(q//8 if dr<0 else 7-q//8) if dr else 7
        area=max(1,width)*max(1,height)/49
        extra=[area,abs(df)/7,abs(dr)/7,(k%8-d%8)/7,(k//8-d//8)/7,
                (q%8-d%8)/7,(q//8-d//8)/7,float(df==0 or dr==0),
                float(distance(q,d)==2 and min(abs(df),abs(dr))==1),float(edge(d)==0)]
    return np.concatenate([x,np.asarray(extra,np.float32)])

def actions(p):
    moves=p.legal();x=np.stack([enhanced(p.push(m),p.turn) for m in moves]) if moves else np.empty((0,DIM),np.float32)
    return moves,x

def prior(x):
    # The prior is part of the deployed policy and is evaluated separately.
    # Confinement, then supporting king; avoid draw by stalemate or queen loss.
    return .9*x[:,0]-1.2*x[:,40]-.85*x[:,6]-.15*x[:,7]-.08*x[:,47]+.03*x[:,48]+2*x[:,12]-2*x[:,13]-1.5*x[:,28]-1.8*x[:,32]-2*(1-x[:,25])

def prior_policy(p,rng):
    m,x=actions(p);return m[int(np.argmax(prior(x)))]

class ResidualDQN:
    def __init__(self,seed=7,hidden=64):
        self.rng=np.random.default_rng(seed);self.net=Network(DIM,1,hidden,self.rng)
        self.net.p[2].fill(0); self.net.p[3].fill(0)
        self.target=Network(DIM,1,hidden,self.rng);self.sync()
        self.replay=deque(maxlen=24000)
        self.hidden=hidden
    def sync(self):self.target.p=[p.copy() for p in self.net.p]
    def value(self,x,target=False):return prior(x)+(self.target if target else self.net).forward(x)[0][:,0]
    def choose(self,x,epsilon=0):
        # Mate in one and known stalemate/queen hang are encoded with exact legal king mobility.
        if x[:,12].any():return int(np.argmax(x[:,12]))
        safe=np.flatnonzero((x[:,13]==0)&(x[:,28]==0)&(x[:,32]==0))
        if not len(safe):safe=np.arange(len(x))
        if epsilon and self.rng.random()<epsilon:return int(self.rng.choice(safe))
        return int(safe[np.argmax(self.value(x)[safe])])
    def learn(self,batch=32):
        if len(self.replay)<batch:return
        # Uniform replay of stored reward-bearing transitions.
        ids=self.rng.choice(len(self.replay),batch,replace=False)
        samples=[self.replay[int(i)] for i in ids]
        x=np.stack([s[0] for s in samples]);target=np.asarray([s[1] for s in samples],np.float32)
        sizes=[len(s[2]) if not s[3] else 0 for s in samples]
        if sum(sizes):
            nx=np.concatenate([s[2] for s,n in zip(samples,sizes) if n]);q=self.value(nx);qt=self.value(nx,True);at=0
            for i,n in enumerate(sizes):
                if n:
                    current=nx[at:at+n];safe=np.flatnonzero((current[:,13]==0)&(current[:,28]==0)&(current[:,32]==0))
                    if not len(safe):safe=np.arange(n)
                    idx=safe[np.argmax(q[at:at+n][safe])];target[i]+=.98*qt[at+idx];at+=n
        return self.net.update(x,np.zeros(batch,np.int64),target-prior(x),.0005)
    def save(self,path):np.savez_compressed(path,*self.net.p)
    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:p=[f[f"arr_{i}"] for i in range(4)]
        a=cls(hidden=p[0].shape[1])
        if [v.shape for v in p]!=[v.shape for v in a.net.p] or not all(np.isfinite(v).all() for v in p):raise ValueError("Invalid residual checkpoint")
        a.net.p=p;a.sync();return a

def model_policy(a):
    def move(p,rng):
        m,x=actions(p);return m[a.choose(x)]
    return move

def curriculum_position(rng,easy):
    if not easy:return endgame(int(rng.integers(0,100_000)))
    # Match ordinary legal KQK except the defender starts near an edge and kings are closer.
    for _ in range(1000):
        p=endgame(int(rng.integers(0,100_000)));b=p.board
        a=b.index(p.turn*KING);d=b.index(-p.turn*KING)
        if edge(d)==0 and distance(a,d)<=3:return p
    raise RuntimeError("Failed to sample curriculum")

def phi(p,side):
    x=enhanced(p,side)
    return -.5*x[40]-.25*x[6]-.1*x[7]

def validate_splits(validation,test,stress):
    sets=[set(validation),set(test),set(stress)]
    if any(not a or len(a)!=len(s) or any(x<100_000 for x in a) for a,s in zip(sets,(validation,test,stress))) or sum(map(len,sets))!=len(set.union(*sets)):
        raise ValueError("Chess benchmark splits must be nonempty, unique, disjoint and outside training seeds")

def train(out,episodes=900,seed=19,validation=VAL,test=TEST,stress=STRESS):
    validate_splits(validation,test,stress)
    if episodes<1:raise ValueError("Invalid episode budget")
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    a=ResidualDQN(seed);rng=np.random.default_rng(seed);history=[];steps=0;best=(-1,-999)
    def check(ep):
        nonlocal best
        z=evaluate(model_policy(a),validation,"defensive")
        row={k:v for k,v in z.items() if k!="games_data"};row.update(episode=ep,steps=steps);history.append(row)
        score=(z["win_rate"],-(z["mean_mate_turns"] or 999))
        if score>best:best=score;a.save(out/"best.npz")
        print(ep,steps,z["win_rate"],flush=True)
    check(0)
    for ep in range(1,episodes+1):
        easy=rng.random()<max(.15,.8-.65*ep/episodes)
        p=curriculum_position(rng,easy);g=Game(p);side=p.turn;eps=max(.08,.4-.32*ep/(episodes*.7));m,x=actions(p)
        for turn in range(MAX_TURNS):
            i=a.choose(x,eps);oldphi=phi(p,side);g.play(m[i],checked=False);r=g.outcome()
            if not r:g.play(defender_move(g.position,rng,"defensive" if rng.random()<.8 else "random"),checked=False);r=g.outcome()
            done=bool(r) or turn==MAX_TURNS-1
            p2=g.position;raw=1. if winner(r,side) else -.6 if done else -.02
            if done:nx=np.empty((0,DIM),np.float32);nextphi=0.
            else:nm,nx=actions(p2);nextphi=phi(p2,side)
            a.replay.append((x[i].copy(),raw+.98*nextphi-oldphi,nx,done));steps+=1
            if steps%4==0:a.learn()
            if steps%200==0:a.sync()
            if done:break
            p,m,x=p2,nm,nx
        if ep%100==0 or ep==episodes:check(ep)
    a.save(out/"latest.npz")
    path=out/"report.json";path.write_text(json.dumps({"task":"chess-kqk-residual","episodes":episodes,"steps":steps,"seed":seed,"history":history,"validation_seeds":list(validation),"test_seeds":list(test),"stress_seeds":list(stress),"final":{}},indent=2))

def finalize(out,incumbent=None):
    out=Path(out);p=out/"report.json";r=json.loads(p.read_text())
    if r["final"]:raise ValueError("Final already evaluated")
    validate_splits(r["validation_seeds"],r["test_seeds"],r["stress_seeds"])
    model=ResidualDQN.load(out/"best.npz")
    policies=[("trained",model_policy(model)),("prior",model_policy(ResidualDQN(0))),("random",random_move),("heuristic",prior_policy)]
    if incumbent is not None: policies.append(("incumbent",model_policy(ResidualDQN.load(incumbent))))
    from ..benchmark import paired_delta
    comparison="incumbent" if incumbent is not None else "prior"
    for split,seeds,strength in (("test",r["test_seeds"],"random"),("stress",r["stress_seeds"],"defensive")):
        r["final"][split]={name:evaluate(f,seeds,strength) for name,f in policies}
        g=r["final"][split]
        r.setdefault("paired_comparisons",{})[split]=paired_delta({"per_episode":g["trained"]["games_data"]},{"per_episode":g[comparison]["games_data"]})
        print(split,{k:v["win_rate"] for k,v in g.items()},flush=True)
    r["promotion"]={"against":comparison,"accepted":bool(r["paired_comparisons"]["test"]["paired_bootstrap_ci95"][0]>0 and r["paired_comparisons"]["stress"]["delta_win_rate"]>=0)}
    if incumbent is not None:r["incumbent_sha256"]=hashlib.sha256(Path(incumbent).read_bytes()).hexdigest()
    r["checkpoint_sha256"]=hashlib.sha256((out/"best.npz").read_bytes()).hexdigest()
    p.write_text(json.dumps(r,indent=2));return r

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output");p.add_argument("--episodes",type=int,default=900);p.add_argument("--seed",type=int,default=19);p.add_argument("--finalize",action="store_true");a=p.parse_args()
    if a.finalize:finalize(a.output)
    else:train(a.output,a.episodes,a.seed)
