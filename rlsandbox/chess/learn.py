"""Afterstate Double-DQN on variable-length legal chess action sets.

A scalar network evaluates candidate positions from the learner's perspective.
No fixed move encoding and no illegal action exploration.
"""
import numpy as np
from collections import deque
from .rules import *
from ..agent import Network

VALUES=np.array([0,1,3.2,3.3,5,9,0],dtype=np.float32)
FEATURES=40

def distance(a,b):return max(abs(a%8-b%8),abs(a//8-b//8))
def edge(s):return min(s%8,7-s%8,s//8,7-s//8)
def features(p,side):
    b=p.board; own=b.index(side*KING); other=b.index(-side*KING)
    our=[0]*7; their=[0]*7
    center=0.; advancement=0.; attacks=0
    for i,piece in enumerate(b):
        if piece:
            if piece*side>0:
                our[abs(piece)]+=1
                center+=(3.5-max(abs(i%8-3.5),abs(i//8-3.5)))/48
                if abs(piece)==PAWN:advancement+=(i//8 if side==WHITE else 7-i//8)/56
            else:
                their[abs(piece)]+=1
    ourmaterial=float(VALUES@np.asarray(our));theirmaterial=float(VALUES@np.asarray(their))
    q=next((i for i,x in enumerate(b) if x==side*QUEEN),None)
    escapes=0
    for df,dr in KING_DIR:
        x=offset(other,df,dr)
        if x<0 or b[x]*side<0:continue
        # For hypothetical king movement, remove original king and captured piece.
        bb=list(b);bb[other]=0;bb[x]=-side*KING
        if not Position(tuple(bb),side).attacked(x,side):escapes+=1
    checked=float(p.in_check(-side))
    if q is None:
        qs=[0]*8
    else:
        # The endgame inductive bias is explicit and inspectable, not a solver.
        qd=distance(q,other);kd=distance(q,own)
        qs=[1.,qd/7,kd/7,float(qd==1 and kd>1),float(q%8==other%8),float(q//8==other//8),
            float(abs(q%8-other%8)==abs(q//8-other//8)),float(p.attacked(q,-side) and not p.attacked(q,side))]
    terminal=float(sum(their)==1 and escapes==0)
    # In bare-king opponent positions escape count exactly determines legal moves.
    x=[1.,ourmaterial/40,theirmaterial/40,(ourmaterial-theirmaterial)/40,center,advancement,
       distance(own,other)/7,edge(other)/3,edge(own)/3,escapes/8,checked,float(p.in_check(side)),
       terminal*checked,terminal*(1-checked),p.halfmove/100]
    x+= [n/8 for n in our[1:6]]+[n/8 for n in their[1:6]]
    x+=qs
    x+= [float(p.turn==side),float(bool(p.castle)),float(p.ep>=0),float(ourmaterial==9 and theirmaterial==0),
         (abs(other%8-3.5)+abs(other//8-3.5))/7,float(q is not None and distance(q,other)==2),float(distance(own,other)==2)]
    return np.asarray(x,dtype=np.float32)

def candidates(p):
    moves=p.legal()
    nextp=[p.push(m) for m in moves]
    data=np.stack([features(q,p.turn) for q in nextp]) if moves else np.zeros((0,FEATURES),np.float32)
    return moves,nextp,data

class ChessDQN:
    def __init__(self,seed=7,hidden=64,capacity=16000):
        self.rng=np.random.default_rng(seed);self.net=Network(FEATURES,1,hidden,self.rng)
        self.target=Network(FEATURES,1,hidden,self.rng)
        self.replay=deque(maxlen=capacity);self.hidden=hidden
        self.sync()
    def sync(self):self.target.p=[p.copy() for p in self.net.p]
    def act(self,x,epsilon=0):
        if epsilon and self.rng.random()<epsilon:return int(self.rng.integers(len(x)))
        scores=self.net.forward(x)[0][:,0]
        # Explicit mate-in-one check for KQK (same feature for heuristic baseline).
        if np.any(x[:,12]>0):return int(np.argmax(x[:,12]))
        return int(np.argmax(scores))
    def remember(self,x,reward,nx,done):self.replay.append((x.copy(),float(reward),nx.copy(),bool(done)))
    def learn(self,batch=32,gamma=.97,lr=.001):
        if len(self.replay)<batch:return
        samples=[self.replay[int(i)] for i in self.rng.choice(len(self.replay),batch,replace=False)]
        x=np.stack([s[0] for s in samples]);t=np.asarray([s[1] for s in samples],np.float32)
        sizes=[len(s[2]) if not s[3] else 0 for s in samples]
        if sum(sizes):
            nx=np.concatenate([s[2] for s,n in zip(samples,sizes) if n],axis=0)
            online=self.net.forward(nx)[0][:,0]; target=self.target.forward(nx)[0][:,0]
            at=0
            for i,n in enumerate(sizes):
                if n:
                    t[i]+=gamma*target[at+int(np.argmax(online[at:at+n]))];at+=n
        return self.net.update(x,np.zeros(batch,dtype=np.int64),t,lr)
    def save(self,path):
        np.savez_compressed(path,*self.net.p)
    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:weights=[f[f"arr_{i}"] for i in range(4)]
        model=cls(hidden=weights[0].shape[1])
        if [p.shape for p in weights]!=[p.shape for p in model.net.p] or not all(np.isfinite(p).all() for p in weights):raise ValueError("Invalid chess checkpoint")
        model.net.p=weights;model.sync();return model

def random_move(p,rng):
    moves=p.legal();return moves[int(rng.integers(len(moves)))]

def heuristic_score(x):
    # Score material, avoid exposed queens, shrink defender escapes, support with king.
    return 5*x[:,3]-.12*x[:,6]-.6*x[:,7]-.7*x[:,9]+.04*x[:,10]+5*x[:,12]-5*x[:,13]-.75*x[:,28]-.5*x[:,32]

def heuristic_move(p,rng=None):
    moves,_,x=candidates(p)
    return moves[int(np.argmax(heuristic_score(x)))]

def defender_move(p,rng,strength):
    moves=p.legal()
    if strength=="random":return moves[int(rng.integers(len(moves)))]
    # Bare king defense: take undefended queen, otherwise flee the edge and attacking king.
    scores=[]
    for m in moves:
        n=p.push(m);king=n.board.index(p.turn*KING);other=n.board.index(-p.turn*KING)
        take=float(abs(p.board[m.dst])==QUEEN)
        scores.append(100*take+3*edge(king)+distance(king,other)+float(rng.random())*.25)
    return moves[int(np.argmax(scores))]
