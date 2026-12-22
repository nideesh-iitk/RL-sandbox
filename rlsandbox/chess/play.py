"""Play legal chess against a saved sandbox policy via UCI moves."""
import argparse
import numpy as np
from .rules import *
from .learn import ChessDQN,heuristic_move,random_move,defender_move
from .experiment import endgame,model_policy
from .endgame_v2 import ResidualDQN,model_policy as residual_policy
from .policy_search import policy as search_policy
from .selfplay import Network, search as tree_search
from .search_cache import CachedNetwork

def load_policy(path,model_type):
    if model_type=="dqn":return model_policy(ChessDQN.load(path))
    if model_type=="residual":return residual_policy(ResidualDQN.load(path))
    with np.load(path,allow_pickle=False) as f:return search_policy(f["weights"])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint");p.add_argument("--model-type",choices=["dqn","residual","search","selfplay"],default="dqn")
    p.add_argument("--mode",choices=["full","kqk"],default="full");p.add_argument("--seed",type=int,default=8123)
    p.add_argument("--human-color",choices=["white","black"]);p.add_argument("--fen")
    p.add_argument("--watch",action="store_true",help="Watch model versus heuristic without typing moves")
    p.add_argument("--simulations",type=int,default=64,help="Search budget for selfplay model")
    p.add_argument("--piece-priority",action="store_true")
    p.add_argument("--discount",type=float,default=1.)
    p.add_argument("--proof-search",action="store_true")
    p.add_argument("--cache-entries", type=int, default=0)
    a=p.parse_args();rng=np.random.default_rng(a.seed)
    if a.cache_entries<0:p.error("cache entries must be nonnegative")
    if a.proof_search and a.model_type!="selfplay":p.error("proof search requires selfplay model")
    if a.cache_entries and a.model_type!="selfplay":p.error("cache requires selfplay model")
    if a.simulations<1:p.error("simulations must be positive")
    if not 0<a.discount<=1:p.error("discount must be in (0, 1]")
    g=Game(Position.from_fen(a.fen) if a.fen else endgame(a.seed) if a.mode=="kqk" else Position.from_fen())
    if a.model_type in ("residual","search") and a.mode!="kqk":p.error("Endgame-specific model; use --mode kqk")
    if a.model_type=="selfplay" and not a.checkpoint:p.error("Selfplay model requires --checkpoint")
    net=Network.load(a.checkpoint) if a.model_type=="selfplay" else None
    if net is not None and a.cache_entries:net=CachedNetwork(net,a.cache_entries)
    model=load_policy(a.checkpoint,a.model_type) if a.checkpoint and net is None else heuristic_move
    attacker=None
    if a.mode=="kqk":
        if sorted(abs(x) for x in g.position.board if x)!=[QUEEN,KING,KING]:p.error("KQK mode requires exactly two kings and one queen")
        attacker=WHITE if QUEEN in g.position.board else BLACK
    human=(WHITE if a.human_color=="white" else BLACK) if a.human_color else -attacker if attacker else WHITE
    # Endgame-specific policies are trained on queen-side decisions only.
    if attacker is not None and a.model_type in ("residual","search") and human==attacker and not a.watch:p.error("Select defender color, or use --watch")
    for _ in range(300):
        pos=g.position;legal=pos.legal();result=g.outcome(legal)
        print(pos.render())
        if result:print("Result:",result);return
        if pos.turn==human and not a.watch:
            while True:
                s=input("UCI move (e2e4, e7e8q, 'moves', 'q'): ").strip().lower()
                if s=="q":return
                if s=="moves":print(" ".join(m.uci() for m in legal));continue
                try:m=Move.parse(s)
                except ValueError:print("Invalid move notation");continue
                if m in legal:break
                print("Illegal move")
        elif net is not None and (not a.watch or pos.turn!=human):
            moves,pi=tree_search(net,g,rng,a.simulations,piece_priority=a.piece_priority,discount=a.discount,proof_search=a.proof_search)
            m=moves[int(np.argmax(pi))]
        elif a.mode=="kqk" and a.model_type in ("residual","search"):
            m=model(pos,rng) if pos.turn==attacker else defender_move(pos,rng,"defensive")
        else:m=model(pos,rng) if not a.watch or pos.turn!=human else heuristic_move(pos,rng)
        print("Move:",m.uci());g.play(m)
    print("Sandbox game cap; no chess win assigned.")
if __name__=="__main__":main()
