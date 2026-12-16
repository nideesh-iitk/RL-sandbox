"""Chess RL curriculum, held-out position tests and full-game self-play."""
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np
from .rules import *
from .learn import *

# Distinct namespaces for chess. Validation is the only selection input.
VALIDATION=tuple(range(100_000,100_032))
TEST=tuple(range(200_000,200_096))
STRESS=tuple(range(300_000,300_096))
FULL_TEST=tuple(range(400_000,400_016))
MAX_TURNS=35

def endgame(seed):
    rng=np.random.default_rng(seed);side=1 if rng.integers(2)==0 else -1
    while True:
        a,d,q=map(int,rng.choice(64,3,replace=False))
        if distance(a,d)<2:continue
        b=[0]*64;b[a]=side*KING;b[d]=-side*KING;b[q]=side*QUEEN
        p=Position(tuple(b),side,"")
        if not p.in_check(-side):return p

def winner(outcome,side):
    return outcome==("white" if side==WHITE else "black")

def play_endgame(policy,seed,strength,max_turns=MAX_TURNS,trace=False):
    rng=np.random.default_rng(seed+31_000_000)
    p=endgame(seed);side=p.turn; g=Game(p)
    start=p.fen()
    for turns in range(1,max_turns+1):
        m=policy(g.position,rng);g.play(m,checked=False)
        result=g.outcome()
        if result:break
        g.play(defender_move(g.position,rng,strength),checked=False)
        result=g.outcome()
        if result:break
    else:result="cap"
    return dict(seed=seed,side="white" if side==WHITE else "black",outcome="win" if winner(result,side) else "timeout" if result=="cap" else "draw" if result=="draw" else "loss",turns=turns,**(dict(fen=start,moves=g.moves) if trace else {}))

def model_policy(model):return lambda p,rng:candidates_action(model,p)
def candidates_action(model,p):
    moves,_,x=candidates(p);return moves[model.act(x)]

def evaluate(policy,seeds,strength):
    results=[play_endgame(policy,s,strength,trace=i<5) for i,s in enumerate(seeds)]
    wins=sum(x["outcome"]=="win" for x in results)
    return dict(games=len(results),wins=wins,win_rate=wins/len(results),draws=sum(x["outcome"]=="draw" for x in results),timeouts=sum(x["outcome"]=="timeout" for x in results),mean_mate_turns=float(np.mean([x["turns"] for x in results if x["outcome"]=="win"])) if wins else None,games_data=results)

def potential(p,side):
    x=features(p,side)
    # Training-only distance/mobility feedback; does not decide legal moves or test outcomes.
    return -.45*x[9]-.30*x[6]-.20*x[7]-.3*x[28]

def train_endgame(output,episodes=600,seed=7,eval_every=100):
    output=Path(output);output.mkdir(parents=True,exist_ok=False);rng=np.random.default_rng(seed);agent=ChessDQN(seed)
    best=(-1,float("-inf"));history=[];steps=0
    def validation(ep):
        nonlocal best
        stats=evaluate(model_policy(agent),VALIDATION,"defensive")
        score=(stats["win_rate"],-(stats["mean_mate_turns"] or 999))
        history.append(dict(episode=ep,steps=steps,**{k:v for k,v in stats.items() if k!="games_data"}))
        if score>best:best=score;agent.save(output/"best.npz")
        print("episode",ep,"steps",steps,"validation",round(stats["win_rate"],3),flush=True)
    validation(0)
    for episode in range(1,episodes+1):
        p=endgame(int(rng.integers(0,100_000)));side=p.turn;g=Game(p)
        eps=max(.08,.8-.72*episode/max(1,episodes*.7))
        moves,_,x=candidates(p)
        for turn in range(MAX_TURNS):
            idx=agent.act(x,eps);oldphi=potential(p,side)
            g.play(moves[idx],checked=False);result=g.outcome()
            if not result:
                # Mix weaker random and stronger defensive opponents during training.
                g.play(defender_move(g.position,rng,"defensive" if rng.random()<.55 else "random"),checked=False);result=g.outcome()
            done=bool(result) or turn==MAX_TURNS-1
            raw=1. if winner(result,side) else -.65 if done else -.015
            p2=g.position
            if done:nx=np.empty((0,FEATURES),np.float32);nextphi=0
            else:nmoves,_,nx=candidates(p2);nextphi=potential(p2,side)
            agent.remember(x[idx],raw+.97*nextphi-oldphi,nx,done);steps+=1
            if steps%4==0:agent.learn(lr=.0007)
            if steps%300==0:agent.sync()
            if done:break
            p,moves,x=p2,nmoves,nx
        if episode%eval_every==0 or episode==episodes:validation(episode)
    agent.save(output/"latest.npz")
    report=dict(task="chess-kqk",seed=seed,episodes=episodes,steps=steps,history=history,benchmark=dict(validation=list(VALIDATION),test=list(TEST),stress=list(STRESS),max_turns=MAX_TURNS),final={})
    (output/"report.json").write_text(json.dumps(report,indent=2))
    return report

def finalize_endgame(output):
    output=Path(output);path=output/"report.json";report=json.loads(path.read_text())
    if report["final"]:raise ValueError("Final benchmark already opened")
    if report["benchmark"]!={"validation":list(VALIDATION),"test":list(TEST),"stress":list(STRESS),"max_turns":MAX_TURNS}:raise ValueError("Benchmark manifest mismatch")
    agent=ChessDQN.load(output/"best.npz")
    for split,seeds,strength in (("test",TEST,"random"),("stress",STRESS,"defensive")):
        report["final"][split]={name:evaluate(policy,seeds,strength) for name,policy in (("trained",model_policy(agent)),("random",random_move),("heuristic",heuristic_move))}
        print(split,{k:round(v["win_rate"],3) for k,v in report["final"][split].items()},flush=True)
    report["checkpoint_sha256"]=hashlib.sha256((output/"best.npz").read_bytes()).hexdigest()
    path.write_text(json.dumps(report,indent=2));return report

def opening(seed,plies=4):
    g=Game();rng=np.random.default_rng(seed)
    for _ in range(plies):
        if g.outcome():break
        g.play(random_move(g.position,rng),checked=False)
    return g

def full_game(policy,opponent,seed,side,limit=80):
    g=opening(seed);start=g.position.fen();rng=np.random.default_rng(seed+72_000_000);initial=len(g.moves)
    for _ in range(limit):
        p=g.position;result=g.outcome()
        if result:break
        g.play((policy if p.turn==side else opponent)(p,rng),checked=False)
    else:result=g.outcome() or "cap"
    x=features(g.position,side)
    return {"seed":seed,"side":side,"outcome":"win" if winner(result,side) else "loss" if result in ("white","black") else "draw","reason":result,"plies":len(g.moves)-initial,"material_delta":round(float(x[3])*40,3),"fen":start,"moves":g.moves[initial:]}

def full_selfplay(output,games=60,seed=7,limit=80):
    """Exploratory full-game training: both players use the same network.
    Train on terminal zero-sum outcome and discounted material-potential change.
    The target is an n-step Monte Carlo return; no claim of strong chess play.
    """
    output=Path(output);output.mkdir(parents=True,exist_ok=False);rng=np.random.default_rng(seed);agent=ChessDQN(seed)
    steps=0;history=[]
    initial=ChessDQN(seed)
    for game in range(1,games+1):
        g=opening(int(rng.integers(0,100_000)));trajectory=[]
        for _ in range(limit):
            p=g.position;result=g.outcome()
            if result:break
            moves,_,x=candidates(p)
            a=agent.act(x,max(.1,.65-.55*game/max(1,games)))
            g.play(moves[a],checked=False)
            trajectory.append((p.turn,x[a]));steps+=1
        else:result=g.outcome() or "cap"
        # From each mover's point of view, train discounted terminal and final material difference.
        final=g.position
        samples=[]
        for i,(side,x) in enumerate(trajectory):
            v=1 if winner(result,side) else -1 if result in ("white","black") else 0
            material=float(features(final,side)[3])-float(x[3])
            target=(.99**(len(trajectory)-i-1))*v+.4*material
            samples.append((x,target))
        if samples:
            for _ in range(4):
                ids=rng.integers(len(samples),size=min(32,len(samples)));xx=np.stack([samples[i][0] for i in ids]);yy=np.asarray([samples[i][1] for i in ids],np.float32)
                agent.net.update(xx,np.zeros(len(ids),np.int64),yy,.0005)
        if game%10==0:print("full selfplay",game,"plies",steps,flush=True)
        history.append(result)
    agent.save(output/"best.npz")
    report={"task":"chess-full","seed":seed,"games":games,"plies":steps,"training_outcomes":{x:history.count(x) for x in set(history)},"evaluation":{}}
    # Test both colors on identical openings. No final-map selection.
    for name,policy in (("trained",model_policy(agent)),("untrained",model_policy(initial)),("heuristic",heuristic_move)):
        for oppname,opp in (("random",random_move),("heuristic",heuristic_move)):
            records=[full_game(policy,opp,s,side,limit) for s in FULL_TEST for side in (WHITE,BLACK)]
            report["evaluation"][name+"-vs-"+oppname]={"games":len(records),"wins":sum(x["outcome"]=="win" for x in records),"draws":sum(x["outcome"]=="draw" for x in records),"losses":sum(x["outcome"]=="loss" for x in records),"average_material_delta":float(np.mean([x["material_delta"] for x in records])),"records":records}
    (output/"report.json").write_text(json.dumps(report,indent=2));return report

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("train-endgame");a.add_argument("output");a.add_argument("--episodes",type=int,default=600);a.add_argument("--seed",type=int,default=7);a.add_argument("--eval-every",type=int,default=100)
    b=sub.add_parser("finalize-endgame");b.add_argument("output")
    c=sub.add_parser("selfplay");c.add_argument("output");c.add_argument("--games",type=int,default=60);c.add_argument("--seed",type=int,default=7);c.add_argument("--limit",type=int,default=80)
    args=vars(p.parse_args());command=args.pop("command")
    if command=="train-endgame":train_endgame(**args)
    elif command=="finalize-endgame":finalize_endgame(**args)
    else:full_selfplay(**args)
