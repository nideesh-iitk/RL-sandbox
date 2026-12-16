"""Play any registered task or watch a trained agent."""
import argparse,time
from .tasks import get_task,TASKS,allowed_actions
from .agent import DQN

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task",choices=TASKS,default="beacon"); p.add_argument("--checkpoint")
    p.add_argument("--seed",type=int,default=33333333); p.add_argument("--difficulty",choices=["easy","normal","hard"],default="normal"); p.add_argument("--delay",type=float,default=.15)
    p.add_argument("--safety-filter",action="store_true")
    a=p.parse_args(); t=get_task(a.task); e=t.make(a.seed,a.difficulty)
    model=DQN.load(a.checkpoint) if a.checkpoint else None
    if model and (model.obs_dim!=t.observation_dim or model.actions!=t.actions): p.error("Checkpoint is incompatible with task")
    for _ in range(e.max_steps):
        print(e.render())
        if model:
            obs=e.observe(); action=model.act(obs,mask=allowed_actions(t,obs) if a.safety_filter else None); print(t.action_names[action]); time.sleep(a.delay)
        else:
            while True:
                raw=input("  ".join(f"{i}={n}" for i,n in enumerate(t.action_names))+" | q=quit: ").strip()
                if raw=="q": return
                if raw.isdigit() and int(raw)<t.actions: action=int(raw); break
        _,r,done,info=e.step(action)
        if done: print(e.render(),info,sep="\n"); break

if __name__=="__main__": main()
