"""DQN with replay, Double-DQN targets, Huber loss, Adam and target network."""
import numpy as np

class Network:
    def __init__(self, inputs, outputs, hidden, rng):
        self.p = [
            (rng.standard_normal((inputs,hidden))*np.sqrt(2/inputs)).astype(np.float32),
            np.zeros(hidden,np.float32),
            (rng.standard_normal((hidden,outputs))*np.sqrt(2/hidden)).astype(np.float32),
            np.zeros(outputs,np.float32)]
        self.m = [np.zeros_like(p) for p in self.p]
        self.v = [np.zeros_like(p) for p in self.p]
        self.t=0
    def forward(self,x):
        w,b,u,c=self.p
        h=np.maximum(x@w+b,0)
        return h@u+c,h
    def update(self,x,a,target,lr):
        q,h=self.forward(x)
        err=q[np.arange(len(a)),a]-target
        dq=np.zeros_like(q)
        dq[np.arange(len(a)),a]=np.clip(err,-1,1)/len(a)
        dh=(dq@self.p[2].T)*(h>0)
        grads=[x.T@dh,dh.sum(0),h.T@dq,dq.sum(0)]
        self.t+=1
        for j,g in enumerate(grads):
            self.m[j]=.9*self.m[j]+.1*g
            self.v[j]=.999*self.v[j]+.001*g*g
            self.p[j]-=lr*(self.m[j]/(1-.9**self.t))/(np.sqrt(self.v[j]/(1-.999**self.t))+1e-8)
        return float(np.mean(np.where(abs(err)<1,.5*err**2,abs(err)-.5)))

class DQN:
    def __init__(self, obs_dim, actions, seed=0, hidden=64, capacity=20000):
        self.rng=np.random.default_rng(seed)
        self.net=Network(obs_dim,actions,hidden,self.rng)
        self.target=Network(obs_dim,actions,hidden,self.rng)
        self.sync()
        self.actions=actions
        self.obs_dim=obs_dim
        self.hidden=hidden
        self.capacity=capacity
        self.x=np.zeros((capacity,obs_dim),np.float32)
        self.nx=np.zeros_like(self.x)
        self.a=np.zeros(capacity,np.int64)
        self.r=np.zeros(capacity,np.float32)
        self.done=np.zeros(capacity,np.float32)
        self.count=0
    def sync(self):
        self.target.p=[p.copy() for p in self.net.p]
    def act(self, obs, epsilon=0, mask=None):
        if mask is None:
            if epsilon>0 and self.rng.random()<epsilon: return int(self.rng.integers(self.actions))
            return int(np.argmax(self.net.forward(obs)[0]))
        mask=np.asarray(mask,dtype=bool)
        if mask.shape!=(self.actions,) or not np.any(mask): raise ValueError("Invalid action mask")
        if epsilon>0 and self.rng.random()<epsilon:
            return int(self.rng.choice(np.flatnonzero(mask)))
        return int(np.argmax(np.where(mask,self.net.forward(obs)[0],-np.inf)))
    def remember(self,x,a,r,nx,done):
        i=self.count % self.capacity
        self.x[i],self.a[i],self.r[i],self.nx[i],self.done[i]=x,a,r,nx,done
        self.count+=1
    def learn(self,batch=64,gamma=.97,lr=.001,mask_fn=None,augment_fn=None):
        if self.count<batch: return None
        idx=self.rng.choice(min(self.count,self.capacity),batch,replace=False)
        x=self.x[idx]; a=self.a[idx]; nx=self.nx[idx]
        if augment_fn is not None: x,a,nx=augment_fn(x,a,nx,self.rng)
        next_values=self.net.forward(nx)[0]
        if mask_fn is not None:
            masks=mask_fn(nx)
            if masks.shape!=next_values.shape: raise ValueError("Invalid batch action mask")
            # Terminal observations may have no safe action; terminal bootstrap is zero.
            masks=np.where(masks.any(axis=1,keepdims=True),masks,True)
            next_values=np.where(masks,next_values,-np.inf)
        next_act=next_values.argmax(1)
        next_q=self.target.forward(nx)[0][np.arange(batch),next_act]
        target=self.r[idx]+gamma*(1-self.done[idx])*next_q
        return self.net.update(x,a,target,lr)
    def save(self,path):
        np.savez_compressed(path, *self.net.p)
    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            p=[f[f"arr_{i}"] for i in range(4)]
        model=cls(p[0].shape[0],p[2].shape[1],hidden=p[0].shape[1])
        if [q.shape for q in p] != [q.shape for q in model.net.p] or not all(np.isfinite(q).all() for q in p):
            raise ValueError("Invalid checkpoint")
        model.net.p=p
        model.sync()
        return model

    def save_training(self,path,metadata,best_weights=None):
        """Serialize all mutable learning state at an episode boundary."""
        import json, os
        from pathlib import Path
        path=Path(path); tmp=path.with_name(path.name+".tmp")
        arrays={f"p{i}":v for i,v in enumerate(self.net.p)}
        arrays.update({f"m{i}":v for i,v in enumerate(self.net.m)})
        arrays.update({f"v{i}":v for i,v in enumerate(self.net.v)})
        arrays.update({f"target{i}":v for i,v in enumerate(self.target.p)})
        size=min(self.count,self.capacity)
        arrays.update(x=self.x[:size],nx=self.nx[:size],a=self.a[:size],r=self.r[:size],done=self.done[:size])
        meta=dict(obs_dim=self.obs_dim,actions=self.actions,hidden=self.hidden,capacity=self.capacity,
                  count=self.count,t=self.net.t,rng=self.rng.bit_generator.state,metadata=metadata)
        if best_weights is not None: arrays.update({f"best{i}":v for i,v in enumerate(best_weights)})
        arrays["meta"]=np.asarray(json.dumps(meta))
        with tmp.open("wb") as f: np.savez_compressed(f,**arrays)
        os.replace(tmp,path)

    @classmethod
    def load_training(cls,path):
        import json
        with np.load(path,allow_pickle=False) as f:
            meta=json.loads(str(f["meta"]))
            model=cls(meta["obs_dim"],meta["actions"],hidden=meta["hidden"],capacity=meta["capacity"])
            model.net.p=[f[f"p{i}"] for i in range(4)]
            model.net.m=[f[f"m{i}"] for i in range(4)]
            model.net.v=[f[f"v{i}"] for i in range(4)]
            model.target.p=[f[f"target{i}"] for i in range(4)]
            model.net.t=meta["t"]; model.count=meta["count"]
            model.rng.bit_generator.state=meta["rng"]
            size=min(model.count,model.capacity)
            for k in ("x","nx","a","r","done"): getattr(model,k)[:size]=f[k]
            metadata=meta["metadata"]
            if "best0" in f: metadata["_best_weights"]=[f[f"best{i}"] for i in range(4)]
        return model,metadata
