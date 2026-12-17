"""Batched Euler pilots for the two supervised MNIST experiments."""
import argparse
import json
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from local_pc import HERE, mnist
from multimodal import graph


class BatchPC:
    def __init__(self,dims,edges,kind,seed,bias,independent):
        g=torch.Generator().manual_seed(seed)
        self.dims=dims
        self.edges=edges
        self.kind=kind
        self.g=g
        self.incoming={b for a,b in edges}
        self.M=[torch.randn((dims[b],dims[a]),generator=g)/(2*dims[a]**.5) for a,b in edges]
        self.W=[torch.randn((dims[b],dims[a]),generator=g)/(2*dims[b]**.5)
                if independent else m.clone() for (a,b),m in zip(edges,self.M)]
        self.bias=[torch.zeros(n) for n in dims]
        self.fit_bias=bias

    def new(self,n,sigma=0.):
        return ([torch.randn((n,k),generator=self.g)*sigma for k in self.dims],
                [torch.zeros((n,k)) for k in self.dims])

    def evolve(self,state,clamp,steps,dt,tau,gamma=1.,wd=0.,ad=0.,train=False,isolate_invalid=False):
        value,error=state
        for p,y in clamp.items():
            value[p].copy_(y)
        a_step=dt/tau
        w_step=dt/gamma
        bad=torch.zeros(len(value[0]),dtype=torch.bool)
        for step in range(steps):
            v=[h.tanh() if a==1 else h.relu() if a==2 else h for h,a in zip(value,self.kind)]
            derivatives=[1-f.square() if a==1 else (h>0) if a==2 else 1.
                         for f,h,a in zip(v,value,self.kind)]
            prediction=[b.expand_as(x).clone() for b,x in zip(self.bias,value)]
            correction=[torch.zeros_like(x) for x in value]
            for (a,b),m,w in zip(self.edges,self.M,self.W):
                prediction[b].addmm_(v[a],m.T)
                correction[a].addmm_(error[b],w)
                if train:
                    local=error[b].T@v[a]/len(v[a])
                    m.mul_(1-w_step*wd).add_(local,alpha=w_step)
                    w.mul_(1-w_step*wd).add_(local,alpha=w_step)
            next_error=[e+a_step*(h-p-e) if i in self.incoming else e
                        for i,(e,h,p) in enumerate(zip(error,value,prediction))]
            for i,h in enumerate(value):
                if i not in clamp:
                    h.add_(correction[i]*derivatives[i]-error[i]-ad*h,alpha=a_step)
                if train and self.fit_bias and i in self.incoming:
                    self.bias[i].add_(error[i].mean(0),alpha=w_step)
            error=next_error
            if step%64==63 or step==steps-1:
                if isolate_invalid:
                    bad |= ~torch.stack([x.isfinite().all(1) for x in value+error]).all(0)
                    if bad.any():
                        for x in value+error:
                            x[bad]=0
                        if bad.all():
                            break
                elif any(not x.isfinite().all() for x in value+error):
                    raise FloatingPointError(f"Non-finite MNIST trajectory by Euler step {step+1}")
        energy=self.energy(value)
        if isolate_invalid:
            bad |= ~energy.isfinite()
            energy[bad]=torch.nan
            for x in value+error:
                x[bad]=torch.nan
        elif not torch.isfinite(energy).all():
            raise FloatingPointError("Non-finite MNIST dynamics")
        return (value,error),energy

    def energy(self,value):
        pred=[b.expand_as(x).clone() for x,b in zip(value,self.bias)]
        for (a,b),m in zip(self.edges,self.M):
            x=value[a]
            v=x.tanh() if self.kind[a]==1 else x.relu() if self.kind[a]==2 else x
            pred[b].addmm_(v,m.T)
        return sum((value[b]-pred[b]).square().sum(-1)*.5 for b in self.incoming)

    def local_update(self,state,eta,decay,normalize=False):
        value,error=state
        for (a,b),m,w in zip(self.edges,self.M,self.W):
            v=value[a]
            src=v.tanh() if self.kind[a]==1 else v.relu() if self.kind[a]==2 else v
            change=error[b].T@src/len(src)
            rate=min(eta,.4/max(float(src.square().sum(1).mean()),1e-8)) if normalize else eta
            m.mul_(1-rate*decay).add_(change,alpha=rate)
            w.mul_(1-rate*decay).add_(change,alpha=rate)
        if self.fit_bias:
            for b in self.incoming:
                self.bias[b].add_(error[b].mean(0),alpha=eta)


def kmeans(x,k=3):
    centers=[x[0]]
    for _ in range(k-1):
        d=torch.cdist(x,torch.stack(centers)).amin(1)
        centers.append(x[d.argmax()])
    center=torch.stack(centers)
    for _ in range(40):
        idx=torch.cdist(x,center).argmin(1)
        for j in range(k):
            if (idx==j).any():
                center[j]=x[idx==j].mean(0)
    return center


def choose(rng,y,n):
    return np.concatenate([rng.choice(np.where(y==k)[0],n,replace=False) for k in range(10)])


def fit(net,x,label,out_layer,epochs,hold,tau,gamma,dt,wd,rng,two_stage,normalize):
    hist=[]
    for e in range(epochs):
        en=[]
        for idx in rng.permutation(len(x)).reshape(-1,50):
            clamp={0:x[idx],out_layer:label[idx]}
            state=net.new(len(idx))
            if two_stage:
                state,energy=net.evolve(state,clamp,hold,dt,tau)
                net.local_update(state,.1,wd,normalize=normalize)
            else:
                state,_=net.evolve(state,clamp,hold//4,dt,tau)
                _,energy=net.evolve(state,clamp,hold-hold//4,dt,tau,gamma,wd,train=True)
            en.extend(energy.tolist())
        hist.append(float(np.mean(en)))
    return hist


def gen(net,y,out_layer,steps,dt,tau,ad,sigma,extra):
    initial=net.new(len(y),sigma)
    for factor in (1,4,10):
        state=tuple([x.clone() for x in group] for group in initial)
        try:
            state,energy=net.evolve(state,{out_layer:torch.eye(10)[y],**extra},steps*factor,dt/factor,tau,ad=ad)
        except FloatingPointError:
            continue
        return state[0][0],energy,dt/factor
    return torch.full((len(y),784),float("nan")),torch.full((len(y),),float("nan")),dt/10


def plot(out,rows,curve,centers):
    fig,axs=plt.subplots(len(rows)+1,10,figsize=(12,1.5*(len(rows)+1)),squeeze=False)
    for i,(x,name) in enumerate([(centers,"Train means"),*rows]):
        for j in range(10):
            ax=axs[i,j]
            raw=x[j].reshape(28,28)
            if np.isfinite(raw).all():
                ax.imshow(raw,cmap="gray",vmin=raw.min(),vmax=raw.max()+1e-7)
            else:
                ax.text(.5,.5,"Non-finite",ha="center",va="center",fontsize=7)
            ax.set_xticks([])
            ax.set_yticks([])
            if j==0:
                ax.set_ylabel(name,fontsize=8)
    fig.tight_layout()
    fig.savefig(out/"generated.png",dpi=145)
    plt.close(fig)
    fig,ax=plt.subplots()
    for name,y in curve:
        ax.plot(np.arange(len(y))+1,y,label=name)
    ax.set(xlabel="Epoch",ylabel="Prediction energy after clamping")
    if curve:
        ax.legend()
    fig.tight_layout()
    fig.savefig(out/"training.png",dpi=150)
    plt.close(fig)


@torch.no_grad()
def run(paper,pilot,two_stage,normalize):
    torch.set_num_threads(2)
    suffix="_normalized_step" if normalize else "_smoke" if pilot else "_two_stage" if two_stage else ""
    out=HERE/"outputs"/f"{paper}_mnist{suffix}"
    out.mkdir(parents=True,exist_ok=True)
    x,y=mnist(HERE/"data",True)
    xt,yt=mnist(HERE/"data",False)
    subset,epochs,hold= (10,1,12) if pilot else (100,6,75)
    generation=50 if pilot else 3000
    sun=paper=="sun"
    dt=.02 if sun else .005
    tau=.2 if sun else .1
    gamma=.8 if sun else .2
    seeds=[610] if pilot else [610,611,612]
    if two_stage:
        epochs,hold=12,100
    cfg=dict(seeds=seeds,training_images_per_label=subset,epochs=epochs,training_steps=hold,
             generation_steps=generation,dt=dt,tau=tau,gamma=gamma,draws=4,device="cpu",
             held_out_per_digit=10 if pilot else 50, batch=50,
             learning="two-stage local step of 0.1" if two_stage else "online after blackout",
             energy_based_learning_rate_cap=normalize,
             generated_display="independent min-max per panel, metrics always use raw values")
    (out/"config.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
    rows=[]
    plots=[]
    curves=[]
    for seed in seeds:
        rng=np.random.default_rng(seed)
        idx=choose(rng,y,subset)
        tids=choose(rng,yt,cfg["held_out_per_digit"])
        train=torch.from_numpy(x[idx]).float()
        truth=torch.from_numpy(xt[tids]).float()
        labels=torch.tensor(y[idx].astype(int))
        test_labels=torch.tensor(yt[tids].astype(int))
        centers=torch.stack([train[labels==i].mean(0) for i in range(10)])
        modes=torch.cat([kmeans(train[labels==i]) for i in range(10)])
        mode_label=torch.arange(10).repeat_interleave(3)
        valid_radius=torch.stack([torch.quantile(torch.cdist(truth[test_labels==i],modes[3*i:3*i+3]).amin(1),.95)
                                  for i in range(10)])
        np.savez_compressed(out/f"split_{seed}.npz",train_indices=idx,test_indices=tids,centers=centers,
                            modes=modes,mode_labels=mode_label,radii=valid_radius)
        conditions=(("no_WD",0.,0),("WD",.05,0)) if sun else tuple((f"Type {k}",.02,k) for k in (1,2,3))
        for name,wd,kind in conditions:
            if sun:
                dims,edges,act=[784,600,10],[(0,1),(1,2)],[1,1,0]
                out_layer=2
            else:
                dims,edges,act=graph(kind,image=True)
                out_layer=3
            net=BatchPC(dims,edges,act,seed,bias=not sun,independent=sun)
            rng=np.random.default_rng(seed+789)
            checkpoint=out/f"model_{seed}_{name.replace(' ','_')}.pt"
            try:
                if checkpoint.exists():
                    cached=torch.load(checkpoint,map_location="cpu",weights_only=True)
                    assert cached["dims"]==dims and cached["edges"]==edges and cached["kind"]==act
                    for key in ("M","W","bias"):
                        setattr(net,key,cached[key])
                    history=cached["training"]
                    if "rng_state" in cached:
                        net.g.set_state(cached["rng_state"])
                    else:
                        for _ in range(epochs*(len(train)//50)):
                            net.new(50)
                else:
                    history=fit(net,train,torch.eye(10)[labels],out_layer,epochs,hold,tau,gamma,dt,wd,rng,two_stage,normalize)
            except FloatingPointError as exc:
                row=dict(seed=seed,model=name,accuracy=None,cosine=None,energy=None,outside=None,
                         generation_dt=None,nonfinite=None,empirical_mode_coverage=None,
                         correct_in_radius=None,status="non-finite training")
                rows.append(row)
                print(json.dumps(row),str(exc),flush=True)
                continue
            if not checkpoint.exists():
                torch.save({"M":net.M,"W":net.W,"bias":net.bias,"dims":dims,"edges":edges,"kind":act,
                            "training":history,"rng_state":net.g.get_state()},checkpoint)
            if seed==seeds[0]:
                curves.append((name,history))
            state,_=net.evolve(net.new(len(truth)),{0:truth},250 if not pilot else 30,dt,tau)
            accuracy=float((state[0][out_layer].argmax(1)==test_labels).float().mean())
            run_settings=[(0.,0.,{}),(.05,0.,{})] if sun else [(.05 if kind==1 else 0.,1.,{})]
            if kind==2:
                state,_=net.evolve(net.new(len(train)),{0:train,3:torch.eye(10)[labels]},generation//2,dt,tau)
                latent=torch.cat([kmeans(state[0][5][labels==i]) for i in range(10)])
                run_settings.append((0.,1.,{5:latent.reshape(10,3,5)[:,torch.arange(4)%3].flatten(0,1)}))
            for ad,sigma,extra in run_settings:
                target=torch.arange(10).repeat_interleave(4)
                name_run=f"{name}_ad{ad:g}"+("_latent" if extra else "")
                sample=out/f"gen_{seed}_{name_run.replace(' ','_')}.npz"
                if sample.exists():
                    net.new(len(target),sigma)
                    arr=np.load(sample)
                    image,energy=(torch.from_numpy(arr[x]) for x in ("images","energy"))
                    actual_dt=float(arr["generation_dt"]) if "generation_dt" in arr else None
                    # An old artifact with non-finite image came from the terminal retry.
                    if actual_dt is None:
                        actual_dt=dt if image.isfinite().all() else dt/10
                else:
                    image,energy,actual_dt=gen(net,target,out_layer,generation,dt,tau,ad,sigma,extra)
                cos=torch.nn.functional.cosine_similarity(image,centers[target])
                dist=torch.cdist(image,modes)
                nearest=dist.argmin(1)
                inside=dist.amin(1)<=valid_radius[mode_label[nearest]]
                valid=inside&(mode_label[nearest]==target)
                if not sample.exists():
                    np.savez_compressed(sample,images=image,target=target,cosine=cos,energy=energy,
                                        nearest_mode=nearest,in_radius=inside,correct_mode=valid,
                                        generation_dt=actual_dt)
                row=dict(seed=seed,model=name_run,accuracy=accuracy,cosine=float(cos.nanmean()),
                         energy=float(energy.nanmean()),outside=1-float(inside.float().mean()),
                         generation_dt=actual_dt,nonfinite=float((~image.isfinite().all(1)).float().mean()),
                         empirical_mode_coverage=float(nearest[valid].unique().numel()/30),
                         correct_in_radius=float(valid.float().mean()),
                         status="completed" if image.isfinite().all() else "non-finite generation")
                rows.append(row)
                print(json.dumps(row),flush=True)
                if seed==seeds[0]:
                    plots.append((image[::4].numpy(),name_run))
    with (out/"metrics.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(out,plots,curves,centers.numpy())


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("paper",choices=("sun","multimodal"))
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--two-stage",action="store_true")
    parser.add_argument("--normalized-step",action="store_true")
    args=parser.parse_args()
    run(args.paper,args.pilot,args.two_stage or args.normalized_step,args.normalized_step)
