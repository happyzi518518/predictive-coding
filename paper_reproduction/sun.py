"""Sun & Orchard 2020 low-dimensional paired four-condition replication."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from local_pc import HERE, LocalPC


def equilibrium(net, tag, decay):
    w0,w1 = net.matrices()
    i = np.eye(w0.shape[0])
    system = np.block([[-w0,i],[np.zeros((w1.shape[0],w0.shape[1])), -w1]])
    b = np.r_[np.zeros(w0.shape[0]),-tag]
    return np.linalg.solve(system.T@system+decay*np.eye(system.shape[1]),system.T@b)


def verify():
    net=LocalPC([10,5,3],[(0,1),(1,2)],[0,0,0],np.random.default_rng(380))
    tag=np.eye(3)[0]
    state=net.new(np.random.default_rng(2020),1.)
    net.run(state,{2:tag},250000,.001,.05,ad=.05)
    delta=float(np.max(np.abs(state[0][:-3]-equilibrium(net,tag,.05))))
    assert delta<1e-8,delta
    return delta


def dataset(seed):
    rng=np.random.default_rng(seed)
    center=rng.uniform(-1.5,1.5,(3,10))
    labels=np.arange(200)%3
    train=center[labels]+rng.normal(0,.2,(200,10))
    test_labels=np.arange(300)%3
    test=center[test_labels]+rng.normal(0,.2,(300,10))
    return center,train,labels,test,test_labels


def run(out,cfg):
    out.mkdir(parents=True,exist_ok=True)
    (out/"config.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
    curve=[]
    rows=[]
    for seed in cfg["seeds"]:
        center,x,y,test,test_y=dataset(seed)
        classes=np.eye(3)
        for activation in cfg["activation"]:
            for wd in (0.,.05):
                rng=np.random.default_rng(seed+201)
                net=LocalPC([10,5,3],[(0,1),(1,2)],[activation]*3,rng,independent=True)
                for epoch in range(cfg["epochs"]):
                    residual=[]
                    for idx in rng.permutation(len(y)).reshape(-1,20):
                        state=net.new(rng,0.,batch=len(idx))
                        clamp={0:x[idx],2:classes[y[idx]]}
                        net.run(state,clamp,cfg["blackout"],.001,.05)
                        net.run(state,clamp,cfg["training_steps"]-cfg["blackout"],
                                .001,.05,gamma=.1,wd=wd,train=True)
                        residual.append(np.mean(np.sum(net.residual(state[0])**2,axis=-1))/2)
                    curve.append((seed,activation,wd,epoch+1,np.mean(residual)))
                tag_result=[]
                for row in test:
                    state=net.new(rng,0.)
                    net.run(state,{0:row},cfg["classification_steps"],.001,.05)
                    tag_result.append(net.layer(state[0],2).argmax())
                acc=float(np.mean(tag_result==test_y))
                net.save(out/f"seed{seed}_act{activation}_wd{wd}.npz")
                for ad in (0.,.01,.05):
                    rng=np.random.default_rng(seed+389)
                    generated=[]
                    errors=[]
                    labels=np.repeat(np.arange(3),cfg["draws"])
                    for label in labels:
                        state=net.new(rng,1.)
                        net.run(state,{2:classes[label]},cfg["generation_steps"],.001,.05,ad=ad)
                        generated.append(net.layer(state[0],0).copy())
                        errors.append(float((net.residual(state[0])**2).sum()/2))
                    gen=np.array(generated)
                    dist=np.linalg.norm(gen-center[labels],axis=1)
                    spread=np.sqrt(np.mean((gen.reshape(3,-1,10)-gen.reshape(3,-1,10).mean(1,keepdims=True))**2))
                    rows.append((seed,activation,wd,ad,acc,np.mean(dist),spread,np.mean(errors)))
                    np.savez_compressed(out/f"gen_seed{seed}_act{activation}_wd{wd}_ad{ad}.npz",
                                        x=gen,labels=labels,center=center,train=x,train_labels=y,
                                        distance=dist,energy=errors)
                print(f"Sun seed={seed} activation={activation} weight decay={wd} test_acc={acc:.3f}",flush=True)
    for name,data,head in (
        ("metrics",rows,("seed","activation","weight_decay","activity_decay","accuracy","distance","within_class_rms","energy")),
        ("training",curve,("seed","activation","weight_decay","epoch","energy"))
    ):
        with (out/f"{name}.csv").open("w",newline="",encoding="utf-8") as f:
            writer=csv.writer(f)
            writer.writerow(head)
            writer.writerows(data)
    plot(out,cfg,curve)


def plot(out,cfg,curve):
    seed=cfg["seeds"][0]
    fig,axes=plt.subplots(len(cfg["activation"]),4,squeeze=False,figsize=(12,3*len(cfg["activation"])))
    for activation,panels in zip(cfg["activation"],axes):
        for ax,(wd,ad) in zip(panels,((0.,0.),(.05,0.),(0.,.01),(.05,.01))):
            d=np.load(out/f"gen_seed{seed}_act{activation}_wd{wd}_ad{ad}.npz")
            x=d["train"]
            mean=x.mean(0)
            _,_,v=np.linalg.svd(x-mean,full_matrices=False)
            for label,color in enumerate(("tab:blue","tab:orange","tab:green")):
                pts=(x[d["train_labels"]==label]-mean)@v[:2].T
                gen=(d["x"][d["labels"]==label]-mean)@v[:2].T
                ax.scatter(*pts.T,s=7,c=color,alpha=.24)
                ax.scatter(*gen.T,s=16,c=color,marker="+")
            ax.set_title(f"{'Tanh' if activation else 'Linear'} | W {wd:g}, activity {ad:g}")
            ax.set(xlim=(-6,6),ylim=(-6,6),xlabel="Train PCA 1",ylabel="Train PCA 2")
    fig.tight_layout()
    fig.savefig(out/"generated.png",dpi=155)
    plt.close(fig)
    fig,ax=plt.subplots()
    for activation in cfg["activation"]:
        for wd in (0.,.05):
            selected=[row for row in curve if row[:3]==(seed,activation,wd)]
            ax.plot([row[3] for row in selected],[row[4] for row in selected],
                    label=f"{'tanh' if activation else 'linear'} / {wd:g}")
    ax.set(xlabel="Epoch",ylabel="Mean end-of-clamp prediction energy",yscale="log")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out/"training.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    cfg={"seeds":[2020] if args.pilot else [2020,2021,2022],
         "activation":[0] if args.pilot else [0,1],
         "epochs":1 if args.pilot else 5, "training_steps":100 if args.pilot else 4000,
         "classification_steps":150 if args.pilot else 1500,
         "generation_steps":250 if args.pilot else 10000, "draws":3 if args.pilot else 67,
         "linear_equilibrium_max_error":verify(), "test_sampling":"same mixture, new draws",
         "blackout":20 if args.pilot else 1000,
         "training_reset":"zero each batch","batch":20,"independent_feedback":True}
    run(HERE/"outputs"/("sun_batch_pilot" if args.pilot else "sun_batch_synthetic"),cfg)
