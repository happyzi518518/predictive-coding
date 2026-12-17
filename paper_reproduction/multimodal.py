"""Reimplement the three Ganjidoost & Orchard architectures as explicit PC graphs."""
import argparse
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from local_pc import HERE, LocalPC


def graph(kind, width=20, image=False):
    if image:
        dims=[784,128,64,10]
        edges=[(0,1),(1,2),(2,3)]
        act=[0,2,2,0]
        if kind>1:
            dims.extend([10,5])
            edges.extend([(0,4),(4,0),(4,5),(5,4)])
            act.extend([2,1])
            if kind==3:
                edges.append((5,5))
    else:
        dims=[width,3]
        edges=[(0,1)]
        act=[0,0]
        if kind>1:
            dims.append(5)
            edges.extend([(0,2),(2,0)])
            act.append(1)
            if kind==3:
                edges.append((2,2))
    return dims,edges,act


def dataset(seed):
    rng=np.random.default_rng(seed)
    center=rng.normal(size=(6,20))
    assert np.linalg.matrix_rank(center)==6
    eps=rng.normal(0,.3,(6,50,20))
    train=(center[:,None]+eps-eps.mean(1,keepdims=True)).reshape(-1,20)
    test=center[:,None]+rng.normal(0,.3,(6,200,20))
    mode=np.repeat(np.arange(6),50)
    class_of=np.array([0,1,0,1,2,2])
    radius=float(np.quantile(np.linalg.norm(test-center[:,None],axis=-1),.95))
    return center,train,mode,class_of,test.reshape(-1,20),radius


def two_means(x):
    centers=x[[0,np.linalg.norm(x-x[0],axis=1).argmax()]].copy()
    for _ in range(40):
        assignment=np.linalg.norm(x[:,None]-centers,axis=-1).argmin(1)
        for k in range(2):
            if np.any(assignment==k):
                centers[k]=x[assignment==k].mean(0)
    return centers


def fit(net,x,tag,rng,epochs,hold,two_stage=False):
    history=[]
    for k in range(epochs):
        values=[]
        for ids in np.array_split(rng.permutation(len(x)),(len(x)+19)//20):
            state=net.new(rng,.0,batch=len(ids))
            clamp={0:x[ids],1:tag[ids]}
            if two_stage:
                net.run(state,clamp,hold,.001,.1)
                value,error=state
                start=0
                for a,b in net.edges:
                    src=net.layer(value,a)
                    src=np.tanh(src) if net.kinds[a]==1 else src
                    change=net.layer(error,b).T@src/len(src)
                    stop=start+change.size
                    for param in (net.weights,net.feedback):
                        param[start:stop]+=.1*(change.ravel()-.02*param[start:stop])
                    start=stop
                for b in {b for _,b in net.edges}:
                    net.layer(net.bias,b)[:]+=.1*net.layer(error,b).mean(0)
            else:
                net.run(state,clamp,hold//4,.001,.1)
                net.run(state,clamp,hold*3//4,.001,.1,gamma=.2,wd=.02,train=True)
            values.append(float(np.mean((net.residual(state[0])**2).sum(-1))/2))
        history.append(np.mean(values))
    return history


def assess(net,rng,draws,steps,center,class_of,radius,latent=None,manual=False):
    labels=np.repeat(np.arange(3),1+3*draws)
    scale=np.tile(np.r_[0,np.repeat([1.,2.,3.],draws)],3)
    state=net.new(rng,1.,batch=len(labels))
    for a in state:
        a*=scale[:,None]
    clamp={1:np.eye(3)[labels]}
    if latent is not None:
        banks=np.tile(np.arange(1+3*draws)%2,3)
        clamp[2]=latent[labels,banks] if manual else state[0][:,-5:]+latent[labels,banks]
    initial=[a.copy() for a in state]
    effective_dt=.001
    for factor in (1,4,10):
        state=tuple(a.copy() for a in initial)
        effective_dt=.001/factor
        try:
            net.run(state,clamp,steps*factor,effective_dt,.1,ad=.05 if len(net.edges)==1 else 0.)
        except FloatingPointError:
            continue
        break
    finite=np.isfinite(state[0]).all(1)
    x=net.layer(state[0],0).copy()
    with np.errstate(invalid="ignore",over="ignore"):
        d=np.linalg.norm(x[:,None]-center,axis=-1)
        energy=.5*(net.residual(state[0])**2).sum(-1)
    nearest=d.argmin(-1)
    inside=(d.min(-1)<=radius)&finite
    right=inside&(class_of[nearest]==labels)
    seen={int(k) for k in nearest[right]}
    return x,labels,nearest,d,energy,scale,inside,right,{"inside":float(inside.mean()),
            "correct_mode":float(right.mean()),"outside":float((~inside).mean()),
            "coverage":len(seen)/6,"mode_counts":np.bincount(nearest[right],minlength=6).tolist(),
            "generation_dt":effective_dt,"nonfinite_rate":float((~finite).mean()),
            "distance":float(d[finite].min(1).mean()) if finite.any() else None,
            "energy":float(energy[finite].mean()) if finite.any() else None}


def run(small,two_stage=False):
    out=HERE/"outputs"/("multimodal_checked_pilot" if small else
                       "multimodal_two_stage" if two_stage else "multimodal_checked_synthetic")
    out.mkdir(parents=True,exist_ok=True)
    seeds=[2500] if small else [2500,2501,2502]
    epochs,hold,steps,draws=(1,120,300,3) if small else (10,1600,12000,20)
    if two_stage:
        epochs,hold=24,1600
    cfg=dict(seeds=seeds,epochs=epochs,training_steps=hold,generation_steps=steps,draws_per_sd=draws,
             train_dt=.001,tau=.1,gamma=.2,weight_decay=.02,type_I_generation_activity_decay=.05,
             training_update="freeze during inference then local step 0.1" if two_stage else "online after blackout",
             cluster_membership="distance within held-out mixture 95th percentile noise radius")
    (out/"config.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
    summary=[]
    training=[]
    example={}
    for seed in seeds:
        centers,x,mode,class_of,test,radius=dataset(seed)
        tag=np.eye(3)[class_of[mode]]
        test_y=np.repeat(class_of,200)
        for kind in range(1,4):
            rng=np.random.default_rng(seed+632)
            net=LocalPC(*graph(kind),rng,use_bias=True)
            history=fit(net,x,tag,rng,epochs,hold,two_stage)
            training.extend((seed,kind,k+1,v) for k,v in enumerate(history))
            net.save(out/f"model_{seed}_{kind}.npz")
            state=net.new(rng,0.,batch=len(test))
            net.run(state,{0:test},2000,.001,.1)
            acc=float((net.layer(state[0],1).argmax(1)==test_y).mean())
            options={"tag_only_random":(None,False)}
            if kind==2:
                state=net.new(rng,0.,batch=len(x))
                net.run(state,{0:x,1:tag},4000,.001,.1)
                z=net.layer(state[0],2)
                lat=np.stack([two_means(z[tag[:,i].astype(bool)]) for i in range(3)])
                np.save(out/f"latent_centers_{seed}.npy",lat)
                options["inferred_cluster_latent"]=(lat,True)
                options["noisy_clamped_latent"]=(lat,False)
            for condition,(latent,manual) in options.items():
                out_gen=assess(net,np.random.default_rng(seed+749),draws,steps,centers,class_of,radius,latent,manual)
                a,y,mode_hat,d,energy,scale,inside,right,metrics=out_gen
                np.savez_compressed(out/f"gen_{seed}_{kind}_{condition}.npz",x=a,tag=y,mode=mode_hat,
                                    distance=d,energy=energy,scale=scale,inside=inside,valid=right,
                                    truth=x,truth_mode=mode,centers=centers,class_of=class_of,radius=radius)
                row=dict(seed=seed,kind=kind,condition=condition,accuracy=acc,radius=radius,**metrics)
                summary.append(row)
                if seed==seeds[0]:
                    example[kind,condition]=out_gen
                print(json.dumps(row),flush=True)
    (out/"metrics.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
    with (out/"training.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(("seed","type","epoch","energy"))
        writer.writerows(training)
    centers,x,mode,_,_,_=dataset(seeds[0])
    mean=x.mean(axis=0)
    _,_,pca=np.linalg.svd(x-mean,full_matrices=False)
    fig, axes=plt.subplots(1,4,figsize=(12,3.2),sharex=True,sharey=True)
    for ax,key in zip(axes,[(1,"tag_only_random"),(2,"tag_only_random"),
                            (2,"inferred_cluster_latent"),(3,"tag_only_random")]):
        g,y,_,_,_,_,inside,right,_=example[key]
        t=(x-mean)@pca[:2].T
        pred=(g-mean)@pca[:2].T
        for k in range(6):
            ax.scatter(*t[mode==k].T,s=5,alpha=.28)
        for label,c in enumerate(("tab:blue","tab:orange","tab:green")):
            ax.scatter(*pred[y==label].T,s=7,marker="+",c=c)
        ax.set(title=f"Type {key[0]} | {'Tag + latent' if 'inferred' in key[1] else 'Tag only'}",
               xlabel="Train PCA 1",xlim=(-7,7),ylim=(-7,7))
    axes[0].set_ylabel("Train PCA 2")
    fig.tight_layout()
    fig.savefig(out/"generated.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--two-stage",action="store_true")
    args=parser.parse_args()
    run(args.pilot,args.two_stage)
