"""Three-input, two-output Sun Figure 4/5 reconstruction and SVD check."""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from local_pc import HERE, LocalPC


def run(symmetric):
    out=HERE/"outputs"/("sun_shallow_symmetric" if symmetric else "sun_shallow")
    out.mkdir(exist_ok=True)
    seeds=[2010,2011,2012]
    (out/"config.json").write_text(json.dumps(dict(seeds=seeds,dims=[3,2],epochs=6,dt=.001,tau=.05,
             gamma=.1,batch=20,steps_train=4000,steps_generate=10000,n_train=200,draws_per_class=150,
             symmetric_feedback=symmetric),
             indent=2),encoding="utf-8")
    report=[]
    fig,axes=plt.subplots(1,4,figsize=(12,3.5),sharex=True,sharey=True)
    for seed in seeds:
        rng=np.random.default_rng(seed)
        center=np.array([[1.25,.35,-.60],[-.25,1.45,.85]])@np.linalg.qr(rng.normal(size=(3,3)))[0]
        tag=np.eye(2)
        learned=tag@np.linalg.pinv(center.T)
        restored=(np.linalg.pinv(learned)@tag).T
        err=float(np.max(np.abs(restored-center)))
        assert err<1e-12
        labels=np.tile(np.arange(2),100)
        train=center[labels]+rng.normal(0,.18,(len(labels),3))
        test_labels=np.tile(np.arange(2),150)
        test=center[test_labels]+rng.normal(0,.18,(len(test_labels),3))
        _,_,basis=np.linalg.svd(train-train.mean(0),full_matrices=False)
        for wi,wd in enumerate((0.,.05)):
            rng=np.random.default_rng(seed+978)
            model=LocalPC([3,2],[(0,1)],[0,0],rng,independent=not symmetric)
            for _ in range(6):
                for ix in rng.permutation(len(train)).reshape(-1,20):
                    state=model.new(rng,0.,batch=len(ix))
                    model.run(state,{0:train[ix],1:tag[labels[ix]]},4000,.001,.05,
                              gamma=.1,wd=wd,train=True)
            model.save(out/f"model_{seed}_{wd}.npz")
            eval_state=model.new(rng,0.,batch=len(test))
            model.run(eval_state,{0:test},1500,.001,.05)
            accuracy=float((model.layer(eval_state[0],1).argmax(1)==test_labels).mean())
            for ai,ad in enumerate((0.,.05)):
                rng=np.random.default_rng(seed+701)
                y=np.repeat(np.arange(2),150)
                state=model.new(rng,1.,batch=len(y))
                model.layer(state[1],0)[:]=0.
                model.run(state,{1:tag[y]},10000,.001,.05,ad=ad)
                x=model.layer(state[0],0)
                d=np.linalg.norm(x-center[y],axis=1)
                rms=np.mean(np.std(x.reshape(2,-1,3),axis=1))
                report.append(dict(seed=seed,wd=wd,ad=ad,distance=float(d.mean()),spread=float(rms),
                                   accuracy=accuracy,energy=float(np.square(model.residual(state[0])).sum()/len(x)/2),
                                   svd_error=err))
                np.savez(out/f"generated_{seed}_{wd}_{ad}.npz",x=x,tag=y,centers=center,
                         train=train,train_labels=labels,distance=d)
                if seed==seeds[0]:
                    ax=axes[wi*2+ai]
                    for c,color in enumerate(("tab:blue","tab:orange")):
                        ax.scatter(*(train[labels==c]@basis[:2].T).T,c=color,s=6,alpha=.3)
                        ax.scatter(*(x[y==c]@basis[:2].T).T,c=color,s=9,marker="+")
                    ax.set(title=f"WD {wd} | AD {ad}",xlabel="PC1")
    axes[0].set_ylabel("PC2")
    fig.tight_layout()
    fig.savefig(out/"generated.png",dpi=150)
    plt.close(fig)
    (out/"metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--symmetric",action="store_true")
    run(parser.parse_args().symmetric)
