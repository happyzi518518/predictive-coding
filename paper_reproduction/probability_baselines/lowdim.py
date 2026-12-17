"""Raw-space and five-dimensional GMM comparison, with frozen PCN readouts."""

import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

HERE=Path(__file__).resolve().parent
REPRO=HERE.parent
sys.path.insert(0,str(REPRO/'type3_sampling'))
from sampling import FrozenTypeIII, direct, fit_mixture, log_likelihood, make_starts, quantile_distance, sampled_prior
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from local_pc import LocalPC
from multimodal import dataset, fit, graph

SEEDS=(2500,2501,2502,2503,2504)
N=96


def make_data(case,seed):
    if case=='equal':
        centers, train, mode, class_of, _,_=dataset(seed)
        weights=np.tile([.5,.5],(3,1))
    else:
        rng=np.random.default_rng(seed+5031)
        centers=rng.normal(size=(9,20))
        assert np.linalg.matrix_rank(centers)==9
        mode=np.repeat(np.arange(9),np.tile([70,20,10],3))
        class_of=np.repeat(np.arange(3),3)
        weights=np.tile([.7,.2,.1],(3,1))
        train=centers[mode]+rng.normal(0,.3,(len(mode),20))
        for m in range(9):
            group=mode==m
            train[group]+=centers[m]-train[group].mean(0)
    rng=np.random.default_rng(seed+89120)
    modes=np.repeat(np.arange(len(centers)),200)
    true=centers[modes]+rng.normal(0,.3,(len(modes),20))
    # Equal setting exactly preserves the old split and data generator.
    # Unequal setting preserves its frequencies in both independent partitions.
    counts_val=np.repeat(80,len(centers)) if case=='equal' else np.tile([168,48,24],3)
    counts_test=np.repeat(120,len(centers)) if case=='equal' else np.tile([252,72,36],3)
    if case=='equal':
        val=np.concatenate([true[modes==m][:n] for m,n in enumerate(counts_val)])
        test=np.concatenate([true[modes==m][80:] for m in range(len(centers))])
    else:
        val_mode=np.repeat(np.arange(len(centers)),counts_val)
        test_mode=np.repeat(np.arange(len(centers)),counts_test)
        val=centers[val_mode]+rng.normal(0,.3,(len(val_mode),20))
        test=centers[test_mode]+rng.normal(0,.3,(len(test_mode),20))
    val_mode=np.repeat(np.arange(len(centers)),counts_val)
    test_mode=np.repeat(np.arange(len(centers)),counts_test)
    radius=float(np.quantile(np.linalg.norm(val-centers[val_mode],axis=1),.95))
    return dict(centers=centers,train=train,train_mode=mode,class_of=class_of,weights=weights,
                val=val,val_mode=val_mode,test=test,test_mode=test_mode,radius=radius)


def diagonal_mixture(x,k,seed):
    """Diagonal EM with a small variance floor, independent of mode identities."""
    rng=np.random.default_rng(seed)
    best=-np.inf
    chosen=None
    for _ in range(3):
        center=x[rng.choice(len(x),k,replace=False)]
        weights=np.ones(k)/k
        var=np.broadcast_to(x.var(0)+1e-4,(k,x.shape[1])).copy()
        last=-np.inf
        for _ in range(100):
            delta=x[:,None]-center
            lp=np.log(weights)-.5*(np.log(2*np.pi*var).sum(1)+(delta**2/var).sum(2))
            denom=np.logaddexp.reduce(lp,axis=1)
            score=denom.sum()
            if score>best:
                best=score
                chosen=(weights,center,np.stack([np.diag(s) for s in var]))
            if abs(score-last)<1e-6:
                break
            last=score
            resp=np.exp(lp-denom[:,None])
            n=resp.sum(0)
            if np.any(n<1):
                break
            weights=n/len(x)
            center=resp.T@x/n[:,None]
            var=np.maximum(np.einsum('nk,nkd->kd',resp,(x[:,None]-center)**2)/n[:,None],1e-4)
    return chosen


def gmm(train, label, validation, val_label, seed, diagonal=False):
    models={}
    choices={}
    for tag in range(3):
        points=train[label==tag]
        check=validation[val_label==tag]
        fn=diagonal_mixture if diagonal else fit_mixture
        candidates=[fn(points,k,seed+5100+10*tag+k) for k in range(1,6)]
        ll=[float(np.logaddexp.reduce(log_likelihood(check,m),axis=1).mean()) for m in candidates]
        i=int(np.argmax(ll))
        models[tag]=candidates[i]
        choices[tag]=dict(k=i+1,validation_log_likelihood=ll)
    return models,choices


def autoencoder(data,seed,archive):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rng=np.random.default_rng(seed+143)
    net=nn.Sequential(nn.Linear(20,5),nn.Tanh(),nn.Linear(5,20))
    optim=torch.optim.Adam(net.parameters(),lr=.015)
    x=torch.from_numpy(data['train']).float()
    xv=torch.from_numpy(data['val']).float()
    best=float('inf')
    checkpoint=None
    loss_history=[]
    t=perf_counter()
    for epoch in range(24):
        for ii in np.array_split(rng.permutation(len(x)),15):
            y=x[ii]
            loss=(net(y)-y).square().mean()
            optim.zero_grad()
            loss.backward()
            optim.step()
        with torch.no_grad():
            val=float((net(xv)-xv).square().mean())
        loss_history.append(val)
        if val<best:
            best=val
            checkpoint={k:v.detach().clone() for k,v in net.state_dict().items()}
    net.load_state_dict(checkpoint)
    archive.update({f'AE_{k}':v.numpy() for k,v in checkpoint.items()})
    archive['AE_validation_mse']=np.asarray(loss_history)
    return net,perf_counter()-t,sum(p.numel() for p in net.parameters())


def fit_pc(data,case,seed,kind,out,archive):
    previous=(REPRO/'outputs/multimodal_two_stage'/f'model_{seed}_2.npz' if kind==2 else
              REPRO/'type3_followup/reproduction'/f'model_staged_{seed}.npz')
    model_path=previous
    train_time=0.
    if case!='equal' or not previous.is_file():
        rng=np.random.default_rng(seed+632)
        network=LocalPC(*graph(kind),rng,use_bias=True)
        t=perf_counter()
        loss=fit(network,data['train'],np.eye(3)[data['class_of'][data['train_mode']]],rng,24,1600,True)
        train_time=perf_counter()-t
        archive[f'PC{kind}_training_loss']=np.asarray(loss)
        model_path=out/f'{case}_{seed}_type{kind}.npz'
        network.save(model_path)
    with np.load(model_path) as p:
        wrapped=FrozenTypeIII(p,.1)
        count=p['weights'].size+p['feedback'].size+p['bias'].size
        assert np.array_equal(p['weights'],p['feedback'])
        active_count=p['weights'].size+p['bias'].size
    return wrapped,dict(checkpoint=str(model_path),train_seconds=train_time,parameters_with_tied=active_count,
                        stored_scalars=count)


def encode(net,x,tags):
    v=np.zeros((len(x),net.size))
    v[:,net.x]=x
    v[:,net.y]=np.eye(3)[tags]
    mask=net.tag_only.copy()
    mask[net.x]=True
    return net.integrate(v,np.zeros_like(v),mask,.02,(6,))[6][0][:,net.z]


def score(x, labels, data, directions):
    c,cl,r=data['centers'],data['class_of'],data['radius']
    dist=np.linalg.norm(x[:,None]-c,axis=2)
    near=dist.argmin(1)
    inside=dist.min(1)<=r
    report=[]
    for tag in range(3):
        q=labels==tag
        ids=np.flatnonzero(cl==tag)
        mode_count=[int(np.sum(q&inside&(near==i))) for i in ids]
        wrong=int(np.sum(q&inside&(cl[near]!=tag)))
        outside=int(np.sum(q&~inside))
        probs=np.array(mode_count+[wrong,outside])/q.sum()
        tv=.5*np.abs(probs-np.r_[data['weights'][tag],0.,0.]).sum()
        truth=data['test'][cl[data['test_mode']]==tag]
        within=[]
        for i in ids:
            chosen=x[q&inside&(near==i)]
            real=data['test'][data['test_mode']==i]
            spread=np.sqrt(chosen.var(0).mean()/real.var(0).mean()) if len(chosen)>1 else None
            cov_fro=np.linalg.norm(np.cov(chosen.T,ddof=0)-np.cov(real.T,ddof=0)) if len(chosen)>1 else None
            within.append(dict(mode=int(i),n=len(chosen),spread_ratio=None if spread is None else float(spread),
                covariance_fro_error=None if cov_fro is None else float(cov_fro),
                mean_error=float(np.linalg.norm(chosen.mean(0)-real.mean(0))) if len(chosen) else None))
        report.append(dict(tag=tag,mode_count=mode_count,correct=sum(mode_count),wrong=wrong,outside=outside,
                           total=int(q.sum()),tv=float(tv),sliced_w2=quantile_distance(x[q],truth,directions),within=within))
    return report


def run(case,seed,out):
    t0=perf_counter()
    data=make_data(case,seed)
    archive=dict(data)
    cls=data['class_of'][data['train_mode']]
    vcls=data['class_of'][data['val_mode']]
    ae, train_ae, ae_count=autoencoder(data,seed,archive)
    pc2, train2=fit_pc(data,case,seed,2,out,archive)
    pc3, train3=fit_pc(data,case,seed,3,out,archive)
    v0,e0,tag=make_starts(pc3,N,np.random.default_rng(seed+31320))
    archive.update(tag=tag,random_v=v0,random_e=e0)
    original=REPRO/'type3_sampling/run_02'/f'test_staged_{seed}.npz'
    keep_old=case=='equal' and original.is_file()
    rng=np.random.default_rng(seed+9420)
    directions=rng.normal(size=(20,64)); directions/=np.linalg.norm(directions,axis=0)
    values={}
    metadata={}
    for method in ('L0','L1','L2','L3'):
        start=perf_counter()
        if method=='L0':
            zz, vv=data['train'],data['val']
        elif method=='L1':
            with torch.no_grad():
                zz=ae[0](torch.from_numpy(data['train']).float()).numpy()
                vv=ae[0](torch.from_numpy(data['val']).float()).numpy()
        else:
            net=pc2 if method=='L2' else pc3
            zz=encode(net,data['train'],cls)
            vv=encode(net,data['val'],vcls)
        if method=='L3' and keep_old:
            path=REPRO/'type3_sampling/run_02'/f'priors_staged_{seed}.npz'
            with np.load(path) as previous, np.load(original) as draw:
                np.testing.assert_array_equal(data['test'],draw['reference_x'])
                np.testing.assert_array_equal(tag,draw['labels'])
                models={i:tuple(previous[f'F_{i}_{k}'] for k in ('weights','means','covariances')) for i in range(3)}
                latent=draw['latent_F']
                historical=draw['F_conditional_ls_x']
        else:
            models, choices=gmm(zz,cls,vv,vcls,seed,method=='L0')
            rng_m=np.random.default_rng(seed+31520)
            latent=np.concatenate([sampled_prior(models[i],N,rng_m) for i in range(3)])
        choices={i:dict(k=len(m[0])) for i,m in models.items()} if method=='L3' and keep_old else choices
        metadata[method]=dict(extra_parameters=sum(len(m[0])*(1+latent.shape[1]*(2 if method=='L0' else (1+latent.shape[1]))) for m in models.values()),
            choices=choices,fit_seconds=perf_counter()-start,reused=method=='L3' and keep_old)
        for i,model in models.items():
            for k,a in zip(('weights','means','covariance'),model):
                archive[f'{method}_{i}_{k}']=a
        archive[f'{method}_latent_draw']=latent
        t=perf_counter()
        if method=='L0':
            x=latent
        elif method=='L1':
            with torch.no_grad():
                x=ae[2](torch.from_numpy(np.tanh(latent)).float()).numpy()
        else:
            x=direct(net,latent,tag,True)
            if method=='L3' and keep_old:
                np.testing.assert_allclose(x,historical,atol=1e-11,rtol=0.)
        values[method]=x
        metadata[method]['decode_seconds']=perf_counter()-t
    v=v0.copy(); v[:,pc3.x]=values['L3']; v[:,pc3.z]=latent
    for k,init,err in (('L4',v,np.zeros_like(e0)),('L5',v0,e0)):
        start=perf_counter()
        state=pc3.integrate(init,err,pc3.tag_only,.02,(12,60))
        metadata[k]=dict(integrate_seconds=perf_counter()-start,rhs_per_draw_12=2400,rhs_per_draw_60=12000)
        for step, (av,ae,velocity) in state.items():
            values[f'{k}_{step}']=av[:,pc3.x]
            archive[f'{k}_{step}_state']=av
            archive[f'{k}_{step}_error']=ae
            archive[f'{k}_{step}_speed']=velocity
        if k=='L5' and keep_old:
            with np.load(original) as draw:
                np.testing.assert_allclose(values['L5_60'],draw['A_x'],atol=1e-10,rtol=0.)
    archive.update(values)
    np.savez_compressed(out/f'{case}_{seed}.npz',**archive)
    rows={k:score(x,tag,data,directions) for k,x in values.items()}
    result=dict(case=case,seed=seed,rows=rows,metadata=metadata,ae_parameters=ae_count,
                ae_train_seconds=train_ae,type2=train2,type3=train3,elapsed=perf_counter()-t0)
    print(case,seed,{k:round(np.mean([row['sliced_w2'] for row in v]),3) for k,v in rows.items()},flush=True)
    return result


def plot(out):
    fig,ax=plt.subplots(2,6,figsize=(12,4.4),layout='constrained')
    for row,case in enumerate(('equal','unequal')):
        with np.load(out/f'{case}_2500.npz') as data:
            real=data['test'][data['class_of'][data['test_mode']]==0]
            center=real.mean(0)
            basis=np.linalg.svd(real-center,full_matrices=False)[2][:2].T
            pr=(real-center)@basis
            for panel,name in zip(ax[row],('L0','L1','L2','L3','L4_60','L5_60')):
                sample=data[name][data['tag']==0]
                panel.scatter(*pr.T,s=5,c='gray',alpha=.25)
                panel.scatter(*((sample-center)@basis).T,s=8,marker='x',alpha=.6)
                panel.set(title=name,xlim=(-7,7),ylim=(-5,5))
                if panel==ax[row,0]: panel.set_ylabel(case)
    fig.savefig(out/'comparison.png',dpi=150)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args(); out=args.out.resolve()
    assert out.is_relative_to(HERE)
    out.mkdir(parents=True,exist_ok=False)
    cfg=dict(command=sys.argv,seeds=SEEDS,draws_per_tag=N,latent_size=5,ae_epochs=24,pc_epochs=24,
             gmm_k=[1,2,3,4,5],budgets=[12,60],noise_sd=.3)
    (out/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    seeds=SEEDS[:1] if args.smoke else SEEDS
    data=[]
    for case in ('equal','unequal'):
        for seed in seeds:
            trial=run(case,seed,out)
            data.append(trial)
            (out/'metrics.json').write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
    with (out/'per_seed.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f)
        w.writerow(('data','seed','method','hit','outside','wrong','tv','sliced_w2','within_spread','within_cov_error'))
        for item in data:
            for k,val in item['rows'].items():
                rows=[r for a in val for r in a['within'] if r['spread_ratio'] is not None]
                w.writerow((item['case'],item['seed'],k,sum(x['correct'] for x in val)/sum(x['total'] for x in val),
                    sum(x['outside'] for x in val),sum(x['wrong'] for x in val),np.mean([x['tv'] for x in val]),
                    np.mean([x['sliced_w2'] for x in val]),np.mean([x['spread_ratio'] for x in rows]) if rows else '',
                    np.mean([x['covariance_fro_error'] for x in rows]) if rows else ''))
    plot(out)


if __name__=='__main__':
    main()
