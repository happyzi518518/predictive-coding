"""MNIST Type I/II/III reconstruction with a documented stable solver and independent evaluation."""

import argparse
import csv
import gzip
import json
import os
from pathlib import Path
import sys
from time import perf_counter, sleep

os.environ['OPENBLAS_NUM_THREADS']='1'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
REPRO=HERE.parent
sys.path.insert(0,str(REPRO))
from mnist_runs import choose, graph, kmeans

SEEDS=(610,611,612,613,614)
EVAL_SEED=9031


def read_data(train):
    prefix='train' if train else 't10k'
    p=REPRO/'data'
    images=np.frombuffer(gzip.decompress((p/f'{prefix}-images-idx3-ubyte.gz').read_bytes()),dtype=np.uint8)[16:].copy()
    labels=np.frombuffer(gzip.decompress((p/f'{prefix}-labels-idx1-ubyte.gz').read_bytes()),dtype=np.uint8)[8:].copy()
    return torch.from_numpy(images.reshape(-1,784)).float()/255,torch.from_numpy(labels.astype(np.int64))


def save_json(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')


def split(y,seed):
    old=REPRO/'outputs/multimodal_mnist_normalized_step'/f'split_{seed}.npz'
    if old.is_file():
        with np.load(old) as saved:
            return saved['train_indices'].copy()
    return choose(np.random.default_rng(seed),y.numpy(),100)


class ViewNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(nn.Linear(784,192),nn.ReLU(),nn.Linear(192,64),nn.ReLU())
        self.head=nn.Linear(64,10)

    def forward(self,x):
        return self.head(self.features(x))


def evaluator(train,y,ref,ref_y,exclude,out):
    torch.manual_seed(EVAL_SEED)
    rng=np.random.default_rng(EVAL_SEED)
    pool=np.setdiff1d(np.arange(len(train)),np.unique(np.concatenate(exclude)))
    train_ids=rng.choice(pool,42000,replace=False)
    rng_t=torch.Generator().manual_seed(EVAL_SEED+1)
    net=ViewNet()
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    train_ids=torch.from_numpy(train_ids)
    history=[]
    for i in range(9):
        for ix in train_ids[torch.randperm(len(train_ids),generator=rng_t)].split(256):
            logit=net(train[ix]); loss=nn.functional.cross_entropy(logit,y[ix]); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            acc=float((net(ref).argmax(1)==ref_y).float().mean())
        history.append(acc)
    torch.save(net.state_dict(),out/'independent_evaluator.pt')
    np.save(out/'evaluator_training_indices.npy',train_ids.numpy())
    print('Independent classifier',history[-1],flush=True)
    return net.eval(),history


class PCN:
    def __init__(self,kind,seed):
        self.dims,self.edges,self.kinds=graph(kind,image=True)
        self.kind=kind
        g=torch.Generator().manual_seed(seed)
        self.weights=[torch.randn((self.dims[b],self.dims[a]),generator=g)*(.5/self.dims[a]**.5) for a,b in self.edges]
        self.bias=[torch.zeros(n) for n in self.dims]
        self.targets={b for _,b in self.edges}

    def state(self,count,seed=None):
        gen=torch.Generator().manual_seed(seed) if seed is not None else None
        return [torch.randn((count,d),generator=gen) if gen else torch.zeros((count,d)) for d in self.dims]

    def load(self,weights,bias):
        self.weights=[x.clone() for x in weights]
        self.bias=[x.clone() for x in bias]

    def prediction(self,values):
        activities=[v.relu() if k==2 else v.tanh() if k==1 else v for v,k in zip(values,self.kinds)]
        predictions=[b.expand_as(v).clone() for b,v in zip(self.bias,values)]
        for (i,j),w in zip(self.edges,self.weights):
            predictions[j].addmm_(activities[i],w.T)
        residual=[v-p if j in self.targets else torch.zeros_like(v) for j,(v,p) in enumerate(zip(values,predictions))]
        return activities,residual

    def gradient(self,values,activities,errors):
        negative=[-e for e in errors]
        for (a,b),w in zip(self.edges,self.weights):
            k=self.kinds[a]
            rec=errors[b]@w
            if k==2:
                rec*=values[a]>0
            elif k==1:
                rec*=1-activities[a].square()
            negative[a]+=rec
        return negative

    def direct_class(self,x):
        z=x
        for i in range(3):
            z=z@self.weights[i].T+self.bias[i+1]
            if i<2:
                z=z.relu()
        return z

    def top_down(self,z):
        assert self.kind>1
        u=z.tanh()@self.weights[6].T+self.bias[4]
        x=u.relu()@self.weights[4].T+self.bias[0]
        return x,u

    def feedforward_start(self,x,y):
        z=self.state(len(x))
        z[0]=x.clone()
        z[3]=y.clone()
        for i in range(2):
            source=z[i].relu() if i else z[i]
            z[i+1]=source@self.weights[i].T+self.bias[i+1]
        if self.kind>1:
            z[4]=x@self.weights[3].T+self.bias[4]
            z[5]=z[4].relu()@self.weights[5].T+self.bias[5]
        return z

    def bound(self):
        return 1.+sum(float(torch.linalg.matrix_norm(w,ord=2)) for w in self.weights)

    def match_state(self,x,y,seconds=0.):
        initial=self.feedforward_start(x,y)
        fixed={0:x,3:y}
        if seconds:
            return self.evolve(initial,fixed,(seconds,),bound=self.bound())[seconds][0]
        return initial

    def fit(self,x,y,xv,yv,seed,epochs):
        hist=[]
        best=-1.
        best_params=None
        rng=np.random.default_rng(seed+381)
        for ep in range(epochs):
            speed=self.bound()
            pred_step=min(.12,.75/(speed*speed))
            energy=[]
            for idx in rng.permutation(len(x)).reshape(-1,50):
                v=self.feedforward_start(x[idx],y[idx])
                for _ in range(30):
                    a,r=self.prediction(v)
                    delta=self.gradient(v,a,r)
                    for i in range(1,len(v)):
                        if i!=3:
                            v[i].add_(delta[i],alpha=pred_step)
                a,r=self.prediction(v)
                energy.append(sum(float(z.square().sum(1).mean()) for z in r)*.5)
                norm=[max(1.,float(h.square().sum(1).mean())) for h in a]
                for (i,j),w in zip(self.edges,self.weights):
                    rate=min(.18,.35/norm[i])
                    w.mul_(1-.02*rate).add_(r[j].T@a[i]/len(idx),alpha=rate)
                for j in self.targets:
                    parents=[norm[i] for i,k in self.edges if k==j]
                    self.bias[j].add_(r[j].mean(0),alpha=min(.1,.35/max(parents)))
            accuracy=float((self.direct_class(xv).argmax(1)==yv).float().mean())
            hist.append(dict(epoch=ep+1,train_energy=float(np.mean(energy)),forward_validation=accuracy,bound=speed))
            if accuracy>best:
                best=accuracy
                best_params=([w.clone() for w in self.weights],[b.clone() for b in self.bias])
        self.load(*best_params)
        return hist,best

    def evolve(self,init,clamp,times,method='split',bound=None,errors=None,step_scale=1.,activity_decay=0.):
        """Integrate explicit error/value equations, splitting the error leak exactly."""
        limit=self.bound() if bound is None else bound
        dt_cap=(min(.01,.12/limit) if method=='split' else .0005)*step_scale
        segments=[round(t*4) for t in times]
        n_per_tick=int(np.ceil(.25/dt_cap))
        dt=.25/n_per_tick
        h=dt/.1
        leak=-np.expm1(-h)
        v=[z.clone() for z in init]
        e=[torch.zeros_like(z) for z in v] if errors is None else [z.clone() for z in errors]
        pieces={}
        whole={i:x for i,x in clamp.items() if isinstance(i,int)}
        mask={i[0]: (i[1],x) for i,x in clamp.items() if isinstance(i,tuple)}
        for i,x in whole.items():
            v[i].copy_(x)
        for i,(sel,x) in mask.items():
            v[i][:,sel]=x
        last=0
        for t,segment in zip(times,segments):
            for step in range(last,segment*n_per_tick):
                a,r=self.prediction(v)
                if method=='split':
                    for old,new in zip(e,r):
                        old.add_(new-old,alpha=leak)
                dv=self.gradient(v,a,e)
                if method=='euler':
                    for old,new in zip(e,r):
                        old.add_(new-old,alpha=h)
                for i,val in enumerate(v):
                    if i not in whole:
                        if activity_decay:
                            dv[i].add_(val,alpha=-activity_decay)
                        if i in mask:
                            dv[i][:,mask[i][0]]=0.
                        val.add_(dv[i],alpha=h)
            last=segment*n_per_tick
            for i,(sel,x) in mask.items():
                assert torch.equal(v[i][:,sel],x)
            finite=torch.stack([a.isfinite().all(1) for a in v+e]).all(0)
            act,r=self.prediction(v)
            dr=self.gradient(v,act,e)
            if activity_decay:
                for i in range(len(v)):
                    dr[i].add_(v[i],alpha=-activity_decay)
            for i in whole:
                dr[i].zero_()
            for i,(sel,_) in mask.items():
                dr[i][:,sel]=0.
            speed=(torch.cat(dr+[y-x for x,y in zip(e,r)],1).square().mean(1).sqrt()/.1).numpy()
            energy=(.5*sum(a.square().sum(1) for a in r)).numpy()
            pieces[t]=([z.clone() for z in v],finite.numpy(),speed,energy,last,dt)
        return pieces


def feature_metrics(independent,gen,target,ref,ref_y,train_features,reference_centers,mean,sd):
    v=torch.from_numpy(gen).float()
    finite=v.isfinite().all(1)
    if not finite.any():
        return dict(n=len(gen),finite=0,accuracy=None)
    raw=v[finite]
    v=raw.clamp(0.,1.)
    label=torch.as_tensor(target)[finite]
    f=independent.features(v)
    pred=independent.head(f).argmax(1)
    f=((f-mean)/sd).numpy()
    ref=((ref-mean)/sd).numpy()
    nnd,index=torch.cdist(torch.from_numpy(f),train_features).min(1)
    k=lambda a,b: (a@b.T/a.shape[1]+1)**3
    xx,yy,xy=k(f,f),k(ref,ref),k(f,ref)
    # Unbiased KID on the fixed independent feature vectors.
    kid=(xx.sum()-np.trace(xx))/(len(f)*(len(f)-1))+(yy.sum()-np.trace(yy))/(len(ref)*(len(ref)-1))-2*xy.mean()
    within=[]
    for c in range(10):
        a,b=f[label.numpy()==c],ref[ref_y==c]
        if len(a)<2:
            continue
        sd_ratio=float(np.sqrt(a.var(0).mean()/b.var(0).mean()))
        centers,radius=reference_centers[c]
        distance,nearest=torch.cdist(torch.from_numpy(a),centers).min(1)
        plausible=distance<=radius
        coverage=nearest[plausible].bincount(minlength=3)
        within.append(dict(tag=c,n=len(a),true_classifier_hits=int((pred[label==c]==c).sum()),
             class_cov_fro=float(np.linalg.norm(np.cov(a.T,ddof=0)-np.cov(b.T,ddof=0))),
             feature_pair_distance=float(torch.pdist(torch.from_numpy(a)).mean()),
             reference_pair_distance=float(torch.pdist(torch.from_numpy(b)).mean()),
             within_spread=sd_ratio,train_feature_cluster_hist=coverage.tolist(),outside_feature_radius=int((~plausible).sum())))
    return dict(n=len(gen),finite=int(finite.sum()),accuracy=float((pred==label).float().mean()),kid=float(kid),
        nearest_training_feature_median=float(nnd.median()),distinct_nearest_training=int(index.unique().numel()),
        pixel_duplicates_after_rounding=int(len(v)-((255*v).round()).unique(dim=0).size(0)),
        outside_pixel_range=float(((raw<0.)|(raw>1.)).float().mean()),by_tag=within)


def gmm_latent(net,train,y,validation,val_y,seed):
    sys.path.insert(0,str(REPRO/'type3_sampling'))
    from sampling import fit_mixture, log_likelihood, sampled_prior
    train_z=net.match_state(train,torch.eye(10)[y],2.)[5].numpy()
    valid_z=net.match_state(validation,torch.eye(10)[val_y],2.)[5].numpy()
    bank={}; choices=[]
    for c in range(10):
        p=[fit_mixture(train_z[y.numpy()==c],k,seed+99+8*c+k) for k in (1,2,3,4)]
        v=valid_z[val_y.numpy()==c]
        scores=[float(np.logaddexp.reduce(log_likelihood(v,model),axis=1).mean()) for model in p]
        i=int(np.argmax(scores))
        bank[c]=p[i]
        choices.append(dict(tag=c,k=i+1,validation_likelihood=scores))
    # Auxiliary diagnostic: does an ordinary readout see information not carried
    # by the network's nominal top-down path? No class vector enters this decoder.
    train_basis=np.c_[np.ones(len(train_z)),train_z]
    val_basis=np.c_[np.ones(len(valid_z)),valid_z]
    penalties=np.diag([0.,1.,1.,1.,1.,1.])
    options=[np.linalg.solve(train_basis.T@train_basis+lam*penalties,train_basis.T@train.numpy())
             for lam in (.01,.1,1.,10.)]
    mse=[float(np.mean((val_basis@b-validation.numpy())**2)) for b in options]
    chosen=int(np.argmin(mse))
    return bank, choices, sampled_prior, options[chosen],dict(l2=(.01,.1,1.,10.)[chosen],val_pixel_mse=mse)


def readouts(net,kind,seed,train,y,val,val_y,test,test_y,draws,run_extensions):
    g=torch.Generator().manual_seed(seed+74)
    requested=torch.arange(10).repeat_interleave(draws)
    tags=torch.eye(10)[requested]
    init=net.state(len(requested),seed+1011)
    for value in init:
        value[::draws].zero_()
    records={}
    notes={}
    masks={}
    t=perf_counter()
    method='M'+str(kind)
    fixed={3:tags}
    if kind==2:
        z=net.match_state(train,torch.eye(10)[y],2.)[5]
        centers=torch.stack([kmeans(z[y==i],k=3) for i in range(10)])
        fixed[5]=centers[requested,torch.arange(len(requested))%draws%3]
        notes['M2_latent_centers']=centers.numpy().tolist()
    bound=net.bound()
    def evaluate_case(key,x,clamp):
        start=perf_counter()
        reached=net.evolve(x,clamp,(3,12,30),bound=bound)
        elapsed=perf_counter()-start
        for stage,result in reached.items():
            v,finite,speed,energy,steps,dt=result
            records[f'{key}_{stage}']=v[0].numpy()
            notes[f'{key}_{stage}']=dict(batch_seconds_through_30=elapsed,activity_steps=steps,dt=dt,finite=int(finite.sum()),
                energy_median=float(np.median(energy[finite])) if finite.any() else None,
                speed_median=float(np.median(speed[finite])) if finite.any() else None)
            masks[f'{key}_{stage}_speed']=speed
            masks[f'{key}_{stage}_energy']=energy
    if not run_extensions:
        evaluate_case(method,init,fixed)
        if kind==3:
            true=torch.cat([test[test_y==i][:draws] for i in range(10)])
            known=np.ones((28,28),bool); known[7:21,7:21]=False
            known=tuple(np.flatnonzero(known.flatten()).tolist())
            hidden=np.setdiff1d(np.arange(784),np.asarray(known))
            observed=true[:,known]
            partial=net.feedforward_start(torch.zeros_like(true),tags)
            partial[0][:,known]=observed
            evaluate_case('M4',partial,{3:tags,(0,known):observed})
            records['M4_true']=true.numpy()
            records['M4_class_mean']=torch.stack([train[y==c].mean(0) for c in range(10)])[requested].numpy()
            masks['hidden']=hidden
            warm=net.match_state(true,tags,2.)
            evaluate_case('M3_sample_warm',warm,{3:tags})
            records['M3_sample_decoder']=net.top_down(warm[5])[0].numpy()
    else:
        bank,choices,sampler,linear,linear_config=gmm_latent(net,train,y,val,val_y,seed)
        rng=np.random.default_rng(seed+512)
        rng_z=np.concatenate([sampler(bank[i],draws,rng) for i in range(10)])
        latent=torch.from_numpy(rng_z).float()
        image,bridge=net.top_down(latent)
        warm=net.feedforward_start(image,tags)
        warm[4],warm[5]=bridge,latent
        records['M5']=image.numpy()
        for c,p in bank.items():
            for key,value in zip(('p','mu','cov'),p):
                masks[f'GMM_{c}_{key}']=value
        masks['M5_latent']=rng_z
        masks['ridge_readout_params']=linear
        notes['M5_config']=choices
        notes['M5_ridge_config']=linear_config
        evaluate_case('M6',warm,{3:tags})
        ridge=(np.c_[np.ones(len(rng_z)),rng_z]@linear).astype(np.float32)
        records['M5_ridge']=ridge
        ridge_warm=net.feedforward_start(torch.from_numpy(ridge),tags)
        ridge_warm[5]=latent
        evaluate_case('M6_ridge',ridge_warm,{3:tags})
    return requested.numpy(),records,notes,masks


@torch.no_grad()
def forward_only(net,data):
    return net.direct_class(data)


def fig(out,seed,rows,draws):
    labels=list(rows)
    fig,axes=plt.subplots(len(rows),10,figsize=(11,1.1*len(rows)),squeeze=False,layout='constrained')
    for row,key in enumerate(labels):
        for c in range(10):
            ax=axes[row,c]; im=rows[key][c*draws].reshape(28,28)
            ax.imshow(im,cmap='gray',vmin=0.,vmax=1.); ax.set_xticks([]); ax.set_yticks([])
            if c==0: ax.set_ylabel(key,rotation=0,ha='right',fontsize=8)
            if row==0: ax.set_title(str(c))
    fig.savefig(out/f'generated_{seed}.png',dpi=155)
    plt.close(fig)


def all_images(out,seed,rows,draws):
    for name, source in rows.items():
        a=np.clip(source,0,1).reshape(10,draws,28,28)
        # Atlas row is target class, column is pre-registered draw index.
        canvas=a.transpose(0,2,1,3).reshape(280,28*draws)
        plt.imsave(out/f'atlas_{seed}_{name}.png',canvas,cmap='gray',vmin=0,vmax=1)


@torch.no_grad()
def measure(ind,records,labels,feat_ref,ref_y,train_f,centers,mean,sd,pack):
    rows={}
    for key,img in records.items():
        if key.endswith(('true','mean')):
            continue
        row=feature_metrics(ind,img,labels,feat_ref,ref_y,train_f,centers,mean,sd)
        if key.startswith('M4'):
            h=pack['hidden']; x=img.clip(0,1)[:,h]; t=records['M4_true'][:,h]
            row.update(missing_mae=float(np.mean(abs(x-t))),missing_mse=float(np.mean((x-t)**2)),
                       class_mean_mae=float(np.mean(abs(records['M4_class_mean'][:,h]-t))),
                       missing_zero_mae=float(np.mean(abs(t))))
        rows[key]=row
    return rows


def old_audit(out,train,seeds):
    """Same failing checkpoints, same starts, stable split compared with historical Euler."""
    report=[]
    for seed in seeds:
        for kind in (1,2,3):
            path=REPRO/'outputs/multimodal_mnist_normalized_step'/f'model_{seed}_Type_{kind}.pt'
            if not path.is_file():
                continue
            cached=torch.load(path,map_location='cpu',weights_only=True)
            model=PCN(kind,seed); model.load(cached['M'],cached['bias'])
            initial=model.state(10,seed+7400)
            fixed={3:torch.eye(10)}
            trials={}
            for method in ('euler','split'):
                end=model.evolve(initial,fixed,(1.5,),method=method)[1.5]
                trials[method]=dict(dt=end[-1],finite=int(end[1].sum()),
                    amplitude=float(end[0][0][end[1]].abs().max()) if end[1].any() else None)
            report.append(dict(seed=seed,kind=kind,results=trials))
    save_json(out/'old_checkpoint_diagnostic.json',report)


def build_reference(ind,train,y,ref,ref_y,val,val_y):
    with torch.no_grad():
        tr=ind.features(train)
        f=ind.features(ref)
        calibration=ind.features(val)
        mean=calibration.mean(0); sd=calibration.std(0).clamp_min(.03)
        standardized=(tr-mean)/sd
        centers=[]
        for i in range(10):
            prototypes=kmeans(standardized[y==i],k=3)
            distances=torch.cdist((calibration[val_y==i]-mean)/sd,prototypes).amin(1)
            centers.append((prototypes,distances.quantile(.95)))
    return f,ref_y.numpy(),standardized,centers,mean,sd


def wait_for_baseline(path,seed):
    deadline=perf_counter()+600
    while perf_counter()<deadline:
        try:
            metrics=json.loads((path/'metrics.json').read_text(encoding='utf-8'))
            if any(row['seed']==seed for row in metrics):
                return
        except (FileNotFoundError,json.JSONDecodeError):
            pass
        sleep(2.)
    raise TimeoutError(f'Baseline results for seed {seed} did not finish')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--from-baseline',type=Path)
    p.add_argument('--classifier-from',type=Path)
    p.add_argument('--epochs',type=int,default=36)
    args=p.parse_args(); out=args.out.resolve()
    assert out.is_relative_to(HERE)
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(3); torch.set_num_interop_threads(1)
    seeds=SEEDS[:1] if args.pilot else SEEDS
    draws=9 if args.pilot else 12
    train,y=read_data(True); alltest,ally=read_data(False)
    eval_rng=np.random.default_rng(EVAL_SEED+413)
    permutation=np.stack([eval_rng.permutation(np.flatnonzero(ally.numpy()==i))[:220] for i in range(10)])
    val_ids=permutation[:,:80].ravel(); test_ids=permutation[:,80:].ravel()
    val,val_y=alltest[val_ids],ally[val_ids]
    test,test_y=alltest[test_ids],ally[test_ids]
    ind=ViewNet()
    if args.from_baseline or args.classifier_from:
        baseline=args.from_baseline or args.classifier_from
        ind.load_state_dict(torch.load(baseline/'independent_evaluator.pt',weights_only=True)); ind.eval()
        history=json.loads((baseline/'config.json').read_text())['independent_accuracy_by_epoch']
        torch.save(ind.state_dict(),out/'independent_evaluator.pt')
        np.save(out/'evaluator_training_indices.npy',np.load(baseline/'evaluator_training_indices.npy'))
    else:
        ind,history=evaluator(train,y,test,test_y,[split(y,s) for s in SEEDS],out)
    if not args.from_baseline:
        old_audit(out,train,(610,) if args.pilot else (610,611,612))
    save_json(out/'config.json',dict(command=sys.argv,seeds=seeds,draws_per_digit=draws,train_per_digit=100,epochs=args.epochs,
        val_ids=val_ids.tolist(),test_ids=test_ids.tolist(),independent_accuracy_by_epoch=history,extension=bool(args.from_baseline)))
    rows=[]
    for seed in seeds:
        if args.from_baseline:
            wait_for_baseline(args.from_baseline,seed)
        ids=split(y,seed); x,tag=train[ids],y[ids]
        reference=build_reference(ind,x,tag,test,test_y,val,val_y)
        gen={}; run_notes={}; saved={}; meta=[]
        for kind in ((3,) if args.from_baseline else (1,2,3)):
            net=PCN(kind,seed)
            if args.from_baseline:
                prior=torch.load(args.from_baseline/f'pc_{seed}_{kind}.pt',weights_only=True)
                net.load(prior['M'],prior['bias'])
                best=prior['best_validation']
            else:
                t0=perf_counter(); hist,best=net.fit(x,torch.eye(10)[tag],val,val_y,seed,args.epochs)
                torch.save(dict(M=net.weights,bias=net.bias,history=hist,best_validation=best),out/f'pc_{seed}_{kind}.pt')
                print('Fit',seed,kind,best,'seconds',round(perf_counter()-t0,2),flush=True)
            supervised=float((forward_only(net,test).argmax(1)==test_y).float().mean())
            meta.append(dict(kind=kind,val_forward=best,test_forward=supervised))
            labels,results,meta_notes,pack=readouts(net,kind,seed,x,tag,val,val_y,test,test_y,draws,bool(args.from_baseline))
            gen.update(results); run_notes.update(meta_notes); saved.update(pack)
        metrics=measure(ind,gen,labels,*reference,saved)
        np.savez_compressed(out/f'images_{seed}.npz',target=labels,train_indices=ids,**gen,**saved)
        all_images(out,seed,{s:x for s,x in gen.items() if not s.endswith(('true','mean'))},draws)
        fig(out,seed,{s:x for s,x in gen.items() if s.endswith('_30') or s.startswith('M5')},draws)
        result=dict(seed=seed,model=meta,generation=metrics,dynamics=run_notes)
        rows.append(result); save_json(out/'metrics.json',rows)
        print('Evaluated',seed,{k:v['accuracy'] for k,v in metrics.items()},flush=True)


if __name__=='__main__':
    main()
