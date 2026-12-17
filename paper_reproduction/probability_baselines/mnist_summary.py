"""Cross-seed reporting and paired image-based diagnostics for frozen MNIST weights."""

import argparse
import csv
from pathlib import Path
import json

from mnist_pcn import HERE,SEEDS,PCN,ViewNet,wait_for_baseline
import numpy as np
import torch


def measure_seed(ind,base,extend,seed):
    with np.load(base/f'images_{seed}.npz') as a,np.load(extend/f'images_{seed}.npz') as b:
        n=len(a['target']); label=torch.tensor(a['target'])
        assert np.array_equal(a['target'],b['target'])
        objects={
            'M3_short':a['M3_3'],'M3_long':a['M3_30'],'warm_sample':a['M3_sample_warm_30'],
            'M5':b['M5'],'M6_short':b['M6_3'],'M6_long':b['M6_30'],
            'M5_ridge':b['M5_ridge'],'M6_ridge':b['M6_ridge_30']}
        features={}
        correct={}
        for name,items in objects.items():
            f=ind.features(torch.from_numpy(items).float().clip(0,1))
            features[name]=f
            correct[name]=ind.head(f).argmax(1)==label
        pairs=[]
        for left,right in (('M3_short','M3_long'),('M3_long','warm_sample'),('M5','M6_short'),('M5','M6_long'),('M5_ridge','M6_ridge')):
            c1,c2=correct[left],correct[right]
            both=c1&c2
            spread=[]
            for l in range(10):
                take=both&(label==l)
                if take.sum()<2:
                    continue
                fs=[features[k][take].var(0,unbiased=False).mean().sqrt().item() for k in (left,right)]
                spread.append(fs)
            pairs.append(dict(left=left,right=right,n=n,rescued=int((~c1&c2).sum()),lost=int((c1&~c2).sum()),
                              both_correct=int(both.sum()),within_spread_on_both=np.mean(spread,axis=0).tolist() if spread else None,
                              comparable_classes=len(spread)))
    net=PCN(3,seed)
    state=torch.load(base/f'pc_{seed}_3.pt',weights_only=True)
    net.load(state['M'],state['bias'])
    # The same nonzero baseline start in each class, at the same physical horizon.
    draw=n//10
    idx=np.arange(10)*draw+1
    initial=[v[idx] for v in net.state(n,seed+1011)]
    labels=torch.eye(10)
    starts=[net.evolve(initial,{3:labels},(3,30),step_scale=k) for k in (1.,.5)]
    step_results=[]
    for t in (3,30):
        a,b=[p[t][0][0] for p in starts]
        p,q=[ind(z.clip(0,1)).argmax(1) for z in (a,b)]
        step_results.append(dict(time=t,main_dt=starts[0][t][-1],half_dt=starts[1][t][-1],
            pixel_mean_absolute_delta=float((a-b).abs().mean()),classification_changes=int((p!=q).sum()),n=len(p)))
    return pairs,step_results


def long_probe(ind,base,extend,seed,out,meta):
    with np.load(base/f'images_{seed}.npz') as a,np.load(extend/f'images_{seed}.npz') as b:
        label=a['target']; draw=len(label)//10
        select=(np.arange(10)[:,None]*draw+np.arange(3)).ravel()
        target=torch.from_numpy(label[select])
        tag=torch.eye(10)[target]
        outdata={'target':target.numpy(),'original_indices':select}
        rows=[]
        def load(kind):
            model=PCN(kind,seed)
            weights=torch.load(base/f'pc_{seed}_{kind}.pt',weights_only=True)
            model.load(weights['M'],weights['bias'])
            return model
        for key,kind in (('M1',1),('M2',2),('M3',3),('M4',3),('M6',3),('M6_ridge',3)):
            net=load(kind)
            fixed={3:tag}
            if key in ('M6','M6_ridge'):
                v=torch.from_numpy(b[('M5' if key=='M6' else 'M5_ridge')][select]).float()
                z=torch.from_numpy(b['M5_latent'][select]).float()
                initial=net.feedforward_start(v,tag)
                initial[5]=z
                if key=='M6':
                    initial[4]=net.top_down(z)[1]
                former=b[f'{key}_30'][select]
            elif key=='M4':
                truth=torch.from_numpy(a['M4_true'][select]); hidden=a['hidden']
                known=tuple(np.setdiff1d(np.arange(784),hidden).tolist()); obs=truth[:,known]
                initial=net.feedforward_start(torch.zeros_like(truth),tag); initial[0][:,known]=obs
                fixed[0,known]=obs
                former=a['M4_30'][select]
            else:
                initial=net.state(len(label),seed+1011)
                for val in initial:
                    val[::draw].zero_()
                initial=[v[select] for v in initial]
                if key=='M2':
                    centers=torch.as_tensor(meta['dynamics']['M2_latent_centers'])
                    fixed[5]=centers[target,torch.as_tensor(select%draw%3)]
                former=a[f'{key}_30'][select]
            for time,result in net.evolve(initial,fixed,(30,90)).items():
                v,finite,speed,energy,count,dt=result
                output=v[0].numpy()
                pred=ind(v[0].clamp(0,1)).argmax(1)
                row=dict(method=key,time=time,accuracy=float((pred==target).float().mean()),steps=count,
                         finite=int(finite.sum()),speed_median=float(np.median(speed)),n=len(output),
                         error_energy_median=float(np.median(energy)))
                if key=='M4':
                    row['missing_mae']=float(np.mean(np.abs(output[:,hidden].clip(0,1)-truth[:,hidden].numpy())))
                if time==30:
                    row['replay_mean_diff_to_original_30']=float(np.mean(np.abs(output-former)))
                rows.append(row)
                outdata[f'{key}_{time}']=output
        np.savez_compressed(out/f'long_{seed}.npz',**outdata)
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,required=True); parser.add_argument('--extension',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args(); out=args.out.resolve()
    assert out.is_relative_to(HERE)
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    ind=ViewNet(); ind.load_state_dict(torch.load(args.baseline/'independent_evaluator.pt',weights_only=True)); ind.eval()
    results=[]
    base=[]
    extra=[]
    with torch.no_grad():
        for seed in SEEDS:
            wait_for_baseline(args.baseline,seed)
            wait_for_baseline(args.extension,seed)
            row=next(row for row in json.loads((args.baseline/'metrics.json').read_text()) if row['seed']==seed)
            extra.append(next(row for row in json.loads((args.extension/'metrics.json').read_text()) if row['seed']==seed))
            base.append(row)
            pairs,steps=measure_seed(ind,args.baseline,args.extension,seed)
            long=long_probe(ind,args.baseline,args.extension,seed,out,row)
            results.append(dict(seed=seed,pairs=pairs,step_checks=steps,long_budget=long))
            (out/'paired.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
            print('Paired and long budget metrics',seed,flush=True)
    with (out/'per_seed.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f)
        w.writerow(('seed','method','n','finite','class_accuracy','kid','within_feature_spread_ratio','class_cov_fro',
                    'nearest_train_feature_median','distinct_nearest_train','pixel_duplicates','outside_pixel',
                    'missing_mae','mean_fill_mae','activity_steps','drift_speed_median'))
        for record in base+extra:
            for key,row in record['generation'].items():
                grouped=row.get('by_tag',[])
                dynamics=record['dynamics'].get(key,{})
                w.writerow((record['seed'],key,row['n'],row['finite'],row['accuracy'],row.get('kid'),
                    np.mean([x['within_spread'] for x in grouped]) if grouped else None,
                    np.mean([x['class_cov_fro'] for x in grouped]) if grouped else None,
                    row.get('nearest_training_feature_median'),row.get('distinct_nearest_training'),
                    row.get('pixel_duplicates_after_rounding'),row.get('outside_pixel_range'),
                    row.get('missing_mae'),row.get('class_mean_mae'),dynamics.get('activity_steps'),dynamics.get('speed_median')))


if __name__=='__main__':
    main()
