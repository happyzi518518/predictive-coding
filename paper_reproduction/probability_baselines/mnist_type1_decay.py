"""Re-evaluate Type I with Sun-style activity decay on the same frozen model and draws."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from mnist_pcn import (
    HERE, SEEDS, PCN, ViewNet, all_images, build_reference, fig, measure, read_data,
    save_json, wait_for_baseline,
)


@torch.no_grad()
def run(args):
    out=args.out.resolve()
    assert out.is_relative_to(HERE)
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    params=json.loads((args.baseline/'config.json').read_text())
    train,y=read_data(True)
    alltest,ally=read_data(False)
    vi,ti=params['val_ids'],params['test_ids']
    ind=ViewNet()
    ind.load_state_dict(torch.load(args.baseline/'independent_evaluator.pt',weights_only=True))
    ind.eval()
    draws=params['draws_per_digit']
    save_json(out/'config.json',dict(baseline=str(args.baseline),decay=args.decay,
        seeds=SEEDS,draws_per_digit=draws,full_times=(3,12,30),long_time=90,long_draws_per_digit=3))
    rows=[]
    for seed in SEEDS:
        wait_for_baseline(args.baseline,seed)
        with np.load(args.baseline/f'images_{seed}.npz') as old:
            ids=old['train_indices']
            labels=old['target']
            no_decay=old['M1_30']
        reference=build_reference(ind,train[ids],y[ids],alltest[ti],ally[ti],alltest[vi],ally[vi])
        net=PCN(1,seed)
        weights=torch.load(args.baseline/f'pc_{seed}_1.pt',weights_only=True)
        net.load(weights['M'],weights['bias'])
        tags=torch.eye(10)[torch.from_numpy(labels)]
        initial=net.state(len(labels),seed+1011)
        for value in initial:
            value[::draws].zero_()
        start=perf_counter()
        checkpoints=net.evolve(initial,{3:tags},(3,12,30),activity_decay=args.decay)
        records={}
        dynamics={}
        raw={}
        for time,(v,finite,speed,energy,steps,dt) in checkpoints.items():
            name=f'M1_{time}'
            records[name]=v[0].numpy()
            raw[f'{name}_speed']=speed
            raw[f'{name}_prediction_energy']=energy
            raw[f'{name}_regularized_energy']=energy+.5*args.decay*sum(x.square().sum(1) for x in v[:3]).numpy()
            dynamics[name]=dict(steps=steps,dt=dt,finite=int(finite.sum()),
                speed_median=float(np.median(speed)),energy_median=float(np.median(energy)),
                regularized_energy_median=float(np.median(raw[f'{name}_regularized_energy'])))
        seconds=perf_counter()-start
        scored=measure(ind,records,labels,*reference,{})
        subset=(np.arange(10)[:,None]*draws+np.arange(3)).ravel()
        long=net.evolve([v[subset] for v in initial],{3:tags[subset]},(30,90),activity_decay=args.decay)
        long_rows=[]
        for time,(v,finite,speed,energy,steps,dt) in long.items():
            pred=ind(v[0].clamp(0,1)).argmax(1).numpy()
            long_rows.append(dict(time=time,n=len(subset),accuracy=float(np.mean(pred==labels[subset])),
                finite=int(finite.sum()),speed_median=float(np.median(speed)),steps=steps))
        np.savez_compressed(out/f'images_{seed}.npz',target=labels,**records,**raw,
            long_indices=subset,long_90=long[90][0][0].numpy())
        all_images(out,seed,records,draws)
        fig(out,seed,{'No decay 30':no_decay,'Decay 30':records['M1_30']},draws)
        rows.append(dict(seed=seed,generation=scored,dynamics=dynamics,long=long_rows,batch_seconds_through_30=seconds))
        save_json(out/'metrics.json',rows)
        print('Type I decay',seed,scored['M1_30']['accuracy'],long_rows[-1]['accuracy'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--decay',type=float,required=True)
    run(parser.parse_args())
