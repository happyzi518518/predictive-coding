"""Compare Type II with and without the latent clue from Ganjidoost Fig. 7."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mnist_pcn import (
    HERE, SEEDS, PCN, ViewNet, all_images, build_reference, fig, kmeans, measure, read_data, save_json,
)


@torch.no_grad()
def run(args):
    out=args.out.resolve()
    assert out.is_relative_to(HERE)
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    params=json.loads((args.baseline/'config.json').read_text())
    base={r['seed']:r for r in json.loads((args.baseline/'metrics.json').read_text())}
    train,y=read_data(True)
    alltest,ally=read_data(False)
    vi,ti=params['val_ids'],params['test_ids']
    ind=ViewNet()
    ind.load_state_dict(torch.load(args.baseline/'independent_evaluator.pt',weights_only=True))
    ind.eval()
    draws=params['draws_per_digit']
    rows=[]
    for seed in SEEDS:
        with np.load(args.baseline/f'images_{seed}.npz') as old:
            ids=old['train_indices']
            labels=old['target']
            clamped=old['M2_30']
        reference=build_reference(ind,train[ids],y[ids],alltest[ti],ally[ti],alltest[vi],ally[vi])
        net=PCN(2,seed)
        weights=torch.load(args.baseline/f'pc_{seed}_2.pt',weights_only=True)
        net.load(weights['M'],weights['bias'])
        tags=torch.eye(10)[torch.from_numpy(labels)]
        initial=net.state(len(labels),seed+1011)
        for value in initial:
            value[::draws].zero_()
        center=torch.as_tensor(base[seed]['dynamics']['M2_latent_centers'])
        hint=center[labels,np.arange(len(labels))%draws%3]
        records={}
        dynamics={}
        for mode in ('without_latent','init_only'):
            start=[v.clone() for v in initial]
            if mode=='init_only':
                start[5]=hint
            frames=net.evolve(start,{3:tags},(3,12,30))
            for time,(v,finite,speed,energy,steps,dt) in frames.items():
                name=f'{mode}_{time}'
                records[name]=v[0].numpy()
                dynamics[name]=dict(steps=steps,dt=dt,finite=int(finite.sum()),
                    drift_speed=float(np.median(speed)),energy=float(np.median(energy)))
        centers=torch.stack([kmeans(train[ids][y[ids]==c],k=3) for c in range(10)])
        reference_fig=centers[labels,np.arange(len(labels))%draws%3].numpy()
        scored=measure(ind,records,labels,*reference,{})
        np.savez_compressed(out/f'images_{seed}.npz',target=labels,true_pixel_centers=centers.numpy(),**records)
        all_images(out,seed,{key:a for key,a in records.items() if key.endswith('_30')},draws)
        fig(out,seed,{'Pixel centers':reference_fig,'No latent clue':records['without_latent_30'],
                      'Latent warm start':records['init_only_30'],'Clamped latent':clamped},draws)
        rows.append(dict(seed=seed,generation=scored,dynamics=dynamics))
        save_json(out/'metrics.json',rows)
        print('Type II latent clue',seed,{k:v['accuracy'] for k,v in scored.items() if k.endswith('_30')},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    run(parser.parse_args())
