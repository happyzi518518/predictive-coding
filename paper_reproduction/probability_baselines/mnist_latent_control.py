"""Pair the exact same latent draws with matching or permuted target digits."""

import argparse
import json
from pathlib import Path

from mnist_pcn import HERE, PCN, SEEDS, ViewNet, wait_for_baseline
import numpy as np
import torch


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--extension',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    out=args.out.resolve(); assert out.is_relative_to(HERE)
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    classifier=ViewNet(); classifier.load_state_dict(torch.load(args.baseline/'independent_evaluator.pt',weights_only=True)); classifier.eval()
    rows=[]
    for seed in SEEDS:
        wait_for_baseline(args.extension,seed)
        with np.load(args.extension/f'images_{seed}.npz') as old:
            target=old['target']; n=len(target)//10
            indices=(np.arange(10)[:,None]*n+np.arange(3)).ravel()
            alternate=((np.arange(10)[:,None]+1)%10*n+np.arange(3)).ravel()
            latent=torch.from_numpy(old['M5_latent']).float()
        network=PCN(3,seed)
        checkpoint=torch.load(args.baseline/f'pc_{seed}_3.pt',weights_only=True)
        network.load(checkpoint['M'],checkpoint['bias'])
        requested=torch.from_numpy(target[indices]); labels=torch.eye(10)[requested]
        z=torch.cat([latent[indices],latent[alternate]])
        t=torch.cat([labels,labels]); image,bridge=network.top_down(z)
        initial=network.feedforward_start(image,t); initial[4]=bridge; initial[5]=z
        frames=network.evolve(initial,{3:t},(30,90))
        ends={}
        for time,record in frames.items():
            output=record[0][0]; hit=(classifier(output.clamp(0,1)).argmax(1)==t.argmax(1)).reshape(2,-1)
            rows.append(dict(seed=seed,time=time,n=len(requested),matched=int(hit[0].sum()),
                             mismatched=int(hit[1].sum()), rescued=int((hit[0]&~hit[1]).sum()),
                             worsened=int((~hit[0]&hit[1]).sum())))
            ends[f'pixels_{time}']=output.numpy()
        np.savez_compressed(out/f'seed_{seed}.npz', matched_indices=indices,mismatched_indices=alternate,
                            target=requested.numpy(),latent=z.numpy(),**ends)
        (out/'metrics.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
        print('Matched and permuted latent',seed,flush=True)


if __name__=='__main__':
    main()
