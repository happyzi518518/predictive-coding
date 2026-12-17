"""Record each failed endpoint separately on the trained Ganjidoost MNIST models."""
import csv
import json

import numpy as np
import torch

from local_pc import HERE, mnist
from mnist_runs import BatchPC, kmeans


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    base=HERE/"outputs/multimodal_mnist_normalized_step"
    out=HERE/"outputs/multimodal_mnist_per_sample"
    out.mkdir(exist_ok=True)
    config=json.loads((base/"config.json").read_text())
    dt=config["dt"]/10
    steps=config["generation_steps"]*10
    (out/"config.json").write_text(json.dumps({"seeds":config["seeds"],"dt":dt,
        "generated_time_seconds":dt*steps,"rule":"mask only a row whose state becomes non-finite",
        "source":"normalized-step checkpoints; no further learning"},indent=2),encoding="utf-8")
    raw,labels=mnist(HERE/"data",True)
    rows=[]
    for seed in config["seeds"]:
        split=np.load(base/f"split_{seed}.npz")
        idx=split["train_indices"]
        x=torch.from_numpy(raw[idx]).float()
        label=torch.tensor(labels[idx],dtype=torch.long)
        for kind in (1,2,3):
            saved=torch.load(base/f"model_{seed}_Type_{kind}.pt",map_location="cpu",weights_only=True)
            net=BatchPC(saved["dims"],saved["edges"],saved["kind"],seed,True,False)
            for key in ("M","W","bias"):
                setattr(net,key,saved[key])
            if "rng_state" in saved:
                net.g.set_state(saved["rng_state"])
            else:
                for _ in range(config["epochs"]*len(x)//50):
                    net.new(50)
            net.new(config["held_out_per_digit"]*10)
            target=torch.arange(10).repeat_interleave(4)
            variants=[("Tag only",{})]
            if kind==2:
                state,_=net.evolve(net.new(len(x)),{0:x,3:torch.eye(10)[label]},
                                   config["generation_steps"]//2,config["dt"],config["tau"])
                zs=state[0][5]
                bank=torch.stack([kmeans(zs[label==i]) for i in range(10)])
                variants.append(("Tag and latent",{5:bank[:,torch.arange(4)%3].flatten(0,1)}))
            for cond,extra in variants:
                state,e=net.evolve(net.new(len(target),1.),{3:torch.eye(10)[target],**extra},steps,
                                   dt,config["tau"],ad=.05 if kind==1 else 0.,isolate_invalid=True)
                sample=state[0][0]
                finite=sample.isfinite().all(1)
                ref=torch.from_numpy(split["modes"])
                d=torch.cdist(sample.nan_to_num(),ref)
                distance,nearest=d.min(1)
                closest=torch.from_numpy(split["mode_labels"])[nearest]
                valid=finite&(closest==target)&(distance<=torch.from_numpy(split["radii"])[closest])
                n_finite=int(finite.sum())
                row={"seed":seed,"type":kind,"condition":cond,"samples":len(target),
                     "finite":n_finite,"valid":int(valid.sum()),
                     "endpoint_rms_median":float(sample[finite].square().mean(dim=1).sqrt().median()) if n_finite else None}
                rows.append(row)
                np.savez_compressed(out/f"{seed}_type{kind}_{cond.replace(' ','_')}.npz",
                                   sample=sample,energy=e,finite=finite,valid=valid,target=target)
                print(json.dumps(row),flush=True)
    with (out/"generation_per_sample.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    run()
