"""Single-mode control for the Ganjidoost Type I synthetic experiment."""
import json

import numpy as np

from local_pc import HERE,LocalPC
from multimodal import dataset,fit,graph


def run():
    root=HERE/"outputs/multimodal_single_mode_sensitivity"
    root.mkdir(exist_ok=True)
    rows=[]
    for seed in (2500,2501,2502):
        center,x,mode,_,_,radius=dataset(seed)
        selected=mode<3
        x,mode,center=x[selected],mode[selected],center[:3]
        tag=np.eye(3)
        rng=np.random.default_rng(seed+632)
        net=LocalPC(*graph(1),rng,use_bias=True)
        log=fit(net,x,tag[mode],rng,24,1600,two_stage=True)
        net.save(root/f"weights_{seed}.npz")
        gen_rng=np.random.default_rng(seed+749)
        requested=np.repeat(np.arange(3),61)
        scale=np.tile(np.r_[0,np.repeat([1.,2.,3.],20)],3)
        start=net.new(gen_rng,1.,batch=len(requested))
        for a in start:
            a*=scale[:,None]
        for activity_decay in (.01,.05):
            state=tuple(a.copy() for a in start)
            net.run(state,{1:tag[requested]},12000,.001,.1,ad=activity_decay)
            sample=net.layer(state[0],0)
            distance=np.linalg.norm(sample-center[requested],axis=-1)
            rows.append(dict(seed=seed,activity_decay=activity_decay,radius=radius,
                             in_target_cluster=float((distance<=radius).mean()),
                             mean_distance=float(distance.mean()),training_energy=log))
            np.savez(root/f"generated_{seed}_{activity_decay}.npz",sample=sample,tag=requested,distance=distance,
                     center=center,train=x,train_tag=mode)
    (root/"summary.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")


if __name__=="__main__":
    run()
