"""Curate archived MNIST images on one display scale and score paired trajectories."""

import json
import sys
import numpy as np
from matplotlib.ticker import PercentFormatter
import torch

from figure_style import (
    BLUE, CONFIG, INK, PALE, PAPER, PURPLE, atlas, canvas, export, image_grid, panel,
)

PB = PAPER / "probability_baselines"
sys.path.insert(0,str(PB))
from mnist_pcn import ViewNet


def grouped(images, labels):
    return np.stack([images[labels==k] for k in range(10)])


def sun_mnist(out):
    author=PAPER/"sun_ganjidoost_followup/author_mnist_replay"
    author_data=np.load(author/"samples.npz")
    source=PAPER/"outputs/sun_mnist"
    keys=("no_WD_ad0","no_WD_ad0.05","WD_ad0","WD_ad0.05")
    seeds=(610,611,612)
    target=out/"03_sun"
    rows=[]
    for seed in seeds:
        bank=[np.load(source/f"gen_{seed}_{name}.npz") for name in keys]
        native=[grouped(a["images"],a["target"]) for a in bank]
        atlas(out/"appendix"/"sun_mnist",f"local_{seed}",list(zip(keys,native)))
        if seed==610:
            rows=list(zip(("No decay","Activity decay","Weight decay","Weight + activity"),[a[:,0] for a in native]))
    titles=[str(i) for i in range(10)]
    fig=canvas(9.2,3.6)
    image_grid(fig, rows, titles)
    export(fig,target,"Fig07_sun_mnist","MNIST decay ablation")
    fig=canvas(9.2,3.6)
    labels=("Class mean","Activity decay 0","Activity decay .01","Activity decay .05")
    values=[author_data["prototypes"],*author_data["images"]]
    image_grid(fig,list(zip(labels,values)),titles)
    export(fig,target/"panels","Fig07_author_replay","",preview=False)
    atlas(out/"appendix"/"sun_mnist","author_replay",
          list(zip(("True class mean","Activity 0","Activity .01","Activity .05"),[a[:,None] for a in values])))


def fig7(out):
    seed=CONFIG["mnist_seed"]
    base=np.load(PB/"mnist_baseline"/f"images_{seed}.npz")
    decay=np.load(PB/"mnist_type1_decay"/f"images_{seed}.npz")
    type2=np.load(PB/"mnist_type2_latent"/f"images_{seed}.npz")
    long=np.load(PB/"mnist_summary"/f"long_{seed}.npz")
    idx=np.arange(10)*(len(base["target"])//10)+1
    choose=long["original_indices"].searchsorted(idx)
    assert np.array_equal(idx,long["original_indices"][choose])
    fig=canvas(9.2,4.6)
    rows=[("Cluster centers",type2["true_pixel_centers"][:,1]),
          ("Type I, 30 s",decay["M1_30"][idx]),
          ("Type II, 30 s",base["M2_30"][idx]),
          ("Type III, 30 s",base["M3_30"][idx]),
          ("Type III, 90 s",long["M3_90"][choose])]
    image_grid(fig,rows,[str(i) for i in range(10)])
    export(fig,out/"05_ganjidoost","Fig10_mnist_fidelity","MNIST generation by PCN type")
    fig=canvas(9.2,3.6)
    truth=base["M4_true"][idx]; hidden=base["hidden"]
    initial=truth.copy(); initial[:,hidden]=0
    mean=truth.copy(); mean[:,hidden]=base["M4_class_mean"][idx][:,hidden]
    rows=[("Real",truth),("Masked",initial),("Class-mean fill",mean),("PC inpainting",base["M4_30"][idx])]
    image_grid(fig,rows,[str(i) for i in range(10)])
    export(fig,out/"appendix"/"mnist","M4_completion","",preview=False)


def predict(model, frames):
    with torch.no_grad():
        return np.stack([model(torch.from_numpy(v).float().clamp(0,1)).argmax(1).numpy() for v in frames])


def mnist_trajectory(out):
    seed=CONFIG["mnist_seed"]
    run=np.load(PB/"mnist_extension"/f"images_{seed}.npz")
    truth=run["target"]
    frames=np.stack([run[k] for k in ("M5","M6_3","M6_12","M6_30")])
    model=ViewNet()
    model.load_state_dict(torch.load(PB/"mnist_baseline"/"independent_evaluator.pt",map_location="cpu",weights_only=True))
    model.eval()
    pred=predict(model,frames)
    first=np.arange(10)*(len(truth)//10)
    fig=canvas(9.2,3.9)
    rows=[(name,ls[first]) for name,ls in zip(("Decoded","3 s","12 s","30 s"),frames)]
    image_grid(fig,rows,[str(i) for i in range(10)],below=[f"Pred. {p}" for p in pred[-1,first]])
    target=out/"06_our_extensions"
    export(fig,target,"Fig13_mnist_trajectory","Paired MNIST trajectories")
    rescue=(pred[0]!=truth)&(pred[-1]==truth)
    miss=(pred[0]!=truth)&(pred[-1]!=truth)
    chosen=[]
    for d, condition in [(1,rescue),(2,rescue),(3,rescue),(6,rescue),(0,miss),(1,miss)]:
        indices=np.flatnonzero((truth==d)&condition)
        if len(indices):
            chosen.append(indices[0])
    chosen=np.asarray(chosen)
    fig=canvas(5.9,3.9)
    image_grid(fig,[(name,ls[chosen]) for name,ls in zip(("Decoded","3 s","12 s","30 s"),frames)],
        [f"Target {truth[i]}" for i in chosen],below=[f"Pred. {pred[0,i]} → {pred[-1,i]}" for i in chosen])
    export(fig,target/"panels","Fig13_typical_trajectories","",preview=False)
    notes_path=out/"appendix"/"mnist"
    notes_path.mkdir(parents=True,exist_ok=True)
    (notes_path/"selected_mnist.json").write_text(json.dumps(dict(seed=seed,all_first_per_tag=first.tolist(),
        typical=chosen.tolist(),target=truth[chosen].tolist(),predictions_by_time=pred[:,chosen].tolist()),
        indent=2),encoding="utf-8")


def diversity(out):
    metrics=json.loads((PB/"mnist_report_data/summary.json").read_text())["groups"]
    left,right="M5_ridge","M6_ridge_30"
    seed=CONFIG["mnist_seed"]
    run=np.load(PB/"mnist_extension"/f"images_{seed}.npz")
    group=int(len(run["target"])/10)
    digit=2
    examples=np.arange(digit*group,digit*group+4)
    fig=canvas(9,3.3)
    image_grid(fig,[("Linear readout",run[left][examples]),("+ PC",run[right][examples])],
        ["1","2","3","4"],bounds=(.16,.15,.48,.82))
    fig.text(.14,.975,"a",fontsize=11,fontweight="bold",va="top")
    fig.text(.32,.975,"Target digit: 2",fontsize=10,color=INK,ha="center",va="top")
    for i,(key,label,color) in enumerate((("accuracy","Target accuracy",BLUE),("spread","Within-class spread",PURPLE))):
        ax=fig.add_axes([.57+.21*i,.17,.17,.70])
        panel(ax,"bc"[i])
        a,b=metrics[left][key],metrics[right][key]
        for v,w in zip(a["per_seed"],b["per_seed"]):
            ax.plot([0,1],[v,w],c=color,lw=1.,alpha=.28)
        ax.plot([0,1],[a["mean"],b["mean"]],c=color,lw=3.,marker="o")
        for x,q,align in ((0,a,"left"),(1,b,"right")):
            ax.annotate(f"{q['mean']:.1%}",(x,q["mean"]),xytext=(0,11),textcoords="offset points",
                        ha=align,color=color,fontsize=10)
        ax.set(xlim=(-.14,1.14),ylim=(0,1.04),xticks=(0,1),xticklabels=("Readout","+ PC"),title=label)
        if key=="spread":
            ax.axhline(1,color=REAL_GRAY,ls="--",lw=1.)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        if i==1:
            ax.set_yticklabels([])
        ax.grid(axis="y",color=PALE,lw=.7)
    export(fig,out/"06_our_extensions","Fig14_mnist_diversity","MNIST accuracy and spread",vector=True)


REAL_GRAY="#78879A"


def all_mnist(out):
    final=out/"appendix"/"mnist"
    for seed in (610,611,612,613,614):
        names=[
            ("mnist_type1_decay","M1_30"),("mnist_type2_latent","without_latent_30"),
            ("mnist_type2_latent","init_only_30"),("mnist_baseline","M2_30"),
            ("mnist_baseline","M3_30"),("mnist_baseline","M4_30")]
        types=[]
        for folder,key in names:
            with np.load(PB/folder/f"images_{seed}.npz") as f:
                types.append((key,grouped(f[key],f["target"])))
        atlas(final,f"ganjidoost_{seed}_all",types)
        with np.load(PB/"mnist_extension"/f"images_{seed}.npz") as f:
            times=("M5","M6_3","M6_12","M6_30","M5_ridge","M6_ridge_3","M6_ridge_12","M6_ridge_30")
            atlas(final,f"extension_{seed}_all",[(k,grouped(f[k],f["target"])) for k in times])
        with np.load(PB/"mnist_summary"/f"long_{seed}.npz") as f:
            times=("M2_90","M3_30","M3_90","M6_90","M6_ridge_90")
            atlas(final,f"long_{seed}_all",[(k,grouped(f[k],f["target"])) for k in times])
