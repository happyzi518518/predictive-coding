"""Prepare image evidence and plot layouts from the archived experiment arrays."""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import math_to_image
from matplotlib.ticker import MaxNLocator
import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / ".work/assets"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE.parent / "src"))
import prepare_assets as original
from figures_synthetic import classify, pchn_data

original.OUT = OUT
PAPER = original.PAPER
INK = "#192626"
TEAL = "#116D60"
PURPLE = "#604285"
RED = "#a8422c"
REAL = "#748184"
PALE = "#dbe2e1"

fonts = Path("C:/Windows/Fonts")
if (fonts/"Inter-Regular.ttf").exists():
    font_manager.fontManager.addfont(fonts/"Inter-Regular.ttf")
    sans = "Inter"
else:
    sans = "DejaVu Sans"
plt.rcParams.update({
    "font.family": sans, "font.size":19,
    "axes.labelsize":20, "axes.titlesize":21, "axes.titleweight":"normal",
    "axes.labelcolor":INK, "xtick.color":INK, "ytick.color":INK,
    "axes.edgecolor":"#435554", "axes.linewidth":.92,
    "xtick.labelsize":19, "ytick.labelsize":19, "text.color":INK,
    "axes.spines.top":False, "axes.spines.right":False,
    "svg.fonttype":"path", "mathtext.fontset":"stix", "axes.unicode_minus":False,
})


def save(fig, stem):
    fig.savefig(OUT/f"{stem}.png", dpi=260, facecolor="white")
    fig.savefig(OUT/f"{stem}.svg", facecolor="white")
    plt.close(fig)


def star(ax, x, y):
    ax.scatter(x, y, marker="*", color=INK, s=235, lw=0, zorder=9)


def sun_geometry():
    for stage in ("solutions", "activity", "joint"):
        fig, ax = plt.subplots(figsize=(4.63, 3.55))
        fig.subplots_adjust(left=.14,right=.96,top=.965,bottom=.205)
        ax.set(xlim=(-.46,3.18),ylim=(-.66,2.86),xticks=(0,1,2,3),yticks=(0,1,2),
               xlabel="$x_1$",ylabel="$x_2$")
        ax.set_aspect("equal", adjustable="box")
        ax.axhline(0,c=PALE,lw=1.2,zorder=0)
        ax.axvline(0,c=PALE,lw=1.2,zorder=0)
        ax.scatter(0,0,marker="o",s=28,c=INK,zorder=4)
        if stage=="joint":
            x = np.array([-.4,3.18])
            ax.plot(x,(5-x)/2,color=TEAL,lw=2.6)
            choices = np.array([[0,2.5],[2,1.5],[3,1]])
            best = np.array([1.,2.])
            along, radial = np.array([2.,-1.])/np.sqrt(5), np.array([1.,2.])/np.sqrt(5)
        else:
            ax.plot([1,1],[-.66,2.86],color=TEAL,lw=2.6)
            choices = np.array([[1.,-.47],[1.,.98],[1.,2.58]])
            best = np.array([1.,0.])
            along, radial = np.array([0.,1.]),np.array([1.,0.])
        ax.scatter(*choices.T,facecolor="white",edgecolor=TEAL,s=64,lw=1.6,zorder=5)
        if stage!="solutions":
            ax.plot([0,best[0]],[0,best[1]],color=PURPLE,ls="--",lw=2,zorder=3)
            corner = np.array([best-.24*radial, best-.24*radial+.24*along,best+.24*along])
            ax.plot(*corner.T,color=PURPLE,lw=1.4,zorder=7)
            ax.scatter(*best,facecolor=PURPLE,edgecolor="white",s=134,lw=1.1,zorder=6)
            if stage=="activity":
                ax.annotate("(1, 0)",best,xytext=(10,-20),textcoords="offset points",
                            size=18,color=PURPLE)
        star(ax,1,2)
        ax.annotate("(1, 2)",(1,2),xytext=(12,10),textcoords="offset points",size=18,color=INK)
        save(fig,"geom_"+stage)


def sun_four():
    folder = PAPER/"sun_ganjidoost_followup/run_02"
    with np.load(folder/"sun_arrays.npz") as data:
        proto = data["prototypes"]
        direction = proto[1]-proto[0]
        axes = np.stack([direction/np.linalg.norm(direction),data["null"]])
        starts = data["start_2500"][[0,1,64,65]] @ axes.T
        conditions = ((0.,0.),(.05,0.),(0.,.05),(.05,.05))
        endpoints = [data[f"generated_2500_{w}_{a}"]@axes.T for w,a in conditions]
        pro = proto@axes.T
    points = np.vstack([pro,starts,*endpoints])
    lo, hi = points.min(0)-.22,points.max(0)+.22
    for i, values in enumerate(endpoints):
        fig,ax = plt.subplots(figsize=(4.78,2.12))
        fig.subplots_adjust(left=.115,right=.97,top=.965,bottom=.215)
        for c,color in enumerate((TEAL,PURPLE)):
            ax.scatter(*values[c*64:(c+1)*64].T,c=color,marker="x",alpha=.56,s=27,lw=1.2)
            ax.scatter(*starts[c*2:(c+1)*2].T,facecolor="white",edgecolor=color,s=53,lw=1.5,zorder=4)
        star(ax,*pro.T)
        ax.axhline(0,color=PALE,lw=1,zorder=0)
        ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),xticks=(-1,0,1,2),yticks=(-1,0,1))
        ax.tick_params(axis="both", labelsize=19,pad=1.6)
        save(fig,f"sun_panel_{i}")


def mode_pairs():
    source = PAPER/"sun_ganjidoost_followup/run_02/paired_modes_arrays.npz"
    with np.load(source) as data:
        for key,shift in [("single_at_mean",np.zeros((1,4))),
                           ("two_balanced_modes",np.stack([-data["offset"][0],data["offset"][0]]))]:
            samples = data["base"][0]+shift[:,None,:]+data["noise"][0,:len(shift)]
            generated = data["generated_"+key][0]
            fig,ax = plt.subplots(figsize=(5.4,3.47))
            fig.subplots_adjust(left=.19,right=.97,bottom=.24,top=.95)
            ax.scatter(*samples.reshape(-1,4)[:,[2,0]].T,c=REAL,s=32,alpha=.61,lw=0)
            ax.scatter(generated[2],generated[0],c=TEAL,marker="X",s=187,
                       edgecolor="white",lw=.9,zorder=5)
            ax.set(xlim=(-2.15,2.15),ylim=(1.48,2.55),xticks=(-1.5,0,1.5),
                   yticks=(1.5,2,2.5),xlabel="Mode axis",ylabel="Class axis")
            save(fig,key)


def type_panels():
    seed = 2500
    data,seq,examples,geometry = pchn_data(seed)
    c,r = data["centers"],float(data["radius"])
    projected = lambda x:(x-geometry["origin"])@geometry["axes"].T
    true = data["train"][np.isin(data["train_mode"],[0,2])]
    pts = projected(true)
    arrays = []
    for kind,mode in [(1,"tag_only_random"),(2,"inferred_cluster_latent")]:
        with np.load(PAPER/f"outputs/multimodal_two_stage/gen_{seed}_{kind}_{mode}.npz") as stored:
            assert np.array_equal(c,stored["centers"])
            arrays.append(stored["x"][stored["tag"]==0])
    arrays.append(seq["A_random_v"][-1,:,:20])
    extents = projected(np.vstack([true,*arrays,seq["B_input_only_v"][-1,:,:20]]))
    limits = np.stack([extents.min(0)-.26,extents.max(0)+.26]).T
    for i,(trial,expected) in enumerate(zip(arrays,(0,61,12))):
        hit = np.isin(classify(trial,c,r),[0,2])
        assert hit.sum()==expected and len(hit)==61
        xy = projected(trial)
        fig,ax = plt.subplots(figsize=(3.72,3.26))
        fig.subplots_adjust(left=.225,right=.978,bottom=.235,top=.95)
        ax.scatter(*pts.T,c=REAL,s=30,alpha=.59,lw=0)
        ax.scatter(*xy[~hit].T,c=RED,marker="x",s=55,alpha=.74,lw=1.65)
        ax.scatter(*xy[hit].T,c=TEAL,marker="x",s=61,alpha=.88,lw=1.65)
        ax.set(xlim=limits[0],ylim=limits[1],xticks=(-3,0,3),yticks=(-1,0,1),
               xlabel="Mode axis",ylabel="Orthogonal axis" if i==0 else "")
        save(fig,f"triad_{i}")

    conditions=("A_random","B_preinferred")
    details = [example for example in examples if example["condition"] in conditions]
    endpoints = [seq[f"{key}_v"][-1,:,:20] for key in conditions]
    all_points=np.vstack([pts,*(projected(y) for y in endpoints),
                          *(np.asarray(ex["projected"]) for ex in details)])
    lo,hi=all_points.min(0)-.4,all_points.max(0)+.4
    metrics=original.json_file(PAPER/f"type3_followup/diagnosis/metrics_staged_{seed}.json")
    roots=[v["root"] for v in metrics["stable_roots"] if v["mode"] in [0,2]]
    fixed=projected(seq["root_v"][roots,:20])
    for i,(key,values) in enumerate(zip(conditions,endpoints)):
        hit=np.isin(classify(values,c,r),[0,2])
        assert (int(hit.sum()),len(hit))==[(12,61),(48,48)][i]
        xy=projected(values)
        fig,ax=plt.subplots(figsize=(5.52,3.55))
        fig.subplots_adjust(left=.175,right=.95,bottom=.241,top=.95)
        ax.scatter(*pts.T,c=REAL,s=27,alpha=.50,lw=0)
        ax.scatter(*xy[~hit].T,c=RED,marker="x",s=48,alpha=.59,lw=1.5)
        ax.scatter(*xy[hit].T,c=TEAL,marker="x",s=48,alpha=.62,lw=1.5)
        for ex in [e for e in details if e["condition"]==key]:
            trajectory=np.asarray(ex["projected"])
            color={"mode0":TEAL,"mode2":PURPLE,"outside":RED}[ex["endpoint_category"]]
            ax.plot(*trajectory.T,c=color,lw=2)
            ax.scatter(*trajectory[0],s=56,facecolor="white",edgecolor=color,lw=1.5,zorder=7)
            ax.scatter(*trajectory[-1],s=59,c=color,marker="x",lw=1.6,zorder=7)
            distances=np.linalg.norm(np.diff(trajectory,axis=0),axis=1)
            j=int(np.argmax(distances))
            if distances[j]>.02:
                ax.annotate("",xy=trajectory[j+1],xytext=.5*(trajectory[j]+trajectory[j+1]),
                            arrowprops={"arrowstyle":"-|>","color":color,"lw":1.45})
        star(ax,*fixed.T)
        ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),xlabel="Mode axis",
               ylabel="Orthogonal axis" if i==0 else "")
        ax.yaxis.set_major_locator(MaxNLocator(4,integer=True))
        save(fig,f"access_{i}")


EXTRA = {
    "previous_activity":r"$x_{i-1}$",
    "current_activity":r"$x_i$",
    "prediction_value":r"$f_i(x_{i-1})$",
    "residual":r"$e_i=x_i-f_i(x_{i-1})$",
    "energy_only":r"$E=\frac{1}{2}\sum_i\|e_i\|^2$",
    "mean_loss_simple":r"$L(a)=\frac{1}{N}\sum_j\|x_j-a\|^2$",
    "mean_expand_simple":r"$L(a)=\frac{1}{N}\sum_j\|x_j-\bar{x}_y\|^2+\|a-\bar{x}_y\|^2$",
    "mean_estimator":r"$a^*=\bar{x}_y=\frac{1}{N}\sum_j x_j$",
    "map_start":r"$A=(1,0),\quad Ax=1\ \Longleftrightarrow\ x_1=1$",
    "map_after":r"$A_*=(1/5,2/5),\quad x_1+2x_2=5$",
    "weight_min":r"$\min_{a+2b=1}\sqrt{a^2+b^2}\quad\Rightarrow\quad A_*=(1/5,2/5)$",
}


def formulas():
    for name,formula in (original.EQUATIONS | EXTRA).items():
        for ext in ("png","svg"):
            math_to_image(formula,OUT/f"{name}.{ext}",prop=FontProperties(size=44),
                          color=INK,dpi=360,format=ext)


if __name__ == "__main__":
    original.cifar_assets()
    original.mnist_assets()
    sun_geometry()
    sun_four()
    mode_pairs()
    type_panels()
    formulas()
