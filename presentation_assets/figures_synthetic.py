"""Redraw Sun, Ganjidoost, and Type III diagnostics from archived numerical results."""

import json
import numpy as np
from matplotlib.ticker import PercentFormatter
from figure_style import (
    BLUE, CONFIG, FAIL, INK, PALE, PAPER, PURPLE, REAL, arrow, canvas, draw_points,
    export, mark, panel,
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sun_trajectory(matrix, tags, start, ad):
    value, e = start.copy(), np.zeros_like(tags)
    traj = [value.copy()]
    for step in range(1, 40001):
        dv = e @ matrix - ad * value
        e += .01 * (tags - value @ matrix.T - e)
        value += .01 * dv
        if step in (100,500,1500,5000,12000,20000,40000):
            traj.append(value.copy())
    return np.asarray(traj)


def sun_decay(out):
    source = PAPER / "sun_ganjidoost_followup/run_02"
    bundle = np.load(source / "sun_arrays.npz")
    rows = read_json(source / "metrics.json")["sun"]
    seed = CONFIG["sun_seed_for_trajectories"]
    prototypes = bundle["prototypes"]
    first = prototypes[1] - prototypes[0]
    axes = np.stack([first / np.linalg.norm(first), bundle["null"]])
    panels = [
        (0., 0., "No decay"), (.05, 0., "Weight decay"),
        (0., .05, "Activity decay"), (.05, .05, "Weight + activity decay"),
    ]
    groups = [bundle[f"generated_{seed}_{wd}_{ad}"] @ axes.T for wd,ad,_ in panels]
    chosen = np.array([0,1,64,65])
    start = bundle[f"start_{seed}"][chosen]
    tags = bundle["labels"][[0,0,1,1]]
    extrema = np.concatenate(groups + [start @ axes.T, prototypes @ axes.T])
    low, high = extrema.min(0)-.17, extrema.max(0)+.17
    fig = canvas(7.6,5.4)
    gs = fig.add_gridspec(2,2,left=.115,right=.97,bottom=.125,top=.86,wspace=.26,hspace=.42)
    handles = [mark("Prototype",INK,"*"), mark("Initial",REAL,"o"), mark("Endpoint",BLUE,"x")]
    handles[1].set_markerfacecolor("white")
    fig.legend(handles=handles,loc="upper center",ncol=3,bbox_to_anchor=(.54,.998))
    target = out / "03_sun"
    for i,(wd,ad,label) in enumerate(panels):
        values = groups[i]
        path = sun_trajectory(bundle[f"M_{seed}_{wd}"],tags,start,ad)
        assert np.allclose(path[-1] @ axes.T, values[chosen], atol=1.e-7)
        trajectory = path @ axes.T
        avg = np.mean([r["distance"] for r in rows if r["wd"]==wd and r["ad"]==ad])

        def draw(ax):
            for c,col in enumerate((BLUE,PURPLE)):
                draw_points(ax, values[c*64:(c+1)*64], col, marker="x", s=27, alpha=.35)
                for case in (2*c,2*c+1):
                    arrow(ax, trajectory[:,case], col, index=2, compact=True)
            draw_points(ax, prototypes @ axes.T, INK, marker="*", s=145, zorder=7)
            ax.axhline(0., c=PALE, lw=1, zorder=0)
            ax.set(xlim=(low[0],high[0]), ylim=(low[1],high[1]), title=f"{label}  ($\\bar{{d}}$ = {avg:.3f})")
        ax = fig.add_subplot(gs[i//2,i%2]); draw(ax)
        panel(ax, "abcd"[i])
        if i%2==0:
            ax.set_ylabel("Data-null direction")
        if i>=2:
            ax.set_xlabel("Prototype axis")
        if i>=2:
            part=canvas(4,3)
            axis=part.add_axes([.16,.14,.80,.71]); draw(axis)
            axis.set(xlabel="Prototype axis", ylabel="Data-null direction")
            export(part,target/"panels",f"Fig06_{i+1}", "", vector=True, preview=False)
    export(fig, target, "Fig06_sun_decay", "Weight and activity decay", vector=True)


def paired_modes(out):
    source = PAPER / "sun_ganjidoost_followup/run_02"
    data = np.load(source / "paired_modes_arrays.npz")
    fig = canvas(6.7,3.25)
    gs = fig.add_gridspec(1,2,left=.115,right=.97,bottom=.20,top=.83,wspace=.19)
    fig.legend(handles=[mark("Training sample",REAL,"o"),mark("Reconstruction",BLUE,"X")],
               loc="upper center",ncol=2,bbox_to_anchor=(.54,.995))
    for i,(key,lab,shifts) in enumerate((
        ("single_at_mean","Unimodal",np.zeros((1,4))),
        ("two_balanced_modes","Bimodal",np.stack((-data["offset"][0],data["offset"][0]))),
    )):
        train=data["base"][0]+shifts[:,None,:]+data["noise"][0,:len(shifts)]
        gen=data["generated_"+key][0]

        def draw(ax):
            draw_points(ax, train.reshape(-1,4)[:,[2,0]], REAL, s=14, alpha=.48, edgecolors="none")
            ax.scatter(gen[2],gen[0],marker="X",c=BLUE,s=100,edgecolor="white",lw=.7,zorder=5)
            ax.set(xlim=(-2.15,2.15),ylim=(1.48,2.55),xticks=(-1.5,0,1.5),
                xlabel="Mode axis",title=lab)
        ax=fig.add_subplot(gs[0,i]); draw(ax)
        panel(ax,"ab"[i])
        if i==0:
            ax.set_ylabel("Class axis")
        sub=canvas(3.4,2.8)
        single=sub.add_axes([.20,.19,.75,.68]);draw(single)
        single.set_ylabel("Class axis")
        export(sub,out/"04_multimodal_problem"/"panels",f"Fig08_{key}", "", vector=True, preview=False)
    export(fig,out/"04_multimodal_problem","Fig08_single_vs_two_modes","Unimodal and bimodal classes",vector=True)


def pchn_data(seed):
    base=PAPER/"type3_followup"
    data=np.load(base/"reproduction"/f"data_staged_{seed}.npz")
    trajectories=np.load(base/"diagnosis"/f"trajectories_staged_{seed}.npz")
    representatives=read_json(base/"visuals"/f"representatives_staged_{seed}.json")
    basin=np.load(base/"visuals"/f"basin_staged_{seed}.npz")
    return data,trajectories,representatives,basin


def classify(points, centers, radius):
    dist=np.linalg.norm(points[:,None]-centers,axis=-1)
    return np.where(dist.min(1)<=radius,dist.argmin(1),-1)


def type_models(out):
    seed=CONFIG["type3_seed"]
    data,seq,_,pfile=pchn_data(seed)
    ref = PAPER / "outputs/multimodal_two_stage"
    c=data["centers"]; radius=float(data["radius"])
    for mode in (0,2):
        assert data["class_of"][mode]==0
    project=lambda values: (values-pfile["origin"]) @ pfile["axes"].T
    source=[]
    for kind, method,label in ((1,"tag_only_random","Type I: label only"),
                               (2,"inferred_cluster_latent","Type II: clamped latent")):
        a=np.load(ref/f"gen_{seed}_{kind}_{method}.npz")
        assert np.array_equal(c,a["centers"])
        source.append((label,a["x"][a["tag"]==0]))
    source.extend([("Type III: random start",seq["A_random_v"][-1,:,:20]),
                   ("Type III: near-mode start",seq["B_input_only_v"][-1,:,:20])])
    train=project(data["train"][np.isin(data["train_mode"],[0,2])])
    projected=[project(x) for _,x in source]
    ext=np.concatenate([train,*projected])
    lim=np.stack((ext.min(0)-.28,ext.max(0)+.28)).T
    fig=canvas(8.8,4.9)
    gs=fig.add_gridspec(2,3,left=.095,right=.97,top=.85,bottom=.14,hspace=.48,wspace=.27)
    target=out/"05_ganjidoost"
    panels=[("Training data",None)]+source
    for i,(text,outputs) in enumerate(panels):
        ax=fig.add_subplot(gs[i//3,i%3])
        modes=None if outputs is None else classify(outputs,c,radius)
        values=None if outputs is None else project(outputs)
        okay=None if modes is None else np.isin(modes,[0,2])

        def draw(ax):
            draw_points(ax,train,REAL,s=19,alpha=.60)
            if outputs is not None:
                draw_points(ax,values[~okay],FAIL,s=34,alpha=.63,marker="x")
                draw_points(ax,values[okay],BLUE,s=42,alpha=.82,marker="x")
            title=text if outputs is None else f"{text}\n{okay.sum()}/{len(okay)} hits"
            ax.set(title=title,xlim=tuple(lim[0]),ylim=tuple(lim[1]),yticks=(-1,0,1),xticks=(-3,0,3))
        draw(ax)
        panel(ax,"abcde"[i])
        if i>=3:
            ax.set_xlabel("Mode axis")
        if i%3==0:
            ax.set_ylabel("Orthogonal axis")
        if i in (2,3,4):
            sub=canvas(4,3)
            single=sub.add_axes([.16,.18,.79,.65]);draw(single)
            single.set(xlabel="Mode axis", ylabel="Orthogonal axis")
            export(sub,target/"panels",f"Fig09_{i+1}", "", vector=True, preview=False)
    last=fig.add_subplot(gs[1,2]); last.axis("off")
    last.legend(handles=[mark("Training sample",REAL,"o"),mark("Hit",BLUE,"x"),mark("Miss",FAIL,"x")],
                loc="center",fontsize=10)
    export(fig,target,"Fig09_type_models","PCN Types I–III",vector=True)


def access(out):
    seed=CONFIG["type3_seed"]
    data,seq,examples,geometry=pchn_data(seed)
    metrics=read_json(PAPER/"type3_followup"/"diagnosis"/f"metrics_staged_{seed}.json")
    project=lambda a:(a-geometry["origin"])@geometry["axes"].T
    true=project(data["train"][np.isin(data["train_mode"],[0,2])])
    settings=[("A_random","Random start"),("B_preinferred","Data-initialized start")]
    selected=[np.asarray(t["projected"]) for t in examples if t["condition"] in dict(settings)]
    endpoints=[project(seq[f"{key}_v"][-1,:,:20]) for key,_ in settings]
    all_points=np.concatenate([true,*selected,*endpoints])
    xr=(all_points[:,0].min()-.4,all_points[:,0].max()+.4)
    yr=(all_points[:,1].min()-.4,all_points[:,1].max()+.4)
    fig=canvas(7.4,3.4)
    gs=fig.add_gridspec(1,2,left=.114,right=.97,bottom=.17,top=.79,wspace=.22)
    handles=[mark("Training sample",REAL,"o"),mark("Fixed point",INK,"*"),
             mark("Hit",BLUE,"x"),mark("Miss",FAIL,"x")]
    fig.legend(handles=handles,loc="upper center",ncol=4,bbox_to_anchor=(.54,.995))
    for i,(key,label) in enumerate(settings):
        ax=fig.add_subplot(gs[0,i])
        draw_points(ax,true,REAL,s=14,alpha=.45)
        outputs=seq[f"{key}_v"][-1,:,:20]
        modes=classify(outputs,data["centers"],float(data["radius"]))
        success=np.isin(modes,[0,2])
        draw_points(ax,project(outputs[~success]),FAIL,s=28,alpha=.34,marker="x")
        draw_points(ax,project(outputs[success]),BLUE,s=32,alpha=.54,marker="x")
        for ex in examples:
            if ex["condition"]==key:
                color={"mode0":BLUE,"mode2":PURPLE,"outside":FAIL}[ex["endpoint_category"]]
                arrow(ax,np.array(ex["projected"]),color,index=0)
        for mode in (0,2):
            roots=[r["root"] for r in metrics["stable_roots"] if r["mode"]==mode]
            draw_points(ax,project(seq["root_v"][roots,:20]),INK,marker="*",s=140,zorder=7)
        panel(ax,"ab"[i])
        ax.set(title=f"{label}\n{success.sum()}/{len(success)} hits",xlim=xr,ylim=yr,xlabel="Mode axis")
        if i==0:
            ax.set_ylabel("Orthogonal axis")
    export(fig,out/"06_our_extensions","Fig11_type3_access","Access to stable modes",vector=True)


def sampling(out):
    record=read_json(PAPER/"type3_sampling"/"summary_complete"/"aggregate.json")
    fig=canvas(7.3,3.4)
    ax=fig.add_axes([.115,.17,.85,.75])
    methods=[("A","Baseline"),("B","4 restarts"),("C","Fixed noise"),("D","Annealed noise"),("F_conditional_ls","GMM + LS")]
    points=np.arange(len(methods))
    for j,(scheme,label,col) in enumerate([("online","Online",BLUE),("staged","Staged",PURPLE)]):
        counts=[record[scheme][key]["hit_rate"] for key,_ in methods]
        rects=ax.bar(points+(j-.5)*.34,counts,width=.34,color=col,label=label)
        ax.bar_label(rects,labels=[f"{v:.1%}" for v in counts],fontsize=8,padding=3)
    ax.set(xticks=points,xticklabels=[k[1] for k in methods],ylim=(0,1.16),ylabel="Hit rate")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y",color=PALE,lw=.7);ax.set_axisbelow(True)
    ax.legend(loc="upper left",ncol=2,fontsize=9)
    export(fig,out/"06_our_extensions","Fig12_sampling","Sampling strategies",vector=True)
    seed=CONFIG["type3_seed"]
    data,_,_,basin=pchn_data(seed)
    test=np.load(PAPER/"type3_sampling"/"run_02"/f"test_staged_{seed}.npz")
    project=lambda a:(a-basin["origin"])@basin["axes"].T
    real=project(test["reference_x"][np.isin(test["reference_mode"],[0,2])])
    panels=[("A_x","Random start"),("D_x","Annealed noise"),("F_conditional_ls_x","GMM + LS")]
    fig=canvas(8.7,3.2)
    results=[test[k][test["labels"]==0] for k,_ in panels]
    all_pts=np.vstack([real,*map(project,results)])
    limits=np.c_[all_pts.min(0)-.22,all_pts.max(0)+.22]
    gs=fig.add_gridspec(1,3,left=.085,right=.97,top=.78,bottom=.20,wspace=.23)
    for i,((_,name),result) in enumerate(zip(panels,results)):
        hit=np.isin(classify(result,data["centers"],float(test["radius"])),[0,2])
        pts=project(result)
        ax=fig.add_subplot(gs[0,i])
        draw_points(ax,real,REAL,s=13,alpha=.42)
        draw_points(ax,pts[~hit],FAIL,s=37,alpha=.64,marker="x")
        draw_points(ax,pts[hit],BLUE,s=37,alpha=.7,marker="x")
        panel(ax,"abc"[i])
        ax.set(xlim=tuple(limits[0]),ylim=tuple(limits[1]),title=f"{name}\n{hit.sum()}/{len(hit)} hits",
               xlabel="Mode axis")
        if i==0:
            ax.set_ylabel("Orthogonal axis")
    export(fig,out/"06_our_extensions"/"panels","Fig12_endpoints","",vector=True,preview=False)
