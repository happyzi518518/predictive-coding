"""Teaching schematic and frozen CIFAR replay figures."""

import numpy as np
from matplotlib.patches import FancyArrowPatch
from figure_style import (
    BLUE, CLASS_NAMES, CONFIG, FAIL, INK, PALE, PURPLE, atlas, canvas, export, image_grid, panel,
)


def overview(out):
    fig = canvas(8,3)
    ax = fig.add_axes([.04, .05, .92, .90]); ax.set_axis_off()
    ax.set(xlim=(0, 10), ylim=(0, 6))
    for y, caption, lhs, middle, rhs, color in (
        (4.1, "Discriminative PCN", "Image", "Hidden state", "Label", BLUE),
        (1.6, "Generative PCN", "Label", "Hidden state", "Image", PURPLE),
    ):
        ax.text(.1, y+1.00, caption, fontsize=11, color=color, fontweight="bold")
        for x, label in zip((1.8, 5, 8.2), (lhs, middle, rhs)):
            ax.text(x, y, label, fontsize=12, ha="center", va="center", color=INK,
                    bbox=dict(boxstyle="round,pad=.52,rounding_size=.19", fc=PALE, ec="none"))
        for a, b in ((2.85, 3.83), (6.17, 7.15)):
            ax.add_patch(FancyArrowPatch((a, y), (b, y), arrowstyle="-|>", mutation_scale=22,
                                         lw=1.2, ec=color, fc=color))
        field = 8.2 if rhs == "Label" else 1.8
        ax.text(field, y-.72, "Clamped label", ha="center", fontsize=8, color=color)
    export(fig, out / "00_overview", "Fig01_task", "PCN architectures", vector=True)


def display(x):
    return (x + 1) / 2


def load_cifar(source):
    return tuple(np.load(source / f"{key}.npz") for key in
        ("cifar_reference", "discriminative_noise", "discriminative_gray", "generative"))


def target_probabilities(logits):
    z = np.exp(logits - logits.max(-1, keepdims=True))
    return (z / z.sum(-1, keepdims=True)).diagonal(axis1=-2, axis2=-1)


def cifar(out, source):
    real, noise, gray, gen = load_cifar(source)
    ids = CONFIG["cifar_selected_classes"]
    labels = [CLASS_NAMES[i] for i in ids]
    image = real["real"][:, 0]
    fig = canvas(9,5.4)
    image_grid(fig, [("Real", image[ids]), ("Noise start", display(noise["images"][0,ids])),
                     ("Noise end", display(noise["images"][-1,ids])),
                     ("Gray start", display(gray["images"][0,ids])),
                     ("Gray end", display(gray["images"][-1,ids]))], labels)
    export(fig, out / "01_classmate_discriminative", "Fig02_cifar_discriminative", "Discriminative inversion")

    colors = [BLUE, PURPLE, FAIL]
    cats = [3, 4, 5]
    pick = [0, 30, 100, 300, 1000]
    st = noise["steps"]
    timeline = [int(np.flatnonzero(st == k)[0]) for k in pick]
    p = target_probabilities(noise["forward_logits"])
    energy = noise["layer_energy"].sum(-1)
    fig = canvas(10,4.2)
    image_grid(fig, [(CLASS_NAMES[c], display(noise["images"][timeline,c])) for c in cats],
        [str(k) for k in pick], bounds=(.1, .1, .50, .88))
    fig.text(.08,.99,"a",fontsize=11,fontweight="bold",va="top")
    fig.text(.30,.99,"Inference step",color=INK,ha="center",va="top")
    for i, (ylabel, values) in enumerate((("PC energy", energy), ("Target probability", p))):
        ax = fig.add_axes([.618, .58-i*.45, .352, .32])
        panel(ax, "bc"[i])
        for c, color in zip(cats, colors):
            ax.plot(st+1, values[:,c], color=color, label=CLASS_NAMES[c], lw=1.4)
        ax.set(xscale="log", ylabel=ylabel, xlim=(1,1100), xticks=(1,11,101,1001),
               xticklabels=("0", "10", "100", "1000"))
        if i == 0:
            ax.set_yscale("log")
            ax.legend(ncol=3, loc="upper right", fontsize=8)
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("Inference step")
            ax.set_ylim(.045, .225)
        ax.grid(axis="y", color=PALE, lw=.7)
    export(fig, out / "01_classmate_discriminative", "Fig03_cifar_energy_score", "Inversion dynamics", vector=True)

    target = out / "02_classmate_generative"
    fig = canvas(9,4.5)
    rows = [("Real", image[ids]), ("Discriminative\ninversion", display(noise["images"][-1,ids])),
            ("Generative\ntop-down", display(gen["direct"][ids])), ("Class mean", real["mean"][ids])]
    image_grid(fig, rows, labels)
    export(fig, target, "Fig04_cifar_comparison", "CIFAR-10 model comparison")
    fig = canvas(8,4.7)
    pick = [0, 15, 60, 100, 300]
    step_index = [int(np.flatnonzero(gen["steps"] == k)[0]) for k in pick]
    cine = [(CLASS_NAMES[c], np.concatenate((display(gen["images"][step_index,c]),
             display(gen["direct"][c:c+1])), axis=0)) for c in (0,1,5,6)]
    image_grid(fig, cine, [f"Step {k}" for k in pick] + ["Top-down"])
    export(fig, target, "Fig05_cifar_generative_trajectory", "Generative PCN trajectories")
    for name, subset in (("models", rows[:3]), ("means", (rows[0], rows[2], rows[3]))):
        fig = canvas(9,3.5)
        image_grid(fig, subset, labels)
        export(fig, target / "panels", f"Fig04_{name}", "", preview=False)

    extra = out / "appendix" / "cifar"
    atlas(extra, "cifar_all_classes", [
        ("CIFAR test", real["real"]), ("Training means", real["mean"][:,None]),
        ("Discriminative noise", display(noise["images"][[0,-1]].swapaxes(0,1))),
        ("Discriminative gray", display(gray["images"][[0,-1]].swapaxes(0,1))),
        ("Generative steps", display(gen["images"][step_index].swapaxes(0,1))),
        ("Generative direct", display(gen["direct"][:,None])),
    ])


def step_check(out, source, step_source):
    if step_source is None or not (step_source/"generative.npz").is_file():
        return
    with np.load(source/"generative.npz") as original,np.load(step_source/"generative.npz") as smaller:
        assert np.array_equal(original["images"][0],smaller["images"][0])
        assert np.array_equal(original["direct"],smaller["direct"])
        target = out / "02_classmate_generative" / "panels"
        cats = [0,1,2,3,5,6,8,9]
        fig = canvas(9,4.4)
        rows=[("Initial",display(original["images"][0,cats])),
              ("0.08 × 300",display(original["images"][-1,cats])),
              ("0.02 × 1200",display(smaller["images"][-1,cats])),
              ("Top-down",display(original["direct"][cats]))]
        image_grid(fig,rows,[CLASS_NAMES[i] for i in cats])
        export(fig,target,"Fig05_step_check","",preview=False)
