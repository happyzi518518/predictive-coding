"""Redraw only from archived experimental arrays. No training or new inference."""

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.mathtext import math_to_image
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import FormatStrFormatter
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "course_presentation/.build/assets"
PAPER = ROOT / "paper_reproduction"
PRESENTATION = ROOT / "presentation_assets"
sys.path.insert(0, str(PRESENTATION))
from figures_synthetic import classify, pchn_data

OUT.mkdir(parents=True, exist_ok=True)
BLUE = "#15756f"
PURPLE = "#675398"
FAIL = "#ad482d"
INK = "#172538"
REAL = "#8d9bab"
GRID = "#d6dde3"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 18,
    "axes.labelsize": 18, "axes.titlesize": 20, "axes.titleweight": "bold",
    "xtick.labelsize": 18, "ytick.labelsize": 18, "text.color": INK,
    "axes.edgecolor": "#5a6774", "axes.labelcolor": INK, "xtick.color": INK,
    "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "svg.fonttype": "path", "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
})


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def output(fig, name):
    fig.savefig(OUT / f"{name}.svg", facecolor="white")
    fig.savefig(OUT / f"{name}.png", dpi=260, facecolor="white")
    plt.close(fig)


def squares(name, array, cifar=False):
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    for i, pixel in enumerate(array):
        if cifar:
            pixel = pixel.transpose(1, 2, 0)
        else:
            pixel = pixel.reshape(28, 28)
        image = Image.fromarray(np.round(np.clip(pixel, 0, 1) * 255).astype("uint8"))
        image.resize((256, 256), Image.Resampling.NEAREST).save(folder / f"{i}.png")


def cifar_assets():
    source = PRESENTATION / "appendix/cifar_replay"
    with np.load(source / "cifar_reference.npz") as real, \
         np.load(source / "discriminative_noise.npz") as noise, \
         np.load(source / "generative.npz") as gen:
        for name, array in [
            ("real", real["real"][:, 0]), ("mean", real["mean"]),
            ("noise_start", (noise["images"][0] + 1) / 2),
            ("noise_end", (noise["images"][-1] + 1) / 2),
            ("top_down", (gen["direct"] + 1) / 2),
        ]:
            squares(name, array, cifar=True)
        for step in (0, 30, 100, 300, 1000):
            index = int(np.flatnonzero(noise["steps"] == step)[0])
            squares(f"noise_{step}", (noise["images"][index] + 1) / 2, cifar=True)
        for step in (0, 15, 60, 100, 300):
            index = int(np.flatnonzero(gen["steps"] == step)[0])
            squares(f"gen_{step}", (gen["images"][index] + 1) / 2, cifar=True)
        st = noise["steps"]
        logits = noise["forward_logits"]
        probs = np.exp(logits - logits.max(-1, keepdims=True))
        probs = (probs / probs.sum(-1, keepdims=True)).diagonal(axis1=-2, axis2=-1)
        energy = noise["layer_energy"].sum(-1)
        for name, cats in [("cat_trace", [3]), ("all_trace", [3, 4, 5])]:
            fig, axs = plt.subplots(2, 1, figsize=(5.2, 5.15), sharex=True)
            fig.subplots_adjust(left=.215, right=.90, top=.94, bottom=.16, hspace=.28)
            axs[0].tick_params(axis="x", which="both", length=0)
            for c, color in zip(cats, (BLUE, PURPLE, FAIL)):
                axs[0].plot(st+1, energy[:, c], c=color, lw=2.4)
                axs[1].plot(st+1, probs[:, c], c=color, lw=2.4, label={3:"Cat",4:"Deer",5:"Dog"}[c])
            axs[0].set(yscale="log", ylabel="PC energy")
            axs[1].set(xscale="log", xlim=(1, 1060), xticks=(1, 11, 101, 1001),
                       xticklabels=("0","10","100","1000"), xlabel="Inference step",
                       ylabel="Target prob.")
            axs[1].yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
            for ax in axs:
                ax.grid(axis="y", c=GRID, lw=.7)
            output(fig, name)


def mnist_assets():
    sun = PAPER / "outputs/sun_mnist"
    for i, key in enumerate(("no_WD_ad0", "no_WD_ad0.05", "WD_ad0", "WD_ad0.05")):
        with np.load(sun / f"gen_610_{key}.npz") as data:
            squares(f"sun_mnist_{i}", np.stack([data["images"][data["target"] == k][0] for k in range(10)]))
    base = PAPER / "probability_baselines"
    with np.load(base / "mnist_baseline/images_610.npz") as initial, \
         np.load(base / "mnist_type1_decay/images_610.npz") as decay, \
         np.load(base / "mnist_type2_latent/images_610.npz") as type2, \
         np.load(base / "mnist_summary/long_610.npz") as long:
        ids = np.arange(10) * (len(initial["target"]) // 10) + 1
        retained = long["original_indices"].searchsorted(ids)
        assert np.array_equal(ids, long["original_indices"][retained])
        rows = [type2["true_pixel_centers"][:, 1], decay["M1_30"][ids], initial["M2_30"][ids],
                initial["M3_30"][ids], long["M3_90"][retained]]
        for i, array in enumerate(rows):
            squares(f"gan_mnist_{i}", array)


def sun_assets():
    folder = PAPER / "sun_ganjidoost_followup/run_02"
    with np.load(folder / "sun_arrays.npz") as data:
        proto = data["prototypes"]
        direction = proto[1] - proto[0]
        axes = np.stack((direction / np.linalg.norm(direction), data["null"]))
        seeds = json_file(folder / "metrics.json")["sun"]
        start = data["start_2500"][[0, 1, 64, 65]] @ axes.T
        groups = [(a, b, data[f"generated_2500_{a}_{b}"] @ axes.T)
                  for a, b in ((0., 0.), (.05, 0.), (0., .05), (.05, .05))]
        xyz = np.vstack([proto @ axes.T, start, *(v for _, _, v in groups)])
        lo, hi = xyz.min(0)-.25, xyz.max(0)+.25
        fig, axs = plt.subplots(2, 2, figsize=(10.45, 5.1), sharex=True, sharey=True)
        fig.subplots_adjust(left=.135, right=.975, bottom=.15, top=.895, wspace=.19, hspace=.48)
        names = ("No decay", "Weight decay", "Activity decay", "Joint decay")
        for (wd, ad, val), ax, name in zip(groups, axs.ravel(), names):
            for c, color in enumerate((BLUE, PURPLE)):
                ax.scatter(*val[c*64:(c+1)*64].T, c=color, marker="x", alpha=.5, s=25)
                ax.scatter(*start[2*c:2*c+2].T, facecolor="white", edgecolor=color, s=48, zorder=3)
            ax.scatter(*(proto @ axes.T).T, c=INK, marker="*", s=173, zorder=4)
            avg = np.mean([r["distance"] for r in seeds if r["wd"] == wd and r["ad"] == ad])
            ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), yticks=(-1, 0, 1),
                   title=f"{name}   ({avg:.3f})")
            ax.axhline(0, c=GRID, lw=1, zorder=0)
        fig.supxlabel("Prototype axis", x=.553, y=.004)
        fig.supylabel("Data-null direction", x=.025)
        output(fig, "sun_four")
    with np.load(folder / "paired_modes_arrays.npz") as data:
        fig, axs = plt.subplots(1, 2, figsize=(11.8, 4.1), sharex=True, sharey=True)
        fig.subplots_adjust(left=.102, right=.98, top=.84, bottom=.21, wspace=.17)
        cases = [("single_at_mean", "Unimodal", np.zeros((1, 4))),
                 ("two_balanced_modes", "Bimodal", np.stack((-data["offset"][0], data["offset"][0])))]
        for ax, (key, title, shift) in zip(axs, cases):
            train = data["base"][0] + shift[:, None, :] + data["noise"][0, :len(shift)]
            gen = data[f"generated_{key}"][0]
            ax.scatter(*train.reshape(-1, 4)[:, [2, 0]].T, c=REAL, s=25, alpha=.6, lw=0)
            ax.scatter(gen[2], gen[0], c=BLUE, marker="X", s=180, edgecolor="white", lw=.8, zorder=4)
            ax.set(xlim=(-2.15, 2.15), ylim=(1.48, 2.55), xticks=(-1.5, 0, 1.5),
                   xlabel="Mode axis", title=title)
        axs[0].set_ylabel("Class axis")
        output(fig, "paired_modes")


def clustered_assets():
    seed = 2500
    data, seq, examples, geometry = pchn_data(seed)
    c, r = data["centers"], float(data["radius"])
    train = data["train"][np.isin(data["train_mode"], [0, 2])]
    project = lambda x: (x - geometry["origin"]) @ geometry["axes"].T
    ref = PAPER / "outputs/multimodal_two_stage"
    methods = [(1, "tag_only_random"), (2, "inferred_cluster_latent")]
    arrays = []
    for kind, method in methods:
        with np.load(ref / f"gen_{seed}_{kind}_{method}.npz") as stored:
            assert np.array_equal(c, stored["centers"])
            arrays.append(stored["x"][stored["tag"] == 0])
    arrays.append(seq["A_random_v"][-1, :, :20])
    all_pts = project(np.vstack([train, *arrays, seq["B_input_only_v"][-1, :, :20]]))
    limits = np.stack((all_pts.min(0)-.26, all_pts.max(0)+.26)).T
    pts = project(train)
    fig, axs = plt.subplots(1, 3, figsize=(12.0, 3.94), sharex=True, sharey=True)
    fig.subplots_adjust(left=.125, right=.97, top=.94, bottom=.21, wspace=.19)
    for i, (ax, output_values, count) in enumerate(zip(axs, arrays, (0, 61, 12))):
        okay = np.isin(classify(output_values, c, r), [0, 2])
        assert okay.sum() == count and len(okay) == 61
        xy = project(output_values)
        ax.scatter(*pts.T, c=REAL, s=25, alpha=.55, lw=0)
        ax.scatter(*xy[~okay].T, c=FAIL, marker="x", s=38, alpha=.65, lw=1.5)
        ax.scatter(*xy[okay].T, c=BLUE, marker="x", s=41, alpha=.83, lw=1.6)
        ax.set(xlim=limits[0], ylim=limits[1], xticks=(-3, 0, 3), yticks=(-1, 0, 1))
    fig.supxlabel("Mode axis", x=.55, y=.015)
    fig.supylabel("Orthogonal axis", x=.029)
    output(fig, "type_comparison")

    config = (("A_random", 12, 61), ("B_preinferred", 48, 48))
    line_samples = [ex for ex in examples if ex["condition"] in {el[0] for el in config}]
    points = np.vstack([pts, *(project(seq[f"{key}_v"][-1, :, :20]) for key, _, _ in config),
                        *(np.asarray(ex["projected"]) for ex in line_samples)])
    lo, hi = points.min(0)-.4, points.max(0)+.4
    metrics = json_file(PAPER / f"type3_followup/diagnosis/metrics_staged_{seed}.json")
    roots = [e["root"] for e in metrics["stable_roots"] if e["mode"] in (0, 2)]
    fixed = project(seq["root_v"][roots, :20])
    fig, axs = plt.subplots(1, 2, figsize=(11.8, 4.0), sharex=True, sharey=True)
    fig.subplots_adjust(left=.105, right=.975, top=.94, bottom=.21, wspace=.18)
    for ax, (key, hits, trials) in zip(axs, config):
        outputs = seq[f"{key}_v"][-1, :, :20]
        xy = project(outputs)
        success = np.isin(classify(outputs, c, r), [0, 2])
        assert success.sum() == hits and len(success) == trials
        ax.scatter(*pts.T, c=REAL, s=22, alpha=.50, lw=0)
        ax.scatter(*xy[~success].T, c=FAIL, marker="x", s=38, alpha=.51)
        ax.scatter(*xy[success].T, c=BLUE, marker="x", s=39, alpha=.58)
        for example in line_samples:
            if example["condition"] != key:
                continue
            path = np.asarray(example["projected"])
            color = {"mode0": BLUE, "mode2": PURPLE, "outside": FAIL}[example["endpoint_category"]]
            ax.plot(*path.T, c=color, lw=1.8, alpha=.82)
            ax.scatter(*path[0], facecolor="white", edgecolor=color, s=44, zorder=5)
            ax.scatter(*path[-1], c=color, marker="x", s=70, zorder=5)
            segments = np.linalg.norm(np.diff(path, axis=0), axis=1)
            k = int(np.argmax(segments))
            if segments[k] > .02:
                ax.annotate("", xy=path[k+1], xytext=(path[k+1]+path[k])/2,
                            arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.4})
        ax.scatter(*fixed.T, c=INK, marker="*", s=180, zorder=6)
        ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), xlabel="Mode axis")
    axs[0].set_ylabel("Orthogonal axis")
    output(fig, "access")


def geometry_assets():
    for name, weight, best in [("vertical", False, (1, 0)), ("tilted", True, (1, 2))]:
        fig, ax = plt.subplots(figsize=(4.85, 3.30))
        fig.subplots_adjust(left=.15, right=.96, top=.96, bottom=.20)
        ax.axhline(0, c=GRID, lw=1)
        ax.axvline(0, c=GRID, lw=1)
        v = np.linspace(-1.2, 2.7, 20)
        if weight:
            ax.plot(v, (5-v)/2, c=BLUE, lw=2.6)
        else:
            ax.plot(np.ones_like(v), v, c=BLUE, lw=2.6)
            ax.scatter([1, 1], [-.65, 1.3], c=BLUE, s=45, zorder=3)
        ax.plot([0,best[0]], [0,best[1]], c=PURPLE, lw=2, ls="--")
        ax.scatter(1, 2, c=INK, marker="*", s=193, zorder=5)
        if not weight:
            ax.scatter(*best, c=PURPLE, s=74, zorder=5)
            ax.annotate("(1, 0)", (1, 0), (12, 8), textcoords="offset points", c=PURPLE)
        ax.annotate("(1, 2)", (1, 2), (12, 6 if weight else 2),
                    textcoords="offset points", c=INK)
        ax.set(xlim=(-.42, 2.62), ylim=(-.87, 2.75), xticks=(0,1,2), yticks=(0,1,2),
               xlabel="$x_1$", ylabel="$x_2$")
        ax.set_aspect("equal", adjustable="box")
        output(fig, name)


EQUATIONS = {
    "energy": r"$e_i=x_i-f_i(x_{i-1}),\qquad E=\frac{1}{2}\sum_i\|e_i\|^2$",
    "mean_loss": r"$L(a)=\frac{1}{N}\sum_{j=1}^{N}\|x_j-a\|^2$",
    "mean_expand": r"$L(a)=\frac{1}{N}\sum_{j=1}^{N}\|x_j-\bar{x}_y\|^2+\|\bar{x}_y-a\|^2$",
    "mean_min": r"$\bar{x}_y=\frac{1}{N}\sum_{j=1}^{N}x_j,\qquad a^*=\bar{x}_y$",
    "inverse": r"$Ax=y,\qquad A(x+z)=y\quad(Az=0)$",
    "map_a": r"$A=(1,\,0),\qquad y=1$",
    "map_b": r"$A=(1/5,\,2/5),\qquad y=1$",
    "ridge": r"$x_{\lambda}=(A^{\mathsf{T}}A+\lambda I)^{-1}A^{\mathsf{T}}y"
             r"\ \longrightarrow\ A^{\dagger}y\quad(\lambda\to 0^+)$",
    "theorem": r"$A_*=YX^{\dagger},\qquad \ker A_*=(\mathrm{col}\,X)^\perp$",
    "norms": r"$\|x_i+z\|^2=\|x_i\|^2+\|z\|^2,\qquad z\in\ker A_*$",
}


def math_assets():
    for name, formula in EQUATIONS.items():
        math_to_image(formula, OUT/f"{name}.svg", prop=FontProperties(size=31),
                      color=INK, format="svg")
        math_to_image(formula, OUT/f"{name}.png", prop=FontProperties(size=31),
                      color=INK, dpi=400, format="png")


if __name__ == "__main__":
    cifar_assets()
    mnist_assets()
    sun_assets()
    clustered_assets()
    geometry_assets()
    math_assets()
