"""Plot the recorded trajectories and map two input slices of the attraction basins."""

import argparse
import json
from pathlib import Path
import sys

from reproduce import TAU, mode_assignment, name, new_output
import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np

from diagnose import MODES, STEP, lookup_root
from frozen_dynamics import FrozenTypeIII

PALETTE = ["#f6f2eb", "#7a777b", "#7655a5", "#06878b", "#e27b22"]
LABELS = ["Not near a certified root", "Outside clusters / stable root", "Other class", "Mode 0", "Mode 2"]


def geometry(centers):
    origin = centers[list(MODES)].mean(axis=0)
    axis1 = centers[MODES[1]]-centers[MODES[0]]
    axis1 /= np.linalg.norm(axis1)
    axis2 = centers[1]-origin
    axis2 -= (axis2 @ axis1)*axis1
    axis2 /= np.linalg.norm(axis2)
    return origin, np.stack([axis1, axis2])


def plot_grid(source, diagnosis, schedule, seed, out):
    key = name(schedule, seed)
    data = np.load(source/f"data_{key}.npz")
    state = np.load(diagnosis/f"trajectories_{key}.npz")
    diagnostics = json.loads((diagnosis/f"metrics_{key}.json").read_text(encoding="utf-8"))
    net = FrozenTypeIII(np.load(source/f"model_{key}.npz"), TAU)
    centers = data["centers"]
    origin, axes = geometry(centers)
    distance = np.linalg.norm(centers[0]-centers[2])
    xmarks, ymarks = np.linspace(-distance, distance, 31), np.linspace(-.63*distance, .63*distance, 31)
    xg, yg = np.meshgrid(xmarks, ymarks)
    gx = origin + np.c_[xg.ravel(), yg.ravel()] @ axes
    v = np.zeros((len(gx), net.size))
    v[:, net.y.start] = 1
    v[:, net.x] = gx
    e = np.zeros_like(v)
    fixed = net.tag_only.copy()
    fixed[net.x] = True
    warm_v, warm_e, _ = net.integrate(v, e, fixed, STEP, (6,))[6]
    starts = {"Zero hidden and errors": (v, e), "Hidden inferred at each input": (warm_v, warm_e)}
    fig, panels = plt.subplots(1, 2, figsize=(10.3, 5.1), sharex=True, sharey=True, layout="constrained")
    true_projected = (centers-origin) @ axes.T
    radius = float(data["radius"])
    cmap = ListedColormap(PALETTE)
    archive = dict(grid_x=xmarks, grid_y=ymarks, input_plane=gx, origin=origin, axes=axes,
                   times=np.array([12, 30, 60]))
    for col, (panel, (title, (init_v, init_e))) in enumerate(zip(panels, starts.items())):
        snapshots = net.integrate(init_v, init_e, net.tag_only, STEP, (12, 30, 60))
        end_v, end_e, speed = snapshots[60]
        near, gap = lookup_root(end_v, end_e, state["root_v"], state["root_e"])
        raw_mode, _ = mode_assignment(end_v[:, net.x], centers, radius)
        marks = np.zeros(len(end_v), dtype=int)
        root_labels = np.array([r["mode"] for r in diagnostics["stable_roots"]], dtype=int)
        if len(root_labels):
            certified = (gap < .08) & (speed < 1e-3)
            labels = root_labels[near[certified]]
            label_codes = np.where(labels == 0, 3, np.where(labels==2, 4, np.where(labels < 0, 1, 2)))
            marks[certified] = label_codes
        panel.pcolormesh(xg, yg, marks.reshape(xg.shape), shading="nearest", cmap=cmap, vmin=-.5, vmax=4.5)
        projected_train = (data["train"]-origin) @ axes.T
        for mode, color in zip(MODES, PALETTE[3:]):
            real_points = projected_train[data["train_mode"] == mode]
            panel.scatter(*real_points.T, facecolors="none", edgecolors="white", s=15, linewidths=.47, alpha=.85)
            panel.scatter(*true_projected[mode], c=color, edgecolor="black", marker="*", s=155, zorder=4)
        panel.set(title=title, xlabel="Axis between centers", aspect="equal")
        archive[f"initial_v_{col}"] = init_v
        archive[f"initial_e_{col}"] = init_e
        archive[f"end_mode_{col}"] = raw_mode
        archive[f"root_gap_{col}"] = gap
        archive[f"grid_category_{col}"] = marks
        archive[f"terminal_v_{col}"] = np.stack([a[0] for a in snapshots.values()])
        archive[f"terminal_e_{col}"] = np.stack([a[1] for a in snapshots.values()])
        archive[f"terminal_speed_{col}"] = np.stack([a[2] for a in snapshots.values()])
    panels[0].set_ylabel("Axis toward another class")
    panels[1].legend(handles=[Patch(color=col, label=label) for col, label in zip(PALETTE, LABELS)] +
                    [Line2D([], [], marker="*", color="black", linestyle="none", label="True cluster center")],
                    bbox_to_anchor=(1.02, .5), loc="center left", fontsize=7.5)
    fig.suptitle(f"60-second basin slices | Tag 0 | {schedule}, seed {seed}")
    fig.savefig(out/f"basin_{key}.png", dpi=165)
    plt.close(fig)
    np.savez_compressed(out/f"basin_{key}.npz", **archive)


def plot_trajectories(source, diagnosis, schedule, seed, out):
    key = name(schedule, seed)
    data = np.load(source/f"data_{key}.npz")
    state = np.load(diagnosis/f"trajectories_{key}.npz")
    config = json.loads((diagnosis/"config.json").read_text(encoding="utf-8"))
    times = config["times"]
    centers, origin_and_axes = data["centers"], geometry(data["centers"])
    origin, axes = origin_and_axes
    radius = float(data["radius"])
    train, center_plot = (data["train"]-origin) @ axes.T, (centers-origin) @ axes.T
    fig, panels = plt.subplots(2, 3, figsize=(12, 7.8), sharex=True, sharey=True, layout="constrained")
    choices = [("A_random", "A | Random + no cue"), ("B_input_only", "B | Image initialization"),
               ("C_persistent", "C | Partial input clamped"), ("A_small_random", "A | Lower-variance start"),
               ("B_preinferred", "B | Hidden warm-up then release"), ("C_release", "C control | Release the same cue")]
    records = []
    for panel, (key_condition, title) in zip(panels.flat, choices):
        values = state[f"{key_condition}_v"][:, :, :20]
        requests = state[f"{key_condition}_requested"]
        projected = (values-origin) @ axes.T
        mode, dist = mode_assignment(values[-1], centers, radius)
        for k in range(len(centers)):
            color = PALETTE[3] if k == 0 else PALETTE[4] if k == 2 else "#c1bbbd"
            panel.scatter(*train[data["train_mode"]==k].T, s=8, alpha=.45, c=color)
            panel.scatter(*center_plot[k], s=70, marker="*", c=color, edgecolor="#343030", linewidth=.55)
        panel.scatter(*projected[-1].T, s=11, marker="x", linewidths=.6, c="#252128", alpha=.57)
        for category, outcome in (("mode0", mode==0), ("mode2", mode==2), ("outside", mode==-1)):
            eligible = np.flatnonzero(outcome)
            if not len(eligible):
                continue
            representative = eligible[np.argsort(dist[eligible])[len(eligible)//2]]
            color = {"mode0": PALETTE[3], "mode2": PALETTE[4], "outside": "#3c343e"}[category]
            curve = projected[:, representative]
            panel.plot(*curve.T, color=color, linewidth=1.4, marker=".", alpha=.95)
            panel.scatter(*curve[0], c=color, edgecolor="#222222", marker="o", s=25)
            records.append(dict(condition=key_condition, endpoint_category=category, draw=int(representative),
                                requested=int(requests[representative]), time=times,
                                distance_to_mode0=np.linalg.norm(values[:, representative]-centers[0], axis=1).tolist(),
                                distance_to_mode2=np.linalg.norm(values[:, representative]-centers[2], axis=1).tolist(),
                                projected=curve.tolist()))
        panel.set_title(title, fontsize=10)
    for panel in panels[1]:
        panel.set_xlabel("Axis between centers")
    for panel in panels[:, 0]:
        panel.set_ylabel("Axis toward another class")
    fig.suptitle(f"Two target modes and inference paths | Tag 0 | {schedule}, seed {seed}\n"
                 "Stars: true centers. Crosses: all predictions. Marked paths: median-distance examples per outcome.")
    fig.savefig(out / f"trajectories_{key}.png", dpi=160)
    plt.close(fig)
    (out/f"representatives_{key}.json").write_text(json.dumps(records, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reproduction", type=Path, required=True)
    parser.add_argument("--diagnosis", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = new_output(args.out)
    config = dict(command=sys.argv, plotted_schedules=["online", "staged"], plotted_seed=2500,
                  grid_side=31, trajectory_budget_seconds=60, hidden_warm_up_seconds=6,
                  dt=STEP, color_rule="verified root within joint distance .08 and speed < 1e-3")
    (out/"config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    for schedule in config["plotted_schedules"]:
        plot_trajectories(args.reproduction, args.diagnosis, schedule, config["plotted_seed"], out)
        plot_grid(args.reproduction, args.diagnosis, schedule, config["plotted_seed"], out)
        print(f"Finished {schedule}", flush=True)


if __name__ == "__main__":
    main()
