"""Make per-seed tables, paired comparisons, and a fixed-seed visualization."""

import argparse
import csv
import json
from pathlib import Path

from sampling import HERE, OLD, SCHEDULES, mode_assignment
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def table(source, out, results):
    rows = []
    paired = []
    pooled = {}
    for result in results:
        schedule, seed = result["schedule"], result["seed"]
        with np.load(source/f"test_{schedule}_{seed}.npz") as data, np.load(OLD/"reproduction"/f"data_{schedule}_{seed}.npz") as training:
            expected = data["labels"]
            assigned = {}
            for method in result["rows"]:
                key = method["method"]
                mode, _ = mode_assignment(data[f"{key}_x"], training["centers"], float(data["radius"]))
                assigned[key] = (mode>=0)&(training["class_of"][mode.clip(0)]==expected)
                for row in method["by_tag"]:
                    m0, m1 = row["within"]
                    select = expected==row["tag"]
                    first, second = training["centers"][[m0["mode"], m1["mode"]]]
                    axis = second-first
                    between = (data[f"{key}_x"][select]-(first+second)/2)@axis/(axis@axis)
                    failed_between = int((~assigned[key][select] & (abs(between)<.35)).sum())
                    rows.append(dict(schedule=schedule, seed=seed, method=key, tag=row["tag"], draw_count=row["n"],
                                     mode_a=m0["mode"], mode_b=m1["mode"], count_a=row["counts"][0], count_b=row["counts"][1],
                                     correct=row["correct"], wrong=row["wrong"], outside=row["outside"], nonfinite=row["nonfinite"],
                                     failures_projected_between=failed_between,
                                     whole_sliced_w2=row["whole_sliced_w2"], within_a_sw2=m0["sliced_w2"],
                                     within_b_sw2=m1["sliced_w2"], spread_ratio_a=m0["spread_ratio"], spread_ratio_b=m1["spread_ratio"],
                                     stationary=row.get("stationary"), terminal_speed=row.get("speed_median"),
                                     forward_retains_tag=row["forward_retains_tag"], test_classification=result["forward_true_accuracy"],
                                     oracle_target_hits=row.get("oracle_target_hits"), wall_seconds=method["wall_seconds"],
                                     rhs_per_output=method["rhs_per_output"]))
            for left, right in (("A", "B"), ("A", "C"), ("A", "D"), ("F_direct", "F_conditional_ls"),
                                ("F_direct", "F_warm"), ("F_conditional_ls", "F_warm"), ("F_warm", "F_warm_plus_noise")):
                if right not in assigned:
                    continue
                a,b = assigned[left], assigned[right]
                paired.append(dict(schedule=schedule, seed=seed, before=left, after=right, draws=len(a),
                                   rescued=int((~a&b).sum()), lost=int((a&~b).sum())))
    with (out/"per_seed_per_tag.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for schedule in SCHEDULES:
        pooled[schedule] = {}
        methods = {r["method"] for r in rows if r["schedule"]==schedule}
        for method in sorted(methods):
            specific = [r for r in rows if r["schedule"]==schedule and r["method"]==method]
            spread = [r[k] for r in specific for k in ("spread_ratio_a", "spread_ratio_b") if r[k] is not None]
            within = [r[k] for r in specific for k in ("within_a_sw2", "within_b_sw2") if r[k] is not None]
            working = sum(r["correct"] for r in specific)
            draws = sum(r["draw_count"] for r in specific)
            pooled[schedule][method] = dict(hits=working, n=draws, hit_rate=working/draws,
                   outside=sum(r["outside"] for r in specific), wrong=sum(r["wrong"] for r in specific),
                   failures_projected_between=sum(r["failures_projected_between"] for r in specific),
                   sliced_w2=float(np.mean([r["whole_sliced_w2"] for r in specific])),
                   within_w2=float(np.mean(within)) if within else None, n_within=len(within),
                   within_spread=float(np.mean(spread)) if spread else None, n_spread=len(spread),
                   stationary=sum(r["stationary"] for r in specific) if specific[0]["stationary"] is not None else None,
                   forward_retains_tag=sum(r["forward_retains_tag"] for r in specific),
                   wall_seconds=float(np.mean([r["wall_seconds"] for r in specific])),
                   rhs_per_output=specific[0]["rhs_per_output"])
    (out/"aggregate.json").write_text(json.dumps(pooled, indent=2, allow_nan=False), encoding="utf-8")
    (out/"paired.json").write_text(json.dumps(paired, indent=2), encoding="utf-8")
    return pooled


def scatter(source, out):
    methods = [("A", "Original"), ("D", "Annealing"), ("F_direct", "GMM + direct"),
               ("F_conditional_ls", "GMM + least squares"), ("F_warm", "GMM + PC inference")]
    fig, axes = plt.subplots(2, len(methods), figsize=(14.2, 5.5), sharex=True, sharey=True, layout="constrained")
    bounds = []
    for ax_row, schedule in zip(axes, SCHEDULES):
        with np.load(source/f"test_{schedule}_2500.npz") as data, np.load(OLD/"reproduction"/f"data_{schedule}_2500.npz") as train:
            centers = train["centers"]
            mid = centers[[0,2]].mean(0)
            first = centers[2]-centers[0]
            first /= np.linalg.norm(first)
            second = centers[1]-mid
            second -= (second@first)*first
            second /= np.linalg.norm(second)
            basis = np.stack([first,second],axis=1)
            true = (data["reference_x"]-mid)@basis
            for ax, (key, title) in zip(ax_row, methods):
                for m, c in ((0,"#7ccacc"),(2,"#f1b382")):
                    ax.scatter(*true[data["reference_mode"]==m].T, s=9, c=c, alpha=.43, linewidths=0.)
                x = data[f"{key}_x"][data["labels"]==0]
                projected = (x-mid)@basis
                bounds.append(projected)
                mode, _ = mode_assignment(x, centers, float(data["radius"]))
                for mask, color in ((mode==0,"#087573"),(mode==2,"#c96318"),(~np.isin(mode,[0,2]),"#3c3c48")):
                    ax.scatter(*projected[mask].T, s=13, color=color, alpha=.76, marker="x", linewidths=.8)
                ax.set_title(f"{title}\nTarget hits {int(np.isin(mode,[0,2]).sum())}/{len(x)}", fontsize=10)
                ax.grid(alpha=.13)
            ax_row[0].set_ylabel(f"{schedule.capitalize()}\nOrthogonal coordinate")
    for ax in axes[-1]:
        ax.set_xlabel("Axis across modes")
    limits = np.concatenate(bounds)
    axes[0,0].set_xlim(min(-5,limits[:,0].min()-.2),max(5,limits[:,0].max()+.2))
    axes[0,0].set_ylim(min(-2,limits[:,1].min()-.2),max(2,limits[:,1].max()+.2))
    fig.suptitle("Tag 0, seed 2500 | dots: held-out data, crosses: all generated endpoints")
    fig.savefig(out/"tag0_fixed_seed.png",dpi=165)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    out = args.out.resolve()
    assert out.is_relative_to(HERE)
    out.mkdir(parents=True, exist_ok=False)
    results = json.loads((args.run/"metrics.json").read_text(encoding="utf-8"))
    assert len(results)==6
    table(args.run, out, results)
    scatter(args.run, out)


if __name__ == "__main__":
    main()
