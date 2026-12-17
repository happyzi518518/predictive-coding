"""Train the existing Type III graph under the documented synthetic protocol."""

import argparse
import csv
import json
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from local_pc import LocalPC
from multimodal import dataset, fit, graph

SEEDS = (2500, 2501, 2502)
SCHEDULES = {"online": (10, False, "multimodal_checked_synthetic"),
             "staged": (24, True, "multimodal_two_stage")}
TAU = .1
DT = .001


def new_output(path):
    target = path.resolve()
    if not target.is_relative_to(HERE):
        raise ValueError("Use a new output directory under the Type III follow-up")
    target.mkdir(parents=True, exist_ok=False)
    return target


def mode_assignment(x, centers, radius):
    finite = np.isfinite(x).all(axis=1)
    distances = np.full((len(x), len(centers)), np.inf)
    distances[finite] = np.linalg.norm(x[finite, None] - centers, axis=2)
    nearest = distances.argmin(axis=1)
    best = distances[np.arange(len(x)), nearest]
    return np.where(best <= radius, nearest, np.where(finite, -1, -2)), best


def name(schedule, seed):
    return f"{schedule}_{seed}"


def replicate(seed, schedule, out):
    epoch, two_stage, previous = SCHEDULES[schedule]
    centers, train, train_mode, class_of, test, radius = dataset(seed)
    test_mode = np.repeat(np.arange(len(class_of)), 200)
    tags = np.eye(len(np.unique(class_of)))
    rng = np.random.default_rng(seed + 632)
    net = LocalPC(*graph(3), rng, use_bias=True)
    state_path = out / f"model_{name(schedule, seed)}.npz"
    t1 = perf_counter()
    loss = fit(net, train, tags[class_of[train_mode]], rng, epoch, 1600, two_stage)
    net.save(state_path)
    training_elapsed = perf_counter() - t1
    init_rng = np.random.default_rng(seed + 749)
    target = np.repeat(np.arange(len(tags)), 61)
    scales = np.tile(np.r_[0., np.repeat([1., 2., 3.], 20)], len(tags))
    start_v, start_e = net.new(init_rng, 1., batch=len(scales))
    start_v *= scales[:, None]
    start_e *= scales[:, None]
    start_v[:, 20:23] = tags[target]
    state = (start_v.copy(), start_e.copy())
    net.run(state, {1: tags[target]}, 12000, DT, TAU)
    endpoint = net.layer(state[0], 0)
    mode, distance = mode_assignment(endpoint, centers, radius)
    right = (mode >= 0) & (class_of[mode.clip(0)] == target)
    classified = net.new(rng, 0., batch=len(test))
    net.run(classified, {0: test}, 2000, DT, TAU)
    pred_y = net.layer(classified[0], 1).argmax(1)
    generative_classified = net.new(rng, 0., batch=len(target))
    net.run(generative_classified, {0: endpoint}, 2000, DT, TAU)
    gen_y = net.layer(generative_classified[0], 1).argmax(1)
    old_dir = HERE.parent / "outputs" / previous
    with np.load(old_dir / f"gen_{seed}_3_tag_only_random.npz") as old:
        old_x = old["x"]
        agree = float(np.max(np.abs(old_x - endpoint)))
    with np.load(old_dir / f"model_{seed}_3.npz") as old:
        weights_agree = all(np.array_equal(old[key], getattr(net, key))
                            for key in ("weights", "feedback", "bias"))
    expected = np.bincount(train_mode[class_of[train_mode] == 0], minlength=len(class_of))
    test_pdf = mode_assignment(test, centers, radius)[0]
    np.savez_compressed(out / f"data_{name(schedule, seed)}.npz", centers=centers, train=train,
                        train_mode=train_mode, class_of=class_of, test=test, test_mode=test_mode,
                        radius=radius, start_v=start_v, start_e=start_e, target=target, scale=scales,
                        end_v=state[0], end_e=state[1], mode=mode, distance=distance, test_pred=pred_y,
                        generated_pred=gen_y, test_scored_mode=test_pdf)
    results = dict(schedule=schedule, seed=seed, target_counts=expected.tolist(), mode_counts=[
        np.bincount(mode[(target == i) & (mode >= 0)], minlength=len(class_of)).tolist()
        for i in range(len(tags))], correct=int(right.sum()), total=len(target),
        outside=int((mode == -1).sum()), wrong_class=int((~right & (mode >= 0)).sum()),
        nonfinite=int((mode == -2).sum()), correct_reclassified=int((gen_y == target).sum()),
        distinct_correct_modes=len(np.unique(mode[right])), classification_accuracy=float((pred_y == class_of[test_mode]).mean()),
        historical_max_abs_delta=agree, historical_weights_identical=weights_agree,
        training_wall_seconds=training_elapsed)
    return results, loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    out = new_output(args.out)
    cfg = dict(command=sys.argv, seeds=SEEDS, schedules=SCHEDULES, dims=[20, 3, 5],
               data_code="../multimodal.py::dataset", graph_code="../multimodal.py::graph(3)",
               train_seconds_per_batch=1.6, batch=20, gamma=.2, tau=TAU, dt=DT, weight_decay=.02,
               error_leak=1., activity_decay=0., inference_seconds=12, init_scales=[0, 1, 2, 3],
               repeats_per_nonzero_scale_per_tag=20, weight_and_order_seed_offset=632, generation_seed_offset=749)
    (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    rows = []
    with (out / "training.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["schedule", "seed", "epoch", "squared_prediction_residual_energy"])
        for schedule in SCHEDULES:
            for seed in SEEDS:
                result, history = replicate(seed, schedule, out)
                rows.append(result)
                writer.writerows((schedule, seed, epoch, e) for epoch, e in enumerate(history, 1))
                print(json.dumps(result, allow_nan=False), flush=True)
    (out / "metrics.json").write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
