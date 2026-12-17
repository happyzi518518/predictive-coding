"""Compare randomized, warm, and clamped-cue inference with frozen Type III weights."""

import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

from reproduce import DT, HERE, SCHEDULES, SEEDS, TAU, mode_assignment, name, new_output
import numpy as np

from frozen_dynamics import FrozenTypeIII

STEP = .02
TIMES = (0, 1, 3, 6, 12, 20, 30, 45, 60)
MODES = (0, 2)
CUE = np.arange(5)
ROOT_GAP = 1e-6
ATTRACTOR_REAL_PART = -1e-7
SPEED_LIMIT = 1e-3
DRIFT_LIMIT = .02


def score(v, centers, radius, class_of):
    modes, distance = mode_assignment(v, centers, radius)
    good = np.isin(modes, MODES)
    counts = np.array([(modes == k).sum() for k in MODES])
    wrong = int(((modes >= 0) & (class_of[modes.clip(0)] != 0)).sum())
    outside, nonfinite = int((modes == -1).sum()), int((modes == -2).sum())
    n = len(modes)
    proportions = np.r_[counts, wrong, outside, nonfinite]/n
    tv = .5 * np.abs(proportions - np.array([.5, .5, 0., 0., 0.])).sum()
    return modes, distance, dict(counts=counts.tolist(), n=n, wrong=wrong, outside=outside,
                                 nonfinite=nonfinite, valid=int(good.sum()), tv_to_true=float(tv),
                                 valid_mix=(counts/counts.sum()).tolist() if good.any() else None)


def prepare(net, data, seed):
    """C and its release control share all initial values and error states bit-for-bit."""
    take = data["target"] == 0
    v, e = data["start_v"][take], data["start_e"][take]
    n = 24
    rng = np.random.default_rng(seed+8588)
    requested = np.repeat(MODES, n)
    indices = np.concatenate([rng.choice(np.flatnonzero(data["test_mode"] == k), size=n, replace=False)
                              for k in MODES])
    real = data["test"][indices]
    scaffold = np.zeros((len(real), net.size))
    scaffold[:, net.y.start] = 1.
    zeros = np.zeros_like(scaffold)
    v_b = scaffold.copy()
    v_b[:, net.x] = real
    teaching = net.tag_only.copy()
    teaching[net.x] = True
    warm_v, warm_e, _ = net.integrate(v_b, zeros, teaching, STEP, (6,))[6]
    v_c, e_c = rng.normal(size=scaffold.shape), rng.normal(size=scaffold.shape)
    v_c[:, net.y] = scaffold[:, net.y]
    v_c[:, CUE] = real[:, CUE]
    held = net.tag_only.copy()
    held[CUE] = True
    near_v, near_e = .3*v[1:21].copy(), .3*e[1:21].copy()
    near_v[:, net.y] = v[1:21, net.y]
    no_mode = np.full(len(v), -1)
    cases = {"A_random": (v, e, net.tag_only, no_mode),
             "A_small_random": (near_v, near_e, net.tag_only, np.full(len(near_v), -1)),
             "B_input_only": (v_b, zeros, net.tag_only, requested),
             "B_preinferred": (warm_v, warm_e, net.tag_only, requested),
             "C_persistent": (v_c, e_c, held, requested),
             "C_release": (v_c, e_c, net.tag_only, requested)}
    return cases, real, indices


def solve_roots(net, case, trajectories, data):
    """Search from all tested phase-space endpoints and two data centers."""
    centers, radius, class_of = data["centers"], float(data["radius"]), data["class_of"]
    roots, errors, details, candidate_rows = [], [], [], []
    root_starts = [(key, i, terminal) for key in case if key != "C_persistent"
                   for i, terminal in enumerate(trajectories[key][0][-1])]
    for k in MODES:
        v = np.zeros(net.size)
        v[net.y.start] = 1.
        v[net.x] = centers[k]
        root_starts.append(("true_center_with_zero_latent", k, v))
    for key, i, terminal in root_starts:
        if not np.isfinite(terminal).all():
            continue
        v, e, gap, spectral = net.relax_to_candidate(terminal, net.tag_only)
        stable = gap < ROOT_GAP and spectral < ATTRACTOR_REAL_PART
        index = -1
        if stable:
            matches = [j for j, vv in enumerate(roots) if np.linalg.norm(v-vv) < .007]
            if matches:
                index = matches[0]
            else:
                index = len(roots)
                mode, dist, _ = score(v[None, net.x], centers, radius, class_of)
                details.append(dict(root=index, mode=int(mode[0]), distance=float(dist[0]),
                                    distance_to_targets=np.linalg.norm(v[net.x]-centers[list(MODES)], axis=1).tolist(),
                                    residual_energy=float(.5*(e @ e)), gap=gap, largest_real_eigenvalue=spectral,
                                    first_seed_condition=key, first_seed_draw=i,
                                    jacobian_finite_difference_max_delta=net.check_jacobian(v, net.tag_only)))
                roots.append(v)
                errors.append(e)
        candidate_rows.append(dict(condition=key, draw=i, candidate_stable_root=index, gap=gap,
                                   largest_real_eigenvalue=spectral,
                                   shift_from_dynamics_endpoint=float(np.linalg.norm(v-terminal))))
    return np.asarray(roots).reshape(-1, net.size), np.asarray(errors).reshape(-1, net.size), details, candidate_rows


def lookup_root(v, e, roots, root_errors):
    if not len(roots):
        return np.full(len(v), -1), np.full(len(v), np.inf)
    sq = (v[:, None]-roots)**2 + (e[:, None]-root_errors)**2
    sq = np.where(np.isfinite(sq), sq, np.inf)
    distances = np.sqrt(sq.sum(axis=2))
    closest = distances.argmin(1)
    return closest, distances.min(1)


def follow_fixed_points(net, roots, errors, details, rng):
    chosen = [next((d["root"] for d in details if d["mode"] == mode), None) for mode in (*MODES, -1)]
    rows = []
    for chosen_index in chosen:
        if chosen_index is None:
            continue
        v = np.repeat(roots[[chosen_index]], 12, axis=0)
        e = errors[chosen_index]+rng.normal(0., .03, v.shape)
        noise = rng.normal(0., .03, v.shape)
        noise[:, net.y] = 0.
        v += noise
        vf, ef, speed = net.integrate(v, e, net.tag_only, STEP, (60,))[60]
        nearest, gap = lookup_root(vf, ef, roots, errors)
        rows.append(dict(root=int(chosen_index), recovered=int(((nearest == chosen_index) & (gap < .08)).sum()),
                         draws=len(v), terminal_median_root_distance=float(np.median(gap)),
                         terminal_median_speed=float(np.median(speed))))
    return rows


def sensitivity(net, cases, trajectories, data):
    rows = []
    for key in ("A_random", "B_preinferred", "C_persistent"):
        v, e, mask, _ = cases[key]
        subset = np.unique(np.r_[0, np.linspace(1, len(v)-1, 9, dtype=int)])
        times = (12, 60)
        fine = net.integrate(v[subset], e[subset], mask, STEP/2, times)
        euler = net.integrate(v[subset], e[subset], mask, DT, (12,), method="euler")
        half_euler = net.integrate(v[subset], e[subset], mask, DT/2, (12,), method="euler")
        radius = float(data["radius"])
        centers = data["centers"]
        for t in times:
            base = trajectories[key][0][TIMES.index(t), subset]
            comparisons = {"RK4_half": (base, fine[t][0])}
            if t == 12:
                comparisons["Euler_vs_RK4"] = (base, euler[t][0])
                comparisons["Euler_half"] = (euler[t][0], half_euler[t][0])
            for comparison, (baseline, alternate) in comparisons.items():
                before = mode_assignment(baseline[:, net.x], centers, radius)[0]
                after = mode_assignment(alternate[:, net.x], centers, radius)[0]
                rows.append(dict(condition=key, time=t, comparison=comparison, draws=len(base),
                                 bucket_changes=int((before != after).sum()),
                                 max_input_delta=float(np.linalg.norm(baseline[:, net.x]-alternate[:, net.x], axis=1).max())))
    return rows


def run_case(schedule, seed, source, out):
    t1 = perf_counter()
    key = name(schedule, seed)
    with np.load(source / f"model_{key}.npz") as checkpoint:
        net = FrozenTypeIII(checkpoint, TAU)
    with np.load(source / f"data_{key}.npz") as pack:
        data = {k: pack[k] for k in pack.files}
    cases, true_inputs, true_indices = prepare(net, data, seed)
    centers, radius, class_of = data["centers"], float(data["radius"]), data["class_of"]
    archive = {"true_inputs": true_inputs, "true_indices": true_indices}
    trajectories = {}
    rows = []
    individual = []
    for condition, (v, e, fixed, requested) in cases.items():
        snapshots = net.integrate(v, e, fixed, STEP, TIMES)
        arrays = tuple(np.stack([snapshots[t][k] for t in TIMES]) for k in range(3))
        trajectories[condition] = arrays
        for typ, array in zip(("v", "e", "speed"), arrays):
            archive[f"{condition}_{typ}"] = array
        archive[f"{condition}_requested"] = requested
        archive[f"{condition}_fixed"] = fixed
    root_v, root_e, certificates, root_runs = solve_roots(net, cases, trajectories, data)
    archive.update(root_v=root_v, root_e=root_e)
    recall = follow_fixed_points(net, root_v, root_e, certificates, np.random.default_rng(seed+25212))
    selected_checks = sensitivity(net, cases, trajectories, data)
    paper_start = data["target"] == 0
    paper_saved = data["end_v"][paper_start, net.x]
    our_paper = trajectories["A_random"][0][TIMES.index(12), :, net.x]
    replay_difference = float(np.linalg.norm(our_paper-paper_saved, axis=1).max())
    free_input = np.setdiff1d(np.arange(net.dims[0]), CUE)
    test_errors = np.linalg.norm(data["test"][:, free_input] - centers[data["test_mode"]][:, free_input], axis=1)
    radius_unseen = float(np.quantile(test_errors, .95))
    for condition, (vs, es, speeds) in trajectories.items():
        requested = cases[condition][3]
        groups = [("all", np.ones(len(requested), dtype=bool))]
        if condition == "A_random":
            groups.extend((f"sigma_{i}", data["scale"][paper_start] == i) for i in (0, 1, 2, 3))
        if (requested >= 0).all():
            groups.extend((f"source_{i}", requested == i) for i in MODES)
        for t in (0, 12, 30, 60):
            frame = TIMES.index(t)
            v, e, velocity = vs[frame], es[frame], speeds[frame]
            closest, root_distance = lookup_root(v, e, root_v, root_e)
            change = np.sqrt(((v-vs[max(0, frame-1)])**2).mean(1))
            for subgroup, selected in groups:
                modes, dist, metrics = score(v[selected, net.x], centers, radius, class_of)
                metrics.update(condition=condition, cohort=subgroup, time=t, speed_median=float(np.median(velocity[selected])),
                               stationary=int(((velocity[selected] < SPEED_LIMIT) & (change[selected] < DRIFT_LIMIT)).sum()),
                               close_to_verified_unclamped_root=int((root_distance[selected] < .08).sum()))
                if (requested >= 0).all():
                    cue_miss = np.linalg.norm(v[selected, :20][:, free_input] -
                                              centers[requested[selected]][:, free_input], axis=1)
                    metrics.update(source_hits=int((modes == requested[selected]).sum()),
                                   unseen_source_hit=int((cue_miss<=radius_unseen).sum()),
                                   unseen_mae=float(np.mean(abs(v[selected, :20][:, free_input] - true_inputs[selected][:, free_input]))))
                rows.append(metrics)
                if t == 60 and subgroup == "all":
                    for i in range(len(v)):
                        individual.append(dict(condition=condition, draw=i, requested=int(requested[i]),
                                               mode=int(modes[i]), nearest_mode_distance=float(dist[i]),
                                               terminal_speed=float(velocity[i]), previous_sample_change_rms=float(change[i]),
                                               nearest_verified_root=int(closest[i]), distance_to_root=float(root_distance[i])))
    np.savez_compressed(out / f"trajectories_{key}.npz", **archive)
    with (out / f"endpoints_{key}.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(individual[0]))
        writer.writeheader()
        writer.writerows(individual)
    with (out / f"root_search_{key}.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(root_runs[0]))
        writer.writeheader()
        writer.writerows(root_runs)
    classification = diagnosis_classification(net, data)
    results = dict(schedule=schedule, seed=seed, radius=radius, unseen_radius=radius_unseen, groups=rows,
                   stable_roots=certificates, local_perturbations=recall, step_checks=selected_checks,
                   max_12s_difference_to_euler_reproduction=replay_difference, classification=classification,
                   wall_seconds=perf_counter()-t1)
    (out / f"metrics_{key}.json").write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"schedule": schedule, "seed": seed, "roots": [r["mode"] for r in certificates],
                      "condition_hits": {x["condition"]: x["counts"] for x in rows if x["time"]==60 and x["cohort"]=="all"},
                      "elapsed": results["wall_seconds"]}), flush=True)
    return results


def diagnosis_classification(net, data):
    results = {}
    x = data["test"]
    labels = data["class_of"][data["test_mode"]]
    results["clamped_input_full_test"] = float(np.mean(data["test_pred"] == labels))
    # Also evaluate the paper's wording as initialization followed by release.
    selected = np.concatenate([np.flatnonzero(data["test_mode"]==k)[:50] for k in range(6)])
    start = np.zeros((len(selected), net.size))
    start[:, net.x] = x[selected]
    full_free = np.zeros(net.size, dtype=bool)
    end = net.integrate(start, np.zeros_like(start), full_free, STEP, (3, 12, 60))
    for time, (v, _, _) in end.items():
        results[f"input_initialization_only_{time}s"] = float((v[:, net.y].argmax(1) == labels[selected]).mean())
    results["initialization_only_n"] = len(selected)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reproduction", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = args.reproduction.resolve()
    assert (source/"metrics.json").is_file()
    out = new_output(args.out)
    config = dict(command=sys.argv, reproduction=str(source.relative_to(HERE)), seeds=SEEDS,
                  schedules=list(SCHEDULES), tag=0, modes=MODES, tau=TAU, method="RK4", dt=STEP,
                  times=TIMES, cue_coords=CUE.tolist(), heldout_per_mode=24, cue_seed_offset=8588,
                  root_probe_seed_offset=25212, preinference_seconds=6, root_gradient_tol=ROOT_GAP,
                  stable_eigenvalue_tol=ATTRACTOR_REAL_PART, root_match_distance=.08,
                  terminal_speed_rms_threshold=SPEED_LIMIT, last_state_change_rms_threshold=DRIFT_LIMIT)
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    summary = [run_case(schedule, seed, source, out) for schedule in SCHEDULES for seed in SEEDS]
    (out / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
