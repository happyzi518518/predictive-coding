"""Separate the initial latent value from the initial error, and verify Euler parity."""

import argparse
import json
from pathlib import Path
import sys

from reproduce import DT, SCHEDULES, SEEDS, TAU, name, new_output
import numpy as np

from diagnose import STEP, lookup_root, score
from frozen_dynamics import FrozenTypeIII


def run(schedule, seed, source, diagnosis, out):
    key = name(schedule, seed)
    with np.load(source/f"model_{key}.npz") as checkpoint:
        net = FrozenTypeIII(checkpoint, TAU)
    data = np.load(source/f"data_{key}.npz")
    observed = np.load(diagnosis/f"trajectories_{key}.npz")
    archive = {}
    rows = []
    metrics_args = (data["centers"], float(data["radius"]), data["class_of"])
    target = observed["B_preinferred_requested"]
    v_full = observed["B_input_only_v"][0]
    z = observed["B_preinferred_v"][0, :, net.z]
    warm_errors = observed["B_preinferred_e"][0]
    random = observed["A_random_v"][0, 1:49].copy()
    for label, first_value, use_latent, use_errors in (
        ("full_input_only", v_full, False, False),
        ("full_input_plus_latent", v_full, True, False),
        ("full_input_plus_errors", v_full, False, True),
        ("full_input_plus_latent_and_errors", v_full, True, True),
        ("random_input_plus_latent", random, True, False),
    ):
        initial = first_value.copy()
        initial[:, net.z] = z if use_latent else 0.
        error = warm_errors.copy() if use_errors else np.zeros_like(initial)
        states = net.integrate(initial, error, net.tag_only, STEP, (12, 30, 60))
        archive[f"{label}_v_initial"] = initial
        archive[f"{label}_e_initial"] = error
        archive[f"{label}_v"] = np.stack([t[0] for t in states.values()])
        archive[f"{label}_e"] = np.stack([t[1] for t in states.values()])
        endpoint, end_e, speed = states[60]
        assigned, _, row = score(endpoint[:, net.x], *metrics_args)
        rows.append(dict(condition=label, source_hits=int((target==assigned).sum()),
                         exact_mode_by_source=[[(assigned[target==i]==j).sum().item() for j in (0,2)] for i in (0,2)],
                         median_speed=float(np.median(speed)), **row))
        references = {"full_input_only": "B_input_only", "full_input_plus_latent_and_errors": "B_preinferred"}
        if label in references:
            ref = observed[f"{references[label]}_v"][-1]
            np.testing.assert_allclose(endpoint, ref, rtol=0., atol=2e-12)
    x0, e0 = observed["A_random_v"][0], observed["A_random_e"][0]
    exact_euler = net.integrate(x0, e0, net.tag_only, DT, (12,), "euler")[12]
    take = data["target"] == 0
    abs_difference = max(float(abs(exact_euler[0]-data["end_v"][take]).max()),
                         float(abs(exact_euler[1]-data["end_e"][take]).max()))
    assert abs_difference < 5e-7
    finer = net.integrate(x0, e0, net.tag_only, STEP/2, (12, 60))
    integration = []
    for t, frame in ((12, 4), (60, 8)):
        actual, error, speed = finer[t]
        base = observed["A_random_v"][frame]
        base_error = observed["A_random_e"][frame]
        archive[f"half_dt_{t}_v"] = actual
        archive[f"half_dt_{t}_e"] = error
        archive[f"half_dt_{t}_speed"] = speed
        before, _, before_metrics = score(base[:, net.x], *metrics_args)
        after, _, after_metrics = score(actual[:, net.x], *metrics_args)
        original_root, original_gap = lookup_root(base, base_error, observed["root_v"], observed["root_e"])
        alternative_root, alternative_gap = lookup_root(actual, error, observed["root_v"], observed["root_e"])
        comparable = (original_gap<.08) & (alternative_gap<.08)
        delta = np.linalg.norm(base[:, net.x]-actual[:, net.x], axis=1)
        integration.append(dict(time=t, n=len(before), mode_bucket_changes=int((before!=after).sum()),
                                root_changes=int((comparable & (original_root!=alternative_root)).sum()),
                                both_root_assigned=int(comparable.sum()), median_input_delta=float(np.median(delta)),
                                maximum_input_delta=float(delta.max()), main_score=before_metrics, half_step_score=after_metrics))
    np.savez_compressed(out/f"checks_{key}.npz", target=target, **archive)
    result = dict(seed=seed, schedule=schedule, initial_state=rows, integration=integration,
                  euler_legacy_max_abs_delta=abs_difference)
    print(json.dumps(dict(seed=seed, schedule=schedule, source_hits=[x["source_hits"] for x in rows],
                          mode_bucket_changes=[x["mode_bucket_changes"] for x in integration],
                          euler_legacy_max_abs_delta=abs_difference)), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reproduction", type=Path, required=True)
    parser.add_argument("--diagnosis", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = new_output(args.out)
    config = dict(command=sys.argv, seeds=SEEDS, schedules=list(SCHEDULES), tag=0, dt=STEP,
                  final_seconds=60, baseline_euler_dt=DT, tested_rk4_dt=STEP/2,
                  choices="same held-out samples and warm states as diagnosis")
    (out/"config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    rows = [run(schedule, seed, args.reproduction, args.diagnosis, out)
            for schedule in SCHEDULES for seed in SEEDS]
    (out/"metrics.json").write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
