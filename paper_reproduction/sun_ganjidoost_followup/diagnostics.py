"""Small, CPU-only diagnostics. Existing run directories are read-only inputs."""

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "outputs"
SEEDS = (2500, 2501, 2502)


def ridge_inverse(matrix, target, activity_decay):
    if activity_decay == 0:
        return target @ np.linalg.pinv(matrix).T
    gram = matrix @ matrix.T + activity_decay * np.eye(len(matrix))
    return np.linalg.solve(gram, target.T).T @ matrix


def sun(out):
    """Shallow linear PC with explicit error neurons and paired initial states."""
    prototypes = np.array([[1.2, .1, .3], [.2, 1., .4]])
    labels = np.eye(2)
    pinv = np.linalg.pinv(prototypes.T)
    null = np.linalg.svd(prototypes)[2][-1]
    assert np.max(abs(ridge_inverse(pinv, labels, 0) - prototypes)) < 1e-12
    rows = []
    archive = {"prototypes": prototypes, "labels": labels, "pinv": pinv, "null": null}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        initial_matrix = rng.normal(0, .2, (2, 3)) + np.array([[.8], [-.6]]) * null
        tags = np.repeat(labels, 64, axis=0)
        target = np.repeat(prototypes, 64, axis=0)
        start = rng.normal(size=target.shape)
        test_ids = np.repeat(np.arange(2), 200)
        test = prototypes[test_ids] + rng.normal(0, .05, (len(test_ids), 3))
        archive[f"start_{seed}"] = start
        for wd in (0., .05):
            matrix = initial_matrix.copy()
            error = np.zeros_like(labels)
            for _ in range(60000):
                change = error.T @ prototypes / len(prototypes) - wd * matrix
                error += .001 / .1 * (labels - prototypes @ matrix.T - error)
                matrix += .001 / .2 * change
            if wd:
                expected = np.linalg.solve(prototypes.T @ prototypes + len(prototypes) * wd * np.eye(3),
                                           prototypes.T @ labels).T
            else:
                expected = pinv + np.outer(initial_matrix @ null, null)
            train_delta = float(abs(matrix - expected).max())
            assert train_delta < 1e-6
            archive[f"M_{seed}_{wd}"] = matrix
            for ad in (0., .05):
                value = start.copy()
                error = np.zeros_like(tags)
                for _ in range(40000):
                    dv = error @ matrix - ad * value
                    error += .001 / .1 * (tags - value @ matrix.T - error)
                    value += .001 / .1 * dv
                analytic = ridge_inverse(matrix, tags, ad)
                if not ad:
                    projection = np.eye(3) - np.linalg.pinv(matrix) @ matrix
                    analytic += start @ projection
                delta = float(abs(value - analytic).max())
                assert delta < 1e-6
                archive[f"generated_{seed}_{wd}_{ad}"] = value
                rows.append(dict(seed=seed, wd=wd, ad=ad,
                                 training_analytic_max_delta=train_delta,
                                 generation_analytic_max_delta=delta,
                                 distance=float(np.linalg.norm(value - target, axis=1).mean()),
                                 within_tag_rms=float(np.mean(np.std(value.reshape(2, 64, 3), axis=1)**2)**.5),
                                 residual_energy=float(.5 * np.mean(np.sum((tags - value @ matrix.T)**2, axis=1))),
                                 classification_accuracy=float(((test @ matrix.T).argmax(1) == test_ids).mean()),
                                 learned_null_weight=float(np.linalg.norm(matrix @ null))))
    np.savez_compressed(out / "sun_arrays.npz", **archive)
    return rows


def mode_metrics(samples, labels, centers, classes, radius):
    distance = np.linalg.norm(samples[:, None] - centers, axis=2)
    nearest = distance.argmin(1)
    inside = distance.min(1) <= radius
    correct = inside & (classes[nearest] == labels)
    counts = np.bincount(nearest[correct], minlength=len(centers))
    return dict(correct=float(correct.mean()), wrong=float((inside & ~correct).mean()),
                outside=float((~inside).mean()), coverage=float((counts > 0).mean()),
                mode_counts=counts.tolist(), distance=float(distance.min(1).mean()))


def legacy_type_i(out):
    """Solve the equilibrium of the *old* Type I graph without changing its weights."""
    rows = []
    archive = {}
    multi = OLD / "multimodal_two_stage"
    single = OLD / "multimodal_single_mode_sensitivity"
    for seed in SEEDS:
        radius = float(json.loads((multi / "metrics.json").read_text())[0]["radius"])
        for setting in ("single", "multi"):
            if setting == "single":
                weights = single / f"weights_{seed}.npz"
                data = np.load(single / f"generated_{seed}_0.05.npz")
                generated, labels, centers = (data[k] for k in ("sample", "tag", "center"))
                classes = np.arange(len(centers))
                single_rows = json.loads((single / "summary.json").read_text())
                radius = next(row["radius"] for row in single_rows if row["seed"] == seed)
            else:
                weights = multi / f"model_{seed}_1.npz"
                data = np.load(multi / f"gen_{seed}_1_tag_only_random.npz")
                generated, labels, centers, classes = (data[k] for k in ("x", "tag", "centers", "class_of"))
                radius = float(data["radius"])
            with np.load(weights) as state:
                matrix = state["weights"].reshape(len(np.unique(classes)), -1)
                feedback = state["feedback"].reshape(matrix.shape)
                bias = state["bias"][-len(matrix):]
            assert np.array_equal(matrix, feedback)
            target = np.eye(len(matrix))[labels] - bias
            endpoint = ridge_inverse(matrix, target, .05)
            stationary = (target - endpoint @ matrix.T) @ matrix - .05 * endpoint
            rows.append(dict(seed=seed, setting=setting, radius=radius,
                             checkpoint=str(weights.relative_to(HERE.parent)),
                             endpoint_gradient_max=float(abs(stationary).max()),
                             mean_saved_to_endpoint=float(np.linalg.norm(generated-endpoint, axis=-1).mean()),
                             saved=mode_metrics(generated, labels, centers, classes, radius),
                             analytic=mode_metrics(endpoint, labels, centers, classes, radius)))
            archive[f"endpoint_{setting}_{seed}"] = endpoint
            archive[f"saved_{setting}_{seed}"] = generated
            archive[f"tag_{setting}_{seed}"] = labels
    np.savez_compressed(out / "legacy_type_i_arrays.npz", **archive)
    return rows


def paired_modes(out):
    """One mode at the mean, one at a lobe, or two balanced modes per Tag."""
    rng = np.random.default_rng(6901)
    base = 2 * np.eye(4)[:2]
    offset = np.array([[0, 0, 1.5, 0], [0, 0, 0, 1.5]])
    noise = rng.normal(0, .15, (2, 2, 200, 4))
    noise -= noise.mean(axis=2, keepdims=True)
    radius = float(np.quantile(np.linalg.norm(rng.normal(0, .15, (100000, 4)), axis=1), .95))
    labels = np.repeat(np.arange(2), 128)
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), sharex=True, sharey=True)
    archive = {"noise": noise, "base": base, "offset": offset}
    offsets = (np.zeros_like(offset[:, None]), -offset[:, None], np.stack([-offset, offset], axis=1))
    cases = ("single_at_mean", "single_at_lobe", "two_balanced_modes")
    for ax, case, shift in zip(axes, cases, offsets):
        means = base[:, None] + shift
        mode_count = means.shape[1]
        points = means[:, :, None] + noise[:, :mode_count]
        flat = points.reshape(-1, 4)
        truth = np.repeat(np.arange(2), mode_count * 200)
        # Use the same loss and its closed form in both conditions.
        matrix = np.linalg.solve(flat.T @ flat / len(flat) + .01 * np.eye(4),
                                 flat.T @ np.eye(2)[truth] / len(flat)).T
        samples = ridge_inverse(matrix, np.eye(2)[labels], .05)
        test = means[:, :, None] + rng.normal(0, .15, (2, mode_count, 200, 4))
        test = test.reshape(-1, 4)
        classes = np.repeat(np.arange(2), mode_count)
        rows.append(dict(case=case, within_tag_true_mass=[1/mode_count]*mode_count, radius=radius,
                         heldout_real=mode_metrics(test, truth, means.reshape(-1, 4), classes, radius),
                         classification_accuracy=float(((test @ matrix.T).argmax(1) == truth).mean()),
                         generated=mode_metrics(samples, labels, means.reshape(-1, 4), classes, radius)))
        for subcluster in points[0]:
            ax.scatter(subcluster[:, 2], subcluster[:, 0], s=7, alpha=.25)
        ax.scatter(samples[0, 2], samples[0, 0], c="black", marker="x", s=80, label="Inferred input")
        ax.set(xlabel="Coordinate that separates modes", title=case.replace("_", " ").capitalize())
        archive[f"M_{case}"] = matrix
        archive[f"generated_{case}"] = samples
        archive[f"heldout_{case}"] = test
    axes[0].set_ylabel("Category coordinate")
    axes[1].legend(loc="lower center")
    fig.tight_layout()
    fig.savefig(out / "paired_modes.png", dpi=160)
    plt.close(fig)
    np.savez_compressed(out / "paired_modes_arrays.npz", **archive)
    return rows


def pchn(out, presentations):
    """2024 single-population ReLU PC-HN, small three-seed mechanism pilot."""
    archive = {}
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed + 7300)
        dims, patterns, draws = 100, 10, 4
        targets = rng.normal(size=(patterns, dims))
        matrix = rng.normal(0, 1 / (2 * np.sqrt(dims)), (dims, dims))
        bias = np.zeros(dims)
        error = np.zeros(dims)
        # Follow the tabulated tau, gamma, dt and clamp duration. The publication
        # does not pin down initialization/order, so both are explicit here.
        order = rng.permutation(patterns)
        for _ in range(presentations):
            for p in order:
                target = targets[p]
                source = np.maximum(target, 0.)
                for _ in range(10000):
                    derror = target - matrix @ source - bias - error
                    matrix += .005 * np.outer(error, source)
                    bias += .01 * error
                    error += .01 * derror
        text_case = [("near", targets.repeat(draws, axis=0) + rng.normal(0, np.sqrt(.5), (patterns * draws, dims))),
                     ("random", rng.normal(size=(patterns * draws, dims)))]
        archive[f"M_{seed}"] = matrix
        archive[f"W_{seed}"] = matrix.T
        archive[f"bias_{seed}"] = bias
        archive[f"targets_{seed}"] = targets
        archive[f"order_{seed}"] = order
        known = np.arange(patterns).repeat(draws)
        for initial, value in text_case:
            archive[f"{initial}_{seed}_start"] = value.copy()
            error = np.zeros_like(value)
            times = {0, 1000, 10000, 30000}
            for step in range(max(times)+1):
                active = value > 0
                residual = value - np.maximum(value, 0.) @ matrix.T - bias
                dv = -error + (error @ matrix) * active
                de = residual - error
                if step in times:
                    distance = (np.mean((value[:, None] - targets)**2, axis=-1))**.5
                    closest = distance.argmin(1)
                    nearest = distance.min(1)
                    valid = nearest < .20
                    speed = np.mean(np.concatenate([dv, de], axis=1)**2, axis=1)**.5 / .1
                    rows.append(dict(seed=seed, presentations=presentations, start=initial, simulated_seconds=step/1000,
                                     hits=int(valid.sum()), draws=len(value),
                                     correct_cued=int((valid & (known == closest)).sum()) if initial == "near" else None,
                                     mode_counts=np.bincount(closest[valid], minlength=patterns).tolist(),
                                     nearest_rms=float(nearest.mean()),
                                     prediction_error_rms=float(np.mean(residual**2)**.5),
                                     speed_rms_median=float(np.median(speed)),
                                     near_stationary=int((speed < 1e-3).sum())))
                value += .01 * dv
                error += .01 * de
            archive[f"{initial}_{seed}_end"] = value
            archive[f"{initial}_{seed}_end_error"] = error
            assert np.isfinite(value).all() and np.isfinite(error).all()
    np.savez_compressed(out / f"pchn_arrays_{presentations}_presentations.npz", **archive)
    return rows


def mnist_step(out):
    """Identical Type I checkpoint and initial states, with only Euler dt changed."""
    import torch

    torch.set_num_threads(1)
    rows = []
    archive = {}
    for seed in (610, 611, 612):
        path = OLD / "multimodal_mnist_normalized_step" / f"model_{seed}_Type_1.pt"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        assert all(torch.equal(m, w) for m, w in zip(saved["M"], saved["W"]))
        raw_mats = [a.numpy().astype(float) for a in saved["M"]]
        bias = [b.numpy().astype(float) for b in saved["bias"]]
        m0, m1, m2 = raw_mats
        spec_norm = max(np.linalg.norm(m, 2) for m in raw_mats)
        # Upper bound for ||J|| in every ReLU region: each source has one
        # prediction edge and the targets of those edges are distinct.
        bound_dt = .1 * 1.05 / (.05 + (1 + spec_norm)**2)
        fine_dt = .0005 / max(2, int(np.ceil(.001/bound_dt)))
        rng = np.random.default_rng(seed + 9800)
        tags = np.eye(10)[[0, 3, 6, 9]]
        starts = [rng.normal(size=(len(tags), d)) for d in saved["dims"][:-1]]
        for layer, values in enumerate(starts):
            archive[f"start_{seed}_{layer}"] = values
        archive[f"tag_{seed}"] = tags
        for dt in (.005, .0005, fine_dt):
            value = [s.copy() for s in starts]
            err = [np.zeros((len(tags), d)) for d in saved["dims"][1:]]
            marks = {round(seconds/dt) for seconds in (0, .25, .5, 1., 1.5)}
            with np.errstate(over="ignore", invalid="ignore"):
                for step in range(max(marks)+1):
                    x, h1, h2 = value
                    e1, e2, e3 = err
                    r1 = h1 - x @ m0.T - bias[1]
                    r2 = h2 - np.maximum(h1, 0.) @ m1.T - bias[2]
                    r3 = tags - np.maximum(h2, 0.) @ m2.T - bias[3]
                    dx = e1 @ m0 - .05*x
                    dh1 = (e2 @ m1) * (h1 > 0) - e1 - .05*h1
                    dh2 = (e3 @ m2) * (h2 > 0) - e2 - .05*h2
                    if step in marks:
                        r = np.concatenate([r1, r2, r3], axis=1)
                        valid = np.isfinite(np.concatenate(value + err + [r], axis=1)).all(1)
                        if valid.any():
                            peak = float(abs(r[valid]).max())
                            log_rms = float(np.log10(peak) + np.log10(np.mean((r[valid]/peak)**2))/2) if peak else None
                        else:
                            log_rms = None
                        rows.append(dict(seed=seed, dt=dt, time=step*dt,
                                         checkpoint=str(path.relative_to(HERE.parent)),
                                         largest_weight_singular_value=float(spec_norm),
                                         sufficient_dt_bound=float(bound_dt), finite=int(valid.sum()),
                                         log10_residual_rms=log_rms))
                    if step < max(marks):
                        value = [a + dt/.1*b for a, b in zip(value, [dx, dh1, dh2])]
                        err = [e + dt/.1*(r-e) for e, r in zip(err, [r1, r2, r3])]
            for layer, values in enumerate(value):
                archive[f"value_{seed}_{dt}_{layer}"] = values
    np.savez_compressed(out / "mnist_step_arrays.npz", **archive)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(HERE):
        parser.error("Place diagnostics under this follow-up directory")
    out.mkdir(parents=True, exist_ok=False)
    config = dict(command=sys.argv, python=sys.version, numpy=np.__version__, seeds=SEEDS,
                  sun=dict(dt=.001, tau=.1, gamma=.2, train_seconds=60, infer_seconds=40,
                           wd=[0, .05], ad=[0, .05], draws_per_tag=64, heldout_per_tag=200),
                  legacy=dict(datasets=["single", "multi"], ad=.05, training=False),
                  paired_modes=dict(seed=6901, sigma=.15, modes_per_tag=[1, 2], wd=.01, ad=.05),
                  pchn=dict(seed_offset=7300, dt=.001, tau=.1, gamma_matrix=.2, gamma_bias=.1,
                            wd=0, sigma_cue=np.sqrt(.5), dims=100, patterns=10, presentations=[1, 5],
                            draws_per_pattern=4, hold_seconds=10, inference_seconds=30,
                            match_rms=.20, stationary_speed_rms=1e-3, activation="ReLU"),
                  mnist_step=dict(seeds=[610, 611, 612], seed_offset=9800, targets=[0, 3, 6, 9],
                                  inference_seconds=1.5, dt=[.005, .0005, "below sector bound"],
                                  weights="old Type I normalized-step checkpoints", tau=.1, ad=.05))
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    start = perf_counter()
    results = {}
    for fn in (sun, legacy_type_i, paired_modes, pchn, mnist_step):
        t0 = perf_counter()
        results[fn.__name__] = fn(out) if fn != pchn else pchn(out, 1) + pchn(out, 5)
        print(f"{fn.__name__}: {len(results[fn.__name__])} rows, {perf_counter()-t0:.2f} seconds", flush=True)
    (out / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Total: {perf_counter()-start:.2f} seconds", flush=True)


if __name__ == "__main__":
    main()
