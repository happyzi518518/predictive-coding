"""Change only the scale of the perturbation added to the fixed Type II code."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from local_pc import LocalPC


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(HERE):
        parser.error("Use a new directory under this follow-up")
    out.mkdir(parents=True, exist_ok=False)
    old = HERE.parent / "outputs" / "multimodal_two_stage"
    seeds = [2500, 2501, 2502]
    config = dict(command=sys.argv, seeds=seeds, seed_offset=749, time=12, dt=.001, tau=.1,
                  weight_training=False, checkpoint_directory=str(old.relative_to(HERE.parent)),
                  noise=["none", "scaled to .3 (except zero start)", "legacy (sd 0, 1, 2, 3)"])
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    rows = []
    t0 = perf_counter()
    for seed in seeds:
        ckpt = np.load(old / f"model_{seed}_2.npz")
        net = LocalPC(ckpt["dims"], ckpt["edges"], ckpt["activation"], np.random.default_rng(seed), use_bias=True)
        for key in ("weights", "feedback", "bias"):
            setattr(net, key, ckpt[key])
        legacy = np.load(old / f"gen_{seed}_2_inferred_cluster_latent.npz")
        noisy_legacy = np.load(old / f"gen_{seed}_2_noisy_clamped_latent.npz")
        ref_centers, target, scales, classes, radius = (legacy[k] for k in ("centers", "tag", "scale", "class_of", "radius"))
        bank = np.load(old / f"latent_centers_{seed}.npy")
        bank_index = np.tile(np.arange(len(target)//3) % 2, 3)
        latent = bank[target, bank_index]
        rng = np.random.default_rng(seed + 749)
        start = net.new(rng, 1., batch=len(target))
        standard_noise = start[0][:, -latent.shape[1]:].copy()
        for arr in start:
            arr *= scales[:, None]
        archive = {"target": target, "value_init": start[0], "error_init": start[1],
                   "latent_init": latent, "standard_noise": standard_noise}
        for condition, amplitude, reference in (("zero", np.zeros_like(scales), legacy),
                                                ("paper_sd", .3 * (scales != 0), None),
                                                ("legacy_sd", scales, noisy_legacy)):
            state = tuple(a.copy() for a in start)
            fixed = latent + standard_noise * amplitude[:, None]
            net.run(state, {1: np.eye(3)[target], 2: fixed}, 12000, .001, .1)
            generated = net.layer(state[0], 0)
            if reference is not None:
                np.testing.assert_allclose(generated, reference["x"], atol=2e-12, rtol=0.)
            assert np.array_equal(net.layer(state[0], 2), fixed)
            assert all(np.array_equal(getattr(net, key), ckpt[key]) for key in ("weights", "feedback", "bias"))
            distances = np.linalg.norm(generated[:, None] - ref_centers, axis=-1)
            nearest = distances.argmin(1)
            inside = distances.min(1) <= radius
            correct = inside & (classes[nearest] == target)
            counts = np.bincount(nearest[correct], minlength=len(ref_centers))
            rows.append(dict(seed=seed, condition=condition, n=len(target),
                             correct=float(correct.mean()), outside=float((~inside).mean()),
                             wrong=float((inside & ~correct).mean()), mode_counts=counts.tolist(),
                             coverage=float((counts > 0).mean())))
            archive[f"sample_{condition}"] = generated
            archive[f"clamped_latent_{condition}"] = fixed
            print(json.dumps(rows[-1]), flush=True)
        np.savez_compressed(out / f"samples_{seed}.npz", **archive)
    (out / "metrics.json").write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Total: {perf_counter()-t0:.2f} seconds", flush=True)


if __name__ == "__main__":
    main()
