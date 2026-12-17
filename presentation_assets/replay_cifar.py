"""Replay the original frozen CIFAR models with raw images and synchronized logs."""

import argparse
import ast
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT
DATA = REPO / "data/cifar-10-batches-py"


def load_frozen(source, name, checkpoint):
    # This host has no torchvision. Use the original class definition verbatim
    # without evaluating the surrounding dataset imports or training entry point.
    tree = ast.parse(source.read_text(encoding="utf-8"))
    definition = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)
    namespace = {"torch": torch, "nn": nn, "F": nn.functional, "__name__": name}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(source), "exec"), namespace)
    model = namespace[name]()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    return model.eval().requires_grad_(False)


def batch(path):
    with path.open("rb") as f:
        dataset = pickle.load(f, encoding="bytes")  # existing, local CIFAR archive
    return dataset[b"data"].reshape(-1, 3, 32, 32), np.asarray(dataset[b"labels"])


def reference(seed):
    pixels, labels = batch(DATA / "test_batch")
    rng = np.random.default_rng(seed)
    indices = [rng.choice(np.flatnonzero(labels == k), 4, replace=False) for k in range(10)]
    sums = np.zeros((10, 3, 32, 32))
    counts = np.zeros(10, dtype=int)
    for i in range(1, 6):
        x, y = batch(DATA / f"data_batch_{i}")
        for k in range(10):
            selected = x[y == k]
            sums[k] += selected.sum(0)
            counts[k] += len(selected)
    return dict(real=pixels[indices].astype(np.float32) / 255, reference_indices=np.asarray(indices),
                mean=(sums / counts[:, None, None, None] / 255).astype(np.float32),
                mean_counts=counts)


def layer_errors(model, values, generative):
    if generative:
        residuals = [values[i] - layer(values[i + 1]) for i, layer in enumerate(model.layers)]
    else:
        residuals = [values[i + 1] - layer(values[i]) for i, layer in enumerate(model.layers)]
    return torch.stack([0.5 * e.flatten(1).square().sum(1) for e in residuals], 1)


def frames_to_output(frames):
    return np.stack(frames)


def discriminative(model, config, start_mode):
    torch.manual_seed(config["cifar_seed"])
    count = config["cifar_discriminative_steps"]
    checkpoints = sorted(set(np.geomspace(1, count, 51).round().astype(int)) | {0, 5, 15, 30, 60, 100, 300, count})
    tag = torch.eye(10)
    initial = torch.zeros(10, 3, 32, 32)
    if start_mode == "noise":
        initial = (torch.randn_like(initial) * 0.3).clamp(-1, 1)
    with torch.no_grad():
        free = [a.detach().clone().requires_grad_(True) for a in model.forward_init(initial)[:-1]]
    optimizer = torch.optim.Adam(free, lr=config["cifar_discriminative_lr"])
    images, residuals, logits = [], [], []
    for step in range(count + 1):
        if step in checkpoints:
            with torch.no_grad():
                images.append(free[0].detach().numpy().copy())
                residuals.append(layer_errors(model, free + [tag], False).numpy())
                logits.append(model(free[0]).numpy())
        if step == count:
            break
        optimizer.zero_grad(set_to_none=True)
        loss = layer_errors(model, free + [tag], False).sum(1).mean()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            free[0].clamp_(-1, 1)
    return dict(steps=checkpoints, images=frames_to_output(images),
                layer_energy=frames_to_output(residuals), forward_logits=frames_to_output(logits))


def generative(model, config):
    torch.manual_seed(config["cifar_seed"])
    count = config["cifar_generative_steps"]
    tag = torch.eye(10)
    free = [(torch.randn(10, 3, 32, 32) * 0.6).clamp(-1, 1)]
    for shape in ((64, 16, 16), (128, 8, 8), (256, 4, 4)):
        free.append(torch.randn(10, *shape) * 0.3)
    for var in free:
        var.requires_grad_(True)
    checkpoints = sorted(set(range(0, count + 1, max(5,count//60))) | {0, 5, 15, 30, 60, 100, 180, count})
    images, residuals = [], []
    for step in range(count + 1):
        if step in checkpoints:
            with torch.no_grad():
                images.append(free[0].detach().numpy().copy())
                residuals.append(layer_errors(model, free + [tag], True).numpy())
        if step == count:
            break
        gradients = torch.autograd.grad(model.compute_energy(free + [tag], reduction="sum"), free)
        with torch.no_grad():
            for var, grad in zip(free, gradients):
                var.sub_(config["cifar_generative_lr"] * grad.clamp(-5, 5))
            free[0].clamp_(-1, 1)
    with torch.no_grad():
        direct = model.generate(tag).numpy()
        direct_energy = layer_errors(model, model.top_down_init(tag), True).numpy()
    return dict(steps=checkpoints, images=frames_to_output(images),
                layer_energy=frames_to_output(residuals), direct=direct, direct_energy=direct_energy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "figure_config.json")
    parser.add_argument("--out", type=Path, default=HERE / "appendix" / "cifar_replay")
    parser.add_argument("--generative-step-check", action="store_true",
                        help="Pair the original generative replay with a quarter-step repeat")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    out = args.out.resolve()
    assert out.is_relative_to(HERE)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    sources = [
        (REPO / "gpcn_cifar10.py", "GenerativeConvPCN", REPO / "results_gpcn/gpcn_cifar10.pt"),
        (REPO / "pcn_cifar10.py", "ConvPCN", REPO / "results/conv_pcn_cifar10.pt"),
    ]
    if args.generative_step_check:
        sources=sources[:1]
        config["cifar_generative_steps"] *= 4
        config["cifar_generative_lr"] /= 4
    else:
        np.savez_compressed(out / "cifar_reference.npz", **reference(config["cifar_reference_seed"]))
    manifest = dict(config=config, torch=torch.__version__, device="cpu", checkpoints={})
    for source, name, checkpoint in sources:
        manifest["checkpoints"][name] = dict(path=checkpoint.relative_to(ROOT).as_posix(),
            sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            source=source.relative_to(ROOT).as_posix(), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
        model = load_frozen(source, name, checkpoint)
        if name == "GenerativeConvPCN":
            results = {"generative": generative(model, config)}
        else:
            results = {f"discriminative_{mode}": discriminative(model, config, mode) for mode in ("noise", "gray")}
        for key, data in results.items():
            assert all(np.isfinite(x).all() for x in data.values())
            np.savez_compressed(out / (key + ".npz"), **data)
            print(key, "energy range at end", data["layer_energy"][-1].sum(1).min(),
                  data["layer_energy"][-1].sum(1).max(), flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
