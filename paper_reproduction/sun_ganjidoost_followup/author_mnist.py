"""Evaluate the local peBogacz MNIST50K artifact with the author's Predict code."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import types

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
AUTHOR = HERE.parent / "sources" / "peBogacz-master" / "python"
WEIGHTS = AUTHOR / "MNIST50K_W05v01_tanh_10e.npy"


def author_module():
    # The old module imports two notebook-only packages even in frozen inference.
    # Provide placeholders only if absent. Fail if these are actually called.
    import importlib.util

    def require_notebook(*args, **kwargs):
        raise RuntimeError("A notebook-only UI function was unexpectedly called")

    placeholders = []
    if importlib.util.find_spec("IPython") is None:
        sys.modules["IPython"] = types.ModuleType("IPython")
        display = types.ModuleType("IPython.display")
        display.display = require_notebook
        sys.modules["IPython.display"] = display
        placeholders.extend(["IPython.display", "IPython"])
    if importlib.util.find_spec("ipywidgets") is None:
        widgets = types.ModuleType("ipywidgets")
        widgets.FloatProgress = require_notebook
        sys.modules["ipywidgets"] = widgets
        placeholders.append("ipywidgets")
    if not hasattr(np, "asscalar"):
        np.asscalar = np.ndarray.item
    sys.path.insert(0, str(AUTHOR))
    try:
        import NeuralNetwork
    finally:
        for name in placeholders:
            del sys.modules[name]
    return NeuralNetwork


def plot(path, means, stack):
    fig, axes = plt.subplots(4, 10, figsize=(11, 4.4))
    names = ("Class means", "No activity decay", "Activity decay .01", "Activity decay .05")
    for i, values in enumerate([means, *stack]):
        for j, im in enumerate(values):
            ax = axes[i, j]
            ax.imshow(im.reshape(28, 28), cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(str(j))
            if j == 0:
                ax.set_ylabel(names[i], fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def load_legacy_checkpoint(author):
    """Legacy stream omits the layer-type strings and test-history trailer."""
    net = author.NeuralNetwork()
    with WEIGHTS.open("rb") as source:
        layers = int(np.load(source, allow_pickle=False))
        for index in range(layers):
            kind = (author.Layer.InputPELayer if index == 0 else
                    author.Layer.TopPELayer if index == layers-1 else author.Layer.PELayer)
            layer = kind()
            layer.Load(source)
            assert layer.is_input == (index == 0) and layer.is_top == (index == layers-1)
            net.AddLayer(layer)
        connections = int(np.load(source, allow_pickle=False))
        for _ in range(connections):
            below = int(np.load(source, allow_pickle=False))
            above = int(np.load(source, allow_pickle=False))
            w = np.load(source, allow_pickle=False)
            m = np.load(source, allow_pickle=False)
            net.Connect(below, above, W=w, M=m, symmetric=False)
            net.connections[-1].Load(source)
        assert not source.read(1)
    return net


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=6.)
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(HERE):
        parser.error("Use a new directory under this follow-up")
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(3856)
    author = author_module()
    sys.path.insert(1, str(HERE.parent))
    from local_pc import mnist

    net = load_legacy_checkpoint(author)
    initial_params = [w.clone() for c in net.connections for w in (c.M, c.W)]
    initial_bias = [layer.b.clone() for layer in net.layers]
    ts = [float(layer.tau) for layer in net.layers]
    acts = [c.sigma.__name__ for c in net.connections]
    train, train_y = mnist(HERE.parent / "data", True)
    test, test_y = mnist(HERE.parent / "data", False)
    means = np.stack([train[:50000][train_y[:50000] == i].mean(0) for i in range(10)])
    tags = torch.eye(10, device=author.device)
    config = dict(command=sys.argv, seed=3856, checkpoint=str(WEIGHTS.relative_to(HERE.parent)),
                  sha256=hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(), seconds=args.seconds, dt=.002,
                  activity_decay=[0, .01, .05], tau=ts, sizes=[layer.n for layer in net.layers], activation=acts,
                  reference="First 50,000 raw IDX train images; exact author split/order not established",
                  torch_version=torch.__version__, numpy_version=np.__version__)
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    test_images = torch.as_tensor(test, dtype=torch.float32, device=author.device)
    predicted = net.BackprojectExpectation(test_images).argmax(1).cpu().numpy()
    accuracy = float((predicted == test_y).mean())
    rows, stack = [], []
    for ad in (0., .01, .05):
        net.Allocate(tags)
        net.Reset()
        net.SetvDecay(ad)
        prediction = net.Predict(args.seconds, tags, dt=.002).cpu().numpy().copy()
        stack.append(prediction)
        finite = np.isfinite(prediction).all(1)
        cosines = np.einsum("bi,bi->b", means[finite], prediction[finite]) / (
            np.linalg.norm(means[finite], axis=1) * np.linalg.norm(prediction[finite], axis=1))
        pe = [float(torch.mean(layer.e**2).sqrt()) for layer in net.layers]
        rows.append(dict(activity_decay=ad, finite=int(finite.sum()), average_cosine=float(cosines.mean()),
                         raw_pixel_rms=float(np.mean(prediction[finite].astype(float)**2)**.5),
                         cosine_by_digit=dict(zip(map(str, np.flatnonzero(finite)), cosines.tolist())),
                         error_state_rms_by_layer=pe))
        print(json.dumps(rows[-1]), flush=True)
    assert all(torch.equal(a, b) for a, b in zip(initial_params, [w for c in net.connections for w in (c.M, c.W)]))
    assert all(torch.equal(a, layer.b) for a, layer in zip(initial_bias, net.layers))
    np.savez_compressed(out / "samples.npz", prototypes=means, images=np.stack(stack), test_predictions=predicted)
    (out / "metrics.json").write_text(json.dumps(dict(classification_accuracy=accuracy, test_n=len(test),
                                                       reference_pixel_rms=float(np.mean(means**2)**.5),
                                                       results=rows), indent=2, allow_nan=False), encoding="utf-8")
    plot(out / "digits_common_scale.png", means, stack)


if __name__ == "__main__":
    main()
