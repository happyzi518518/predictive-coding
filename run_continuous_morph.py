import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import math
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from pcn_cifar10 import ConvPCN, CIFAR10_CLASSES, tv_loss


def gaussian_blur_2d(x, sigma=0.8):
    """Apply a small differentiable 3x3 Gaussian smoothing kernel to encourage spatially continuous features."""
    if sigma <= 0:
        return x
    coords = torch.tensor([-1.0, 0.0, 1.0], device=x.device, dtype=x.dtype)
    g1d = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g1d = g1d / g1d.sum()
    g2d = torch.outer(g1d, g1d)
    kernel = g2d.view(1, 1, 3, 3).repeat(x.shape[1], 1, 1, 1)
    return F.conv2d(x, kernel, padding=1, groups=x.shape[1])


def make_frequency_scale(h=32, w=32, decay_power=1.2, device="cuda"):
    """
    1/f^p spectral prior in 2D rFFT space (standard natural-image spatial continuity prior).
    Ensures input x_0 evolves with spatially continuous low- and mid-frequency structure
    rather than uncorrelated single-pixel static.
    """
    fy = torch.fft.fftfreq(h, device=device)[:, None]
    fx = torch.fft.rfftfreq(w, device=device)[None, :]
    freqs = torch.sqrt(fx ** 2 + fy ** 2)
    scale = 1.0 / torch.clamp(freqs, min=1.0 / max(h, w)) ** decay_power
    scale = scale / scale.mean()
    return scale


def spectrum_to_image(spec_real, spec_imag, freq_scale):
    """Map Fourier parameters to a spatially continuous RGB image in [-1, 1]."""
    spec = torch.complex(spec_real, spec_imag) * freq_scale
    img = torch.fft.irfft2(spec, s=(32, 32), norm="ortho")
    return torch.tanh(img)


def run_temporal_trajectory_all10(model, device, out_dir):
    """
    Experiment 1: Continuous temporal evolution of x_0(t) from t=0 to equilibrium
    for all 10 clamped labels, using a 1/f natural-image spectral continuity prior
    so the intermediate states are visually smooth and continuous.
    """
    B = 10
    xL_fixed = torch.eye(10, device=device)
    freq_scale = make_frequency_scale(32, 32, decay_power=1.3, device=device)

    torch.manual_seed(42)
    # Initialize small smooth random spectrum
    spec_r = (torch.randn(B, 3, 32, 17, device=device) * 0.15).requires_grad_(True)
    spec_i = (torch.randn(B, 3, 32, 17, device=device) * 0.15).requires_grad_(True)

    with torch.no_grad():
        x0_init = spectrum_to_image(spec_r, spec_i, freq_scale)
        xs_init = model.forward_init(x0_init)

    hidden_vars = [xs_init[l].detach().clone().requires_grad_(True)
                   for l in range(1, model.num_layers)]

    steps = 1200
    opt = torch.optim.Adam([
        {"params": [spec_r, spec_i], "lr": 0.03},
        {"params": hidden_vars, "lr": 0.02},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-4)

    snap_steps = [0, 10, 25, 50, 100, 200, 400, 800, 1200]
    gif_steps = set(range(0, 60, 3)) | set(range(60, 250, 10)) | set(range(250, 1201, 40))

    snapshots = {}
    gif_frames = []

    def record_state(step_idx):
        with torch.no_grad():
            x0_cur = spectrum_to_image(spec_r, spec_i, freq_scale)
            xs = [x0_cur] + hidden_vars + [xL_fixed]
            be = torch.zeros(B, device=device)
            for l in range(model.num_layers):
                err = xs[l + 1] - model.layers[l](xs[l])
                be = be + 0.5 * (err ** 2).view(B, -1).sum(dim=1)
            logits = model(x0_cur)
            preds = logits.argmax(dim=1).cpu().tolist()
            y_vals = logits.diagonal().cpu().tolist()
            imgs = ((x0_cur.cpu() + 1.0) / 2.0).clamp(0.0, 1.0)
            return imgs, be.cpu().tolist(), preds, y_vals

    snapshots[0] = record_state(0)
    gif_frames.append((0, snapshots[0]))

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        x0_cur = spectrum_to_image(spec_r, spec_i, freq_scale)
        xs = [x0_cur] + hidden_vars + [xL_fixed]

        batch_energies = torch.zeros(B, device=device)
        for l in range(model.num_layers):
            pred = model.layers[l](xs[l])
            err = xs[l + 1] - pred
            batch_energies = batch_energies + 0.5 * (err ** 2).view(B, -1).sum(dim=1)

        loss = batch_energies.sum() + 0.02 * tv_loss(x0_cur) * B
        loss.backward()
        opt.step()
        sched.step()

        if step in snap_steps or step in gif_steps:
            state = record_state(step)
            if step in snap_steps:
                snapshots[step] = state
            if step in gif_steps:
                gif_frames.append((step, state))

    # Plot filmstrip: 10 rows (classes) x len(snap_steps) cols (time)
    n_cols = len(snap_steps)
    fig, axes = plt.subplots(10, n_cols, figsize=(2.1 * n_cols, 20))
    for r in range(10):
        for c_idx, st in enumerate(snap_steps):
            ax = axes[r, c_idx]
            imgs, energies, preds, y_vals = snapshots[st]
            ax.imshow(imgs[r].permute(1, 2, 0).numpy(), interpolation="bilinear")
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(f"t = {st}", fontsize=11, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(f"{r}: {CIFAR10_CLASSES[r]}", fontsize=10, fontweight="bold")
            if c_idx == n_cols - 1:
                mark = "OK" if preds[r] == r else f"->{CIFAR10_CLASSES[preds[r]]}"
                ax.set_xlabel(f"F*={energies[r]:.4f}, y={y_vals[r]:.2f} ({mark})", fontsize=8)

    plt.suptitle("Continuous Temporal Evolution of Equilibrium Inputs x0(t) (1/f Spatial Continuity Prior)", fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    filmstrip_path = os.path.join(out_dir, "continuous_evolution_10classes.png")
    plt.savefig(filmstrip_path, dpi=150)
    plt.close(fig)
    print(f"Saved temporal filmstrip to {filmstrip_path}")

    # Also build an animated GIF (2x5 grid of all 10 classes evolving together)
    pil_frames = []
    for st, (imgs, energies, preds, y_vals) in gif_frames:
        fig, axes = plt.subplots(2, 5, figsize=(10, 4.6))
        for i in range(10):
            ax = axes[i // 5, i % 5]
            ax.imshow(imgs[i].permute(1, 2, 0).numpy(), interpolation="bilinear")
            ax.set_xticks([])
            ax.set_yticks([])
            mark = "OK" if preds[i] == i else CIFAR10_CLASSES[preds[i]]
            ax.set_title(f"{CIFAR10_CLASSES[i]} (y={y_vals[i]:.2f})", fontsize=9, fontweight="bold")
            ax.set_xlabel(f"F={energies[i]:.4f} [{mark}]", fontsize=8)
        plt.suptitle(f"ConvPCN Input-Free Relaxation to Equilibrium  |  Step t = {st}", fontsize=12, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        pil_frames.append(Image.fromarray(buf))
        plt.close(fig)

    # Hold final frame longer
    pil_frames.extend([pil_frames[-1]] * 12)
    gif_path = os.path.join(out_dir, "continuous_evolution_10classes.gif")
    pil_frames[0].save(gif_path, save_all=True, append_images=pil_frames[1:], duration=100, loop=0)
    print(f"Saved animated GIF to {gif_path}")

    # Print final summary
    _, final_e, final_p, final_y = snapshots[steps]
    print("\n=== Experiment 1: Continuous Spectral-Prior Equilibrium (10 classes) ===")
    for c in range(10):
        print(f"  {c} ({CIFAR10_CLASSES[c]:10s}): F*={final_e[c]:.5f}, pred={CIFAR10_CLASSES[final_p[c]]:10s}, y={final_y[c]:.3f}")


def run_label_interpolation_morph(model, device, out_dir):
    """
    Experiment 2: Continuous output-label interpolation!
    Clamp output x_L(alpha) = (1 - alpha) * e_{c1} + alpha * e_{c2} for alpha in [0.0, 0.1, ..., 1.0].
    Warm-start each alpha from the previous equilibrium state so x_0*(alpha) morphs continuously
    along the equilibrium manifold between the two classes!
    """
    pairs = [
        (0, 8),  # airplane -> ship
        (1, 9),  # automobile -> truck
        (3, 5),  # cat -> dog
        (4, 7),  # deer -> horse
        (2, 6),  # bird -> frog
    ]
    alphas = np.linspace(0.0, 1.0, 11)
    freq_scale = make_frequency_scale(32, 32, decay_power=1.3, device=device)

    all_pair_imgs = []
    all_pair_meta = []

    for p_idx, (c1, c2) in enumerate(pairs):
        torch.manual_seed(100 + p_idx)
        spec_r = (torch.randn(1, 3, 32, 17, device=device) * 0.15).requires_grad_(True)
        spec_i = (torch.randn(1, 3, 32, 17, device=device) * 0.15).requires_grad_(True)
        with torch.no_grad():
            x0_init = spectrum_to_image(spec_r, spec_i, freq_scale)
            xs_init = model.forward_init(x0_init)
        hidden_vars = [xs_init[l].detach().clone().requires_grad_(True)
                       for l in range(1, model.num_layers)]

        pair_imgs = []
        pair_meta = []

        for a_idx, alpha in enumerate(alphas):
            xL_fixed = torch.zeros(1, 10, device=device)
            xL_fixed[0, c1] = float(1.0 - alpha)
            xL_fixed[0, c2] = float(alpha)

            # First alpha needs more steps to reach equilibrium; subsequent alphas warm-start smoothly
            n_steps = 900 if a_idx == 0 else 350
            opt = torch.optim.Adam([
                {"params": [spec_r, spec_i], "lr": 0.025 if a_idx == 0 else 0.015},
                {"params": hidden_vars, "lr": 0.02 if a_idx == 0 else 0.012},
            ])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=5e-4)

            for _ in range(n_steps):
                opt.zero_grad(set_to_none=True)
                x0_cur = spectrum_to_image(spec_r, spec_i, freq_scale)
                xs = [x0_cur] + hidden_vars + [xL_fixed]
                energy = 0.0
                for l in range(model.num_layers):
                    err = xs[l + 1] - model.layers[l](xs[l])
                    energy = energy + 0.5 * (err ** 2).sum()
                loss = energy + 0.02 * tv_loss(x0_cur)
                loss.backward()
                opt.step()
                sched.step()

            with torch.no_grad():
                x0_cur = spectrum_to_image(spec_r, spec_i, freq_scale)
                xs = [x0_cur] + hidden_vars + [xL_fixed]
                energy = sum(0.5 * ((xs[l + 1] - model.layers[l](xs[l])) ** 2).sum().item()
                             for l in range(model.num_layers))
                logits = model(x0_cur)[0]
                img = ((x0_cur[0].cpu() + 1.0) / 2.0).clamp(0.0, 1.0)
                pair_imgs.append(img)
                pair_meta.append((alpha, energy, logits[c1].item(), logits[c2].item()))

        all_pair_imgs.append(pair_imgs)
        all_pair_meta.append(pair_meta)

    fig, axes = plt.subplots(len(pairs), len(alphas), figsize=(22, 11))
    for r, (c1, c2) in enumerate(pairs):
        for col, alpha in enumerate(alphas):
            ax = axes[r, col]
            img = all_pair_imgs[r][col]
            _, energy, y1, y2 = all_pair_meta[r][col]
            ax.imshow(img.permute(1, 2, 0).numpy(), interpolation="bilinear")
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(f"α = {alpha:.1f}", fontsize=11, fontweight="bold")
            if col == 0:
                ax.set_ylabel(f"{CIFAR10_CLASSES[c1]}\n↓\n{CIFAR10_CLASSES[c2]}", fontsize=10, fontweight="bold")
            ax.set_xlabel(f"y1={y1:.2f}, y2={y2:.2f}\nF*={energy:.4f}", fontsize=7.5)

    plt.suptitle("Continuous Label Interpolation: xL(α) = (1-α)·e_c1 + α·e_c2  →  Equilibrium Input x0*(α)", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    morph_path = os.path.join(out_dir, "label_interpolation_morph.png")
    plt.savefig(morph_path, dpi=160)
    plt.close(fig)
    print(f"Saved label interpolation morph to {morph_path}")


def run_real_image_to_target_morph(model, device, out_dir, data_dir):
    """
    Experiment 3: Start from a REAL CIFAR-10 test image of class c1, then clamp the
    label to a DIFFERENT class c2, and watch x_0(t) continuously morph from the real image
    to the new class equilibrium!
    """
    test_ds = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=False,
        transform=transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
    )

    # Pick high-confidence real test images for 4 intuitive pairs
    pairs = [
        (0, 8),  # real airplane -> clamped ship
        (1, 9),  # real automobile -> clamped truck
        (3, 5),  # real cat -> clamped dog
        (4, 7),  # real deer -> clamped horse
    ]

    selected_imgs = []
    for c1, _ in pairs:
        best_img = None
        best_score = -1e9
        with torch.no_grad():
            for idx in range(500):
                img, lbl = test_ds[idx]
                if lbl == c1:
                    logit = model(img.unsqueeze(0).to(device))[0, c1].item()
                    if logit > best_score:
                        best_score = logit
                        best_img = img
        selected_imgs.append(best_img)

    x0_start = torch.stack(selected_imgs, dim=0).to(device)  # [4, 3, 32, 32]
    B = len(pairs)
    xL_target = torch.zeros(B, 10, device=device)
    for i, (_, c2) in enumerate(pairs):
        xL_target[i, c2] = 1.0

    # Parameterize perturbation delta in smooth Fourier space so edits are continuous
    freq_scale = make_frequency_scale(32, 32, decay_power=1.2, device=device)
    delta_r = torch.zeros(B, 3, 32, 17, device=device, requires_grad=True)
    delta_i = torch.zeros(B, 3, 32, 17, device=device, requires_grad=True)

    with torch.no_grad():
        xs_init = model.forward_init(x0_start)
    hidden_vars = [xs_init[l].detach().clone().requires_grad_(True)
                   for l in range(1, model.num_layers)]

    steps = 800
    opt = torch.optim.Adam([
        {"params": [delta_r, delta_i], "lr": 0.015},
        {"params": hidden_vars, "lr": 0.015},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-4)

    snap_steps = [0, 20, 60, 120, 250, 500, 800]
    snaps = {}

    def get_x0():
        delta = torch.fft.irfft2(torch.complex(delta_r, delta_i) * freq_scale, s=(32, 32), norm="ortho")
        return torch.clamp(x0_start + delta, -1.0, 1.0)

    def record():
        with torch.no_grad():
            x0_cur = get_x0()
            logits = model(x0_cur)
            imgs = ((x0_cur.cpu() + 1.0) / 2.0).clamp(0.0, 1.0)
            y1s = [logits[i, pairs[i][0]].item() for i in range(B)]
            y2s = [logits[i, pairs[i][1]].item() for i in range(B)]
            return imgs, y1s, y2s

    snaps[0] = record()
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        x0_cur = get_x0()
        xs = [x0_cur] + hidden_vars + [xL_target]
        energy = 0.0
        for l in range(model.num_layers):
            err = xs[l + 1] - model.layers[l](xs[l])
            energy = energy + 0.5 * (err ** 2).sum()
        loss = energy + 0.02 * tv_loss(x0_cur - x0_start) * B
        loss.backward()
        opt.step()
        sched.step()
        if step in snap_steps:
            snaps[step] = record()

    # Plot: 4 rows x (len(snap_steps) + 1 col for amplified delta)
    n_cols = len(snap_steps) + 1
    fig, axes = plt.subplots(B, n_cols, figsize=(2.2 * n_cols, 9.2))
    for r, (c1, c2) in enumerate(pairs):
        orig_img = snaps[0][0][r]
        final_img = snaps[steps][0][r]
        for col, st in enumerate(snap_steps):
            ax = axes[r, col]
            imgs, y1s, y2s = snaps[st]
            ax.imshow(imgs[r].permute(1, 2, 0).numpy(), interpolation="bilinear")
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(f"t = {st}", fontsize=11, fontweight="bold")
            if col == 0:
                ax.set_ylabel(f"Real {CIFAR10_CLASSES[c1]}\n→ Clamped {CIFAR10_CLASSES[c2]}", fontsize=9.5, fontweight="bold")
            ax.set_xlabel(f"{CIFAR10_CLASSES[c1][:4]}:{y1s[r]:.2f}\n{CIFAR10_CLASSES[c2][:4]}:{y2s[r]:.2f}", fontsize=8)

        # Last column: amplified difference (x0* - x0_orig)
        ax = axes[r, -1]
        diff = final_img - orig_img
        diff_vis = (diff / (diff.abs().max() + 1e-6)) * 0.5 + 0.5
        ax.imshow(diff_vis.permute(1, 2, 0).numpy(), interpolation="bilinear")
        ax.set_xticks([])
        ax.set_yticks([])
        if r == 0:
            ax.set_title("Δx0 (amplified)", fontsize=11, fontweight="bold")
        ax.set_xlabel(f"L2={diff.norm().item():.2f}", fontsize=8)

    plt.suptitle("Real CIFAR-10 Image → Re-clamped Target Label: Continuous Equilibrium Morphing", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    real_morph_path = os.path.join(out_dir, "real_image_target_morph.png")
    plt.savefig(real_morph_path, dpi=160)
    plt.close(fig)
    print(f"Saved real-image morph to {real_morph_path}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(base_dir, "results")
    data_dir = os.path.join(base_dir, "data")
    ckpt_path = os.path.join(out_dir, "conv_pcn_cifar10.pt")

    model = ConvPCN().to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    print("Running Experiment 1: Continuous temporal evolution for all 10 classes...")
    run_temporal_trajectory_all10(model, device, out_dir)

    print("\nRunning Experiment 2: Continuous label interpolation morphing...")
    run_label_interpolation_morph(model, device, out_dir)

    print("\nRunning Experiment 3: Real image -> re-clamped target class morphing...")
    run_real_image_to_target_morph(model, device, out_dir, data_dir)

    print("\nAll continuous intermediate morphing experiments completed!")


if __name__ == "__main__":
    main()
