import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import time
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


class GenerativeConvPCN(nn.Module):
    """
    Top-Down Generative Convolutional Predictive Coding Network (gPCN) for CIFAR-10.
    Follows Rao & Ballard (1999) / Salvatori et al. (2021):
      - Top-down predictions: mu_{l-1} = g_l(x_l; theta_l), l = L..1
        x_4 (10-dim label) -> x_3 (256x4x4) -> x_2 (128x8x8) -> x_1 (64x16x16) -> x_0 (3x32x32 image)
      - Prediction errors:    eps_{l-1} = x_{l-1} - g_l(x_l; theta_l)
      - Variational Free Energy:
          F(x_0..x_4; theta) = 0.5 * sum_{l=1}^4 ||x_{l-1} - g_l(x_l; theta_l)||_2^2
    Training uses purely local PC inference + local Hebbian weight updates (no global backprop).
    """
    def __init__(self):
        super().__init__()
        # self.layers[k] maps x_{k+1} -> mu_k  (so layers[3]: x4->x3, ..., layers[0]: x1->x0)
        self.layers = nn.ModuleList([
            # g_1: x_1 (64x16x16) -> x_0 (3x32x32)
            nn.Sequential(
                nn.ConvTranspose2d(64, 3, kernel_size=4, stride=2, padding=1),
                nn.Tanh(),
            ),
            # g_2: x_2 (128x8x8) -> x_1 (64x16x16)
            nn.Sequential(
                nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
                nn.GroupNorm(8, 64),
                nn.GELU(),
            ),
            # g_3: x_3 (256x4x4) -> x_2 (128x8x8)
            nn.Sequential(
                nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
                nn.GroupNorm(16, 128),
                nn.GELU(),
            ),
            # g_4: x_4 (10) -> x_3 (256x4x4)
            nn.Sequential(
                nn.Linear(10, 256 * 4 * 4),
                nn.LayerNorm(256 * 4 * 4),
                nn.GELU(),
                nn.Unflatten(1, (256, 4, 4)),
            ),
        ])
        self.num_layers = len(self.layers)  # 4 transitions, 5 node layers: x_0..x_4

    def top_down_init(self, xL):
        """Initialize states x_4, x_3, x_2, x_1, x_0 via a top-down generative pass."""
        xs = [None] * (self.num_layers + 1)
        xs[self.num_layers] = xL
        h = xL
        for l in range(self.num_layers - 1, -1, -1):
            h = self.layers[l](h)
            xs[l] = h
        return xs

    def generate(self, xL):
        """Exact global equilibrium (F=0) when x_L is clamped and x_0..x_{L-1} are free."""
        return self.top_down_init(xL)[0]

    def compute_energy(self, xs, reduction="mean"):
        """
        Compute total variational free energy:
            F = 0.5 * sum_{l=0}^{L-1} ||x_l - g_{l+1}(x_{l+1})||_2^2
        """
        batch_size = xs[0].shape[0]
        denom = batch_size if reduction == "mean" else 1.0
        total_energy = 0.0
        for l in range(self.num_layers):
            pred = self.layers[l](xs[l + 1])
            err = xs[l] - pred
            total_energy = total_energy + 0.5 * (err ** 2).sum() / denom
        return total_energy

    def train_step_pc(self, x0, y_onehot, weight_optimizer, infer_steps=10, infer_lr=0.05):
        """
        One Generative PC training step:
          Phase 1 (Inference): Clamp x_0=image and x_4=y_onehot; relax hidden states x_1, x_2, x_3.
          Phase 2 (Learning):  Hold equilibrium states x* fixed; update weights locally.
        """
        for p in self.parameters():
            p.requires_grad_(False)

        with torch.no_grad():
            xs_init = self.top_down_init(y_onehot)

        hidden_states = [xs_init[l].detach().clone().requires_grad_(True)
                         for l in range(1, self.num_layers)]
        x0_fixed = x0.detach()
        xL_fixed = y_onehot.detach()

        # Phase 1: Local PC inference on hidden states
        for _ in range(infer_steps):
            xs = [x0_fixed] + hidden_states + [xL_fixed]
            energy_sum = self.compute_energy(xs, reduction="sum")
            grads = torch.autograd.grad(energy_sum, hidden_states)
            with torch.no_grad():
                for h, g in zip(hidden_states, grads):
                    h.sub_(infer_lr * g.clamp_(-5.0, 5.0))

        # Phase 2: Local Hebbian weight update at equilibrium
        for p in self.parameters():
            p.requires_grad_(True)

        weight_optimizer.zero_grad(set_to_none=True)
        xs_eq = [x0_fixed] + [h.detach() for h in hidden_states] + [xL_fixed]
        eq_energy = self.compute_energy(xs_eq, reduction="mean")
        eq_energy.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=5.0)
        weight_optimizer.step()

        return eq_energy.item()


def evaluate_gpcn_classification(model, loader, device, infer_steps=35, infer_lr=0.1):
    """
    Evaluate classification accuracy of Generative ConvPCN:
      1. Iterative PC inference: clamp x_0=test_image, unclamp x_1..x_4, minimize F, take argmax(x_4*).
      2. Prototype MSE matching: compare x_0 against the 10 class prototypes g(e_c) (minimum F at x_0).
    """
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        prototypes = model.generate(torch.eye(10, device=device))  # [10, 3, 32, 32]
        proto_flat = prototypes.view(10, -1)

    correct_infer = 0
    correct_proto = 0
    total = 0
    per_class_correct = [0] * 10
    per_class_total = [0] * 10

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        B = images.shape[0]

        # (a) Fast prototype reconstruction matching
        with torch.no_grad():
            img_flat = images.view(B, -1)
            dists = torch.cdist(img_flat, proto_flat, p=2)  # [B, 10]
            preds_proto = dists.argmin(dim=1)
            correct_proto += (preds_proto == labels).sum().item()

        # (b) Iterative PC inference with x_4 unclamped
        xL_init = torch.full((B, 10), 0.1, device=device)
        with torch.no_grad():
            xs_init = model.top_down_init(xL_init)

        x_vars = [xs_init[l].detach().clone().requires_grad_(True)
                  for l in range(1, model.num_layers + 1)]  # x_1, x_2, x_3, x_4
        opt = torch.optim.Adam(x_vars, lr=infer_lr)

        for _ in range(infer_steps):
            opt.zero_grad(set_to_none=True)
            xs = [images] + x_vars
            energy_sum = model.compute_energy(xs, reduction="sum")
            energy_sum.backward()
            opt.step()

        with torch.no_grad():
            preds_infer = x_vars[-1].argmax(dim=1)
            correct_infer += (preds_infer == labels).sum().item()
            total += B
            for c in range(10):
                mask = (labels == c)
                per_class_total[c] += mask.sum().item()
                per_class_correct[c] += ((preds_infer == labels) & mask).sum().item()

    for p in model.parameters():
        p.requires_grad_(True)

    acc_infer = 100.0 * correct_infer / total
    acc_proto = 100.0 * correct_proto / total
    per_class_acc = [100.0 * per_class_correct[c] / max(1, per_class_total[c]) for c in range(10)]
    return acc_infer, acc_proto, per_class_acc


def run_noise_to_equilibrium_all10(model, device, out_dir):
    """
    Fix each of the 10 class labels (x_4 = one_hot(c)), initialize x_0 from pure random Gaussian
    noise (and hidden states from noise), and run PURE Generative PC dynamics (no extra priors!)
    until equilibrium (F* -> 0). Watch random noise melt continuously into recognizable class prototypes!
    """
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    torch.manual_seed(42)
    B = 10
    xL_fixed = torch.eye(10, device=device)

    # Start x_0 from pure random noise in [-1, 1]
    x0_var = (torch.randn(B, 3, 32, 32, device=device) * 0.6).clamp(-1.0, 1.0).requires_grad_(True)
    # Start hidden states from random noise too (to verify full top-down convergence)
    hidden_vars = [
        (torch.randn(B, 64, 16, 16, device=device) * 0.3).requires_grad_(True),
        (torch.randn(B, 128, 8, 8, device=device) * 0.3).requires_grad_(True),
        (torch.randn(B, 256, 4, 4, device=device) * 0.3).requires_grad_(True),
    ]

    steps = 300
    lr = 0.08  # Pure PC gradient descent: x_l <- x_l - lr * dF/dx_l (no Adam needed!)

    snap_steps = [0, 5, 15, 30, 60, 100, 180, 300]
    gif_steps = set(range(0, 40, 2)) | set(range(40, 120, 5)) | set(range(120, 301, 15))
    snapshots = {}
    gif_frames = []
    energy_history = []

    def record():
        with torch.no_grad():
            xs = [x0_var] + hidden_vars + [xL_fixed]
            be = torch.zeros(B, device=device)
            for l in range(model.num_layers):
                err = xs[l] - model.layers[l](xs[l + 1])
                be = be + 0.5 * (err ** 2).view(B, -1).sum(dim=1)
            imgs = ((x0_var.cpu() + 1.0) / 2.0).clamp(0.0, 1.0)
            return imgs, be.cpu().tolist()

    snapshots[0] = record()
    gif_frames.append((0, snapshots[0]))
    energy_history.append((0, float(np.mean(snapshots[0][1]))))

    for step in range(1, steps + 1):
        xs = [x0_var] + hidden_vars + [xL_fixed]
        energy_sum = model.compute_energy(xs, reduction="sum")
        grads = torch.autograd.grad(energy_sum, [x0_var] + hidden_vars)
        with torch.no_grad():
            for var, g in zip([x0_var] + hidden_vars, grads):
                var.sub_(lr * g.clamp_(-5.0, 5.0))
            x0_var.clamp_(-1.0, 1.0)

        if step % 5 == 0 or step in snap_steps or step in gif_steps:
            state = record()
            if step % 5 == 0:
                energy_history.append((step, float(np.mean(state[1]))))
            if step in snap_steps:
                snapshots[step] = state
            if step in gif_steps:
                gif_frames.append((step, state))

    # 1. Save 10-class final equilibrium grid (comparing pure relaxation from noise vs exact F=0 top-down)
    with torch.no_grad():
        exact_imgs = ((model.generate(xL_fixed).cpu() + 1.0) / 2.0).clamp(0.0, 1.0)

    final_imgs, final_energies = snapshots[steps]
    fig, axes = plt.subplots(2, 10, figsize=(20, 4.8))
    for c in range(10):
        axes[0, c].imshow(final_imgs[c].permute(1, 2, 0).numpy(), interpolation="bilinear")
        axes[0, c].set_title(f"{c}: {CIFAR10_CLASSES[c]}", fontsize=11, fontweight="bold")
        axes[0, c].set_xlabel(f"F*={final_energies[c]:.5f}", fontsize=8.5)
        axes[0, c].set_xticks([]); axes[0, c].set_yticks([])

        axes[1, c].imshow(exact_imgs[c].permute(1, 2, 0).numpy(), interpolation="bilinear")
        axes[1, c].set_xlabel("Exact F=0", fontsize=8.5)
        axes[1, c].set_xticks([]); axes[1, c].set_yticks([])

    axes[0, 0].set_ylabel("Relaxed from\nRandom Noise", fontsize=10, fontweight="bold")
    axes[1, 0].set_ylabel("Exact Top-Down\nEquilibrium", fontsize=10, fontweight="bold")
    plt.suptitle("Generative ConvPCN (gPCN) on CIFAR-10: Equilibrium Inputs (x0*) with Clamped Class Labels", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    grid_path = os.path.join(out_dir, "gpcn_equilibrium_10classes.png")
    plt.savefig(grid_path, dpi=180)
    plt.close(fig)
    print(f"Saved gPCN equilibrium grid to {grid_path}")

    # 2. Save temporal filmstrip (noise -> class prototype)
    n_cols = len(snap_steps)
    fig, axes = plt.subplots(10, n_cols, figsize=(2.1 * n_cols, 19))
    for r in range(10):
        for col, st in enumerate(snap_steps):
            ax = axes[r, col]
            imgs, es = snapshots[st]
            ax.imshow(imgs[r].permute(1, 2, 0).numpy(), interpolation="bilinear")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(f"t = {st}", fontsize=11, fontweight="bold")
            if col == 0:
                ax.set_ylabel(f"{r}: {CIFAR10_CLASSES[r]}", fontsize=10, fontweight="bold")
            if col == n_cols - 1:
                ax.set_xlabel(f"F*={es[r]:.5f}", fontsize=8.5)
    plt.suptitle("gPCN Pure Dynamics: Random Noise → Equilibrium Class Prototypes (All 10 Classes)", fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    film_path = os.path.join(out_dir, "gpcn_noise_to_equilibrium.png")
    plt.savefig(film_path, dpi=150)
    plt.close(fig)
    print(f"Saved gPCN temporal filmstrip to {film_path}")

    # 3. Save animated GIF
    pil_frames = []
    for st, (imgs, es) in gif_frames:
        fig, axes = plt.subplots(2, 5, figsize=(10, 4.5))
        for i in range(10):
            ax = axes[i // 5, i % 5]
            ax.imshow(imgs[i].permute(1, 2, 0).numpy(), interpolation="bilinear")
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{CIFAR10_CLASSES[i]}", fontsize=10, fontweight="bold")
            ax.set_xlabel(f"F={es[i]:.3f}", fontsize=8)
        plt.suptitle(f"Generative ConvPCN (gPCN) Relaxation from Noise  |  Step t = {st}", fontsize=12, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.93])
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        pil_frames.append(Image.fromarray(buf))
        plt.close(fig)
    pil_frames.extend([pil_frames[-1]] * 12)
    gif_path = os.path.join(out_dir, "gpcn_noise_to_equilibrium.gif")
    pil_frames[0].save(gif_path, save_all=True, append_images=pil_frames[1:], duration=90, loop=0)
    print(f"Saved gPCN animated GIF to {gif_path}")

    return final_energies, energy_history


def run_gpcn_label_interpolation(model, device, out_dir):
    """
    Continuous output-label interpolation x_4(alpha) = (1-alpha)*e_c1 + alpha*e_c2
    showing clear, smooth, human-visible morphing between class prototypes!
    """
    model.eval()
    pairs = [
        (0, 8),  # airplane -> ship
        (1, 9),  # automobile -> truck
        (3, 5),  # cat -> dog
        (4, 7),  # deer -> horse
        (2, 6),  # bird -> frog
    ]
    alphas = np.linspace(0.0, 1.0, 11)

    fig, axes = plt.subplots(len(pairs), len(alphas), figsize=(20, 10))
    with torch.no_grad():
        for r, (c1, c2) in enumerate(pairs):
            for col, alpha in enumerate(alphas):
                xL = torch.zeros(1, 10, device=device)
                xL[0, c1] = float(1.0 - alpha)
                xL[0, c2] = float(alpha)
                img = ((model.generate(xL)[0].cpu() + 1.0) / 2.0).clamp(0.0, 1.0)
                ax = axes[r, col]
                ax.imshow(img.permute(1, 2, 0).numpy(), interpolation="bilinear")
                ax.set_xticks([]); ax.set_yticks([])
                if r == 0:
                    ax.set_title(f"α = {alpha:.1f}", fontsize=11, fontweight="bold")
                if col == 0:
                    ax.set_ylabel(f"{CIFAR10_CLASSES[c1]}\n↓\n{CIFAR10_CLASSES[c2]}", fontsize=10, fontweight="bold")

    plt.suptitle("Generative ConvPCN (gPCN): Continuous Label Interpolation xL(α) = (1-α)·e_c1 + α·e_c2", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    morph_path = os.path.join(out_dir, "gpcn_label_interpolation.png")
    plt.savefig(morph_path, dpi=170)
    plt.close(fig)
    print(f"Saved gPCN label interpolation to {morph_path}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    base_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(base_dir, "results_gpcn")
    os.makedirs(out_dir, exist_ok=True)
    data_dir = os.path.join(base_dir, "data")

    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    train_ds = torchvision.datasets.CIFAR10(root=data_dir, train=True, download=False, transform=transform_train)
    test_ds = torchvision.datasets.CIFAR10(root=data_dir, train=False, download=False, transform=transform_test)

    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, num_workers=2, pin_memory=True, persistent_workers=True)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=2, pin_memory=True, persistent_workers=True)

    torch.manual_seed(42)
    model = GenerativeConvPCN().to(device)
    epochs = 12
    infer_steps = 8
    infer_lr = 0.04
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(f"\nStarting Generative ConvPCN (gPCN) training on CIFAR-10 ({epochs} epochs, T={infer_steps}, gamma={infer_lr})...", flush=True)
    t0 = time.time()
    train_energies = []

    for epoch in range(1, epochs + 1):
        model.train()
        ep_e = 0.0
        n_b = 0
        ep_t0 = time.time()
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            y_oh = F.one_hot(labels.to(device, non_blocking=True), num_classes=10).float()
            e = model.train_step_pc(images, y_oh, optimizer, infer_steps=infer_steps, infer_lr=infer_lr)
            ep_e += e
            n_b += 1
        scheduler.step()
        avg_e = ep_e / n_b
        train_energies.append(avg_e)
        print(f"Epoch {epoch:2d}/{epochs} | Train Eq Energy: {avg_e:.2f} | Time: {time.time() - ep_t0:.1f}s", flush=True)

    train_time = time.time() - t0
    ckpt_path = os.path.join(out_dir, "gpcn_cifar10.pt")
    torch.save(model.state_dict(), ckpt_path)
    print(f"\nTraining finished in {train_time:.1f}s. Saved checkpoint to {ckpt_path}", flush=True)

    # Evaluate classification on CIFAR-10 test set
    print("\nEvaluating gPCN classification accuracy on CIFAR-10 test set (iterative PC inference)...", flush=True)
    acc_infer, acc_proto, per_class_acc = evaluate_gpcn_classification(model, test_loader, device, infer_steps=35, infer_lr=0.1)
    print(f"gPCN Test Accuracy (Iterative Free-Energy Inference): {acc_infer:.2f}%", flush=True)
    print(f"gPCN Test Accuracy (Prototype Reconstruction Match):  {acc_proto:.2f}%", flush=True)
    print("Per-class accuracy (Iterative Inference):", flush=True)
    for c, name in enumerate(CIFAR10_CLASSES):
        print(f"  {c} ({name:10s}): {per_class_acc[c]:.2f}%", flush=True)

    # Run noise-to-equilibrium relaxation for all 10 classes + GIF
    print("\nRunning pure PC noise-to-equilibrium relaxation for all 10 classes...", flush=True)
    final_energies, energy_history = run_noise_to_equilibrium_all10(model, device, out_dir)

    # Run continuous label interpolation morphing
    print("Running continuous label interpolation morphing...", flush=True)
    run_gpcn_label_interpolation(model, device, out_dir)

    # Save summary JSON
    summary = {
        "train_time_sec": round(train_time, 1),
        "final_train_energy": round(train_energies[-1], 3),
        "test_acc_iterative_inference": round(acc_infer, 2),
        "test_acc_prototype_matching": round(acc_proto, 2),
        "per_class_test_acc": {CIFAR10_CLASSES[c]: round(per_class_acc[c], 2) for c in range(10)},
        "final_equilibrium_energies_from_noise": {CIFAR10_CLASSES[c]: round(final_energies[c], 6) for c in range(10)},
    }
    summary_path = os.path.join(out_dir, "summary_gpcn.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Saved summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
