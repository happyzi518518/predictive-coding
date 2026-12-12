import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import time
import json
import math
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


CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


class ConvPCN(nn.Module):
    """
    Convolutional Predictive Coding Network (ConvPCN) for CIFAR-10.
    Follows the standard discriminative PCN formulation (Whittington & Bogacz 2017;
    Salvatori et al. 2021; Pinchetti et al. 2022):
      - Forward predictions: mu_l = f_l(x_{l-1}; theta_l), l = 1..L
      - Prediction errors:   eps_l = x_l - mu_l
      - Free energy:         F(x, theta) = 0.5 * sum_{l=1}^L ||x_l - f_l(x_{l-1})||_2^2
    Training uses purely local inference dynamics (no global backpropagation):
      1. Clamp x_0 = image, x_L = one_hot(label)
      2. Relax hidden states x_1..x_{L-1} by minimizing F
      3. Update weights theta_l locally using equilibrium states x*
    """
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([
            # Layer 1: 3x32x32 -> 64x16x16
            nn.Sequential(
                nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
                nn.GroupNorm(8, 64),
                nn.GELU(),
                nn.AvgPool2d(kernel_size=2, stride=2),
            ),
            # Layer 2: 64x16x16 -> 128x8x8
            nn.Sequential(
                nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
                nn.GroupNorm(16, 128),
                nn.GELU(),
                nn.AvgPool2d(kernel_size=2, stride=2),
            ),
            # Layer 3: 128x8x8 -> 256x4x4
            nn.Sequential(
                nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
                nn.GroupNorm(32, 256),
                nn.GELU(),
                nn.AvgPool2d(kernel_size=2, stride=2),
            ),
            # Layer 4: 256x4x4 -> 512
            nn.Sequential(
                nn.Flatten(),
                nn.Linear(256 * 4 * 4, 512),
                nn.LayerNorm(512),
                nn.GELU(),
            ),
            # Layer 5: 512 -> 10
            nn.Linear(512, 10),
        ])
        self.num_layers = len(self.layers)

    def forward_init(self, x0):
        """Initialize all layer states via a bottom-up forward pass."""
        xs = [x0]
        h = x0
        for layer in self.layers:
            h = layer(h)
            xs.append(h)
        return xs

    def forward(self, x0):
        """Standard inference when output x_L is unclamped (equilibrium = forward pass)."""
        h = x0
        for layer in self.layers:
            h = layer(h)
        return h

    def compute_energy(self, xs, reduction="mean", return_layer_energies=False):
        """
        Compute total variational free energy:
            F = 0.5 * sum_{l=1}^L ||x_l - f_l(x_{l-1})||_2^2
        Use reduction='sum' for per-sample state inference (so dF/dx_i is independent of batch_size),
        and reduction='mean' for mini-batch weight updates and logging.
        """
        batch_size = xs[0].shape[0]
        denom = batch_size if reduction == "mean" else 1.0
        layer_energies = []
        total_energy = 0.0
        for l in range(self.num_layers):
            pred = self.layers[l](xs[l])
            err = xs[l + 1] - pred
            e_l = 0.5 * (err ** 2).sum() / denom
            layer_energies.append(e_l)
            total_energy = total_energy + e_l
        if return_layer_energies:
            return total_energy, layer_energies
        return total_energy

    def train_step_pc(self, x0, y_onehot, weight_optimizer, infer_steps=15, infer_lr=0.1):
        """
        One Predictive Coding training step:
          Phase 1 (Inference): Clamp x_0 and x_L, update hidden states x_1..x_{L-1} to minimize F.
          Phase 2 (Learning):  Hold equilibrium states x* fixed, update weights theta locally.
        """
        # Freeze weights during inference phase
        for p in self.parameters():
            p.requires_grad_(False)

        with torch.no_grad():
            xs_init = self.forward_init(x0)

        # Create detached leaf tensors for hidden states x_1..x_{L-1}
        hidden_states = [xs_init[l].detach().clone().requires_grad_(True)
                         for l in range(1, self.num_layers)]
        x0_fixed = x0.detach()
        xL_fixed = y_onehot.detach()

        # Phase 1: Iterative inference (exact per-sample local PC dynamics)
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


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    per_class_correct = [0] * 10
    per_class_total = [0] * 10
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            for c in range(10):
                mask = (labels == c)
                per_class_total[c] += mask.sum().item()
                per_class_correct[c] += ((preds == labels) & mask).sum().item()
    acc = 100.0 * correct / total
    per_class_acc = [100.0 * per_class_correct[c] / max(1, per_class_total[c]) for c in range(10)]
    return acc, per_class_acc


def tv_loss(x):
    """Total variation regularization for smoother natural-image prior."""
    diff_h = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]).mean()
    diff_w = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1]).mean()
    return diff_h + diff_w


def relax_input_to_equilibrium(
    model,
    device,
    init_mode="gray",
    steps=1000,
    lr_x0=0.05,
    lr_hidden=0.05,
    l2_prior=0.0,
    tv_prior=0.0,
    seed=42,
):
    """
    Fix each of the 10 class labels (x_L = one_hot(c)), unclamp x_0 and all hidden states
    x_1..x_{L-1}, and run Predictive Coding dynamics to equilibrium in parallel for all 10 classes.
    """
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    torch.manual_seed(seed)
    B = 10  # All 10 CIFAR-10 classes simultaneously
    xL_fixed = torch.eye(10, device=device)

    if init_mode == "gray":
        # Neutral gray in [-1, 1] space is 0.0
        x0 = torch.zeros(B, 3, 32, 32, device=device)
    elif init_mode == "noise":
        x0 = torch.randn(B, 3, 32, 32, device=device) * 0.3
        x0.clamp_(-1.0, 1.0)
    else:
        raise ValueError(f"Unknown init_mode: {init_mode}")

    with torch.no_grad():
        xs_init = model.forward_init(x0)

    # Now x_0 AND hidden states x_1..x_{L-1} are all mutable!
    x0_var = x0.detach().clone().requires_grad_(True)
    hidden_vars = [xs_init[l].detach().clone().requires_grad_(True)
                   for l in range(1, model.num_layers)]

    # Use Adam for smooth, fast convergence to equilibrium
    opt = torch.optim.Adam([
        {"params": [x0_var], "lr": lr_x0},
        {"params": hidden_vars, "lr": lr_hidden},
    ])

    energy_history = []
    per_class_energy_history = []

    for step in range(steps):
        opt.zero_grad()
        xs = [x0_var] + hidden_vars + [xL_fixed]

        # Compute per-sample energy to log each class individually
        batch_energies = torch.zeros(B, device=device)
        for l in range(model.num_layers):
            pred = model.layers[l](xs[l])
            err = xs[l + 1] - pred
            batch_energies = batch_energies + 0.5 * (err ** 2).view(B, -1).sum(dim=1)

        pc_energy = batch_energies.mean()
        loss = pc_energy

        if l2_prior > 0.0:
            loss = loss + l2_prior * (x0_var ** 2).mean()
        if tv_prior > 0.0:
            loss = loss + tv_prior * tv_loss(x0_var)

        loss.backward()
        opt.step()

        # Keep input image in valid normalized pixel range [-1, 1]
        with torch.no_grad():
            x0_var.clamp_(-1.0, 1.0)

        if step % 10 == 0 or step == steps - 1:
            energy_history.append((step, pc_energy.item()))
            per_class_energy_history.append(batch_energies.detach().cpu().tolist())

    # Evaluate final equilibrium state
    with torch.no_grad():
        xs_final = [x0_var] + hidden_vars + [xL_fixed]
        layer_err_norms = []
        for l in range(model.num_layers):
            pred = model.layers[l](xs_final[l])
            err = xs_final[l + 1] - pred
            layer_err_norms.append((0.5 * (err ** 2).view(B, -1).sum(dim=1)).cpu().tolist())

        # Forward pass on the converged x_0*
        logits = model(x0_var)
        probs = F.softmax(logits, dim=1)
        preds = logits.argmax(dim=1).cpu().tolist()
        target_logits = logits.diagonal().cpu().tolist()
        target_probs = probs.diagonal().cpu().tolist()

        # Convert x_0* from [-1, 1] to [0, 1] for visualization
        imgs = ((x0_var.detach().cpu() + 1.0) / 2.0).clamp(0.0, 1.0)

    return {
        "images": imgs,  # [10, 3, 32, 32] in [0, 1]
        "energy_history": energy_history,
        "per_class_energy_history": per_class_energy_history,
        "final_layer_energies": layer_err_norms,  # [5][10]
        "final_total_energies": per_class_energy_history[-1],  # [10]
        "forward_preds": preds,
        "forward_target_logits": target_logits,
        "forward_target_probs": target_probs,
    }


def save_equilibrium_grid(results_dict, save_path):
    """
    Save a visual comparison figure showing equilibrium inputs for all 10 classes
    across different conditions (rows = conditions, cols = 10 classes).
    """
    cond_names = list(results_dict.keys())
    n_rows = len(cond_names)
    n_cols = 10

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 2.6 * n_rows))
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    for r, cond in enumerate(cond_names):
        res = results_dict[cond]
        imgs = res["images"]
        for c in range(n_cols):
            ax = axes[r, c]
            img_np = imgs[c].permute(1, 2, 0).numpy()
            ax.imshow(img_np, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(f"{c}: {CIFAR10_CLASSES[c]}", fontsize=11, fontweight="bold")
            e_val = res["final_total_energies"][c]
            logit_val = res["forward_target_logits"][c]
            pred_c = res["forward_preds"][c]
            mark = "OK" if pred_c == c else f"->{CIFAR10_CLASSES[pred_c]}"
            ax.set_xlabel(f"F={e_val:.4f}\ny={logit_val:.2f} ({mark})", fontsize=8)
        axes[r, 0].set_ylabel(cond, fontsize=10, fontweight="bold", rotation=90, labelpad=8)

    plt.suptitle("ConvPCN on CIFAR-10: Equilibrium Inputs (x0*) with Clamped Class Labels (xL = one-hot)", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(save_path, dpi=180)
    plt.close(fig)


def save_training_and_energy_curves(train_log, results_dict, save_path):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    # 1. Training Free Energy
    epochs = [x["epoch"] for x in train_log]
    axes[0].plot(epochs, [x["train_energy"] for x in train_log], marker="o", linewidth=2)
    axes[0].set_title("Training Equilibrium Free Energy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Free Energy F")
    axes[0].grid(True, alpha=0.3)

    # 2. Test Classification Accuracy
    axes[1].plot(epochs, [x["test_acc"] for x in train_log], marker="o", color="tab:green", linewidth=2)
    axes[1].set_title("CIFAR-10 Test Classification Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].grid(True, alpha=0.3)

    # 3. Equilibrium Relaxation Energy Curve (Label Clamped, Input Free)
    for cond, res in results_dict.items():
        steps = [s for s, _ in res["energy_history"]]
        vals = [v for _, v in res["energy_history"]]
        axes[2].plot(steps, vals, label=cond, linewidth=2)
    axes[2].set_yscale("log")
    axes[2].set_title("Input-Free PC Relaxation Energy (log scale)")
    axes[2].set_xlabel("Inference Step")
    axes[2].set_ylabel("Mean Free Energy F (10 classes)")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close(fig)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(out_dir, exist_ok=True)
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

    # Data loaders (normalized to [-1, 1])
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    train_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=transform_train
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=transform_test
    )

    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True, num_workers=2, pin_memory=True, persistent_workers=True)
    test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False, num_workers=2, pin_memory=True, persistent_workers=True)

    # Model & Optimizer
    torch.manual_seed(42)
    model = ConvPCN().to(device)
    epochs = 25
    infer_steps = 10
    infer_lr = 0.02
    weight_optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(weight_optimizer, T_max=epochs)

    print(f"\nStarting ConvPCN training on CIFAR-10 ({epochs} epochs, T={infer_steps} inference steps, gamma={infer_lr})...")
    train_log = []
    best_acc = 0.0
    best_state = None
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        ep_energy = 0.0
        n_batches = 0
        ep_t0 = time.time()

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            y_onehot = F.one_hot(labels, num_classes=10).float()

            e = model.train_step_pc(
                images, y_onehot, weight_optimizer,
                infer_steps=infer_steps, infer_lr=infer_lr
            )
            ep_energy += e
            n_batches += 1

        scheduler.step()
        avg_energy = ep_energy / n_batches
        test_acc, per_class_acc = evaluate(model, test_loader, device)
        ep_time = time.time() - ep_t0

        if test_acc > best_acc:
            best_acc = test_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        train_log.append({
            "epoch": epoch,
            "train_energy": avg_energy,
            "test_acc": test_acc,
            "time_sec": ep_time,
        })
        print(f"Epoch {epoch:2d}/{epochs} | Train Eq Energy: {avg_energy:.4f} | Test Acc: {test_acc:.2f}% | Best: {best_acc:.2f}% | Time: {ep_time:.1f}s", flush=True)

    total_time = time.time() - t0
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    final_acc, final_per_class_acc = evaluate(model, test_loader, device)
    print(f"\nTraining finished in {total_time:.1f}s. Final CIFAR-10 Test Accuracy: {final_acc:.2f}%")
    print("Per-class test accuracy:")
    for c, name in enumerate(CIFAR10_CLASSES):
        print(f"  {c} ({name:10s}): {final_per_class_acc[c]:.2f}%")

    # Save trained checkpoint
    ckpt_path = os.path.join(out_dir, "conv_pcn_cifar10.pt")
    torch.save(model.state_dict(), ckpt_path)
    print(f"Saved model checkpoint to {ckpt_path}")

    # Phase 2: Fix each label (all 10 classes), unclamp input x_0, relax to equilibrium
    print("\nRunning label-clamped input-equilibrium inference for all 10 classes...")
    eq_results = {}

    # Condition 1: Pure PC Equilibrium from neutral gray (x0 = 0)
    print("  [1/3] Pure PC Equilibrium (init: neutral gray, no prior)...")
    eq_results["Pure PC\n(Gray Init)"] = relax_input_to_equilibrium(
        model, device, init_mode="gray", steps=1000, lr_x0=0.05, lr_hidden=0.05,
        l2_prior=0.0, tv_prior=0.0
    )

    # Condition 2: Pure PC Equilibrium from random Gaussian noise
    print("  [2/3] Pure PC Equilibrium (init: Gaussian noise, no prior)...")
    eq_results["Pure PC\n(Noise Init)"] = relax_input_to_equilibrium(
        model, device, init_mode="noise", steps=1000, lr_x0=0.05, lr_hidden=0.05,
        l2_prior=0.0, tv_prior=0.0
    )

    # Condition 3: PC Equilibrium with weak Gaussian + Smoothness (TV) sensory prior on x0
    print("  [3/3] PC Equilibrium + Sensory Prior (L2 + TV prior on x0)...")
    eq_results["PC + Prior\n(L2 + TV)"] = relax_input_to_equilibrium(
        model, device, init_mode="gray", steps=1000, lr_x0=0.05, lr_hidden=0.05,
        l2_prior=0.02, tv_prior=0.15
    )

    # Save visualizations
    grid_path = os.path.join(out_dir, "equilibrium_inputs_all_classes.png")
    save_equilibrium_grid(eq_results, grid_path)
    print(f"Saved equilibrium inputs grid to {grid_path}")

    curves_path = os.path.join(out_dir, "training_and_energy_curves.png")
    save_training_and_energy_curves(train_log, eq_results, curves_path)
    print(f"Saved training & energy curves to {curves_path}")

    # Save numerical summary
    summary = {
        "final_test_acc": final_acc,
        "per_class_test_acc": {CIFAR10_CLASSES[c]: round(final_per_class_acc[c], 2) for c in range(10)},
        "train_time_sec": round(total_time, 1),
        "equilibrium_summary": {},
    }
    for cond, res in eq_results.items():
        clean_cond = cond.replace("\n", " ")
        summary["equilibrium_summary"][clean_cond] = {
            CIFAR10_CLASSES[c]: {
                "final_free_energy": round(res["final_total_energies"][c], 6),
                "forward_pred_class": CIFAR10_CLASSES[res["forward_preds"][c]],
                "forward_target_logit": round(res["forward_target_logits"][c], 4),
                "forward_target_prob": round(res["forward_target_probs"][c], 4),
            }
            for c in range(10)
        }

    summary_path = os.path.join(out_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Saved summary to {summary_path}")

    print("\n=== Equilibrium Summary (Pure PC, Gray Init) ===")
    for c, name in enumerate(CIFAR10_CLASSES):
        info = summary["equilibrium_summary"]["Pure PC (Gray Init)"][name]
        print(f"  {c} ({name:10s}): F*={info['final_free_energy']:.6f}, pred={info['forward_pred_class']:10s}, target_logit={info['forward_target_logit']:.3f}")


if __name__ == "__main__":
    main()
