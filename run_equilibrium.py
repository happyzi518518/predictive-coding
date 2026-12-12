import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pcn_cifar10 import ConvPCN, CIFAR10_CLASSES, tv_loss


def relax_input_to_equilibrium_converged(
    model,
    device,
    init_mode="gray",
    steps=2500,
    lr_x0=0.02,
    lr_hidden=0.02,
    l2_prior=0.0,
    tv_prior=0.0,
    seed=42,
):
    """
    Fix each of the 10 class labels (x_L = one_hot(c)), unclamp x_0 and all hidden states
    x_1..x_{L-1}, and minimize the Predictive Coding free energy F(x_0..x_{L-1}, x_L=e_c)
    with cosine-annealed learning rate so every class reaches true equilibrium (F* -> 0).
    """
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    torch.manual_seed(seed)
    B = 10
    xL_fixed = torch.eye(10, device=device)

    if init_mode == "gray":
        # Neutral gray + tiny symmetry-breaking noise to escape GroupNorm zero-variance saddle point
        x0 = torch.randn(B, 3, 32, 32, device=device) * 0.02
    elif init_mode == "noise":
        x0 = torch.randn(B, 3, 32, 32, device=device) * 0.25
        x0.clamp_(-1.0, 1.0)
    else:
        raise ValueError(f"Unknown init_mode: {init_mode}")

    with torch.no_grad():
        xs_init = model.forward_init(x0)

    x0_var = x0.detach().clone().requires_grad_(True)
    hidden_vars = [xs_init[l].detach().clone().requires_grad_(True)
                   for l in range(1, model.num_layers)]

    opt = torch.optim.Adam([
        {"params": [x0_var], "lr": lr_x0},
        {"params": hidden_vars, "lr": lr_hidden},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    energy_history = []
    per_class_energy_history = []

    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        xs = [x0_var] + hidden_vars + [xL_fixed]

        batch_energies = torch.zeros(B, device=device)
        for l in range(model.num_layers):
            pred = model.layers[l](xs[l])
            err = xs[l + 1] - pred
            batch_energies = batch_energies + 0.5 * (err ** 2).view(B, -1).sum(dim=1)

        pc_energy_sum = batch_energies.sum()
        loss = pc_energy_sum

        if l2_prior > 0.0:
            loss = loss + l2_prior * (x0_var ** 2).view(B, -1).mean(dim=1).sum()
        if tv_prior > 0.0:
            loss = loss + tv_prior * tv_loss(x0_var) * B

        loss.backward()
        opt.step()
        sched.step()

        with torch.no_grad():
            x0_var.clamp_(-1.0, 1.0)

        if step % 20 == 0 or step == steps - 1:
            energy_history.append((step, batch_energies.mean().item()))
            per_class_energy_history.append(batch_energies.detach().cpu().tolist())

    with torch.no_grad():
        xs_final = [x0_var] + hidden_vars + [xL_fixed]
        layer_err_norms = []
        for l in range(model.num_layers):
            pred = model.layers[l](xs_final[l])
            err = xs_final[l + 1] - pred
            layer_err_norms.append((0.5 * (err ** 2).view(B, -1).sum(dim=1)).cpu().tolist())

        logits = model(x0_var)
        probs = F.softmax(logits, dim=1)
        preds = logits.argmax(dim=1).cpu().tolist()
        target_logits = logits.diagonal().cpu().tolist()
        target_probs = probs.diagonal().cpu().tolist()
        imgs = ((x0_var.detach().cpu() + 1.0) / 2.0).clamp(0.0, 1.0)

    return {
        "images": imgs,
        "energy_history": energy_history,
        "per_class_energy_history": per_class_energy_history,
        "final_layer_energies": layer_err_norms,
        "final_total_energies": per_class_energy_history[-1],
        "forward_preds": preds,
        "forward_target_logits": target_logits,
        "forward_target_probs": target_probs,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(base_dir, "results")
    ckpt_path = os.path.join(out_dir, "conv_pcn_cifar10.pt")

    model = ConvPCN().to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()
    print(f"Loaded trained ConvPCN from {ckpt_path}")

    eq_results = {}
    print("Running converged label-clamped equilibrium relaxation for all 10 classes...")

    print("  [1/3] Pure PC Equilibrium (Gray Init, no prior)...")
    eq_results["Pure PC\n(Gray Init)"] = relax_input_to_equilibrium_converged(
        model, device, init_mode="gray", steps=2500, lr_x0=0.02, lr_hidden=0.02,
        l2_prior=0.0, tv_prior=0.0
    )

    print("  [2/3] Pure PC Equilibrium (Noise Init, no prior)...")
    eq_results["Pure PC\n(Noise Init)"] = relax_input_to_equilibrium_converged(
        model, device, init_mode="noise", steps=2500, lr_x0=0.02, lr_hidden=0.02,
        l2_prior=0.0, tv_prior=0.0, seed=123
    )

    print("  [3/3] PC Equilibrium + Sensory Prior (L2 + TV prior on x0)...")
    eq_results["PC + Prior\n(L2 + TV)"] = relax_input_to_equilibrium_converged(
        model, device, init_mode="gray", steps=2500, lr_x0=0.02, lr_hidden=0.02,
        l2_prior=0.01, tv_prior=0.05
    )

    # Save grid
    cond_names = list(eq_results.keys())
    n_rows = len(cond_names)
    fig, axes = plt.subplots(n_rows, 10, figsize=(20, 2.8 * n_rows))
    for r, cond in enumerate(cond_names):
        res = eq_results[cond]
        imgs = res["images"]
        for c in range(10):
            ax = axes[r, c]
            ax.imshow(imgs[c].permute(1, 2, 0).numpy(), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(f"{c}: {CIFAR10_CLASSES[c]}", fontsize=11, fontweight="bold")
            e_val = res["final_total_energies"][c]
            logit_val = res["forward_target_logits"][c]
            pred_c = res["forward_preds"][c]
            mark = "OK" if pred_c == c else f"->{CIFAR10_CLASSES[pred_c]}"
            ax.set_xlabel(f"F*={e_val:.5f}\ny={logit_val:.2f} ({mark})", fontsize=8.5)
        axes[r, 0].set_ylabel(cond, fontsize=10, fontweight="bold", rotation=90, labelpad=8)

    plt.suptitle("ConvPCN on CIFAR-10 (81.03% Test Acc): Equilibrium Inputs (x0*) with Clamped Labels", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    grid_path = os.path.join(out_dir, "equilibrium_inputs_all_classes.png")
    plt.savefig(grid_path, dpi=180)
    plt.close(fig)
    print(f"Saved grid to {grid_path}")

    # Save relaxation energy curve
    fig, ax = plt.subplots(1, 1, figsize=(7, 4.5))
    for cond, res in eq_results.items():
        steps = [s for s, _ in res["energy_history"]]
        vals = [v for _, v in res["energy_history"]]
        ax.plot(steps, vals, label=cond.replace("\n", " "), linewidth=2)
    ax.set_yscale("log")
    ax.set_title("Label-Clamped Input-Free PC Relaxation (Mean Free Energy over 10 Classes)")
    ax.set_xlabel("Inference Step")
    ax.set_ylabel("Free Energy F (log scale)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    energy_path = os.path.join(out_dir, "equilibrium_energy_curve.png")
    plt.savefig(energy_path, dpi=160)
    plt.close(fig)
    print(f"Saved energy curve to {energy_path}")

    # Update summary.json
    summary_path = os.path.join(out_dir, "summary.json")
    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    summary["equilibrium_summary"] = {}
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
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    for cond, res in eq_results.items():
        clean_cond = cond.replace("\n", " ")
        print(f"\n=== {clean_cond} ===")
        for c, name in enumerate(CIFAR10_CLASSES):
            print(
                f"  {c} ({name:10s}): F*={res['final_total_energies'][c]:.6f}, "
                f"pred={CIFAR10_CLASSES[res['forward_preds'][c]]:10s}, "
                f"y_target={res['forward_target_logits'][c]:.3f}"
            )


if __name__ == "__main__":
    main()
