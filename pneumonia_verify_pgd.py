"""
pneumonia_verify_pgd.py
=======================
Combined CROWN-IBP verification + PGD evaluation on PneumoniaMNIST.
Compares standard vs certified trained models.

Usage:
    python pneumonia_verify_pgd.py --eps 0.1 --samples 50

Environment: venv_lirpa
"""

import os
import time
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from medmnist import PneumoniaMNIST

from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.perturbations import PerturbationLpNorm

from models.models.mlp import MLP
from models.models.token_mlp import TokenMLP

parser = argparse.ArgumentParser()
parser.add_argument("--eps",     type=float, default=0.1)
parser.add_argument("--samples", type=int,   default=50)
parser.add_argument("--pgd_steps",    type=int, default=20)
parser.add_argument("--pgd_restarts", type=int, default=3)
args = parser.parse_args()

EPS          = args.eps
N_SAMPLES    = args.samples
PGD_STEPS    = args.pgd_steps
PGD_RESTARTS = args.pgd_restarts
PGD_STEP_SIZE = (EPS / PGD_STEPS) * 2.5

SAVE_DIR = "saved_models_pneumonia"
device   = torch.device("cpu")

print(f"\n{'='*70}")
print(f"PneumoniaMNIST — CROWN-IBP Verification + PGD Evaluation")
print(f"Epsilon: {EPS}  |  Samples: {N_SAMPLES}  |  PGD Steps: {PGD_STEPS}")
print(f"{'='*70}\n")

# =============================================================
# DATA
# =============================================================
def load_pneumonia(split):
    dataset = PneumoniaMNIST(split=split, download=True, size=28)
    imgs   = torch.tensor(dataset.imgs,   dtype=torch.float32) / 255.0
    labels = torch.tensor(dataset.labels.squeeze(), dtype=torch.long)
    imgs   = imgs.unsqueeze(1)
    return torch.utils.data.TensorDataset(imgs, labels)

test_dataset = load_pneumonia("test")
test_loader  = DataLoader(test_dataset, batch_size=1, shuffle=False)

# =============================================================
# MODEL FACTORY
# =============================================================
ACTIVATIONS = ["relu", "gelu", "silu"]
MODEL_TYPES = ["mlp", "token_mlp"]

def make_model(model_type, activation):
    if model_type == "mlp":
        return MLP(activation_name=activation)
    return TokenMLP(
        img_size=28, patch_size=7, in_channels=1, num_classes=2,
        token_dim=32, hidden_dim=64, activation_name=activation
    )

# =============================================================
# CROWN-IBP CERTIFICATION
# =============================================================
def certified_from_bounds(lb, ub, pred_class):
    for cls in range(lb.shape[1]):
        if cls == pred_class:
            continue
        if lb[0, pred_class] <= ub[0, cls]:
            return False
    return True

def run_crown_ibp(model, n_samples, eps):
    dummy = torch.zeros(1, 1, 28, 28)
    try:
        bounded = BoundedModule(model, dummy, device=device)
    except Exception as e:
        return None, None, str(e)

    ptb = PerturbationLpNorm(norm=float("inf"), eps=eps)

    samples = []
    with torch.no_grad():
        for x, y in test_loader:
            if len(samples) >= n_samples:
                break
            pred = model(x).argmax(1).item()
            if pred == y.item():
                samples.append((x, y.item(), pred))

    ibp_cert = cibp_cert = 0
    ibp_times = []
    cibp_times = []

    for x, true_label, pred_label in samples:
        x_b = BoundedTensor(x, ptb)

        t0 = time.time()
        lb_ibp, ub_ibp = bounded.compute_bounds(x=(x_b,), method="IBP")
        ibp_times.append(time.time() - t0)
        ibp_cert += int(certified_from_bounds(lb_ibp, ub_ibp, pred_label))

        t0 = time.time()
        lb_cibp, ub_cibp = bounded.compute_bounds(x=(x_b,), method="CROWN-IBP")
        cibp_times.append(time.time() - t0)
        cibp_cert += int(certified_from_bounds(lb_cibp, ub_cibp, pred_label))

    n = len(samples)
    return (
        100 * ibp_cert  / n,
        100 * cibp_cert / n,
        None
    )

# =============================================================
# PGD ATTACK
# =============================================================
def pgd_attack(model, images, labels, eps, step_size, steps, restarts):
    model.eval()
    fooled    = torch.zeros(images.size(0), dtype=torch.bool)
    criterion = nn.CrossEntropyLoss(reduction='none')

    for _ in range(restarts):
        delta = torch.empty_like(images).uniform_(-eps, eps)
        delta.requires_grad_(True)

        for _ in range(steps):
            adv = torch.clamp(images + delta, 0, 1)
            loss = criterion(model(adv), labels).sum()
            loss.backward()
            with torch.no_grad():
                delta.data = delta.data + step_size * delta.grad.sign()
                delta.data = torch.clamp(delta.data, -eps, eps)
                delta.data = torch.clamp(images + delta.data, 0, 1) - images
            delta.grad.zero_()

        with torch.no_grad():
            adv_preds = model(torch.clamp(images + delta, 0, 1)).argmax(1)
            fooled    = fooled | (adv_preds != labels)

    return fooled

def run_pgd(model, loader, eps, step_size, steps, restarts, max_samples=500):
    model.eval()
    clean_correct = pgd_correct = total = 0

    all_imgs, all_labels = [], []
    for imgs, labels in loader:
        all_imgs.append(imgs)
        all_labels.append(labels)
        if sum(x.size(0) for x in all_imgs) >= max_samples:
            break

    imgs   = torch.cat(all_imgs)[:max_samples]
    labels = torch.cat(all_labels)[:max_samples]

    # Process in batches of 32
    batch_size = 32
    for i in range(0, len(imgs), batch_size):
        x_batch = imgs[i:i+batch_size]
        y_batch = labels[i:i+batch_size]

        with torch.no_grad():
            clean_preds = model(x_batch).argmax(1)
            clean_correct += (clean_preds == y_batch).sum().item()

        correct_mask = (clean_preds == y_batch)
        if correct_mask.sum() > 0:
            fooled = pgd_attack(
                model, x_batch[correct_mask], y_batch[correct_mask],
                eps, step_size, steps, restarts
            )
            pgd_correct += (~fooled).sum().item()

        total += y_batch.size(0)

    return (
        100.0 * clean_correct / total,
        100.0 * pgd_correct   / total
    )

# =============================================================
# MAIN EVALUATION
# =============================================================
results = []

for model_type in MODEL_TYPES:
    for activation in ACTIVATIONS:
        print(f"[{model_type.upper()} {activation.upper()}]")

        row = {
            "model": model_type, "activation": activation,
            "std_clean": "N/A", "std_pgd": "N/A",
            "std_ibp": "N/A",   "std_crown": "N/A",
            "cert_clean": "N/A", "cert_pgd": "N/A",
            "cert_ibp": "N/A",   "cert_crown": "N/A",
        }

        for mode in ["standard", "certified"]:
            path = os.path.join(
                SAVE_DIR, f"{mode}_{model_type}_{activation}.pth"
            )
            if not os.path.exists(path):
                print(f"  {mode}: NOT FOUND")
                continue

            model = make_model(model_type, activation).to(device)
            model.load_state_dict(torch.load(path, map_location=device))
            model.eval()

            # CROWN-IBP
            ibp, crown, err = run_crown_ibp(model, N_SAMPLES, EPS)
            if err:
                print(f"  {mode} CROWN-IBP: BLOCKED — {err}")
                ibp = crown = "BLOCKED"
            else:
                print(f"  {mode} CROWN-IBP: IBP={ibp:.1f}%  CROWN={crown:.1f}%")

            # PGD
            clean, pgd = run_pgd(
                model, DataLoader(test_dataset, batch_size=32),
                EPS, PGD_STEP_SIZE, PGD_STEPS, PGD_RESTARTS
            )
            print(f"  {mode} PGD:       Clean={clean:.1f}%  PGD={pgd:.1f}%")

            if mode == "standard":
                row["std_clean"] = clean
                row["std_pgd"]   = pgd
                row["std_ibp"]   = ibp
                row["std_crown"] = crown
            else:
                row["cert_clean"] = clean
                row["cert_pgd"]   = pgd
                row["cert_ibp"]   = ibp
                row["cert_crown"] = crown

        results.append(row)
        print()

# =============================================================
# FINAL TABLE
# =============================================================
def fmt(v):
    return f"{v:.1f}%" if isinstance(v, float) else str(v)

print(f"\n{'='*90}")
print(f"PNEUMONIAMNIST FINAL RESULTS @ eps={EPS}")
print(f"Normal vs Pneumonia — Chest X-ray Patch Classification")
print(f"{'='*90}")
print(f"{'Model':<14} {'Act':<6} "
      f"{'Std Clean':>10} {'Std PGD':>8} {'Std CROWN':>10} "
      f"{'Cert Clean':>11} {'Cert PGD':>9} {'Cert CROWN':>11}")
print(f"{'-'*90}")

for r in results:
    print(f"{r['model'].upper():<14} {r['activation'].upper():<6} "
          f"{fmt(r['std_clean']):>10} {fmt(r['std_pgd']):>8} {fmt(r['std_crown']):>10} "
          f"{fmt(r['cert_clean']):>11} {fmt(r['cert_pgd']):>9} {fmt(r['cert_crown']):>11}")

# Save
out = f"results_pneumonia_verify_pgd.txt"
with open(out, "w") as f:
    f.write(f"PneumoniaMNIST @ eps={EPS}\n")
    f.write(f"Steps={PGD_STEPS}, Restarts={PGD_RESTARTS}\n")
    f.write("="*90 + "\n")
    f.write(f"{'Model':<14} {'Act':<6} "
            f"{'Std Clean':>10} {'Std PGD':>8} {'Std CROWN':>10} "
            f"{'Cert Clean':>11} {'Cert PGD':>9} {'Cert CROWN':>11}\n")
    f.write("-"*90 + "\n")
    for r in results:
        f.write(f"{r['model'].upper():<14} {r['activation'].upper():<6} "
                f"{fmt(r['std_clean']):>10} {fmt(r['std_pgd']):>8} {fmt(r['std_crown']):>10} "
                f"{fmt(r['cert_clean']):>11} {fmt(r['cert_pgd']):>9} {fmt(r['cert_crown']):>11}\n")

print(f"\nSaved to: {out}")
print("\nNext: run pneumonia_demo.py for the certificate demonstration")