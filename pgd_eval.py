"""
pgd_eval.py
===========
Evaluates models under PGD (Projected Gradient Descent) attack.
Produces three-way comparison: Clean Accuracy / PGD Robustness / Certified Robustness

PGD is a stronger attack than FGSM — it takes multiple steps in the gradient
direction, making it a much more reliable measure of empirical robustness.

Usage:
    python pgd_eval.py --dataset mnist --eps 0.1 --steps 20 --samples 500
    python pgd_eval.py --dataset fashion_mnist --eps 0.05 --steps 20 --samples 500

Environment: venv_lirpa (or venv — no auto_LiRPA needed for PGD itself)
"""

import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from models.models.mlp import MLP
from models.models.transformer_ffn_verifiable import TinyTransformerFFN
from models.models.token_mlp import TokenMLP

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, default="mnist",
                    choices=["mnist", "fashion_mnist"])
parser.add_argument("--eps", type=float, default=0.1,
                    help="Perturbation budget (L-inf)")
parser.add_argument("--steps", type=int, default=20,
                    help="Number of PGD steps")
parser.add_argument("--step_size", type=float, default=None,
                    help="PGD step size (default: eps/steps * 2.5)")
parser.add_argument("--samples", type=int, default=500,
                    help="Number of test samples to evaluate")
parser.add_argument("--restarts", type=int, default=3,
                    help="Number of random restarts for PGD")
args = parser.parse_args()

DATASET    = args.dataset
EPS        = args.eps
STEPS      = args.steps
STEP_SIZE  = args.step_size if args.step_size else (EPS / STEPS) * 2.5
SAMPLES    = args.samples
RESTARTS   = args.restarts

DATASET_CONFIGS = {
    "mnist":         { "class": datasets.MNIST,        "img_size": 28, "in_ch": 1, "n_cls": 10 },
    "fashion_mnist": { "class": datasets.FashionMNIST, "img_size": 28, "in_ch": 1, "n_cls": 10 },
}
cfg = DATASET_CONFIGS[DATASET]

ACTIVATIONS = ["relu", "gelu", "silu"]
MODEL_TYPES = ["mlp", "token_mlp", "transformer_ffn"]

CERTIFIED_DIR = f"saved_models_certified/{DATASET}"
STANDARD_DIR  = f"saved_models/{DATASET}"

device = torch.device("cpu")

# ─────────────────────────────────────────────────
# DATA
# ─────────────────────────────────────────────────
transform = transforms.ToTensor()
test_full = cfg["class"](root="./data", train=False, download=True, transform=transform)
test_loader = DataLoader(
    Subset(test_full, list(range(SAMPLES))),
    batch_size=32, shuffle=False
)

print(f"\n{'='*70}")
print(f"PGD ROBUSTNESS EVALUATION")
print(f"Dataset:  {DATASET.upper()}")
print(f"Epsilon:  {EPS}  |  Steps: {STEPS}  |  Step size: {STEP_SIZE:.4f}")
print(f"Restarts: {RESTARTS}  |  Samples: {SAMPLES}")
print(f"{'='*70}\n")


# ─────────────────────────────────────────────────
# MODEL FACTORY
# ─────────────────────────────────────────────────
def make_model(model_type, activation):
    if model_type == "mlp":
        return MLP(activation_name=activation)
    elif model_type == "token_mlp":
        return TokenMLP(img_size=cfg["img_size"], patch_size=7,
                        in_channels=cfg["in_ch"], num_classes=cfg["n_cls"],
                        token_dim=32, hidden_dim=64,
                        activation_name=activation)
    elif model_type == "transformer_ffn":
        return TinyTransformerFFN(img_size=cfg["img_size"], patch_size=7,
                                  in_channels=cfg["in_ch"], num_classes=cfg["n_cls"],
                                  embed_dim=64, num_heads=1, depth=1,
                                  mlp_ratio=2.0, activation=activation)


# ─────────────────────────────────────────────────
# PGD ATTACK
# ─────────────────────────────────────────────────
def pgd_attack(model, images, labels, eps, step_size, steps, restarts):
    """
    PGD attack with multiple random restarts.
    Returns True for each sample where attack succeeded (model fooled).
    """
    model.eval()
    batch_size = images.size(0)
    fooled = torch.zeros(batch_size, dtype=torch.bool)

    criterion = nn.CrossEntropyLoss(reduction='none')

    for _ in range(restarts):
        # Random start within epsilon ball
        delta = torch.empty_like(images).uniform_(-eps, eps)
        delta = torch.clamp(delta, -eps, eps)
        delta.requires_grad_(True)

        for step in range(steps):
            adv_images = torch.clamp(images + delta, 0, 1)
            logits = model(adv_images)
            loss = criterion(logits, labels).sum()
            loss.backward()

            with torch.no_grad():
                # Step in gradient direction
                delta.data = delta.data + step_size * delta.grad.sign()
                # Project back to epsilon ball
                delta.data = torch.clamp(delta.data, -eps, eps)
                # Project back to valid image range
                delta.data = torch.clamp(images + delta.data, 0, 1) - images

            delta.grad.zero_()

        # Check which samples are fooled
        with torch.no_grad():
            adv_images = torch.clamp(images + delta, 0, 1)
            adv_preds = model(adv_images).argmax(dim=1)
            fooled = fooled | (adv_preds != labels)

    return fooled


# ─────────────────────────────────────────────────
# EVALUATION FUNCTION
# ─────────────────────────────────────────────────
def evaluate_model(model, loader, eps, step_size, steps, restarts):
    model.eval()

    clean_correct = 0
    pgd_correct   = 0
    total         = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        # Clean accuracy
        with torch.no_grad():
            clean_preds = model(images).argmax(dim=1)
            clean_correct += (clean_preds == labels).sum().item()

        # PGD robustness — only on correctly classified samples
        correct_mask = (clean_preds == labels)
        if correct_mask.sum() > 0:
            correct_images = images[correct_mask]
            correct_labels = labels[correct_mask]

            fooled = pgd_attack(
                model, correct_images, correct_labels,
                eps, step_size, steps, restarts
            )
            pgd_correct += (~fooled).sum().item()

        total += labels.size(0)

    clean_acc = 100.0 * clean_correct / total
    # PGD robustness as % of total samples
    pgd_robust = 100.0 * pgd_correct / total

    return clean_acc, pgd_robust


# ─────────────────────────────────────────────────
# MAIN EVALUATION LOOP
# ─────────────────────────────────────────────────
results = []

for model_type in MODEL_TYPES:
    for activation in ACTIVATIONS:
        print(f"[{model_type.upper()} {activation.upper()}]")

        row = {
            "model": model_type,
            "activation": activation,
            "std_clean": "N/A", "std_pgd": "N/A",
            "cert_clean": "N/A", "cert_pgd": "N/A",
        }

        # Standard trained model
        std_path = os.path.join(STANDARD_DIR, f"{model_type}_{activation}.pth")
        if os.path.exists(std_path):
            model = make_model(model_type, activation).to(device)
            try:
                model.load_state_dict(torch.load(std_path, map_location=device))
                clean, pgd = evaluate_model(
                    model, test_loader, EPS, STEP_SIZE, STEPS, RESTARTS
                )
                row["std_clean"] = clean
                row["std_pgd"]   = pgd
                print(f"  Standard:  Clean={clean:.1f}%  PGD={pgd:.1f}%")
            except Exception as e:
                print(f"  Standard:  ERROR — {e}")
        else:
            print(f"  Standard:  NOT FOUND")

        # Certified trained model
        cert_path = os.path.join(CERTIFIED_DIR, f"{model_type}_{activation}.pth")
        if os.path.exists(cert_path):
            model = make_model(model_type, activation).to(device)
            try:
                model.load_state_dict(torch.load(cert_path, map_location=device))
                clean, pgd = evaluate_model(
                    model, test_loader, EPS, STEP_SIZE, STEPS, RESTARTS
                )
                row["cert_clean"] = clean
                row["cert_pgd"]   = pgd
                print(f"  Certified: Clean={clean:.1f}%  PGD={pgd:.1f}%")
            except Exception as e:
                print(f"  Certified: ERROR — {e}")
        else:
            print(f"  Certified: NOT FOUND")

        results.append(row)
        print()

# ─────────────────────────────────────────────────
# FINAL TABLE
# ─────────────────────────────────────────────────
def fmt(v):
    return f"{v:.1f}%" if isinstance(v, float) else str(v)

print(f"\n{'='*85}")
print(f"FINAL PGD EVALUATION — {DATASET.upper()} @ eps={EPS}")
print(f"{'='*85}")
print(f"{'Model':<18} {'Act':<6} "
      f"{'Std Clean':>10} {'Std PGD':>9} "
      f"{'Cert Clean':>11} {'Cert PGD':>10}")
print(f"{'-'*85}")

for r in results:
    print(f"{r['model'].upper():<18} {r['activation'].upper():<6} "
          f"{fmt(r['std_clean']):>10} {fmt(r['std_pgd']):>9} "
          f"{fmt(r['cert_clean']):>11} {fmt(r['cert_pgd']):>10}")

print(f"\nNote: PGD robustness = % of ALL test samples that resist attack")
print(f"      (correctly classified AND not fooled by PGD)")
print(f"      Steps={STEPS}, Step size={STEP_SIZE:.4f}, Restarts={RESTARTS}")

# Save results
out_file = f"results_pgd_{DATASET}.txt"
with open(out_file, "w") as f:
    f.write(f"PGD EVALUATION — {DATASET.upper()} @ eps={EPS}\n")
    f.write(f"Steps={STEPS}, Step size={STEP_SIZE:.4f}, Restarts={RESTARTS}\n")
    f.write("="*85 + "\n")
    f.write(f"{'Model':<18} {'Act':<6} "
            f"{'Std Clean':>10} {'Std PGD':>9} "
            f"{'Cert Clean':>11} {'Cert PGD':>10}\n")
    f.write("-"*85 + "\n")
    for r in results:
        f.write(f"{r['model'].upper():<18} {r['activation'].upper():<6} "
                f"{fmt(r['std_clean']):>10} {fmt(r['std_pgd']):>9} "
                f"{fmt(r['cert_clean']):>11} {fmt(r['cert_pgd']):>10}\n")

print(f"\nSaved to: {out_file}")