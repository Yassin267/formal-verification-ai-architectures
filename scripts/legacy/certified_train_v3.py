"""
certified_train_v3.py
=====================
Certified adversarial training with improved epsilon scheduling.

Key improvements over v2:
- Earlier epsilon warmup (starts epoch 5, reaches full by epoch 15)
- Model trains at full epsilon for 25 epochs instead of 10
- Kappa schedule: clean loss weight decays over time so model
  focuses more on certified loss in later epochs
- Back to batch size 64 for consistent optimization dynamics

Reference: CROWN-IBP (Zhang et al. 2020), IBP Training (Gowal et al. 2018)

Usage:
    python certified_train_v3.py --dataset mnist --eps 0.1
    python certified_train_v3.py --dataset fashion_mnist --eps 0.05
    python certified_train_v3.py --dataset mnist --eps 0.1 --models mlp,token_mlp

Environment: venv_lirpa
"""

import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.perturbations import PerturbationLpNorm

from models.models.mlp import MLP
from models.models.transformer_ffn_verifiable import TinyTransformerFFN
from models.models.token_mlp import TokenMLP


# =============================================================
# ARGUMENTS
# =============================================================
parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, default="mnist",
                    choices=["mnist", "fashion_mnist"])
parser.add_argument("--eps", type=float, default=None)
parser.add_argument("--epochs", type=int, default=40)
parser.add_argument("--models", type=str, default="all")
parser.add_argument("--activations", type=str, default="all")
args = parser.parse_args()

DATASET = args.dataset
EPOCHS  = args.epochs

MODEL_TYPES = ["mlp", "token_mlp"] if args.models == "all" \
              else [m.strip() for m in args.models.split(",")]
ACTIVATIONS = ["relu", "gelu", "silu"] if args.activations == "all" \
              else [a.strip() for a in args.activations.split(",")]

# =============================================================
# DATASET CONFIGS
# =============================================================
DATASET_CONFIGS = {
    "mnist": {
        "img_size": 28, "in_channels": 1, "num_classes": 10,
        "eps_default": 0.1,
        "train_size": 60000, "test_size": 10000,
        "dataset_class": datasets.MNIST,
        "transform": transforms.ToTensor(),
    },
    "fashion_mnist": {
        "img_size": 28, "in_channels": 1, "num_classes": 10,
        "eps_default": 0.05,
        "train_size": 60000, "test_size": 10000,
        "dataset_class": datasets.FashionMNIST,
        "transform": transforms.ToTensor(),
    },
}

cfg     = DATASET_CONFIGS[DATASET]
EPS     = args.eps if args.eps is not None else cfg["eps_default"]

# Training hyperparameters
BATCH_SIZE = 64       # back to original — consistent with v1
LR         = 0.001

# ── Improved epsilon schedule ──────────────────────────────
# Start warmup at epoch 5, reach full epsilon by epoch 15
# This gives 25 epochs at full epsilon (vs 10 in v2)
EPS_WARMUP_START   = 5
EPS_WARMUP_END     = 15

# ── Alpha schedule ─────────────────────────────────────────
ALPHA_FINAL        = 0.5
ALPHA_WARMUP_START = 5
ALPHA_WARMUP_END   = 20

# ── Kappa schedule (new in v3) ─────────────────────────────
# Clean loss weight decays from 1.0 to 0.5 after epoch 10
# Forces model to focus more on certified loss in later epochs
KAPPA_START        = 1.0
KAPPA_FINAL        = 0.5
KAPPA_DECAY_START  = 10
KAPPA_DECAY_END    = 35

SAVE_DIR     = f"saved_models_certified_v3/{DATASET}"
RESULTS_FILE = f"results_certified_v3_{DATASET}.txt"
os.makedirs(SAVE_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"\n{'='*65}")
print(f"Certified Training v3 (improved epsilon scheduling + kappa decay)")
print(f"Dataset:  {DATASET.upper()}")
print(f"Target epsilon: {EPS}")
print(f"Epochs:   {EPOCHS}  |  Batch: {BATCH_SIZE}")
print(f"Epsilon warmup: epochs {EPS_WARMUP_START}→{EPS_WARMUP_END}")
print(f"Alpha warmup:   epochs {ALPHA_WARMUP_START}→{ALPHA_WARMUP_END}")
print(f"Kappa decay:    epochs {KAPPA_DECAY_START}→{KAPPA_DECAY_END}")
print(f"Models:   {MODEL_TYPES}")
print(f"Device:   {device}")
print(f"{'='*65}\n")


# =============================================================
# DATA
# =============================================================
train_full = cfg["dataset_class"](
    root="./data", train=True, download=True, transform=cfg["transform"]
)
test_full = cfg["dataset_class"](
    root="./data", train=False, download=True, transform=cfg["transform"]
)

train_loader = DataLoader(
    Subset(train_full, list(range(cfg["train_size"]))),
    batch_size=BATCH_SIZE, shuffle=True
)
test_loader = DataLoader(
    Subset(test_full, list(range(cfg["test_size"]))),
    batch_size=256, shuffle=False
)


# =============================================================
# SCHEDULES
# =============================================================
def get_train_epsilon(epoch):
    """Linear epsilon warmup — earlier and faster than v2."""
    if epoch < EPS_WARMUP_START:
        return 0.0
    if epoch >= EPS_WARMUP_END:
        return EPS
    progress = (epoch - EPS_WARMUP_START) / (EPS_WARMUP_END - EPS_WARMUP_START)
    return EPS * progress


def get_alpha(epoch):
    """IBP loss weight schedule."""
    if epoch < ALPHA_WARMUP_START:
        return 0.0
    if epoch >= ALPHA_WARMUP_END:
        return ALPHA_FINAL
    progress = (epoch - ALPHA_WARMUP_START) / (ALPHA_WARMUP_END - ALPHA_WARMUP_START)
    return ALPHA_FINAL * progress


def get_kappa(epoch):
    """
    Clean loss weight — decays from 1.0 to 0.5.
    Forces model to prioritize certified loss in later epochs.
    New in v3.
    """
    if epoch < KAPPA_DECAY_START:
        return KAPPA_START
    if epoch >= KAPPA_DECAY_END:
        return KAPPA_FINAL
    progress = (epoch - KAPPA_DECAY_START) / (KAPPA_DECAY_END - KAPPA_DECAY_START)
    return KAPPA_START - (KAPPA_START - KAPPA_FINAL) * progress


# =============================================================
# MODEL FACTORY
# =============================================================
def make_model(model_type, activation):
    img_size = cfg["img_size"]
    in_ch    = cfg["in_channels"]
    num_cls  = cfg["num_classes"]

    if model_type == "mlp":
        return MLP(activation_name=activation)
    elif model_type == "token_mlp":
        return TokenMLP(
            img_size=img_size, patch_size=7, in_channels=in_ch,
            num_classes=num_cls, token_dim=32, hidden_dim=64,
            activation_name=activation
        )
    elif model_type == "transformer_ffn":
        return TinyTransformerFFN(
            img_size=img_size, patch_size=7, in_channels=in_ch,
            num_classes=num_cls, embed_dim=64, num_heads=1,
            depth=1, mlp_ratio=2.0, activation=activation
        )
    raise ValueError(f"Unknown model: {model_type}")


# =============================================================
# CERTIFIED TRAINING STEP
# =============================================================
def train_certified_epoch(model, bounded_model, loader, optimizer,
                          criterion, train_eps, alpha, kappa, device):
    model.train()
    total_loss = correct = total = 0

    use_ibp = (train_eps > 0 and alpha > 0 and bounded_model is not None)
    ptb = PerturbationLpNorm(norm=float("inf"), eps=train_eps) if use_ibp else None

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        logits_clean = model(images)
        loss_clean   = criterion(logits_clean, labels)

        if use_ibp:
            x_bounded    = BoundedTensor(images, ptb)
            lb, ub       = bounded_model.compute_bounds(
                x=(x_bounded,), method="IBP"
            )
            worst_case   = ub.clone()
            for b in range(images.size(0)):
                worst_case[b, labels[b]] = lb[b, labels[b]]
            loss_ibp     = criterion(worst_case, labels)

            # v3: kappa controls clean loss weight
            # total = kappa * clean + (1-kappa) * alpha * ibp
            loss_total = kappa * loss_clean + (1 - kappa) * alpha * loss_ibp
        else:
            loss_total = loss_clean

        optimizer.zero_grad()
        loss_total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()

        total_loss += loss_total.item()
        _, predicted = torch.max(logits_clean, 1)
        total   += labels.size(0)
        correct += (predicted == labels).sum().item()

    return total_loss / len(loader), 100.0 * correct / total


# =============================================================
# EVALUATION
# =============================================================
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            _, predicted = torch.max(model(images), 1)
            total   += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100.0 * correct / total


def certified_accuracy_ibp(bounded_model, loader, epsilon, device,
                            max_samples=200):
    if bounded_model is None or epsilon <= 0:
        return 0.0

    ptb = PerturbationLpNorm(norm=float("inf"), eps=epsilon)
    certified = total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        for i in range(images.size(0)):
            if total >= max_samples:
                break
            x = images[i:i+1]
            y = labels[i].item()
            with torch.no_grad():
                pred = bounded_model(x).argmax(dim=1).item()
                if pred != y:
                    total += 1
                    continue
            x_bounded = BoundedTensor(x, ptb)
            lb, ub = bounded_model.compute_bounds(
                x=(x_bounded,), method="IBP"
            )
            cert = all(
                lb[0, y] > ub[0, cls]
                for cls in range(lb.shape[1]) if cls != y
            )
            certified += int(cert)
            total     += 1
        if total >= max_samples:
            break

    return 100.0 * certified / total if total > 0 else 0.0


# =============================================================
# MAIN LOOP
# =============================================================
results = {}
lines   = [
    f"CERTIFIED TRAINING V3 — {DATASET.upper()}\n",
    f"Epsilon: {EPS}  |  Epochs: {EPOCHS}\n",
    f"Epsilon schedule: warmup epochs {EPS_WARMUP_START}→{EPS_WARMUP_END}\n",
    f"Kappa decay: epochs {KAPPA_DECAY_START}→{KAPPA_DECAY_END}\n",
    "=" * 80 + "\n"
]

for model_type in MODEL_TYPES:
    results[model_type] = {}

    for activation in ACTIVATIONS:
        print(f"\n{'='*65}")
        print(f"Model: {model_type.upper()}  |  Activation: {activation}")
        print(f"{'='*65}")

        model = make_model(model_type, activation).to(device)
        dummy = torch.zeros(
            1, cfg["in_channels"], cfg["img_size"], cfg["img_size"]
        ).to(device)

        try:
            bounded_model = BoundedModule(model, dummy, device=device)
            print(f"  auto_LiRPA: wrapped successfully")
        except Exception as e:
            print(f"  auto_LiRPA: fallback ({e})")
            bounded_model = None

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=LR)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=EPOCHS
        )

        best_test_acc = 0.0
        best_cert_acc = 0.0

        for epoch in range(EPOCHS):
            train_eps = get_train_epsilon(epoch)
            alpha     = get_alpha(epoch)
            kappa     = get_kappa(epoch)

            train_loss, train_acc = train_certified_epoch(
                model, bounded_model, train_loader,
                optimizer, criterion, train_eps, alpha, kappa, device
            )
            scheduler.step()

            test_acc = evaluate(model, test_loader, device)

            cert_acc = 0.0
            if epoch % 5 == 0 or epoch == EPOCHS - 1:
                try:
                    cert_acc = certified_accuracy_ibp(
                        bounded_model, test_loader, EPS, device,
                        max_samples=100
                    )
                except Exception:
                    cert_acc = -1.0

            best_test_acc = max(best_test_acc, test_acc)
            if cert_acc > 0:
                best_cert_acc = max(best_cert_acc, cert_acc)

            print(f"  Epoch [{epoch+1:2d}/{EPOCHS}] | "
                  f"Loss: {train_loss:.4f} | "
                  f"Train: {train_acc:.1f}% | "
                  f"Test: {test_acc:.1f}% | "
                  f"IBP: {cert_acc:.1f}% | "
                  f"ε={train_eps:.4f} α={alpha:.2f} κ={kappa:.2f}")

        save_path = os.path.join(SAVE_DIR, f"{model_type}_{activation}.pth")
        torch.save(model.state_dict(), save_path)
        print(f"\n  Saved: {save_path}")
        print(f"  Best Test:     {best_test_acc:.2f}%")
        print(f"  Best IBP Cert: {best_cert_acc:.2f}% @ eps={EPS}")

        results[model_type][activation] = {
            "test_acc":     best_test_acc,
            "cert_acc_ibp": best_cert_acc,
            "epsilon":      EPS,
        }

        lines.append(
            f"{model_type.upper():<20} {activation.upper():<8} | "
            f"Test: {best_test_acc:.2f}% | "
            f"IBP Cert: {best_cert_acc:.2f}% @ eps={EPS}\n"
        )


# =============================================================
# SUMMARY
# =============================================================
print(f"\n{'='*65}")
print(f"CERTIFIED TRAINING V3 COMPLETE — {DATASET.upper()}")
print(f"{'='*65}")

for model_type, model_results in results.items():
    print(f"\nMODEL: {model_type.upper()}")
    print("-" * 65)
    for act, metrics in model_results.items():
        print(f"  {act.upper():<8} | "
              f"Test: {metrics['test_acc']:.2f}% | "
              f"IBP Cert: {metrics['cert_acc_ibp']:.2f}% "
              f"@ eps={metrics['epsilon']}")

with open(RESULTS_FILE, "w") as f:
    f.writelines(lines)

print(f"\nSaved: {RESULTS_FILE}")
print(f"Next: run verify_certified.py with CERTIFIED_DIR = saved_models_certified_v3/")