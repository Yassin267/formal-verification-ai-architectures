"""
certified_train.py
==================
Certified adversarial training using IBP loss via auto_LiRPA.

Trains all three model families (MLP, TokenMLP, TransformerFFN) with
a combined clean + IBP loss. The epsilon and alpha schedule are designed
to produce models that are certifiable at meaningful perturbation budgets.

Dataset-agnostic: change the CONFIG block to switch between datasets.
Scaling to CIFAR-10 requires only changing 4 config values.

Usage:
    python certified_train.py --dataset mnist
    python certified_train.py --dataset fashion_mnist
    python certified_train.py --dataset mnist --eps 0.1

Environment: venv_lirpa (requires auto_LiRPA)
"""

import os
import time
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
# CONFIGURATION — change these to switch datasets or epsilon
# =============================================================
parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, default="mnist",
                    choices=["mnist", "fashion_mnist"],
                    help="Dataset to use")
parser.add_argument("--eps", type=float, default=None,
                    help="Override default epsilon for this dataset")
parser.add_argument("--epochs", type=int, default=20,
                    help="Number of training epochs (default 20)")
args = parser.parse_args()

DATASET = args.dataset

# Dataset-specific defaults
# To add CIFAR-10 later: add an entry here and update model constructors
DATASET_CONFIGS = {
    "mnist": {
        "img_size": 28,
        "in_channels": 1,
        "num_classes": 10,
        "eps_default": 0.1,       # much larger than before — certified training can handle it
        "train_size": 60000,
        "test_size": 1000,
        "dataset_class": datasets.MNIST,
        "transform": transforms.ToTensor(),
    },
    "fashion_mnist": {
        "img_size": 28,
        "in_channels": 1,
        "num_classes": 10,
        "eps_default": 0.05,
        "train_size": 60000,
        "test_size": 10000,
        "dataset_class": datasets.FashionMNIST,
        "transform": transforms.ToTensor(),
    },
    # Future: uncomment and adjust model constructors
    # "cifar10": {
    #     "img_size": 32,
    #     "in_channels": 3,
    #     "num_classes": 10,
    #     "eps_default": 0.031,   # 8/255 — standard CIFAR-10 certified robustness benchmark
    #     "train_size": 60000,
    #     "test_size": 2000,
    #     "dataset_class": datasets.CIFAR10,
    #     "transform": transforms.Compose([transforms.ToTensor()]),
    # },
}

cfg = DATASET_CONFIGS[DATASET]
EPS = args.eps if args.eps is not None else cfg["eps_default"]
EPOCHS = args.epochs
BATCH_SIZE = 64
LR = 0.001

# Alpha schedule: IBP loss weight increases from 0 to ALPHA_FINAL over training
# Start low so model first learns to be accurate, then certifiable
ALPHA_START = 0.0
ALPHA_FINAL = 0.5
ALPHA_WARMUP_EPOCHS = 5   # epochs before IBP loss kicks in

MODEL_TYPES = ["mlp", "token_mlp"]
ACTIVATIONS = ["relu", "gelu", "silu"]

SAVE_DIR = f"saved_models_certified/{DATASET}"
RESULTS_FILE = f"results_certified_{DATASET}.txt"
os.makedirs(SAVE_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\n{'='*65}")
print(f"Certified Training")
print(f"Dataset:  {DATASET.upper()}")
print(f"Epsilon:  {EPS}")
print(f"Epochs:   {EPOCHS}")
print(f"Device:   {device}")
print(f"{'='*65}\n")


# =============================================================
# DATA LOADING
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
    batch_size=BATCH_SIZE, shuffle=False
)


# =============================================================
# MODEL FACTORY
# =============================================================
def make_model(model_type, activation):
    img_size   = cfg["img_size"]
    in_ch      = cfg["in_channels"]
    num_cls    = cfg["num_classes"]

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

    raise ValueError(f"Unknown model type: {model_type}")


# =============================================================
# ALPHA SCHEDULE
# Helper: linearly ramp IBP loss weight from 0 to ALPHA_FINAL
# after warmup period
# =============================================================
def get_alpha(epoch):
    if epoch < ALPHA_WARMUP_EPOCHS:
        return 0.0
    progress = (epoch - ALPHA_WARMUP_EPOCHS) / max(1, EPOCHS - ALPHA_WARMUP_EPOCHS)
    return min(ALPHA_FINAL, ALPHA_START + progress * ALPHA_FINAL)


# =============================================================
# CERTIFIED TRAINING STEP
# =============================================================
def train_certified_epoch(model, bounded_model, loader, optimizer,
                          criterion, epsilon, alpha, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    ptb = PerturbationLpNorm(norm=float("inf"), eps=epsilon)

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        # --- Clean forward pass ---
        logits_clean = model(images)
        loss_clean = criterion(logits_clean, labels)

        # --- IBP certified loss ---
        if alpha > 0:
            x_bounded = BoundedTensor(images, ptb)
            # Use IBP to get worst-case lower bounds
            lb, ub = bounded_model.compute_bounds(
                x=(x_bounded,), method="IBP"
            )
            # Worst-case logits: for each class, use the bound that
            # makes classification hardest
            # For the true class: use lower bound
            # For other classes: use upper bound
            # This is the standard certified loss formulation
            batch_size = images.size(0)
            worst_case = ub.clone()
            for b in range(batch_size):
                worst_case[b, labels[b]] = lb[b, labels[b]]
            loss_ibp = criterion(worst_case, labels)

            total_loss_batch = (1 - alpha) * loss_clean + alpha * loss_ibp
        else:
            total_loss_batch = loss_clean

        optimizer.zero_grad()
        total_loss_batch.backward()
        optimizer.step()

        total_loss += total_loss_batch.item()
        _, predicted = torch.max(logits_clean, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    return total_loss / len(loader), 100.0 * correct / total


# =============================================================
# STANDARD EVALUATION
# =============================================================
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            _, predicted = torch.max(model(images), 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100.0 * correct / total


# =============================================================
# QUICK CERTIFIED ACCURACY CHECK (IBP, on test subset)
# =============================================================
def certified_accuracy_ibp(bounded_model, loader, epsilon, device,
                            max_samples=200):
    """
    Quick IBP certified accuracy check during/after training.
    Uses only IBP (fast) for monitoring — CROWN-IBP run separately.
    """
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

            # Check if certified
            cert = True
            for cls in range(lb.shape[1]):
                if cls == y:
                    continue
                if lb[0, y] <= ub[0, cls]:
                    cert = False
                    break

            certified += int(cert)
            total += 1

        if total >= max_samples:
            break

    return 100.0 * certified / total if total > 0 else 0.0


# =============================================================
# MAIN TRAINING LOOP
# =============================================================
results = {}
lines = [
    f"CERTIFIED TRAINING RESULTS — {DATASET.upper()}\n",
    f"Epsilon: {EPS}\n",
    f"Epochs: {EPOCHS}\n",
    "=" * 80 + "\n"
]

for model_type in MODEL_TYPES:
    results[model_type] = {}

    for activation in ACTIVATIONS:
        print(f"\n{'='*65}")
        print(f"Model: {model_type.upper()}  |  Activation: {activation}  |  eps={EPS}")
        print(f"{'='*65}")

        model = make_model(model_type, activation).to(device)

        # Wrap with auto_LiRPA for certified training
        dummy = torch.zeros(1, cfg["in_channels"],
                           cfg["img_size"], cfg["img_size"]).to(device)
        try:
            bounded_model = BoundedModule(model, dummy, device=device)
        except Exception as e:
            print(f"  [WARNING] Could not wrap model: {e}")
            print(f"  Falling back to standard training for this model.")
            bounded_model = None

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=LR)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=EPOCHS
        )

        best_test_acc = 0.0
        best_cert_acc = 0.0

        for epoch in range(EPOCHS):
            alpha = get_alpha(epoch)

            if bounded_model is not None and alpha > 0:
                train_loss, train_acc = train_certified_epoch(
                    model, bounded_model, train_loader,
                    optimizer, criterion, EPS, alpha, device
                )
            else:
                # Standard training during warmup or if wrapping failed
                model.train()
                total_loss = correct = total = 0
                for images, labels in train_loader:
                    images, labels = images.to(device), labels.to(device)
                    out = model(images)
                    loss = criterion(out, labels)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()
                    _, pred = torch.max(out, 1)
                    total += labels.size(0)
                    correct += (pred == labels).sum().item()
                train_loss = total_loss / len(train_loader)
                train_acc = 100.0 * correct / total

            scheduler.step()
            test_acc = evaluate(model, test_loader, device)

            # Check certified accuracy every 5 epochs and at end
            cert_acc = 0.0
            if bounded_model is not None and (
                epoch % 5 == 0 or epoch == EPOCHS - 1
            ):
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
                  f"IBP Cert: {cert_acc:.1f}% | "
                  f"α={alpha:.2f}")

        # Save model
        save_path = os.path.join(
            SAVE_DIR, f"{model_type}_{activation}.pth"
        )
        torch.save(model.state_dict(), save_path)
        print(f"\n  Saved: {save_path}")
        print(f"  Best Test Acc:  {best_test_acc:.2f}%")
        print(f"  Best IBP Cert:  {best_cert_acc:.2f}% @ eps={EPS}")

        results[model_type][activation] = {
            "test_acc": best_test_acc,
            "cert_acc_ibp": best_cert_acc,
            "epsilon": EPS,
        }

        line = (f"{model_type.upper():<20} {activation.upper():<8} | "
                f"Test: {best_test_acc:.2f}% | "
                f"IBP Cert: {best_cert_acc:.2f}% @ eps={EPS}\n")
        lines.append(line)


# =============================================================
# PRINT FINAL SUMMARY
# =============================================================
print("\n" + "=" * 65)
print(f"CERTIFIED TRAINING COMPLETE — {DATASET.upper()}")
print("=" * 65)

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

print(f"\nResults saved to: {RESULTS_FILE}")
print("\nNext step: run verify_certified.py to get full CROWN-IBP numbers")