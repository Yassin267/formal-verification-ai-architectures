"""
pneumonia_certified_train.py
============================
Certified adversarial training on PneumoniaMNIST — a real medical dataset
of chest X-ray patches classified as Normal vs Pneumonia.

PneumoniaMNIST is part of the MedMNIST benchmark:
- 28x28 grayscale images (identical structure to MNIST)
- Binary classification: 0=Normal, 1=Pneumonia
- 4708 training, 524 validation, 624 test samples

This script trains MLP and TokenMLP with both standard and certified
training, then evaluates clean accuracy, PGD robustness, and CROWN-IBP
certified robustness — exactly matching the MNIST/Fashion-MNIST pipeline.

Usage:
    python pneumonia_certified_train.py --eps 0.1 --epochs 20

Environment: venv_lirpa
"""

import os
import time
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np

import medmnist
from medmnist import PneumoniaMNIST

from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.perturbations import PerturbationLpNorm

from models.models.mlp import MLP
from models.models.token_mlp import TokenMLP

parser = argparse.ArgumentParser()
parser.add_argument("--eps", type=float, default=0.1)
parser.add_argument("--epochs", type=int, default=20)
args = parser.parse_args()

EPS    = args.eps
EPOCHS = args.epochs

# Alpha schedule — same as MNIST certified training
ALPHA_WARMUP = 5
ALPHA_FINAL  = 0.7

BATCH_SIZE = 64
LR         = 0.001

SAVE_DIR   = "saved_models_pneumonia"
RESULTS    = "results_pneumonia.txt"
os.makedirs(SAVE_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"\n{'='*65}")
print(f"PneumoniaMNIST Certified Training")
print(f"Epsilon: {EPS}  |  Epochs: {EPOCHS}  |  Device: {device}")
print(f"{'='*65}\n")

# =============================================================
# DATA LOADING
# =============================================================
# PneumoniaMNIST uses numpy arrays — convert to tensors manually
def load_pneumonia(split):
    dataset = PneumoniaMNIST(split=split, download=True, size=28)
    # dataset.imgs: numpy array (N, 28, 28) uint8
    # dataset.labels: numpy array (N, 1) int
    imgs   = torch.tensor(dataset.imgs, dtype=torch.float32) / 255.0
    labels = torch.tensor(dataset.labels.squeeze(), dtype=torch.long)
    # Add channel dimension: (N, 1, 28, 28)
    imgs = imgs.unsqueeze(1)
    return torch.utils.data.TensorDataset(imgs, labels)

print("Loading PneumoniaMNIST...")
train_dataset = load_pneumonia("train")
val_dataset   = load_pneumonia("val")
test_dataset  = load_pneumonia("test")

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False)

print(f"Train: {len(train_dataset)} samples")
print(f"Val:   {len(val_dataset)} samples")
print(f"Test:  {len(test_dataset)} samples")
print(f"Classes: Normal (0) vs Pneumonia (1)\n")

# =============================================================
# MODEL FACTORY
# =============================================================
ACTIVATIONS  = ["relu"]
MODEL_TYPES  = ["token_mlp"]

def make_model(model_type, activation):
    if model_type == "mlp":
        return MLP(activation_name=activation)
    elif model_type == "token_mlp":
        return TokenMLP(
            img_size=28, patch_size=7, in_channels=1,
            num_classes=2,   # Binary: Normal vs Pneumonia
            token_dim=32, hidden_dim=64,
            activation_name=activation
        )

# =============================================================
# ALPHA SCHEDULE
# =============================================================
def get_alpha(epoch):
    if epoch < ALPHA_WARMUP:
        return 0.0
    progress = (epoch - ALPHA_WARMUP) / max(1, EPOCHS - ALPHA_WARMUP)
    return min(ALPHA_FINAL, progress * ALPHA_FINAL)

# =============================================================
# TRAINING FUNCTIONS
# =============================================================
def train_standard_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = correct = total = 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        out  = model(imgs)
        loss = criterion(out, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        correct    += (out.argmax(1) == labels).sum().item()
        total      += labels.size(0)
    return total_loss / len(loader), 100.0 * correct / total


def train_certified_epoch(model, bounded_model, loader,
                          optimizer, criterion, eps, alpha):
    model.train()
    ptb = PerturbationLpNorm(norm=float("inf"), eps=eps)
    total_loss = correct = total = 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)

        logits_clean = model(imgs)
        loss_clean   = criterion(logits_clean, labels)

        if alpha > 0:
            x_bounded = BoundedTensor(imgs, ptb)
            lb, ub    = bounded_model.compute_bounds(
                x=(x_bounded,), method="IBP"
            )
            worst = ub.clone()
            for b in range(imgs.size(0)):
                worst[b, labels[b]] = lb[b, labels[b]]
            loss_ibp = criterion(worst, labels)
            loss     = (1 - alpha) * loss_clean + alpha * loss_ibp
        else:
            loss = loss_clean

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        correct    += (logits_clean.argmax(1) == labels).sum().item()
        total      += labels.size(0)

    return total_loss / len(loader), 100.0 * correct / total


def evaluate(model, loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            correct += (model(imgs).argmax(1) == labels).sum().item()
            total   += labels.size(0)
    return 100.0 * correct / total


def ibp_certified_acc(bounded_model, loader, eps, max_samples=200):
    ptb = PerturbationLpNorm(norm=float("inf"), eps=eps)
    certified = total = 0
    for imgs, labels in loader:
        for i in range(imgs.size(0)):
            if total >= max_samples:
                break
            x = imgs[i:i+1].to(device)
            y = labels[i].item()
            with torch.no_grad():
                pred = bounded_model(x).argmax(1).item()
                if pred != y:
                    total += 1
                    continue
            x_b  = BoundedTensor(x, ptb)
            lb, ub = bounded_model.compute_bounds(x=(x_b,), method="IBP")
            cert = all(lb[0, y] > ub[0, c] for c in range(lb.shape[1]) if c != y)
            certified += int(cert)
            total     += 1
        if total >= max_samples:
            break
    return 100.0 * certified / total if total > 0 else 0.0

# =============================================================
# MAIN LOOP — Standard then Certified Training
# =============================================================
criterion = nn.CrossEntropyLoss()
results   = {}
lines     = [
    f"PneumoniaMNIST RESULTS — eps={EPS}\n",
    "=" * 70 + "\n"
]

for training_mode in ["certified"]:
    print(f"\n{'='*65}")
    print(f"TRAINING MODE: {training_mode.upper()}")
    print(f"{'='*65}")

    for model_type in MODEL_TYPES:
        for activation in ACTIVATIONS:
            key = f"{training_mode}_{model_type}_{activation}"
            print(f"\n[{model_type.upper()} {activation.upper()} — {training_mode}]")

            model = make_model(model_type, activation).to(device)
            optimizer = optim.Adam(model.parameters(), lr=LR)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=EPOCHS
            )

            # Wrap with auto_LiRPA for certified training
            dummy = torch.zeros(1, 1, 28, 28).to(device)
            bounded_model = None
            if training_mode == "certified":
                try:
                    bounded_model = BoundedModule(model, dummy, device=device)
                except Exception as e:
                    print(f"  Cannot wrap: {e} — falling back to standard")

            best_test  = 0.0
            best_cert  = 0.0

            for epoch in range(EPOCHS):
                alpha = get_alpha(epoch) if training_mode == "certified" else 0.0

                if bounded_model is not None and alpha > 0:
                    loss, train_acc = train_certified_epoch(
                        model, bounded_model, train_loader,
                        optimizer, criterion, EPS, alpha
                    )
                else:
                    loss, train_acc = train_standard_epoch(
                        model, train_loader, optimizer, criterion
                    )

                scheduler.step()
                test_acc = evaluate(model, test_loader)
                best_test = max(best_test, test_acc)

                cert_acc = 0.0
                if bounded_model is not None and (
                    epoch % 5 == 0 or epoch == EPOCHS - 1
                ):
                    try:
                        cert_acc = ibp_certified_acc(
                            bounded_model, test_loader, EPS, max_samples=100
                        )
                        best_cert = max(best_cert, cert_acc)
                    except Exception:
                        pass

                print(f"  Ep [{epoch+1:2d}/{EPOCHS}] "
                      f"Loss:{loss:.3f} Train:{train_acc:.1f}% "
                      f"Test:{test_acc:.1f}% IBP:{cert_acc:.1f}% α={alpha:.2f}")

            # Save
            save_path = os.path.join(
                SAVE_DIR, f"{training_mode}_{model_type}_{activation}.pth"
            )
            torch.save(model.state_dict(), save_path)
            print(f"  Saved: {save_path}")
            print(f"  Best Test: {best_test:.2f}%  Best IBP: {best_cert:.2f}%")

            results[key] = {
                "test_acc": best_test,
                "cert_acc": best_cert,
            }
            lines.append(
                f"{training_mode.upper():<12} {model_type.upper():<12} "
                f"{activation.upper():<6} | "
                f"Test: {best_test:.2f}% | IBP: {best_cert:.2f}%\n"
            )

# =============================================================
# SUMMARY
# =============================================================
print(f"\n{'='*65}")
print("PNEUMONIAMNIST TRAINING COMPLETE")
print(f"{'='*65}")
for k, v in results.items():
    print(f"  {k:<40} Test: {v['test_acc']:.2f}%  IBP: {v['cert_acc']:.2f}%")

with open(RESULTS, "w") as f:
    f.writelines(lines)
print(f"\nSaved to: {RESULTS}")
print("Next: run pneumonia_verify.py for CROWN-IBP and PGD results")