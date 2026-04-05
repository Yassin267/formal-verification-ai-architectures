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
# ARGUMENTS
# =============================================================
parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, default="mnist",
                    choices=["mnist", "fashion_mnist"])
parser.add_argument("--eps", type=float, default=None,
                    help="Target epsilon (default depends on dataset)")
parser.add_argument("--epochs", type=int, default=40,
                    help="Training epochs (default 40 — more than v1)")
parser.add_argument("--models", type=str, default="all",
                    help="Models to train: all, mlp, token_mlp, transformer_ffn")
parser.add_argument("--activations", type=str, default="all",
                    help="Activations: all, relu, gelu, silu")
args = parser.parse_args()

DATASET = args.dataset
EPOCHS  = args.epochs

# Parse model/activation filters
if args.models == "all":
    MODEL_TYPES = ["mlp", "token_mlp", "transformer_ffn"]
else:
    MODEL_TYPES = [m.strip() for m in args.models.split(",")]

if args.activations == "all":
    ACTIVATIONS = ["relu", "gelu", "silu"]
else:
    ACTIVATIONS = [a.strip() for a in args.activations.split(",")]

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
    # Uncomment for CIFAR-10:
    # "cifar10": {
    #     "img_size": 32, "in_channels": 3, "num_classes": 10,
    #     "eps_default": 0.031,  # 8/255 standard benchmark
    #     "train_size": 50000, "test_size": 10000,
    #     "dataset_class": datasets.CIFAR10,
    #     "transform": transforms.Compose([
    #         transforms.ToTensor(),
    #         transforms.Normalize((0.4914, 0.4822, 0.4465),
    #                              (0.2023, 0.1994, 0.2010)),
    #     ]),
    # },
}

cfg = DATASET_CONFIGS[DATASET]
EPS = args.eps if args.eps is not None else cfg["eps_default"]

# Training hyperparameters
BATCH_SIZE = 256        # larger batch for full dataset
LR         = 0.001
ALPHA_FINAL = 0.5       # final IBP loss weight

# Epsilon scheduling parameters
EPS_WARMUP_START  = 10  # epoch to start epsilon warmup
EPS_WARMUP_END    = 30  # epoch to reach full epsilon
ALPHA_WARMUP_START = 10 # epoch to start alpha warmup
ALPHA_WARMUP_END   = 35 # epoch to reach full alpha

SAVE_DIR     = f"saved_models_certified_v2/{DATASET}"
RESULTS_FILE = f"results_certified_v2_{DATASET}.txt"
os.makedirs(SAVE_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"\n{'='*65}")
print(f"Certified Training v2 (with epsilon scheduling)")
print(f"Dataset:  {DATASET.upper()}")
print(f"Target epsilon: {EPS}")
print(f"Epochs:   {EPOCHS}")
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
    batch_size=BATCH_SIZE, shuffle=True, num_workers=0
)
test_loader = DataLoader(
    Subset(test_full, list(range(cfg["test_size"]))),
    batch_size=256, shuffle=False, num_workers=0
)


# =============================================================
# EPSILON AND ALPHA SCHEDULES
# =============================================================
def get_train_epsilon(epoch):
    """
    Epsilon warmup schedule.
    Starts at 0, linearly increases to target EPS.
    This is the key technique from CROWN-IBP paper.
    Prevents IBP bounds from being too loose early in training.
    """
    if epoch < EPS_WARMUP_START:
        return 0.0
    if epoch >= EPS_WARMUP_END:
        return EPS
    progress = (epoch - EPS_WARMUP_START) / (EPS_WARMUP_END - EPS_WARMUP_START)
    return EPS * progress


def get_alpha(epoch):
    """
    Alpha schedule: IBP loss weight.
    Increases from 0 to ALPHA_FINAL alongside epsilon warmup.
    """
    if epoch < ALPHA_WARMUP_START:
        return 0.0
    if epoch >= ALPHA_WARMUP_END:
        return ALPHA_FINAL
    progress = (epoch - ALPHA_WARMUP_START) / (ALPHA_WARMUP_END - ALPHA_WARMUP_START)
    return ALPHA_FINAL * progress


# =============================================================
# MODEL FACTORY
# =============================================================
def make_model(model_type, activation):
    img_size  = cfg["img_size"]
    in_ch     = cfg["in_channels"]
    num_cls   = cfg["num_classes"]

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
                          criterion, train_eps, alpha, device):
    model.train()
    total_loss = correct = total = 0

    # Only use IBP if epsilon > 0
    use_ibp = (train_eps > 0 and alpha > 0 and bounded_model is not None)
    ptb = PerturbationLpNorm(norm=float("inf"), eps=train_eps) if use_ibp else None

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        logits_clean = model(images)
        loss_clean   = criterion(logits_clean, labels)

        if use_ibp:
            x_bounded = BoundedTensor(images, ptb)
            lb, ub    = bounded_model.compute_bounds(x=(x_bounded,), method="IBP")

            # Worst-case logits for certified loss
            worst_case = ub.clone()
            for b in range(images.size(0)):
                worst_case[b, labels[b]] = lb[b, labels[b]]

            loss_ibp  = criterion(worst_case, labels)
            loss_total = (1 - alpha) * loss_clean + alpha * loss_ibp
        else:
            loss_total = loss_clean

        optimizer.zero_grad()
        loss_total.backward()

        # Gradient clipping for stability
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
            lb, ub = bounded_model.compute_bounds(x=(x_bounded,), method="IBP")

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
    f"CERTIFIED TRAINING V2 — {DATASET.upper()}\n",
    f"Epsilon: {EPS}  |  Epochs: {EPOCHS}\n",
    f"Epsilon schedule: warmup from epoch {EPS_WARMUP_START} to {EPS_WARMUP_END}\n",
    "=" * 80 + "\n"
]

for model_type in MODEL_TYPES:
    results[model_type] = {}

    for activation in ACTIVATIONS:
        print(f"\n{'='*65}")
        print(f"Model: {model_type.upper()}  |  Activation: {activation}  |  eps={EPS}")
        print(f"{'='*65}")

        model = make_model(model_type, activation).to(device)

        dummy = torch.zeros(
            1, cfg["in_channels"], cfg["img_size"], cfg["img_size"]
        ).to(device)

        try:
            bounded_model = BoundedModule(model, dummy, device=device)
            print(f"  auto_LiRPA: model wrapped successfully")
        except Exception as e:
            print(f"  auto_LiRPA: fallback to standard training ({e})")
            bounded_model = None

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=LR)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

        best_test_acc  = 0.0
        best_cert_acc  = 0.0

        for epoch in range(EPOCHS):
            train_eps = get_train_epsilon(epoch)
            alpha     = get_alpha(epoch)

            train_loss, train_acc = train_certified_epoch(
                model, bounded_model, train_loader,
                optimizer, criterion, train_eps, alpha, device
            )
            scheduler.step()

            test_acc  = evaluate(model, test_loader, device)

            # Check certified accuracy every 5 epochs and at end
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
                  f"IBP@{EPS}: {cert_acc:.1f}% | "
                  f"ε_train={train_eps:.4f} α={alpha:.2f}")

        # Save
        save_path = os.path.join(SAVE_DIR, f"{model_type}_{activation}.pth")
        torch.save(model.state_dict(), save_path)
        print(f"\n  Saved: {save_path}")
        print(f"  Best Test:      {best_test_acc:.2f}%")
        print(f"  Best IBP Cert:  {best_cert_acc:.2f}% @ eps={EPS}")

        results[model_type][activation] = {
            "test_acc":     best_test_acc,
            "cert_acc_ibp": best_cert_acc,
            "epsilon":      EPS,
        }

        line = (f"{model_type.upper():<20} {activation.upper():<8} | "
                f"Test: {best_test_acc:.2f}% | "
                f"IBP Cert: {best_cert_acc:.2f}% @ eps={EPS}\n")
        lines.append(line)


# =============================================================
# SUMMARY
# =============================================================
print(f"\n{'='*65}")
print(f"CERTIFIED TRAINING V2 COMPLETE — {DATASET.upper()}")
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

print(f"\nResults saved to: {RESULTS_FILE}")
print(f"Next: run verify_certified.py pointing at saved_models_certified_v2/")