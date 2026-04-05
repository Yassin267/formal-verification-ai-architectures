"""
epsilon_stress_test.py
======================
Stress tests certified TokenMLP by gradually increasing epsilon
beyond the training epsilon to find the "safety margin."

Tests the certified model at increasing epsilon values and plots
the degradation curve — showing how gracefully certification degrades.

Usage:
    python epsilon_stress_test.py --dataset mnist --activation relu
    python epsilon_stress_test.py --dataset fashion_mnist --activation relu

Environment: venv_lirpa
"""

import argparse
import torch
import time
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.perturbations import PerturbationLpNorm

from models.models.token_mlp import TokenMLP
from models.models.mlp import MLP

parser = argparse.ArgumentParser()
parser.add_argument("--dataset",    type=str, default="mnist",
                    choices=["mnist", "fashion_mnist"])
parser.add_argument("--activation", type=str, default="relu",
                    choices=["relu", "gelu", "silu"])
parser.add_argument("--samples",    type=int, default=100)
args = parser.parse_args()

DATASET    = args.dataset
ACTIVATION = args.activation
N_SAMPLES  = args.samples

# Epsilon values to test — start below training eps, go well above
if DATASET == "mnist":
    TRAIN_EPS = 0.1
    EPS_VALUES = [0.01, 0.05, 0.08, 0.1, 0.12, 0.15, 0.18, 0.2, 0.25, 0.3]
else:
    TRAIN_EPS = 0.05
    EPS_VALUES = [0.01, 0.02, 0.03, 0.05, 0.07, 0.08, 0.1, 0.12, 0.15, 0.2]

device = torch.device("cpu")

print(f"\n{'='*65}")
print(f"EPSILON STRESS TEST — Robustness-Accuracy Frontier")
print(f"Dataset: {DATASET.upper()} | Activation: {ACTIVATION.upper()}")
print(f"Training epsilon: {TRAIN_EPS}")
print(f"Test epsilons: {EPS_VALUES}")
print(f"Samples: {N_SAMPLES}")
print(f"{'='*65}\n")

# =============================================================
# LOAD DATA
# =============================================================
transform     = transforms.ToTensor()
dataset_class = datasets.MNIST if DATASET == "mnist" else datasets.FashionMNIST
test_dataset  = dataset_class(root="./data", train=False,
                               download=True, transform=transform)
test_loader   = DataLoader(test_dataset, batch_size=1, shuffle=False)

# =============================================================
# CERTIFICATION HELPER
# =============================================================
def certified_from_bounds(lb, ub, pred_class):
    for cls in range(lb.shape[1]):
        if cls == pred_class:
            continue
        if lb[0, pred_class] <= ub[0, cls]:
            return False
    return True

def run_crown_ibp_at_eps(model, bounded_model, samples, eps):
    ptb = PerturbationLpNorm(norm=float("inf"), eps=eps)
    certified = 0
    for x, true_label, pred_label in samples:
        x_b = BoundedTensor(x, ptb)
        lb, ub = bounded_model.compute_bounds(x=(x_b,), method="CROWN-IBP")
        certified += int(certified_from_bounds(lb, ub, pred_label))
    return 100.0 * certified / len(samples)

# =============================================================
# COLLECT SAMPLES ONCE
# =============================================================
def collect_samples(model, loader, n):
    samples = []
    with torch.no_grad():
        for x, y in loader:
            if len(samples) >= n:
                break
            pred = model(x).argmax(1).item()
            if pred == y.item():
                samples.append((x, y.item(), pred))
    return samples

# =============================================================
# RUN STRESS TEST FOR BOTH MODELS
# =============================================================
models_to_test = [
    ("TokenMLP", TokenMLP(img_size=28, patch_size=7, in_channels=1,
                          num_classes=10, token_dim=32, hidden_dim=64,
                          activation_name=ACTIVATION),
     f"saved_models_certified/{DATASET}/token_mlp_{ACTIVATION}.pth"),
    ("MLP",      MLP(activation_name=ACTIVATION),
     f"saved_models_certified/{DATASET}/mlp_{ACTIVATION}.pth"),
]

all_results = {}

for model_name, model, model_path in models_to_test:
    print(f"\n{'─'*65}")
    print(f"Model: {model_name} ({ACTIVATION.upper()}) — Certified Trained")
    print(f"{'─'*65}")

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # Clean accuracy
    correct = total = 0
    with torch.no_grad():
        for x, y in test_loader:
            pred = model(x).argmax(1).item()
            correct += int(pred == y.item())
            total += 1
            if total >= 1000:
                break
    clean_acc = 100.0 * correct / total
    print(f"Clean accuracy: {clean_acc:.1f}%")

    # Wrap with auto_LiRPA
    dummy = torch.zeros(1, 1, 28, 28)
    bounded_model = BoundedModule(model, dummy, device=device)

    # Collect correctly classified samples at training epsilon
    samples = collect_samples(model, test_loader, N_SAMPLES)
    print(f"Collected {len(samples)} correctly classified samples\n")

    results = {"clean_acc": clean_acc, "eps_results": {}}

    print(f"  {'Epsilon':>10} {'CROWN-IBP':>12} {'vs Train eps':>14}")
    print(f"  {'─'*40}")

    for eps in EPS_VALUES:
        t0   = time.time()
        cert = run_crown_ibp_at_eps(model, bounded_model, samples, eps)
        elapsed = time.time() - t0

        marker = " ← training eps" if eps == TRAIN_EPS else ""
        marker = " ← ABOVE training eps" if eps > TRAIN_EPS and marker == "" else marker

        print(f"  eps={eps:<8.3f} | CROWN-IBP: {cert:6.1f}%{marker}")
        results["eps_results"][eps] = cert

        # Early stop if certification drops to 0
        if cert == 0.0 and eps > TRAIN_EPS:
            print(f"  → Certification collapsed at eps={eps}")
            for remaining_eps in EPS_VALUES[EPS_VALUES.index(eps)+1:]:
                results["eps_results"][remaining_eps] = 0.0
                print(f"  eps={remaining_eps:<8.3f} | CROWN-IBP:    0.0% (skipped)")
            break

    all_results[model_name] = results

# =============================================================
# FINAL COMPARISON TABLE
# =============================================================
print(f"\n{'='*65}")
print(f"EPSILON STRESS TEST RESULTS — {DATASET.upper()}")
print(f"Certified Training | Activation: {ACTIVATION.upper()}")
print(f"{'='*65}")
print(f"\n{'Epsilon':>10} | {'TokenMLP CROWN-IBP':>20} | {'MLP CROWN-IBP':>15}")
print(f"{'─'*55}")

for eps in EPS_VALUES:
    token_cert = all_results.get("TokenMLP", {}).get("eps_results", {}).get(eps, "N/A")
    mlp_cert   = all_results.get("MLP",      {}).get("eps_results", {}).get(eps, "N/A")

    def fmt(v):
        return f"{v:.1f}%" if isinstance(v, float) else str(v)

    marker = " ← train" if eps == TRAIN_EPS else ""
    print(f"  {eps:<8.3f} | {fmt(token_cert):>18} | {fmt(mlp_cert):>13}{marker}")

print(f"\nClean Accuracy:")
for name, res in all_results.items():
    print(f"  {name}: {res['clean_acc']:.1f}%")

print(f"\nKey Finding:")
token_at_train = all_results.get("TokenMLP", {}).get("eps_results", {}).get(TRAIN_EPS, 0)
mlp_at_train   = all_results.get("MLP",      {}).get("eps_results", {}).get(TRAIN_EPS, 0)
print(f"  At training epsilon ({TRAIN_EPS}):")
print(f"    TokenMLP: {token_at_train:.1f}%  |  MLP: {mlp_at_train:.1f}%")

# Find where each model drops below 50%
for name, res in all_results.items():
    for eps, cert in sorted(res["eps_results"].items()):
        if cert < 50.0:
            print(f"  {name} drops below 50% at eps={eps}")
            break

# Save results
out_file = f"results_stress_test_{DATASET}_{ACTIVATION}.txt"
with open(out_file, "w") as f:
    f.write(f"Epsilon Stress Test — {DATASET.upper()} — {ACTIVATION.upper()}\n")
    f.write(f"Training epsilon: {TRAIN_EPS}\n")
    f.write("="*55 + "\n")
    f.write(f"{'Epsilon':>10} | {'TokenMLP':>12} | {'MLP':>10}\n")
    f.write("─"*40 + "\n")
    for eps in EPS_VALUES:
        t = all_results.get("TokenMLP", {}).get("eps_results", {}).get(eps, "N/A")
        m = all_results.get("MLP",      {}).get("eps_results", {}).get(eps, "N/A")
        def fmt(v): return f"{v:.1f}%" if isinstance(v, float) else str(v)
        f.write(f"  {eps:<8.3f} | {fmt(t):>10} | {fmt(m):>8}\n")

print(f"\nSaved to: {out_file}")