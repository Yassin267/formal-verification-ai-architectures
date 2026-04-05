"""
pneumonia_demo.py
=================
Formal Certificate Demonstration — PneumoniaMNIST
==================================================
Takes chest X-ray patches from the PneumoniaMNIST test set,
runs certified TokenMLP, and outputs a formal safety certificate.

This demonstrates the practical application of formal verification
to real medical AI — showing that classification decisions can be
mathematically proven robust to imaging perturbations.

Usage:
    python pneumonia_demo.py --eps 0.1 --num_samples 5
    python pneumonia_demo.py --eps 0.1 --num_samples 10 --activation silu

Environment: venv_lirpa
"""

import os
import time
import argparse
import torch
import torch.nn as nn

from medmnist import PneumoniaMNIST
from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.perturbations import PerturbationLpNorm

from models.models.token_mlp import TokenMLP

parser = argparse.ArgumentParser()
parser.add_argument("--eps",        type=float, default=0.1)
parser.add_argument("--num_samples",type=int,   default=5)
parser.add_argument("--activation", type=str,   default="silu",
                    choices=["relu", "gelu", "silu"])
args = parser.parse_args()

EPS        = args.eps
N_SAMPLES  = args.num_samples
ACTIVATION = args.activation
SAVE_DIR   = "saved_models_pneumonia"

CLASS_NAMES = {0: "NORMAL", 1: "PNEUMONIA"}

device = torch.device("cpu")

# =============================================================
# LOAD MODEL
# =============================================================
model = TokenMLP(
    img_size=28, patch_size=7, in_channels=1, num_classes=2,
    token_dim=32, hidden_dim=64, activation_name=ACTIVATION
).to(device)

model_path = os.path.join(
    SAVE_DIR, f"certified_token_mlp_{ACTIVATION}.pth"
)

if not os.path.exists(model_path):
    print(f"ERROR: Model not found at {model_path}")
    print("Run pneumonia_certified_train.py first.")
    exit(1)

model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()
print(f"Loaded: certified_token_mlp_{ACTIVATION}.pth")

# Wrap with auto_LiRPA
dummy         = torch.zeros(1, 1, 28, 28)
bounded_model = BoundedModule(model, dummy, device=device)
ptb           = PerturbationLpNorm(norm=float("inf"), eps=EPS)

# =============================================================
# LOAD DATA
# =============================================================
dataset = PneumoniaMNIST(split="test", download=True, size=28)
imgs    = torch.tensor(dataset.imgs,   dtype=torch.float32) / 255.0
labels  = torch.tensor(dataset.labels.squeeze(), dtype=torch.long)
imgs    = imgs.unsqueeze(1)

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

def get_confidence(logits):
    probs = torch.softmax(logits, dim=1)
    return probs[0, logits.argmax(1).item()].item() * 100

# =============================================================
# DEMO
# =============================================================
print(f"\n{'='*65}")
print(f"FORMAL CERTIFICATE DEMONSTRATION")
print(f"Model:      TokenMLP ({ACTIVATION.upper()} activation)")
print(f"Task:       Chest X-ray Classification — Normal vs Pneumonia")
print(f"Dataset:    PneumoniaMNIST (real clinical chest X-ray patches)")
print(f"Epsilon:    {EPS} (L∞ perturbation budget)")
print(f"Verifier:   CROWN-IBP (auto_LiRPA)")
print(f"{'='*65}\n")

print("What this demonstrates:")
print("For each correctly classified chest X-ray patch, we formally")
print("prove that NO perturbation within the epsilon budget can change")
print("the model's classification decision. This is a mathematical")
print("guarantee — not a statistical estimate.\n")

certified_count = 0
total_count     = 0
sample_count    = 0

for i in range(len(imgs)):
    if sample_count >= N_SAMPLES:
        break

    x = imgs[i:i+1].to(device)
    y = labels[i].item()

    # Clean prediction
    with torch.no_grad():
        logits = model(x)
        pred   = logits.argmax(1).item()
        conf   = get_confidence(logits)

    # Only demonstrate on correctly classified samples
    if pred != y:
        continue

    sample_count += 1
    total_count  += 1

    # Run CROWN-IBP verification
    x_bounded = BoundedTensor(x, ptb)
    t0 = time.time()
    lb, ub = bounded_model.compute_bounds(x=(x_bounded,), method="CROWN-IBP")
    t_verify = time.time() - t0

    certified = certified_from_bounds(lb, ub, pred)
    certified_count += int(certified)

    # Certificate output
    print(f"{'─'*65}")
    print(f"Sample {sample_count}  |  True Label: {CLASS_NAMES[y]}")
    print(f"{'─'*65}")
    print(f"  Prediction:     {CLASS_NAMES[pred]} (confidence: {conf:.1f}%)")
    print(f"  Perturbation:   L∞ ball, ε = {EPS}")
    print(f"  Verified in:    {t_verify:.4f} seconds")
    print()

    if certified:
        print(f"  ╔══════════════════════════════════════════════════════╗")
        print(f"  ║  ✓  FORMAL CERTIFICATE ISSUED                       ║")
        print(f"  ║                                                      ║")
        print(f"  ║  This chest X-ray patch is classified as:            ║")
        print(f"  ║                                                      ║")
        print(f"  ║      {CLASS_NAMES[pred]:<48} ║")
        print(f"  ║                                                      ║")
        print(f"  ║  This decision is MATHEMATICALLY PROVEN to be        ║")
        print(f"  ║  robust against any imaging perturbation within      ║")
        print(f"  ║  ε = {EPS} (L∞ norm).                              ║")
        print(f"  ║                                                      ║")
        print(f"  ║  No scanner noise, compression artifact, or          ║")
        print(f"  ║  calibration difference within this bound can        ║")
        print(f"  ║  alter this classification.                          ║")
        print(f"  ║                                                      ║")
        print(f"  ║  Verification method: CROWN-IBP (auto_LiRPA)        ║")
        print(f"  ╚══════════════════════════════════════════════════════╝")
    else:
        print(f"  ┌──────────────────────────────────────────────────────┐")
        print(f"  │  ✗  CERTIFICATE NOT ISSUED                          │")
        print(f"  │                                                      │")
        print(f"  │  Classification: {CLASS_NAMES[pred]:<36} │")
        print(f"  │  The verifier could not confirm robustness at        │")
        print(f"  │  ε = {EPS}. Bounds are too loose for certification. │")
        print(f"  │  Consider reducing epsilon or resubmitting image.    │")
        print(f"  └──────────────────────────────────────────────────────┘")
    print()

# =============================================================
# SUMMARY
# =============================================================
print(f"{'='*65}")
print(f"DEMONSTRATION SUMMARY")
print(f"{'='*65}")
print(f"  Samples demonstrated:  {sample_count}")
print(f"  Certificates issued:   {certified_count}/{sample_count} "
      f"= {100*certified_count/max(1,sample_count):.1f}%")
print(f"  Perturbation budget:   ε = {EPS} (L∞)")
print(f"  Activation:            {ACTIVATION.upper()}")
print()
print(f"  Clinical interpretation:")
print(f"  For {100*certified_count/max(1,sample_count):.0f}% of correctly classified patches,")
print(f"  the classification decision is formally proven robust")
print(f"  to imaging noise, scanner calibration differences,")
print(f"  and compression artifacts within ε = {EPS}.")
print()
print(f"  This provides stronger safety evidence than empirical")
print(f"  testing alone — a mathematical proof, not a statistical")
print(f"  estimate — directly relevant to FDA AI device guidelines")
print(f"  and EU AI Act compliance requirements.")
print(f"{'='*65}")