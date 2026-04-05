"""
verify_certified.py
===================
Runs CROWN-IBP verification on certified-trained models.
Compares results against standard-trained models at same epsilon.

Usage:
    python verify_certified.py --dataset mnist --eps 0.1 --samples 50
    python verify_certified.py --dataset fashion_mnist --eps 0.05 --samples 50

Environment: venv_lirpa
"""

import os
import time
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.perturbations import PerturbationLpNorm

from models.models.mlp import MLP
from models.models.transformer_ffn_verifiable import TinyTransformerFFN
from models.models.token_mlp import TokenMLP

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, default="mnist",
                    choices=["mnist", "fashion_mnist"])
parser.add_argument("--eps", type=float, default=0.1)
parser.add_argument("--samples", type=int, default=50)
args = parser.parse_args()

DATASET   = args.dataset
EPS       = args.eps
N_SAMPLES = args.samples

DATASET_CONFIGS = {
    "mnist":         { "class": datasets.MNIST,        "img_size": 28, "in_ch": 1, "n_cls": 10 },
    "fashion_mnist": { "class": datasets.FashionMNIST, "img_size": 28, "in_ch": 1, "n_cls": 10 },
}
cfg = DATASET_CONFIGS[DATASET]

device = torch.device("cpu")

transform = transforms.ToTensor()
test_dataset = cfg["class"](root="./data", train=False, download=True, transform=transform)
test_loader  = DataLoader(test_dataset, batch_size=1, shuffle=False)

ACTIVATIONS  = ["relu", "gelu", "silu"]
MODEL_TYPES  = ["mlp", "token_mlp", "transformer_ffn"]

CERTIFIED_DIR = f"saved_models_certified_v3/fashion_mnist/"
STANDARD_DIR  = f"saved_models/fashion_mnist"


def make_model(model_type, activation):
    if model_type == "mlp":
        return MLP(activation_name=activation)
    elif model_type == "token_mlp":
        return TokenMLP(img_size=cfg["img_size"], patch_size=7,
                        in_channels=cfg["in_ch"], num_classes=cfg["n_cls"],
                        token_dim=32, hidden_dim=64, activation_name=activation)
    elif model_type == "transformer_ffn":
        return TinyTransformerFFN(img_size=cfg["img_size"], patch_size=7,
                                  in_channels=cfg["in_ch"], num_classes=cfg["n_cls"],
                                  embed_dim=64, num_heads=1, depth=1,
                                  mlp_ratio=2.0, activation=activation)


def certified_from_bounds(lb, ub, pred_class):
    for cls in range(lb.shape[1]):
        if cls == pred_class:
            continue
        if lb[0, pred_class] <= ub[0, cls]:
            return False
    return True


def run_verification(model, n_samples, eps):
    """Run IBP + CROWN-IBP verification on n_samples correctly classified."""
    dummy = torch.zeros(1, cfg["in_ch"], cfg["img_size"], cfg["img_size"])
    try:
        bounded = BoundedModule(model, dummy, device=device)
    except Exception as e:
        return None, None, None, None, str(e)

    ptb = PerturbationLpNorm(norm=float("inf"), eps=eps)

    samples = []
    with torch.no_grad():
        for x, y in test_loader:
            if len(samples) >= n_samples:
                break
            pred = model(x).argmax(dim=1).item()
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
    return (100*ibp_cert/n, 100*cibp_cert/n,
            sum(ibp_times)/len(ibp_times),
            sum(cibp_times)/len(cibp_times), None)


print(f"\n{'='*75}")
print(f"CROWN-IBP VERIFICATION OF CERTIFIED-TRAINED MODELS")
print(f"Dataset: {DATASET.upper()}  |  Epsilon: {EPS}  |  Samples: {N_SAMPLES}")
print(f"{'='*75}\n")

results = []

for model_type in MODEL_TYPES:
    for activation in ACTIVATIONS:
        cert_path = os.path.join(CERTIFIED_DIR, f"{model_type}_{activation}.pth")
        std_path  = os.path.join(STANDARD_DIR,  f"{model_type}_{activation}.pth")

        print(f"[{model_type.upper()} {activation.upper()}]")

        # --- Certified-trained model ---
        if os.path.exists(cert_path):
            model = make_model(model_type, activation).to(device)
            try:
                model.load_state_dict(torch.load(cert_path, map_location=device))
                model.eval()
                ibp, cibp, t_ibp, t_cibp, err = run_verification(model, N_SAMPLES, EPS)
                if err:
                    print(f"  Certified model: BLOCKED — {err}")
                    cert_result = ("BLOCKED", "BLOCKED")
                else:
                    print(f"  Certified model:  IBP={ibp:.1f}%  CROWN-IBP={cibp:.1f}%")
                    cert_result = (ibp, cibp)
            except Exception as e:
                print(f"  Certified model: ERROR — {e}")
                cert_result = ("ERROR", "ERROR")
        else:
            print(f"  Certified model: NOT FOUND ({cert_path})")
            cert_result = ("N/A", "N/A")

        # --- Standard-trained model (comparison) ---
        if os.path.exists(std_path):
            model = make_model(model_type, activation).to(device)
            try:
                model.load_state_dict(torch.load(std_path, map_location=device))
                model.eval()
                ibp, cibp, t_ibp, t_cibp, err = run_verification(model, N_SAMPLES, EPS)
                if err:
                    print(f"  Standard model:   BLOCKED — {err}")
                    std_result = ("BLOCKED", "BLOCKED")
                else:
                    print(f"  Standard model:   IBP={ibp:.1f}%  CROWN-IBP={cibp:.1f}%")
                    std_result = (ibp, cibp)
            except Exception as e:
                print(f"  Standard model:  ERROR — {e}")
                std_result = ("ERROR", "ERROR")
        else:
            print(f"  Standard model:  NOT FOUND ({std_path})")
            std_result = ("N/A", "N/A")

        results.append({
            "model": model_type, "activation": activation,
            "cert_ibp": cert_result[0], "cert_cibp": cert_result[1],
            "std_ibp":  std_result[0],  "std_cibp":  std_result[1],
        })
        print()

# Final comparison table
print(f"\n{'='*75}")
print(f"FINAL COMPARISON — Standard vs Certified Training @ eps={EPS}")
print(f"{'='*75}")
print(f"{'Model':<18} {'Act':<6} {'Std IBP':>8} {'Std CROWN':>10} {'Cert IBP':>9} {'Cert CROWN':>11}")
print(f"{'-'*75}")

for r in results:
    def fmt(v):
        return f"{v:.1f}%" if isinstance(v, float) else str(v)
    print(f"{r['model'].upper():<18} {r['activation'].upper():<6} "
          f"{fmt(r['std_ibp']):>8} {fmt(r['std_cibp']):>10} "
          f"{fmt(r['cert_ibp']):>9} {fmt(r['cert_cibp']):>11}")