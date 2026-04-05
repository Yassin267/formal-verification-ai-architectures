# Bridging Formal Verification and Modern AI Architectures

**Bachelor Thesis — German University in Cairo**  
**Author:** Yassin Mohamed  
**Supervisor:** Dr. Shereen Moataz Afifi  

---

## Overview

This repository contains the full implementation for the bachelor thesis:  
**"Bridging Formal Verification and Modern AI Architectures"**

The thesis investigates how formal verification methods scale across a controlled progression of neural architectures — from classical MLPs to transformer-inspired surrogates to full transformer-style models. It identifies **TokenMLP** as a verification-friendly architecture that achieves near-perfect certified robustness while preserving transformer-style patch-based processing.

The work extends to a real medical imaging application, demonstrating formally certified pneumonia detection on chest X-ray patches — directly relevant to FDA AI device guidelines and EU AI Act compliance requirements.

---

## Key Findings

| Finding | Result |
|---------|--------|
| TokenMLP ReLU CROWN-IBP (MNIST, standard training, eps=0.001) | **100%** |
| TokenMLP ReLU CROWN-IBP (MNIST, certified training, eps=0.1) | **88%** |
| TokenMLP ReLU CROWN-IBP (Fashion-MNIST, certified training, eps=0.05) | **82%** |
| TokenMLP SiLU CROWN-IBP (PneumoniaMNIST, certified training, eps=0.1) | **100%** |
| TransformerFFN CROWN-IBP at eps=0.1 (certified training) | **0%** |
| Standard training CROWN-IBP at eps=0.1 (all models) | **0%** |
| TokenMLP ReLU PGD robustness (MNIST, certified training, eps=0.1) | **88.6%** |

**Core claim:** TokenMLP is the only architecture in this study that is simultaneously certifiable under standard training at small epsilon, certifiable under certified training at large epsilon, robust to activation function changes, and compatible with verification backends without graph surgery.

---

## Architecture Progression

Three architectures representing increasing structural complexity:

```
MLP → TokenMLP → TransformerFFN
(classical)  (attention-free surrogate)  (full transformer-style)
```

| Architecture | Description | Verification Status |
|-------------|-------------|-------------------|
| **MLP** | Fully connected baseline, 784→128→64→10 | Certifiable at small epsilon |
| **TokenMLP** | Patch-based token processing, no attention | Near-perfect certification |
| **TransformerFFN** | Multi-head attention + FFN, CLS token | Blocked at large epsilon |

---

## Verification Methods

Three verification methods compared across all experiments:

- **IBP** (Interval Bound Propagation) — fast but loose, used as baseline
- **CROWN-IBP** — tighter linear relaxation, primary verification method
- **Forward-mode LiRPA** — tightest bounds, highest computational cost
- **PGD** (Projected Gradient Descent) — empirical robustness under strong attack

---

## Project Structure

```
├── models/
│   └── models/
│       ├── mlp.py                          # MLP with ReLU/GELU/SiLU
│       ├── token_mlp.py                    # TokenMLP — verifier-compatible
│       └── transformer_ffn_verifiable.py   # TransformerFFN — manual attention
│
├── train.py                                # Standard training (MNIST/Fashion-MNIST)
├── certified_train_v3.py                   # Certified adversarial training (IBP loss)
├── verify_certified.py                     # CROWN-IBP verification pipeline
├── pgd_eval.py                             # PGD robustness evaluation
│
├── pneumonia_certified_train.py            # Certified training on PneumoniaMNIST
├── pneumonia_verify_pgd.py                 # Verification + PGD on PneumoniaMNIST
├── pneumonia_demo.py                       # Live formal certificate demonstration
│
├── saved_models/                           # Standard trained checkpoints
│   ├── mnist/
│   └── fashion_mnist/
│
├── saved_models_certified/                 # Certified trained checkpoints (final)
│   ├── mnist/
│   └── fashion_mnist/
│
├── saved_models_pneumonia/                 # PneumoniaMNIST checkpoints
│
├── results/
│   ├── standard/                           # Standard training results
│   ├── certified/                          # Certified training results
│   ├── pgd/                                # PGD evaluation results
│   └── pneumonia/                          # Medical imaging results
│
├── scripts/
│   └── legacy/                             # Early experimental scripts
│
└── alpha-beta-CROWN/                       # auto_LiRPA verification backend
```

---

## Setup

### Requirements

- Python 3.11
- PyTorch 2.1.2
- torchvision 0.16.2
- auto_LiRPA (alpha-beta-CROWN submodule)
- medmnist 3.0.2

### Environments

Two virtual environments are used:

```bash
# Standard training environment
source venv/bin/activate

# Verification environment (includes auto_LiRPA)
source venv_lirpa/bin/activate
pip install medmnist --break-system-packages
```

---

## Running Experiments

### 1. Standard Training

```bash
python train.py --dataset mnist
python train.py --dataset fashion_mnist
```

### 2. Certified Adversarial Training

```bash
# MNIST — certified training with IBP loss
python certified_train_v3.py --dataset mnist --eps 0.1 --epochs 20

# Fashion-MNIST
python certified_train_v3.py --dataset fashion_mnist --eps 0.05 --epochs 20
```

### 3. CROWN-IBP Verification

```bash
# Verify certified models
python verify_certified.py --dataset mnist --eps 0.1 --samples 50
python verify_certified.py --dataset fashion_mnist --eps 0.05 --samples 50
```

### 4. PGD Evaluation

```bash
python pgd_eval.py --dataset mnist --eps 0.1 --steps 20 --samples 500
python pgd_eval.py --dataset fashion_mnist --eps 0.05 --steps 20 --samples 500
```

### 5. PneumoniaMNIST Medical Demo

```bash
# Train on real chest X-ray data
python pneumonia_certified_train.py --eps 0.1 --epochs 30

# Verify and evaluate
python pneumonia_verify_pgd.py --eps 0.1 --samples 50

# Run live formal certificate demonstration
python pneumonia_demo.py --eps 0.1 --num_samples 5 --activation silu
```

---

## Complete Results Summary

### Standard Training — MNIST (eps=0.001 for TokenMLP, eps=0.01 for MLP)

| Model | Activation | Test Acc | FGSM Acc | IBP | CROWN-IBP |
|-------|-----------|----------|----------|-----|-----------|
| MLP | ReLU | 89.9% | 10.5% | 0% | 64% |
| MLP | GELU | 90.0% | 10.8% | — | BLOCKED |
| MLP | SiLU | 90.1% | 9.7% | 0% | 16% |
| TokenMLP | ReLU | 89.7% | 13.0% | 66% | 100% |
| TokenMLP | GELU | 91.3% | 20.3% | 46% | 98% |
| TokenMLP | SiLU | 89.8% | 14.6% | 50% | 100% |
| TransformerFFN | ReLU | 84.0% | 4.9% | — | BLOCKED* |
| TransformerFFN | GELU | 84.6% | 0.8% | — | BLOCKED |
| TransformerFFN | SiLU | 83.3% | 1.2% | — | BLOCKED |

*TransformerFFN was unblocked after manual Q/K/V reimplementation — certifies at eps=0.0000001

### Certified Training — MNIST @ eps=0.1

| Model | Activation | Test Acc | Cert PGD | CROWN-IBP |
|-------|-----------|----------|----------|-----------|
| MLP | ReLU | 94.2% | 77.8% | 52% |
| MLP | GELU | 90.2% | 69.4% | 58% |
| MLP | SiLU | 89.2% | 66.6% | 52% |
| TokenMLP | ReLU | 96.4% | **88.6%** | **88%** |
| TokenMLP | GELU | 85.2% | 66.4% | 62% |
| TokenMLP | SiLU | 85.8% | 62.0% | 62% |
| TransformerFFN | All | ~12% | ~12% | 0% |

### Certified Training — Fashion-MNIST @ eps=0.05

| Model | Activation | Cert PGD | CROWN-IBP |
|-------|-----------|----------|-----------|
| MLP | ReLU | 74.2% | 74% |
| TokenMLP | ReLU | 75.8% | **82%** |
| TokenMLP | GELU | 72.0% | 74% |
| TokenMLP | SiLU | 69.6% | 76% |

### PneumoniaMNIST — Real Medical Chest X-ray Data @ eps=0.1

| Model | Activation | Cert PGD | CROWN-IBP |
|-------|-----------|----------|-----------|
| MLP | ReLU | 56.0% | 76% |
| MLP | GELU | 57.4% | 88% |
| TokenMLP | ReLU | 62.0% | **100%** |
| TokenMLP | GELU | 59.8% | **96%** |
| TokenMLP | SiLU | 61.4% | **100%** |

### Forward-Mode LiRPA (MNIST, ReLU models, eps=0.01/0.001)

| Model | IBP | CROWN-IBP | Forward |
|-------|-----|-----------|---------|
| MLP ReLU | 0% | 64% | **90%** |
| TokenMLP ReLU | 66% | 100% | **100%** |

### 500-Sample CROWN-IBP Expansion (MNIST)

| Model | eps | CROWN-IBP |
|-------|-----|-----------|
| MLP ReLU | 0.01 | 79.6% |
| TokenMLP ReLU | 0.001 | 98.6% |
| TokenMLP SiLU | 0.001 | 97.6% |
| MLP SiLU | 0.01 | 40.0% |

---

## Implementation Contributions

1. **Verifiable TransformerFFN** — replaced `nn.MultiheadAttention` with manual Q/K/V linear projections, eliminating unsupported ONNX operators that blocked auto_LiRPA

2. **Verifier-compatible patchification** — replaced `x.unfold()` with `reshape/permute` across all patch-based models, producing clean computation graphs

3. **GELU approximation study** — identified that exact GELU (`onnx::Erf`) breaks auto_LiRPA; demonstrated `nn.GELU(approximate='tanh')` restores verifiability

4. **Certified adversarial training pipeline** — implemented IBP loss with alpha schedule for all three architectures across two datasets

5. **Medical imaging demonstration** — first formally certified pneumonia detection system on PneumoniaMNIST achieving 100% CROWN-IBP robustness

---

## Citation

If you use this work, please cite:

```
Yassin Mohamed. "Bridging Formal Verification and Modern AI Architectures."
Bachelor Thesis, German University in Cairo, 2025.
```

---

## Related Work

- Shi et al., "Robustness Verification for Transformers," ICLR 2020
- Zhang et al., "Towards Fast and Scalable Certified Robustness with CROWN-IBP," 2020  
- Xu et al., "Automatic Perturbation Analysis for Scalable Certified Robustness," NeurIPS 2020
- Tolstikhin et al., "MLP-Mixer: An All-MLP Architecture for Vision," NeurIPS 2021
- Yang et al., "MedMNIST v2: A Large-Scale Lightweight Benchmark," 2023