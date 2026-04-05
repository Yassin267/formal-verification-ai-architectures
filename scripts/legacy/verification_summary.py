print("=" * 120)
print("THESIS VERIFICATION SUMMARY")
print("=" * 120)

# ============================================================
# 1. Clean Accuracy
# ============================================================
print("\nCLEAN TEST ACCURACY")
print("-" * 120)
print(f"{'Model':<18} {'ReLU':<12} {'GELU':<12} {'SiLU':<12}")
print("-" * 120)
print(f"{'MLP':<18} {'89.90%':<12} {'90.00%':<12} {'90.10%':<12}")
print(f"{'TransformerFFN':<18} {'87.30%':<12} {'87.60%':<12} {'86.10%':<12}")
print(f"{'TokenMLP':<18} {'89.70%':<12} {'91.30%':<12} {'89.80%':<12}")

# ============================================================
# 2. FGSM Accuracy
# ============================================================
print("\nFGSM ACCURACY (epsilon = 0.1)")
print("-" * 120)
print(f"{'Model':<18} {'ReLU':<12} {'GELU':<12} {'SiLU':<12}")
print("-" * 120)
print(f"{'MLP':<18} {'9.20%':<12} {'7.80%':<12} {'8.70%':<12}")
print(f"{'TransformerFFN':<18} {'2.90%':<12} {'0.90%':<12} {'2.10%':<12}")
print(f"{'TokenMLP':<18} {'13.00%':<12} {'20.30%':<12} {'14.60%':<12}")

# ============================================================
# 3. Custom IBP Certified Accuracy
# ============================================================
print("\nCUSTOM IBP CERTIFIED ACCURACY")
print("-" * 120)
print(f"{'Model':<18} {'Epsilon':<12} {'ReLU':<12} {'GELU':<12} {'SiLU':<12}")
print("-" * 120)
print(f"{'MLP':<18} {'0.01':<12} {'7.00%':<12} {'3.00%':<12} {'3.00%':<12}")
print(f"{'TokenMLP':<18} {'0.01':<12} {'0.00%':<12} {'0.00%':<12} {'0.00%':<12}")
print(f"{'TokenMLP':<18} {'0.001':<12} {'77.00%':<12} {'81.00%':<12} {'77.00%':<12}")

# ============================================================
# 4. Custom IBP Verification Time (Avg / Sample)
# ============================================================
print("\nCUSTOM IBP VERIFICATION TIME (AVERAGE PER SAMPLE)")
print("-" * 120)
print(f"{'Model':<18} {'Epsilon':<12} {'ReLU':<18} {'GELU':<18} {'SiLU':<18}")
print("-" * 120)
print(f"{'MLP':<18} {'0.01':<12} {'0.001421 s':<18} {'0.001571 s':<18} {'0.001084 s':<18}")
print(f"{'TokenMLP':<18} {'0.001':<12} {'0.003380 s':<18} {'0.003827 s':<18} {'0.003677 s':<18}")

# ============================================================
# 5. Verification Penalty (vs ReLU baseline)
# ============================================================
print("\nVERIFICATION PENALTY (vs ReLU baseline)")
print("-" * 120)
print(f"{'Model':<18} {'Metric':<18} {'GELU vs ReLU':<18} {'SiLU vs ReLU':<18}")
print("-" * 120)
print(f"{'MLP':<18} {'Time Ratio':<18} {'1.11x':<18} {'0.76x':<18}")
print(f"{'TokenMLP':<18} {'Time Ratio':<18} {'1.13x':<18} {'1.09x':<18}")

# ============================================================
# 6. Certified Efficiency (Certified Accuracy / Avg Time per Sample)
# ============================================================
print("\nCERTIFIED EFFICIENCY (Certified Accuracy / Avg Time Per Sample)")
print("-" * 120)
print(f"{'Model':<18} {'Epsilon':<12} {'ReLU':<18} {'GELU':<18} {'SiLU':<18}")
print("-" * 120)

# MLP efficiency
mlp_relu_eff = 7.00 / 0.001421
mlp_gelu_eff = 3.00 / 0.001571
mlp_silu_eff = 3.00 / 0.001084

# TokenMLP efficiency
token_relu_eff = 77.00 / 0.003380
token_gelu_eff = 81.00 / 0.003827
token_silu_eff = 77.00 / 0.003677

print(f"{'MLP':<18} {'0.01':<12} "
      f"{mlp_relu_eff:<18.2f} {mlp_gelu_eff:<18.2f} {mlp_silu_eff:<18.2f}")

print(f"{'TokenMLP':<18} {'0.001':<12} "
      f"{token_relu_eff:<18.2f} {token_gelu_eff:<18.2f} {token_silu_eff:<18.2f}")

# ============================================================
# 7. Notes
# ============================================================
print("\nNOTES")
print("-" * 120)
print("1. TransformerFFN is included as a modern architecture case study for clean accuracy and FGSM,")
print("   but was not directly certified with the custom IBP due to unsupported transformer components.")
print("2. TokenMLP acts as a verification-friendly transformer-inspired surrogate.")
print("3. TokenMLP shows stronger empirical robustness and strong small-radius certification,")
print("   but naive IBP collapses at larger epsilon due to loose interval bounds.")
print("4. GELU improves certified accuracy in TokenMLP, but introduces measurable verification overhead.")
print("5. These results motivate stronger verifiers such as auto_LiRPA (IBP/CROWN) and possibly DeepPoly-style methods.")