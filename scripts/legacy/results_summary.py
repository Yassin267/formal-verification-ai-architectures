print("=" * 140)
print("FINAL THESIS RESULTS SUMMARY")
print("=" * 140)

# ============================================================
# 1. CLEAN TEST ACCURACY (full test set results)
# ============================================================
print("\n1) CLEAN TEST ACCURACY (FULL TEST SET)")
print("-" * 140)
print(f"{'Model':<20} {'ReLU':<12} {'GELU':<12} {'SiLU':<12}")
print("-" * 140)
print(f"{'MLP':<20} {'89.90%':<12} {'90.00%':<12} {'90.10%':<12}")
print(f"{'TransformerFFN':<20} {'87.30%':<12} {'87.60%':<12} {'86.10%':<12}")
print(f"{'TokenMLP':<20} {'89.70%':<12} {'91.30%':<12} {'89.80%':<12}")

# ============================================================
# 2. FGSM ACCURACY
# ============================================================
print("\n2) FGSM ACCURACY (epsilon = 0.1)")
print("-" * 140)
print(f"{'Model':<20} {'ReLU':<12} {'GELU':<12} {'SiLU':<12}")
print("-" * 140)
print(f"{'MLP':<20} {'9.20%':<12} {'7.80%':<12} {'8.70%':<12}")
print(f"{'TransformerFFN':<20} {'2.90%':<12} {'0.90%':<12} {'2.10%':<12}")
print(f"{'TokenMLP':<20} {'13.00%':<12} {'20.30%':<12} {'14.60%':<12}")

# ============================================================
# 3. CUSTOM IBP CERTIFIED ACCURACY
# ============================================================
print("\n3) CUSTOM IBP CERTIFIED ACCURACY")
print("-" * 140)
print(f"{'Model':<20} {'Epsilon':<12} {'ReLU':<12} {'GELU':<12} {'SiLU':<12}")
print("-" * 140)
print(f"{'MLP':<20} {'0.01':<12} {'7.00%':<12} {'3.00%':<12} {'3.00%':<12}")
print(f"{'TokenMLP':<20} {'0.01':<12} {'0.00%':<12} {'0.00%':<12} {'0.00%':<12}")
print(f"{'TokenMLP':<20} {'0.001':<12} {'77.00%':<12} {'81.00%':<12} {'77.00%':<12}")
print(f"{'TransformerFFN':<20} {'N/A':<12} {'N/A':<12} {'N/A':<12} {'N/A':<12}")

# ============================================================
# 4. CUSTOM IBP VERIFICATION TIME (avg / sample)
# ============================================================
print("\n4) CUSTOM IBP VERIFICATION TIME (AVERAGE PER SAMPLE)")
print("-" * 140)
print(f"{'Model':<20} {'Epsilon':<12} {'ReLU':<18} {'GELU':<18} {'SiLU':<18}")
print("-" * 140)
print(f"{'MLP':<20} {'0.01':<12} {'0.001421 s':<18} {'0.001571 s':<18} {'0.001084 s':<18}")
print(f"{'TokenMLP':<20} {'0.001':<12} {'0.003380 s':<18} {'0.003827 s':<18} {'0.003677 s':<18}")
print(f"{'TransformerFFN':<20} {'N/A':<12} {'N/A':<18} {'N/A':<18} {'N/A':<18}")

# ============================================================
# 5. TRANSFORMERFFN INFERENCE TIME (avg / sample, 100-sample subset)
# ============================================================
print("\n5) TRANSFORMERFFN INFERENCE TIME (AVERAGE PER SAMPLE, 100-SAMPLE SUBSET)")
print("-" * 140)
print(f"{'Model':<20} {'ReLU':<18} {'GELU':<18} {'SiLU':<18}")
print("-" * 140)
print(f"{'TransformerFFN':<20} {'0.001515 s':<18} {'0.001053 s':<18} {'0.000879 s':<18}")

# ============================================================
# 6. VERIFICATION PENALTY (vs ReLU baseline)
# ============================================================
print("\n6) VERIFICATION PENALTY (vs ReLU baseline)")
print("-" * 140)
print(f"{'Model':<20} {'Metric':<20} {'GELU vs ReLU':<20} {'SiLU vs ReLU':<20}")
print("-" * 140)
print(f"{'MLP':<20} {'IBP Time Ratio':<20} {'1.11x':<20} {'0.76x':<20}")
print(f"{'TokenMLP':<20} {'IBP Time Ratio':<20} {'1.13x':<20} {'1.09x':<20}")
print(f"{'TransformerFFN':<20} {'Inference Ratio':<20} {'0.69x':<20} {'0.58x':<20}")

# ============================================================
# 7. CERTIFIED EFFICIENCY
# ============================================================
print("\n7) CERTIFIED EFFICIENCY (Certified Accuracy / Avg Verification Time Per Sample)")
print("-" * 140)
print(f"{'Model':<20} {'Epsilon':<12} {'ReLU':<18} {'GELU':<18} {'SiLU':<18}")
print("-" * 140)

# MLP efficiency
mlp_relu_eff = 7.00 / 0.001421
mlp_gelu_eff = 3.00 / 0.001571
mlp_silu_eff = 3.00 / 0.001084

# TokenMLP efficiency
token_relu_eff = 77.00 / 0.003380
token_gelu_eff = 81.00 / 0.003827
token_silu_eff = 77.00 / 0.003677

print(f"{'MLP':<20} {'0.01':<12} "
      f"{mlp_relu_eff:<18.2f} {mlp_gelu_eff:<18.2f} {mlp_silu_eff:<18.2f}")

print(f"{'TokenMLP':<20} {'0.001':<12} "
      f"{token_relu_eff:<18.2f} {token_gelu_eff:<18.2f} {token_silu_eff:<18.2f}")

# ============================================================
# 8. ADVANCED VERIFICATION (auto_LiRPA / CROWN-style, 50-sample probes)
# ============================================================
print("\n8) ADVANCED VERIFICATION (auto_LiRPA / CROWN-style, 50 correctly classified samples)")
print("-" * 140)
print(f"{'Model':<20} {'Epsilon':<12} {'IBP Certified':<24} {'CROWN-IBP Certified':<28} {'Avg IBP Time':<18} {'Avg CROWN-IBP Time':<20}")
print("-" * 140)
print(f"{'MLP ReLU':<20} {'0.01':<12} {'0 / 50 = 0.0%':<24} {'32 / 50 = 64.0%':<28} {'0.001883 s':<18} {'0.004870 s':<20}")
print(f"{'TokenMLP ReLU':<20} {'0.001':<12} {'33 / 50 = 66.0%':<24} {'50 / 50 = 100.0%':<28} {'0.005377 s':<18} {'0.011016 s':<20}")

# ============================================================
# 9. TRANSFORMERFFN ADVANCED VERIFICATION STATUS
# ============================================================
print("\n9) TRANSFORMERFFN ADVANCED VERIFICATION STATUS")
print("-" * 140)
print("Status: NOT SUPPORTED by current auto_LiRPA backend for the real trained TransformerFFN.")
print("Reason: verification fails during graph conversion due to unsupported ONNX operators")
print("generated internally by torch.nn.MultiheadAttention.")
print("Unsupported operators observed:")
print("  - onnx::Mod")
print("  - onnx::If")
print("Interpretation:")
print("  The real ViT-style TransformerFFN (patch embedding + CLS token + positional embeddings +")
print("  MultiheadAttention + FFN) is substantially less tractable for the current verification")
print("  toolchain than MLP and TokenMLP.")

# ============================================================
# 10. KEY TAKEAWAYS
# ============================================================
print("\n10) KEY TAKEAWAYS")
print("-" * 140)
print("1. TokenMLP (especially GELU) achieved the best clean accuracy and strongest FGSM robustness.")
print("2. TransformerFFN, despite being the most transformer-like architecture, was the weakest under FGSM.")
print("3. Custom IBP works well for MLP and TokenMLP, but TransformerFFN is not directly supported by the current handcrafted verifier.")
print("4. TokenMLP is strongly certifiable at small epsilon (0.001), but naive IBP collapses at epsilon=0.01.")
print("5. In TokenMLP, GELU improves certified accuracy but introduces measurable verification overhead (~1.13x vs ReLU).")
print("6. Stronger verifiers matter: on MLP ReLU (50 samples, eps=0.01), IBP certified 0.0% while CROWN-IBP certified 64.0%.")
print("7. TokenMLP is highly verification-friendly: on TokenMLP ReLU (50 samples, eps=0.001), IBP certified 66.0% while CROWN-IBP certified 100.0%.")
print("8. Verification tractability depends not only on architecture, but also on low-level operator implementation.")
print("9. Semantics-preserving implementation changes (e.g., replacing unfold with reshape+permute patchification)")
print("   can determine whether formal verification succeeds.")
print("10. Full transformer-style architectures using MultiheadAttention can introduce unsupported")
print("    operator graphs (e.g., ONNX Mod/If), preventing direct formal certification in the current backend.")
print("-" * 140)