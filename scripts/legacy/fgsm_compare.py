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
# 8. ADVANCED FORMAL VERIFICATION (auto_LiRPA / CROWN-style)
# ============================================================
print("\n8) ADVANCED FORMAL VERIFICATION (auto_LiRPA / CROWN-IBP)")
print("-" * 140)
print(f"{'Model':<20} {'Activation':<12} {'Epsilon':<12} {'IBP Cert.':<15} {'CROWN-IBP Cert.':<18} {'IBP Time':<15} {'CROWN-IBP Time':<18}")
print("-" * 140)
print(f"{'MLP':<20} {'ReLU':<12} {'0.01':<12} {'0.0%':<15} {'60.0%':<18} {'0.004679 s':<15} {'0.014378 s':<18}")
print(f"{'TokenMLP':<20} {'ReLU':<12} {'0.001':<12} {'80.0%':<15} {'100.0%':<18} {'0.006406 s':<15} {'0.016146 s':<18}")

print("\n   Notes:")
print("   - MLP ReLU: 10 correctly classified MNIST samples, eps=0.01, L_inf.")
print("   - TokenMLP ReLU: 10 correctly classified MNIST samples, eps=0.001, L_inf.")
print("   - TokenMLP required replacing torch.nn.functional.unfold with equivalent reshape/permute patchification for verifier compatibility.")
print("   - In both cases, CROWN-IBP produced tighter certificates than plain IBP, at moderate runtime cost.")

# ============================================================
# 9. KEY TAKEAWAYS
# ============================================================
print("\n9) KEY TAKEAWAYS")
print("-" * 140)
print("1. TokenMLP (especially GELU) achieved the best clean accuracy and strongest FGSM robustness.")
print("2. TransformerFFN, despite being the most transformer-like architecture, was the weakest under FGSM.")
print("3. Custom IBP works well for MLP and TokenMLP, but TransformerFFN is not directly supported by the current handcrafted verifier.")
print("4. TokenMLP is strongly certifiable at small epsilon (0.001), but naive IBP collapses at epsilon=0.01.")
print("5. In TokenMLP, GELU improves certified accuracy but introduces measurable verification overhead (~1.13x vs ReLU).")
print("6. These results motivate stronger verifiers such as auto_LiRPA (IBP/CROWN) and potentially DeepPoly-style methods.")
print("7. auto_LiRPA confirms that stronger bound propagation matters: on MLP ReLU (eps=0.01), IBP certified 0% while CROWN-IBP certified 60% on the same 10-sample subset.")
print("8. TokenMLP remains tractable under advanced verification: at eps=0.001, IBP certified 80% and CROWN-IBP certified 100%, supporting its role as a verification-friendly transformer-inspired surrogate.")
print("9. Verifier tractability depends not only on architecture class but also on low-level operator realization: TokenMLP required replacing unfold with an equivalent reshape/permute patchification for compatibility.")