print("=" * 170)
print("FINAL THESIS RESULTS SUMMARY")
print("=" * 170)

# ============================================================
# 1. CLEAN TEST ACCURACY (full test set results)
# ============================================================
print("\n1) CLEAN TEST ACCURACY (FULL TEST SET)")
print("-" * 170)
print(f"{'Model':<24} {'ReLU':<12} {'GELU':<12} {'SiLU':<12}")
print("-" * 170)
print(f"{'MLP':<24} {'89.90%':<12} {'90.00%':<12} {'90.10%':<12}")
print(f"{'TransformerFFN':<24} {'87.30%':<12} {'87.60%':<12} {'86.10%':<12}")
print(f"{'TokenMLP':<24} {'89.70%':<12} {'91.30%':<12} {'89.80%':<12}")

# ============================================================
# 2. FGSM ACCURACY
# ============================================================
print("\n2) FGSM ACCURACY (epsilon = 0.1)")
print("-" * 170)
print(f"{'Model':<24} {'ReLU':<12} {'GELU':<12} {'SiLU':<12}")
print("-" * 170)
print(f"{'MLP':<24} {'9.20%':<12} {'7.80%':<12} {'8.70%':<12}")
print(f"{'TransformerFFN':<24} {'2.90%':<12} {'0.90%':<12} {'2.10%':<12}")
print(f"{'TokenMLP':<24} {'13.00%':<12} {'20.30%':<12} {'14.60%':<12}")

# ============================================================
# 3. CUSTOM IBP CERTIFIED ACCURACY
# ============================================================
print("\n3) CUSTOM IBP CERTIFIED ACCURACY")
print("-" * 170)
print(f"{'Model':<24} {'Epsilon':<12} {'ReLU':<12} {'GELU':<12} {'SiLU':<12}")
print("-" * 170)
print(f"{'MLP':<24} {'0.01':<12} {'7.00%':<12} {'3.00%':<12} {'3.00%':<12}")
print(f"{'TokenMLP':<24} {'0.01':<12} {'0.00%':<12} {'0.00%':<12} {'0.00%':<12}")
print(f"{'TokenMLP':<24} {'0.001':<12} {'77.00%':<12} {'81.00%':<12} {'77.00%':<12}")
print(f"{'TransformerFFN':<24} {'N/A':<12} {'N/A':<12} {'N/A':<12} {'N/A':<12}")

# ============================================================
# 4. CUSTOM IBP VERIFICATION TIME (avg / sample)
# ============================================================
print("\n4) CUSTOM IBP VERIFICATION TIME (AVERAGE PER SAMPLE)")
print("-" * 170)
print(f"{'Model':<24} {'Epsilon':<12} {'ReLU':<18} {'GELU':<18} {'SiLU':<18}")
print("-" * 170)
print(f"{'MLP':<24} {'0.01':<12} {'0.001421 s':<18} {'0.001571 s':<18} {'0.001084 s':<18}")
print(f"{'TokenMLP':<24} {'0.001':<12} {'0.003380 s':<18} {'0.003827 s':<18} {'0.003677 s':<18}")
print(f"{'TransformerFFN':<24} {'N/A':<12} {'N/A':<18} {'N/A':<18} {'N/A':<18}")

# ============================================================
# 5. TRANSFORMERFFN INFERENCE TIME (avg / sample, 100-sample subset)
# ============================================================
print("\n5) TRANSFORMERFFN INFERENCE TIME (AVERAGE PER SAMPLE, 100-SAMPLE SUBSET)")
print("-" * 170)
print(f"{'Model':<24} {'ReLU':<18} {'GELU':<18} {'SiLU':<18}")
print("-" * 170)
print(f"{'TransformerFFN':<24} {'0.001515 s':<18} {'0.001053 s':<18} {'0.000879 s':<18}")

# ============================================================
# 6. ACTIVATION MICROBENCHMARK (CPU)
# ============================================================
print("\n6) ACTIVATION MICROBENCHMARK (CPU, RELATIVE TO ReLU)")
print("-" * 170)
print(f"{'Activation':<24} {'Time':<18} {'Relative to ReLU':<20}")
print("-" * 170)
print(f"{'ReLU':<24} {'0.00029217 s':<18} {'1.000x':<20}")
print(f"{'GELU':<24} {'0.00043447 s':<18} {'1.487x':<20}")
print(f"{'SiLU':<24} {'0.00041147 s':<18} {'1.408x':<20}")

# ============================================================
# 7. VERIFICATION PENALTY (vs ReLU baseline)
# ============================================================
print("\n7) CUSTOM-IBP VERIFICATION PENALTY (vs ReLU baseline)")
print("-" * 170)
print(f"{'Model':<24} {'Metric':<22} {'GELU vs ReLU':<20} {'SiLU vs ReLU':<20}")
print("-" * 170)
print(f"{'MLP':<24} {'IBP Time Ratio':<22} {'1.11x':<20} {'0.76x':<20}")
print(f"{'TokenMLP':<24} {'IBP Time Ratio':<22} {'1.13x':<20} {'1.09x':<20}")
print(f"{'TransformerFFN':<24} {'Inference Ratio':<22} {'0.69x':<20} {'0.58x':<20}")

# ============================================================
# 8. CERTIFIED EFFICIENCY
# ============================================================
print("\n8) CERTIFIED EFFICIENCY (Certified Accuracy / Avg Verification Time Per Sample)")
print("-" * 170)
print(f"{'Model':<24} {'Epsilon':<12} {'ReLU':<18} {'GELU':<18} {'SiLU':<18}")
print("-" * 170)

# MLP efficiency
mlp_relu_eff = 7.00 / 0.001421
mlp_gelu_eff = 3.00 / 0.001571
mlp_silu_eff = 3.00 / 0.001084

# TokenMLP efficiency
token_relu_eff = 77.00 / 0.003380
token_gelu_eff = 81.00 / 0.003827
token_silu_eff = 77.00 / 0.003677

print(f"{'MLP':<24} {'0.01':<12} "
      f"{mlp_relu_eff:<18.2f} {mlp_gelu_eff:<18.2f} {mlp_silu_eff:<18.2f}")

print(f"{'TokenMLP':<24} {'0.001':<12} "
      f"{token_relu_eff:<18.2f} {token_gelu_eff:<18.2f} {token_silu_eff:<18.2f}")

# ============================================================
# 9. PRIMARY ADVANCED VERIFICATION (500-sample CROWN-IBP expansion)
# ============================================================
print("\n9) PRIMARY ADVANCED VERIFICATION (500-SAMPLE CROWN-IBP EXPANSION)")
print("-" * 170)
print("Protocol: first 500 correctly classified MNIST test samples per model.")
print("Note: these are the primary advanced-verification results used for thesis-level comparison.")
print("-" * 170)
print(f"{'Model':<24} {'Activation':<14} {'Epsilon':<12} {'CROWN-IBP Certified':<28} {'Avg Time / Sample':<20}")
print("-" * 170)
print(f"{'MLP':<24} {'ReLU':<14} {'0.01':<12} {'398 / 500 = 79.6%':<28} {'0.078702 s':<20}")
print(f"{'MLP':<24} {'SiLU':<14} {'0.01':<12} {'200 / 500 = 40.0%':<28} {'0.515230 s':<20}")
print(f"{'TokenMLP':<24} {'ReLU':<14} {'0.001':<12} {'493 / 500 = 98.6%':<28} {'0.179724 s':<20}")
print(f"{'TokenMLP':<24} {'SiLU':<14} {'0.001':<12} {'488 / 500 = 97.6%':<28} {'0.531702 s':<20}")

print("\n9.1) LARGE-SAMPLE ACTIVATION-SENSITIVITY COMPARISON (CROWN-IBP)")
print("-" * 170)
print("MLP under activation smoothing:")
print("  - ReLU -> SiLU: 79.6% -> 40.0%  (drop of 39.6 percentage points)")
print("TokenMLP under activation smoothing:")
print("  - ReLU -> SiLU: 98.6% -> 97.6%  (drop of 1.0 percentage point)")

# ============================================================
# 10. EXPLORATORY CROSS-METHOD VERIFIER COMPARISON (50-sample probes)
# ============================================================
print("\n10) EXPLORATORY CROSS-METHOD VERIFIER COMPARISON (50 correctly classified samples)")
print("-" * 170)
print("Purpose: small-sample methodological comparison across verifier families.")
print("These results are retained as exploratory cross-method evidence; Section 9 is the primary advanced-verification result.")
print("-" * 170)
print(f"{'Model':<24} {'Activation':<14} {'Epsilon':<12} {'IBP':<18} {'CROWN-IBP':<18} {'Forward':<18}")
print("-" * 170)
print(f"{'MLP':<24} {'ReLU':<14} {'0.01':<12} {'0 / 50 = 0.0%':<18} {'32 / 50 = 64.0%':<18} {'45 / 50 = 90.0%':<18}")
print(f"{'TokenMLP':<24} {'ReLU':<14} {'0.001':<12} {'33 / 50 = 66.0%':<18} {'50 / 50 = 100.0%':<18} {'50 / 50 = 100.0%':<18}")

print("\n10.1) EXPLORATORY CROSS-METHOD RUNTIME COMPARISON (50-sample probes)")
print("-" * 170)
print(f"{'Model':<24} {'Method':<18} {'Avg Time / Sample':<20}")
print("-" * 170)
print(f"{'MLP ReLU':<24} {'IBP':<18} {'0.001883 s':<20}")
print(f"{'MLP ReLU':<24} {'CROWN-IBP':<18} {'0.004870 s':<20}")
print(f"{'MLP ReLU':<24} {'Forward':<18} {'0.231260 s':<20}")
print(f"{'TokenMLP ReLU':<24} {'IBP':<18} {'0.005377 s':<20}")
print(f"{'TokenMLP ReLU':<24} {'CROWN-IBP':<18} {'0.011016 s':<20}")
print(f"{'TokenMLP ReLU':<24} {'Forward':<18} {'0.357272 s':<20}")

# ============================================================
# 11. EXPLORATORY ADVANCED VERIFICATION ACTIVATION COMPARISON (50-sample probes)
# ============================================================
print("\n11) EXPLORATORY ADVANCED VERIFICATION ACTIVATION COMPARISON (50 correctly classified samples)")
print("-" * 170)

print("\n11.1) MLP (epsilon = 0.01)")
print("-" * 170)
print(f"{'Activation':<24} {'Support Status':<30} {'IBP Certified':<22} {'CROWN-IBP Certified':<24} {'Avg CROWN-IBP Time':<20}")
print("-" * 170)
print(f"{'ReLU':<24} {'Supported':<30} {'0 / 50 = 0.0%':<22} {'32 / 50 = 64.0%':<24} {'0.004870 s':<20}")
print(f"{'SiLU':<24} {'Supported':<30} {'0 / 50 = 0.0%':<22} {'8 / 50 = 16.0%':<24} {'0.011630 s':<20}")
print(f"{'GELU (exact)':<24} {'NOT SUPPORTED (onnx::Erf)':<30} {'N/A':<22} {'N/A':<24} {'N/A':<20}")
print(f"{'GELU (tanh approx)':<24} {'Exploratory workaround':<30} {'0 / 50 = 0.0%':<22} {'1 / 50 = 2.0%':<24} {'0.016393 s':<20}")

print("\n11.2) TokenMLP (epsilon = 0.001)")
print("-" * 170)
print(f"{'Activation':<24} {'Support Status':<30} {'IBP Certified':<22} {'CROWN-IBP Certified':<24} {'Avg CROWN-IBP Time':<20}")
print("-" * 170)
print(f"{'ReLU':<24} {'Supported':<30} {'33 / 50 = 66.0%':<22} {'50 / 50 = 100.0%':<24} {'0.011016 s':<20}")
print(f"{'SiLU':<24} {'Supported':<30} {'25 / 50 = 50.0%':<22} {'50 / 50 = 100.0%':<24} {'0.017012 s':<20}")
print(f"{'GELU (exact)':<24} {'NOT SUPPORTED (onnx::Erf)':<30} {'N/A':<22} {'N/A':<24} {'N/A':<20}")
print(f"{'GELU (tanh approx)':<24} {'Exploratory workaround':<30} {'26 / 50 = 52.0%':<22} {'49 / 50 = 98.0%':<24} {'0.028034 s':<20}")

# ============================================================
# 12. TRANSFORMERFFN ADVANCED VERIFICATION STATUS
# ============================================================
print("\n12) TRANSFORMERFFN ADVANCED VERIFICATION STATUS")
print("-" * 170)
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
# 13. EXPLORATORY HYBRID-ACTIVATION PILOT
# ============================================================
print("\n13) EXPLORATORY HYBRID-ACTIVATION PILOT (Standalone exploratory run; not a strict replacement for main benchmark table)")
print("-" * 170)
print("Model: MLP Hybrid (ReLU in fc1, SiLU in fc2)")
print("Architecture:")
print("  - fc1: 784 -> 128 with ReLU")
print("  - fc2: 128 -> 64 with SiLU")
print("  - fc3: 64 -> 10")
print("Results:")
print("  - Clean Accuracy: 97.51%")
print("  - FGSM Accuracy (epsilon = 0.1): 13.90%")
print("  - Custom IBP (epsilon = 0.01): 1 / 100 = 1.00%")
print("  - Avg Custom IBP Time: 0.001257 s/sample")
print("Interpretation:")
print("  This exploratory pilot suggests that mixed activations can substantially improve empirical")
print("  performance (clean accuracy and FGSM robustness), while still leaving interval-based")
print("  certification very weak. Because this pilot used a separate standalone script, it is")
print("  treated as an exploratory extension rather than a directly comparable core benchmark.")

# ============================================================
# 14. THESIS-LEVEL INTERPRETATION
# ============================================================
print("\n14) THESIS-LEVEL INTERPRETATION")
print("-" * 170)
print("1. TokenMLP is the strongest verification-friendly surrogate in this thesis.")
print("2. On the primary 500-sample CROWN-IBP probe, TokenMLP remained near-perfectly certifiable:")
print("   - TokenMLP ReLU: 98.6%")
print("   - TokenMLP SiLU: 97.6%")
print("3. On the same primary 500-sample probe, MLP was substantially more sensitive to activation smoothing:")
print("   - MLP ReLU: 79.6%")
print("   - MLP SiLU: 40.0%")
print("4. This large-sample evidence strongly suggests that TokenMLP's certification advantage is")
print("   structural rather than a small-sample artifact.")
print("5. Stronger verifiers matter: in the 50-sample exploratory cross-method probe, CROWN-IBP")
print("   substantially outperformed plain IBP, and Forward-mode provided an additional stronger")
print("   but much slower verifier perspective.")
print("6. Forward-mode was retained as exploratory evidence only, since its runtime was far higher")
print("   than CROWN-IBP and therefore less suitable as the primary larger-sample verifier in this thesis.")
print("7. Exact GELU is a backend compatibility boundary in auto_LiRPA because it traces to onnx::Erf.")
print("8. Even when smooth activations are supported (e.g., SiLU), they can sharply reduce MLP")
print("   certification quality and increase verification cost.")
print("9. TokenMLP is much more robust than MLP to activation smoothing under advanced verification:")
print("   - Large-sample CROWN-IBP: MLP 79.6% -> 40.0% vs TokenMLP 98.6% -> 97.6%")
print("   - 50-sample CROWN-IBP: MLP 64.0% -> 16.0% vs TokenMLP 100.0% -> 100.0%")
print("10. TransformerFFN is architecturally closest to a real transformer, but current verification")
print("    backends struggle with its MultiheadAttention-derived operator graph.")
print("11. The exploratory hybrid-activation pilot highlights an important modern trade-off:")
print("    empirical robustness and formal certifiability can diverge when smooth nonlinearities")
print("    are introduced, even partially.")
print("12. Verification tractability depends jointly on architecture, activation function,")
print("    verifier strength, and low-level operator compatibility.")

# ============================================================
# 15. FINAL TAKEAWAYS
# ============================================================
print("\n15) FINAL TAKEAWAYS")
print("-" * 170)
print("• TokenMLP (especially GELU in standard evaluation) achieved the best clean accuracy and strongest FGSM robustness.")
print("• TransformerFFN, despite being the most transformer-like architecture, was the weakest under FGSM and")
print("  the least tractable for current formal verification backends.")
print("• Custom IBP supports MLP and TokenMLP, but not the full TransformerFFN.")
print("• The primary advanced-verification result in this thesis is the 500-sample CROWN-IBP expansion.")
print("• On that primary probe:")
print("  - MLP ReLU: 79.6%")
print("  - MLP SiLU: 40.0%")
print("  - TokenMLP ReLU: 98.6%")
print("  - TokenMLP SiLU: 97.6%")
print("• This shows that TokenMLP remains near-perfectly certifiable even under SiLU, while MLP")
print("  degrades sharply under the same type of activation smoothing.")
print("• The 50-sample cross-method probe showed that CROWN-IBP substantially outperforms plain IBP,")
print("  while Forward-mode can be even stronger on small subsets but at much higher runtime.")
print("• Exact GELU is a backend compatibility boundary (onnx::Erf).")
print("• The exploratory hybrid-activation pilot suggests that better empirical robustness does not")
print("  necessarily translate to stronger formal certification.")
print("• Overall conclusion: TokenMLP is a strong verification-friendly surrogate for transformer-like design,")
print("  while full transformer attention blocks remain a practical tractability boundary.")
print("-" * 170)
print("=" * 170)
print("UPDATED ADVANCED VERIFICATION RESULTS (FINAL THESIS-SAFE VERSION)")
print("=" * 170)

# ============================================================
# 9. PRIMARY ADVANCED VERIFICATION (REGIME-SPECIFIC 500-SAMPLE CROWN-IBP)
# ============================================================
print("\n9) PRIMARY ADVANCED VERIFICATION (REGIME-SPECIFIC 500-SAMPLE CROWN-IBP)")
print("-" * 170)
print("Protocol: first 500 correctly classified MNIST test samples per model.")
print("Note: architecture-specific epsilons were chosen to place each model in a non-trivial certification regime.")
print("-" * 170)
print(f"{'Model':<24} {'Activation':<14} {'Epsilon':<12} {'CROWN-IBP Certified':<28} {'Avg Time / Sample':<20}")
print("-" * 170)
print(f"{'MLP':<24} {'ReLU':<14} {'0.01':<12} {'398 / 500 = 79.6%':<28} {'0.078351 s':<20}")
print(f"{'MLP':<24} {'SiLU':<14} {'0.01':<12} {'200 / 500 = 40.0%':<28} {'0.515230 s':<20}")
print(f"{'TokenMLP':<24} {'ReLU':<14} {'0.001':<12} {'495 / 500 = 99.0%':<28} {'0.214411 s':<20}")
print(f"{'TokenMLP':<24} {'SiLU':<14} {'0.001':<12} {'488 / 500 = 97.6%':<28} {'0.531702 s':<20}")

print("\n9.1) LARGE-SAMPLE ACTIVATION-SENSITIVITY COMPARISON (REGIME-SPECIFIC CROWN-IBP)")
print("-" * 170)
print("MLP under activation smoothing:")
print("  - ReLU -> SiLU: 79.6% -> 40.0%  (drop of 39.6 percentage points)")
print("TokenMLP under activation smoothing:")
print("  - ReLU -> SiLU: 99.0% -> 97.6%  (drop of 1.4 percentage points)")

# ============================================================
# 10. MATCHED-EPSILON FAIRNESS SWEEP (NEW PRIMARY FAIRNESS RESULT)
# ============================================================
print("\n10) MATCHED-EPSILON FAIRNESS SWEEP (500-SAMPLE CROWN-IBP, ReLU ONLY)")
print("-" * 170)
print("Purpose: direct cross-architecture fairness comparison under identical perturbation budgets.")
print("Protocol: first 500 correctly classified MNIST test samples per model; same CROWN-IBP margin-spec method.")
print("-" * 170)
print(f"{'Model':<24} {'Epsilon':<12} {'CROWN-IBP Certified':<28} {'Avg Time / Sample':<20}")
print("-" * 170)
print(f"{'MLP ReLU':<24} {'0.001':<12} {'500 / 500 = 100.0%':<28} {'0.082759 s':<20}")
print(f"{'MLP ReLU':<24} {'0.005':<12} {'478 / 500 = 95.6%':<28} {'0.081884 s':<20}")
print(f"{'MLP ReLU':<24} {'0.01':<12} {'398 / 500 = 79.6%':<28} {'0.078351 s':<20}")
print(f"{'TokenMLP ReLU':<24} {'0.001':<12} {'495 / 500 = 99.0%':<28} {'0.214411 s':<20}")
print(f"{'TokenMLP ReLU':<24} {'0.005':<12} {'427 / 500 = 85.4%':<28} {'0.222381 s':<20}")
print(f"{'TokenMLP ReLU':<24} {'0.01':<12} {'167 / 500 = 33.4%':<28} {'0.186425 s':<20}")

print("\n10.1) MATCHED-EPSILON CERTIFIED ACCURACY GAP (TokenMLP ReLU - MLP ReLU)")
print("-" * 170)
print("At eps = 0.001: 99.0% - 100.0% = -1.0 percentage points")
print("At eps = 0.005: 85.4% - 95.6% = -10.2 percentage points")
print("At eps = 0.01:  33.4% - 79.6% = -46.2 percentage points")

print("\n10.2) MATCHED-EPSILON INTERPRETATION")
print("-" * 170)
print("Interpretation:")
print("- Under matched-epsilon CROWN-IBP, MLP ReLU outperformed TokenMLP ReLU at all tested perturbation budgets.")
print("- TokenMLP ReLU remained near-perfectly certifiable at eps = 0.001 (99.0%), but degraded much more sharply as epsilon increased.")
print("- This shows that TokenMLP's earlier apparent advantage in the regime-specific comparison was not universal.")
print("- TokenMLP's certification advantage is concentrated in tighter perturbation regimes rather than persisting across larger threat budgets.")
print("- TokenMLP remains important as a verification-compatible transformer-inspired surrogate, but not as a universally stronger matched-budget certifier.")

# ============================================================
# 11. EXPLORATORY CROSS-METHOD VERIFIER COMPARISON (50-SAMPLE PROBES)
# ============================================================
print("\n11) EXPLORATORY CROSS-METHOD VERIFIER COMPARISON (50 correctly classified samples)")
print("-" * 170)
print("Purpose: small-sample methodological comparison across verifier families.")
print("These results are retained as exploratory cross-method evidence only; Sections 9 and 10 are the primary advanced-verification results.")
print("-" * 170)
print(f"{'Model':<24} {'Activation':<14} {'Epsilon':<12} {'IBP':<18} {'CROWN-IBP':<18} {'Forward':<18}")
print("-" * 170)
print(f"{'MLP':<24} {'ReLU':<14} {'0.01':<12} {'0 / 50 = 0.0%':<18} {'32 / 50 = 64.0%':<18} {'45 / 50 = 90.0%':<18}")
print(f"{'TokenMLP':<24} {'ReLU':<14} {'0.001':<12} {'33 / 50 = 66.0%':<18} {'50 / 50 = 100.0%':<18} {'50 / 50 = 100.0%':<18}")

print("\n11.1) EXPLORATORY CROSS-METHOD RUNTIME COMPARISON (50-sample probes)")
print("-" * 170)
print(f"{'Model':<24} {'Method':<18} {'Avg Time / Sample':<20}")
print("-" * 170)
print(f"{'MLP ReLU':<24} {'IBP':<18} {'0.001883 s':<20}")
print(f"{'MLP ReLU':<24} {'CROWN-IBP':<18} {'0.004870 s':<20}")
print(f"{'MLP ReLU':<24} {'Forward':<18} {'0.231260 s':<20}")
print(f"{'TokenMLP ReLU':<24} {'IBP':<18} {'0.005377 s':<20}")
print(f"{'TokenMLP ReLU':<24} {'CROWN-IBP':<18} {'0.011016 s':<20}")
print(f"{'TokenMLP ReLU':<24} {'Forward':<18} {'0.357272 s':<20}")

# ============================================================
# 12. EXPLORATORY ADVANCED VERIFICATION ACTIVATION COMPARISON (50-SAMPLE PROBES)
# ============================================================
print("\n12) EXPLORATORY ADVANCED VERIFICATION ACTIVATION COMPARISON (50 correctly classified samples)")
print("-" * 170)

print("\n12.1) MLP (epsilon = 0.01)")
print("-" * 170)
print(f"{'Activation':<24} {'Support Status':<30} {'IBP Certified':<22} {'CROWN-IBP Certified':<24} {'Avg CROWN-IBP Time':<20}")
print("-" * 170)
print(f"{'ReLU':<24} {'Supported':<30} {'0 / 50 = 0.0%':<22} {'32 / 50 = 64.0%':<24} {'0.004870 s':<20}")
print(f"{'SiLU':<24} {'Supported':<30} {'0 / 50 = 0.0%':<22} {'8 / 50 = 16.0%':<24} {'0.011630 s':<20}")
print(f"{'GELU (exact)':<24} {'NOT SUPPORTED (onnx::Erf)':<30} {'N/A':<22} {'N/A':<24} {'N/A':<20}")
print(f"{'GELU (tanh approx)':<24} {'Exploratory workaround':<30} {'0 / 50 = 0.0%':<22} {'1 / 50 = 2.0%':<24} {'0.016393 s':<20}")

print("\n12.2) TokenMLP (epsilon = 0.001)")
print("-" * 170)
print(f"{'Activation':<24} {'Support Status':<30} {'IBP Certified':<22} {'CROWN-IBP Certified':<24} {'Avg CROWN-IBP Time':<20}")
print("-" * 170)
print(f"{'ReLU':<24} {'Supported':<30} {'33 / 50 = 66.0%':<22} {'50 / 50 = 100.0%':<24} {'0.011016 s':<20}")
print(f"{'SiLU':<24} {'Supported':<30} {'25 / 50 = 50.0%':<22} {'50 / 50 = 100.0%':<24} {'0.017012 s':<20}")
print(f"{'GELU (exact)':<24} {'NOT SUPPORTED (onnx::Erf)':<30} {'N/A':<22} {'N/A':<24} {'N/A':<20}")
print(f"{'GELU (tanh approx)':<24} {'Exploratory workaround':<30} {'26 / 50 = 52.0%':<22} {'49 / 50 = 98.0%':<24} {'0.028034 s':<20}")

# ============================================================
# 13. TRANSFORMERFFN ADVANCED VERIFICATION STATUS
# ============================================================
print("\n13) TRANSFORMERFFN ADVANCED VERIFICATION STATUS")
print("-" * 170)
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
# 14. THESIS-LEVEL INTERPRETATION (UPDATED)
# ============================================================
print("\n14) THESIS-LEVEL INTERPRETATION (UPDATED)")
print("-" * 170)
print("1. Architectural design strongly affects practical certifiability, but the effect depends on the threat budget.")
print("2. Under the regime-specific primary probe, TokenMLP appears substantially more certifiable than MLP because it is evaluated in a tighter perturbation regime.")
print("3. Under the matched-epsilon 500-sample CROWN-IBP fairness sweep, MLP ReLU outperformed TokenMLP ReLU at all tested budgets (0.001, 0.005, 0.01).")
print("4. TokenMLP remains near-perfectly certifiable at very small epsilon (99.0% at eps = 0.001), but its certification degrades much more sharply as epsilon increases.")
print("5. Therefore, TokenMLP's earlier apparent certification advantage is regime-dependent rather than universal.")
print("6. TokenMLP's strongest contribution in this thesis is not universally stronger matched-budget certification, but its role as a verification-compatible transformer-inspired surrogate.")
print("7. MLP is highly sensitive to activation smoothing under advanced verification:")
print("   - MLP ReLU -> SiLU: 79.6% -> 40.0%")
print("8. TokenMLP is substantially more stable than MLP under activation smoothing in the regime-specific tight-budget probe:")
print("   - TokenMLP ReLU -> SiLU: 99.0% -> 97.6%")
print("9. Even when smooth activations are supported (e.g., SiLU), they can sharply reduce MLP certification quality and increase verification cost.")
print("10. Exact GELU remains a backend compatibility boundary in auto_LiRPA because it traces to onnx::Erf.")
print("11. Full TransformerFFN remains practically unsupported due to MultiheadAttention-derived operator graph complexity.")
print("12. Overall, verification tractability depends jointly on architecture, activation function, perturbation budget, verifier strength, and low-level operator compatibility.")

# ============================================================
# 15. FINAL TAKEAWAYS (UPDATED)
# ============================================================
print("\n15) FINAL TAKEAWAYS (UPDATED)")
print("-" * 170)
print("• TokenMLP (especially GELU in standard empirical evaluation) achieved the best clean accuracy and strongest FGSM robustness.")
print("• TransformerFFN, despite being the most transformer-like architecture, was the least tractable for current advanced verification backends.")
print("• The primary advanced-verification results in this thesis are now split into two complementary views:")
print("  - Regime-specific 500-sample CROWN-IBP probe")
print("  - Matched-epsilon 500-sample CROWN-IBP fairness sweep")
print("• In the regime-specific probe:")
print("  - MLP ReLU @ eps=0.01: 79.6%")
print("  - MLP SiLU @ eps=0.01: 40.0%")
print("  - TokenMLP ReLU @ eps=0.001: 99.0%")
print("  - TokenMLP SiLU @ eps=0.001: 97.6%")
print("• In the matched-epsilon fairness sweep (ReLU only):")
print("  - MLP ReLU:      100.0% (0.001), 95.6% (0.005), 79.6% (0.01)")
print("  - TokenMLP ReLU:  99.0% (0.001), 85.4% (0.005), 33.4% (0.01)")
print("• This shows that TokenMLP remains extremely strong at tight budgets, but degrades much more sharply as epsilon increases.")
print("• Therefore, TokenMLP is best characterized as a verification-compatible transformer-inspired surrogate with strong tight-budget certifiability, not as a universally stronger matched-budget certifier.")
print("• Overall conclusion: TokenMLP is a valuable verification-friendly bridge toward transformer-like design, while full transformer attention blocks remain a practical tractability boundary.")
print("-" * 170)