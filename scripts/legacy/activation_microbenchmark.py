import time
import torch
import torch.nn.functional as F


# =========================
# 1. Force CPU for fair comparison
# =========================
device = torch.device("cpu")
print(f"Benchmark device: {device}")


# =========================
# 2. Config
# =========================
NUM_RUNS = 200
TENSOR_SHAPE = (1024, 1024)   # Large enough to reduce tiny timing noise

# Random input tensor
x = torch.randn(TENSOR_SHAPE, device=device)


# =========================
# 3. Warm-up (important)
# =========================
for _ in range(20):
    _ = torch.relu(x)
    _ = F.gelu(x)
    _ = F.silu(x)


# =========================
# 4. Benchmark helper
# =========================
def benchmark_activation(fn, name, x, num_runs=200):
    start = time.perf_counter()

    for _ in range(num_runs):
        y = fn(x)

    end = time.perf_counter()

    total_time = end - start
    avg_time = total_time / num_runs

    print("\n" + "=" * 60)
    print(f"{name} Benchmark")
    print("=" * 60)
    print(f"Total Time ({num_runs} runs): {total_time:.6f} seconds")
    print(f"Average Time per Run:       {avg_time:.8f} seconds")

    return avg_time


# =========================
# 5. Run benchmarks
# =========================
relu_time = benchmark_activation(torch.relu, "ReLU", x, NUM_RUNS)
gelu_time = benchmark_activation(F.gelu, "GELU", x, NUM_RUNS)
silu_time = benchmark_activation(F.silu, "SiLU", x, NUM_RUNS)


# =========================
# 6. Relative ratios vs ReLU
# =========================
print("\n" + "=" * 60)
print("RELATIVE COST vs ReLU")
print("=" * 60)
print(f"GELU / ReLU: {gelu_time / relu_time:.3f}x")
print(f"SiLU / ReLU: {silu_time / relu_time:.3f}x")