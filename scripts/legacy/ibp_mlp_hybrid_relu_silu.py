import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# =========================================================
# CONFIG
# =========================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = os.path.join("saved_models", "mlp_hybrid_relu_silu.pth")
EPSILON = 0.01
NUM_SAMPLES = 100  # keep this modest for a quick pilot


# =========================================================
# MODEL: must match saved checkpoint exactly
# =========================================================
class MLPHybridReLUSiLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)

        self.act1 = nn.ReLU()
        self.act2 = nn.SiLU()

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.act1(self.fc1(x))
        x = self.act2(self.fc2(x))
        x = self.fc3(x)
        return x


# =========================================================
# DATA
# =========================================================
def get_test_loader():
    transform = transforms.ToTensor()
    test_dataset = datasets.MNIST(
        root="./data",
        train=False,
        download=True,
        transform=transform
    )
    return DataLoader(test_dataset, batch_size=1, shuffle=False)


# =========================================================
# IBP HELPERS
# =========================================================
def linear_ibp(lower, upper, layer):
    W = layer.weight
    b = layer.bias

    W_pos = torch.clamp(W, min=0)
    W_neg = torch.clamp(W, max=0)

    lower_out = lower @ W_pos.t() + upper @ W_neg.t() + b
    upper_out = upper @ W_pos.t() + lower @ W_neg.t() + b

    return lower_out, upper_out


def relu_ibp(lower, upper):
    return torch.relu(lower), torch.relu(upper)


def silu_ibp(lower, upper, num_points=200):
    """
    Simple conservative interval enclosure for SiLU over [lower, upper].
    SiLU is non-monotonic for negative values, so we sample densely.
    This is acceptable for a small pilot.
    """
    batch_size, dim = lower.shape
    device = lower.device

    t = torch.linspace(0.0, 1.0, steps=num_points, device=device).view(1, 1, num_points)
    l = lower.unsqueeze(-1)
    u = upper.unsqueeze(-1)

    samples = l + (u - l) * t
    values = samples * torch.sigmoid(samples)  # SiLU(x) = x * sigmoid(x)

    lower_out = values.min(dim=-1).values
    upper_out = values.max(dim=-1).values

    return lower_out, upper_out


def verify_with_ibp(model, x, y, eps):
    # Input interval
    lower = torch.clamp(x - eps, 0.0, 1.0).view(1, -1)
    upper = torch.clamp(x + eps, 0.0, 1.0).view(1, -1)

    # fc1 + ReLU
    lower, upper = linear_ibp(lower, upper, model.fc1)
    lower, upper = relu_ibp(lower, upper)

    # fc2 + SiLU
    lower, upper = linear_ibp(lower, upper, model.fc2)
    lower, upper = silu_ibp(lower, upper)

    # fc3
    lower, upper = linear_ibp(lower, upper, model.fc3)

    # Nominal prediction
    with torch.no_grad():
        logits = model(x)
        pred = logits.argmax(dim=1).item()

    if pred != y.item():
        return False

    # Certification: lower bound of predicted logit > upper bound of all others
    pred_lower = lower[0, pred]
    for j in range(10):
        if j == pred:
            continue
        if pred_lower <= upper[0, j]:
            return False

    return True


# =========================================================
# MAIN
# =========================================================
def main():
    print("Running custom IBP for MLP Hybrid (ReLU -> SiLU)...")
    print(f"Device: {DEVICE}")
    print(f"Model: {MODEL_PATH}")
    print(f"Epsilon: {EPSILON}")

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model checkpoint not found: {MODEL_PATH}")

    model = MLPHybridReLUSiLU().to(DEVICE)
    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.eval()

    test_loader = get_test_loader()

    total_checked = 0
    verified_count = 0
    total_time = 0.0

    for x, y in test_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)

        with torch.no_grad():
            pred = model(x).argmax(dim=1)
        if pred.item() != y.item():
            continue

        start = time.time()
        verified = verify_with_ibp(model, x, y, EPSILON)
        elapsed = time.time() - start

        total_time += elapsed
        total_checked += 1
        if verified:
            verified_count += 1

        print(
            f"[{total_checked:03d}/{NUM_SAMPLES}] "
            f"label={y.item()} verified={verified} time={elapsed:.6f}s"
        )

        if total_checked >= NUM_SAMPLES:
            break

    verified_pct = (verified_count / total_checked * 100.0) if total_checked > 0 else 0.0
    avg_time = (total_time / total_checked) if total_checked > 0 else 0.0

    print("\n" + "=" * 60)
    print("HYBRID MLP CUSTOM IBP RESULTS")
    print("=" * 60)
    print(f"Verified: {verified_count}/{total_checked} = {verified_pct:.2f}%")
    print(f"Avg IBP Time: {avg_time:.6f} s/sample")


if __name__ == "__main__":
    main()