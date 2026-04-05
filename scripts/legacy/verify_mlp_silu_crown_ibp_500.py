import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from auto_LiRPA import BoundedModule, BoundedTensor, PerturbationLpNorm


# =========================================================
# CONFIG
# =========================================================
DEVICE = "cpu"
MODEL_PATH = os.path.join("saved_models", "mlp_silu.pth")
EPSILON = 0.01
NUM_SAMPLES = 500


# =========================================================
# MODEL (must match checkpoint exactly)
# =========================================================
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)
        self.act = nn.SiLU()

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.act(self.fc1(x))
        x = self.act(self.fc2(x))
        x = self.fc3(x)
        return x


# =========================================================
# DATA
# =========================================================
def get_mnist_test_loader():
    transform = transforms.ToTensor()
    test_dataset = datasets.MNIST(
        root="./data",
        train=False,
        download=True,
        transform=transform
    )
    return DataLoader(test_dataset, batch_size=1, shuffle=False)


# =========================================================
# HELPERS
# =========================================================
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Checkpoint not found: {MODEL_PATH}")

    model = MLP()
    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model


def get_correct_samples(model, loader, max_samples=500):
    correct_samples = []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x)
            pred = logits.argmax(dim=1)
            if pred.item() == y.item():
                correct_samples.append((x, y))
            if len(correct_samples) >= max_samples:
                break
    return correct_samples


def verify_sample_crown_ibp(model, x, y, eps):
    start = time.time()

    bounded_model = BoundedModule(model, x, device=DEVICE)
    ptb = PerturbationLpNorm(norm=float("inf"), eps=eps)
    bounded_x = BoundedTensor(x, ptb)

    logits = bounded_model(bounded_x)
    pred = logits.argmax(dim=1)

    if pred.item() != y.item():
        elapsed = time.time() - start
        return False, elapsed

    num_classes = logits.size(1)
    pred_class = pred.item()

    verified = True

    for j in range(num_classes):
        if j == pred_class:
            continue

        C = torch.zeros((1, 1, num_classes), device=DEVICE)
        C[0, 0, pred_class] = 1.0
        C[0, 0, j] = -1.0

        lb, ub = bounded_model.compute_bounds(
            x=(bounded_x,),
            C=C,
            method="CROWN-IBP"
        )

        if lb.item() <= 0:
            verified = False
            break

    elapsed = time.time() - start
    return verified, elapsed


# =========================================================
# MAIN
# =========================================================
def main():
    print("Running 500-sample CROWN-IBP for MLP SiLU (CPU, venv_lirpa)...")
    print(f"Checkpoint: {MODEL_PATH}")
    print(f"Epsilon: {EPSILON}")

    model = load_model()
    loader = get_mnist_test_loader()

    correct_samples = get_correct_samples(model, loader, max_samples=NUM_SAMPLES)
    print(f"Collected {len(correct_samples)} correctly classified samples.")

    verified_count = 0
    total_time = 0.0

    for idx, (x, y) in enumerate(correct_samples, start=1):
        verified, elapsed = verify_sample_crown_ibp(model, x, y, EPSILON)
        total_time += elapsed

        if verified:
            verified_count += 1

        if idx % 50 == 0 or idx == len(correct_samples):
            print(
                f"[{idx:03d}/{len(correct_samples)}] "
                f"current_verified={verified_count} "
                f"current_rate={100.0 * verified_count / idx:.2f}%"
            )

    total = len(correct_samples)
    verified_pct = (verified_count / total * 100.0) if total > 0 else 0.0
    avg_time = (total_time / total) if total > 0 else 0.0

    print("\n" + "=" * 70)
    print("FINAL 500-SAMPLE MLP SiLU CROWN-IBP SUMMARY")
    print("=" * 70)
    print(
        f"MLP_SiLU: {verified_count}/{total} = {verified_pct:.1f}% | "
        f"Avg time = {avg_time:.6f} s/sample"
    )


if __name__ == "__main__":
    main()