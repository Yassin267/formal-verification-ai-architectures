import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.perturbations import PerturbationLpNorm


# =========================================================
# CONFIG
# =========================================================
DEVICE = "cpu"
NUM_SAMPLES = 500
EPSILONS = [0.001, 0.005, 0.01]


# =========================================================
# MODELS (EXACT CHECKPOINT-MATCHING)
# =========================================================
class MLP(nn.Module):
    def __init__(self, activation_name="relu"):
        super().__init__()

        if activation_name == "relu":
            self.act = nn.ReLU()
        elif activation_name == "gelu":
            self.act = nn.GELU()
        elif activation_name == "silu":
            self.act = nn.SiLU()
        else:
            raise ValueError(f"Unsupported activation: {activation_name}")

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(28 * 28, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)

    def forward(self, x):
        x = self.flatten(x)
        x = self.act(self.fc1(x))
        x = self.act(self.fc2(x))
        x = self.fc3(x)
        return x


class TokenMLP(nn.Module):
    def __init__(
        self,
        img_size=28,
        patch_size=7,
        in_channels=1,
        num_classes=10,
        token_dim=32,
        hidden_dim=64,
        activation_name="relu"
    ):
        super().__init__()

        assert img_size % patch_size == 0

        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.token_dim = token_dim
        self.hidden_dim = hidden_dim

        self.num_patches_per_side = img_size // patch_size
        self.num_patches = self.num_patches_per_side * self.num_patches_per_side
        self.patch_dim = in_channels * patch_size * patch_size  # 49 for MNIST

        if activation_name == "relu":
            self.act = nn.ReLU()
        elif activation_name == "gelu":
            self.act = nn.GELU()
        elif activation_name == "silu":
            self.act = nn.SiLU()
        else:
            raise ValueError(f"Unsupported activation: {activation_name}")

        self.token_fc = nn.Linear(self.patch_dim, token_dim)              # 49 -> 32
        self.fc1 = nn.Linear(self.num_patches * token_dim, hidden_dim)    # 16*32=512 -> 64
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)                      # 64 -> 64
        self.fc3 = nn.Linear(hidden_dim, num_classes)                     # 64 -> 10

    def extract_patches(self, x):
        """
        Verifier-friendly patch extraction:
        reshape + permute only (not unfold).
        """
        B = x.size(0)
        p = self.patch_size

        patches = x.reshape(
            B,
            self.in_channels,
            self.num_patches_per_side,
            p,
            self.num_patches_per_side,
            p
        )
        patches = patches.permute(0, 2, 4, 1, 3, 5)
        patches = patches.reshape(B, self.num_patches, self.patch_dim)

        return patches

    def forward(self, x):
        patches = self.extract_patches(x)            # [B, 16, 49]
        tokens = self.act(self.token_fc(patches))    # IMPORTANT: exact checkpoint-matching

        x = tokens.reshape(x.size(0), -1)            # [B, 512]
        x = self.act(self.fc1(x))                    # [B, 64]
        x = self.act(self.fc2(x))                    # [B, 64]
        x = self.fc3(x)                              # [B, 10]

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
def load_model(model_name):
    if model_name == "MLP ReLU":
        model = MLP(activation_name="relu")
        checkpoint = "saved_models/mlp_relu.pth"
    elif model_name == "TokenMLP ReLU":
        model = TokenMLP(
            img_size=28,
            patch_size=7,
            in_channels=1,
            num_classes=10,
            token_dim=32,
            hidden_dim=64,
            activation_name="relu"
        )
        checkpoint = "saved_models/token_mlp_relu.pth"
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    state_dict = torch.load(checkpoint, map_location=DEVICE)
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


def verify_sample_crown_ibp_margin_spec(model, x, y, eps):
    """
    Old-style, thesis-safe verification:
    pairwise margin specification with C matrix.
    This is the method you should trust more than raw output interval overlap.
    """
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


def run_model_sweep(model_name, loader):
    print("\n" + "=" * 100)
    print(f"MODEL: {model_name}")
    print("=" * 100)

    model = load_model(model_name)
    correct_samples = get_correct_samples(model, loader, max_samples=NUM_SAMPLES)

    print(f"Collected {len(correct_samples)} correctly classified samples.")

    results = {}

    for eps in EPSILONS:
        print("\n" + "-" * 100)
        print(f"{model_name} | CROWN-IBP margin-spec sweep | eps = {eps}")
        print("-" * 100)

        verified_count = 0
        total_time = 0.0

        for idx, (x, y) in enumerate(correct_samples, start=1):
            verified, elapsed = verify_sample_crown_ibp_margin_spec(model, x, y, eps)
            total_time += elapsed

            if verified:
                verified_count += 1

            if idx % 50 == 0 or idx == len(correct_samples):
                print(
                    f"[{idx:03d}/{len(correct_samples)}] "
                    f"verified={verified_count} "
                    f"rate={100.0 * verified_count / idx:.2f}%"
                )

        total = len(correct_samples)
        verified_pct = 100.0 * verified_count / total
        avg_time = total_time / total

        results[eps] = {
            "verified_count": verified_count,
            "total": total,
            "verified_pct": verified_pct,
            "avg_time": avg_time,
        }

        print("\nRESULT")
        print(f"CROWN-IBP verified: {verified_count}/{total} = {verified_pct:.1f}%")
        print(f"Avg time: {avg_time:.6f} s/sample")

    return results


# =========================================================
# MAIN
# =========================================================
def main():
    print("Running matched-epsilon 500-sample CROWN-IBP sweep (margin-spec, CPU, venv_lirpa)...")
    loader = get_mnist_test_loader()

    all_results = {}

    for model_name in ["MLP ReLU", "TokenMLP ReLU"]:
        all_results[model_name] = run_model_sweep(model_name, loader)

    # =========================================================
    # FINAL TABLE
    # =========================================================
    print("\n" + "=" * 120)
    print("MATCHED-EPSILON CROWN-IBP COMPARISON (500 correctly classified samples, margin-spec)")
    print("=" * 120)
    print(f"{'Model':<20} {'Epsilon':<12} {'Certified':<22} {'Certified %':<14} {'Avg Time / Sample':<18}")
    print("-" * 120)

    for model_name in ["MLP ReLU", "TokenMLP ReLU"]:
        for eps in EPSILONS:
            r = all_results[model_name][eps]
            print(
                f"{model_name:<20} "
                f"{eps:<12} "
                f"{r['verified_count']}/{r['total']:<20} "
                f"{r['verified_pct']:.1f}%{'':<11} "
                f"{r['avg_time']:.6f} s"
            )

    # =========================================================
    # THESIS-READY GAP SUMMARY
    # =========================================================
    print("\n" + "=" * 120)
    print("THESIS-READY INTERPRETATION")
    print("=" * 120)

    for eps in EPSILONS:
        mlp = all_results["MLP ReLU"][eps]
        tok = all_results["TokenMLP ReLU"][eps]
        gap = tok["verified_pct"] - mlp["verified_pct"]

        print(
            f"At eps = {eps}: "
            f"MLP ReLU = {mlp['verified_pct']:.1f}%, "
            f"TokenMLP ReLU = {tok['verified_pct']:.1f}% "
            f"(TokenMLP - MLP gap = {gap:+.1f} percentage points)"
        )


if __name__ == "__main__":
    main()