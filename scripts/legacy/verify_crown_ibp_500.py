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
SAVED_MODELS_DIR = "saved_models"
NUM_SAMPLES = 500

MODEL_CONFIGS = [
    {
        "name": "MLP_ReLU",
        "type": "mlp",
        "activation": "relu",
        "checkpoint": os.path.join(SAVED_MODELS_DIR, "mlp_relu.pth"),
        "eps": 0.01,
    },
    {
        "name": "TokenMLP_ReLU",
        "type": "token_mlp",
        "activation": "relu",
        "checkpoint": os.path.join(SAVED_MODELS_DIR, "token_mlp_relu.pth"),
        "eps": 0.001,
    },
    {
        "name": "TokenMLP_SiLU",
        "type": "token_mlp",
        "activation": "silu",
        "checkpoint": os.path.join(SAVED_MODELS_DIR, "token_mlp_silu.pth"),
        "eps": 0.001,
    },
]


# =========================================================
# MODELS
# =========================================================
class MLP(nn.Module):
    def __init__(self, activation_name="relu"):
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)
        self.act = self._get_activation(activation_name)

    def _get_activation(self, name):
        name = name.lower()
        if name == "relu":
            return nn.ReLU()
        elif name == "silu":
            return nn.SiLU()
        else:
            raise ValueError(f"Unsupported activation: {name}")

    def forward(self, x):
        x = x.view(x.size(0), -1)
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
        activation_name="relu",
    ):
        super().__init__()

        assert img_size % patch_size == 0
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels

        self.num_patches_per_dim = img_size // patch_size
        self.num_patches = self.num_patches_per_dim * self.num_patches_per_dim
        self.patch_dim = in_channels * patch_size * patch_size

        self.token_fc = nn.Linear(self.patch_dim, token_dim)

        self.fc1 = nn.Linear(self.num_patches * token_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, num_classes)

        self.act = self._get_activation(activation_name)

    def _get_activation(self, name):
        name = name.lower()
        if name == "relu":
            return nn.ReLU()
        elif name == "silu":
            return nn.SiLU()
        else:
            raise ValueError(f"Unsupported activation: {name}")

    def extract_patches(self, x):
        # IMPORTANT: reshape/permute only (not unfold)
        B, C, H, W = x.shape
        p = self.patch_size

        x = x.reshape(B, C, H // p, p, W // p, p)
        x = x.permute(0, 2, 4, 1, 3, 5)
        x = x.reshape(B, self.num_patches, self.patch_dim)
        return x

    def forward(self, x):
        patches = self.extract_patches(x)
        tokens = self.token_fc(patches)
        x = tokens.reshape(x.size(0), -1)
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
def load_model(config):
    if config["type"] == "mlp":
        model = MLP(activation_name=config["activation"])
    elif config["type"] == "token_mlp":
        model = TokenMLP(activation_name=config["activation"])
    else:
        raise ValueError(f"Unknown model type: {config['type']}")

    state_dict = torch.load(config["checkpoint"], map_location=DEVICE)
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


def run_crown_ibp(config, loader):
    print(f"\n=== 500-Sample CROWN-IBP: {config['name']} ===")
    print(f"Checkpoint: {config['checkpoint']}")
    print(f"Epsilon: {config['eps']}")

    model = load_model(config)
    correct_samples = get_correct_samples(model, loader, max_samples=NUM_SAMPLES)

    print(f"Collected {len(correct_samples)} correctly classified samples.")

    verified_count = 0
    total_time = 0.0

    for idx, (x, y) in enumerate(correct_samples, start=1):
        verified, elapsed = verify_sample_crown_ibp(model, x, y, config["eps"])
        total_time += elapsed

        if verified:
            verified_count += 1

        # Print every 50 samples only (cleaner and faster)
        if idx % 50 == 0 or idx == len(correct_samples):
            print(
                f"[{idx:03d}/{len(correct_samples)}] "
                f"current_verified={verified_count} "
                f"current_rate={100.0 * verified_count / idx:.2f}%"
            )

    total = len(correct_samples)
    verified_pct = (verified_count / total * 100.0) if total > 0 else 0.0
    avg_time = (total_time / total) if total > 0 else 0.0

    print(f"\nRESULTS for {config['name']}:")
    print(f"CROWN-IBP verified: {verified_count}/{total} = {verified_pct:.1f}%")
    print(f"Avg CROWN-IBP time: {avg_time:.6f} s/sample")

    return {
        "name": config["name"],
        "verified_count": verified_count,
        "total": total,
        "verified_pct": verified_pct,
        "avg_time": avg_time,
    }


# =========================================================
# MAIN
# =========================================================
def main():
    print("Running 500-sample CROWN-IBP expansion (CPU, venv_lirpa)...")
    loader = get_mnist_test_loader()

    all_results = []
    for config in MODEL_CONFIGS:
        result = run_crown_ibp(config, loader)
        all_results.append(result)

    print("\n" + "=" * 70)
    print("FINAL 500-SAMPLE CROWN-IBP SUMMARY")
    print("=" * 70)
    for r in all_results:
        print(
            f"{r['name']}: "
            f"{r['verified_count']}/{r['total']} = {r['verified_pct']:.1f}% | "
            f"Avg time = {r['avg_time']:.6f} s/sample"
        )


if __name__ == "__main__":
    main()