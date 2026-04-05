import time
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from models.models.transformer_ffn import TinyTransformerFFN


# =========================
# 1. Configuration
# =========================
BATCH_SIZE = 1
TEST_SUBSET_SIZE = 100
ACTIVATIONS = ["relu", "gelu", "silu"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# =========================
# 2. Load MNIST test subset
# =========================
transform = transforms.ToTensor()

test_dataset_full = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

test_indices = list(range(TEST_SUBSET_SIZE))
test_dataset = Subset(test_dataset_full, test_indices)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)


# =========================
# 3. Evaluation function
# =========================
def evaluate_with_timing(model, loader, device):
    model.eval()

    correct = 0
    total = 0

    start_time = time.perf_counter()

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            preds = outputs.argmax(dim=1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    end_time = time.perf_counter()

    acc = 100.0 * correct / total
    total_time = end_time - start_time
    avg_time_per_sample = total_time / total

    return acc, total_time, avg_time_per_sample


# =========================
# 4. Run for all activations
# =========================
for activation_name in ACTIVATIONS:
    print("\n" + "=" * 70)
    print(f"TRANSFORMER_FFN CLEAN + TIMING | Activation: {activation_name}")
    print("=" * 70)

    model = TinyTransformerFFN(
        img_size=28,
        patch_size=7,
        in_channels=1,
        num_classes=10,
        embed_dim=64,
        num_heads=4,
        depth=1,
        mlp_ratio=2.0,
        activation=activation_name
    ).to(device)

    model.load_state_dict(
        torch.load(f"saved_models/transformer_ffn_{activation_name}.pth", map_location=device)
    )

    acc, total_time, avg_time_per_sample = evaluate_with_timing(model, test_loader, device)

    print(f"Clean Accuracy (100-sample subset): {acc:.2f}%")
    print(f"Total Inference Time: {total_time:.4f} seconds")
    print(f"Average Inference Time per Sample: {avg_time_per_sample:.6f} seconds")