import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from models.models.mlp import MLP
from models.models.transformer_ffn_verifiable_new import TinyTransformerFFN  # ← updated
from models.models.token_mlp import TokenMLP

# =========================
# 0. Argument parser
# =========================
parser = argparse.ArgumentParser()
parser.add_argument(
    "--dataset",
    type=str,
    default="mnist",
    choices=["mnist", "fashion_mnist"],
    help="Dataset to use: mnist or fashion_mnist"
)
args = parser.parse_args()

DATASET = args.dataset
print(f"\nDataset: {DATASET.upper()}")

# =========================
# 1. Configuration
# =========================
BATCH_SIZE = 64
LEARNING_RATE = 0.001
EPOCHS = 5
TRAIN_SUBSET_SIZE = 5000
TEST_SUBSET_SIZE = 1000

ACTIVATIONS = ["relu", "gelu", "silu"]
MODEL_TYPES = ["mlp", "transformer_ffn", "token_mlp"]

# Save models and results in dataset-specific folders
MODEL_SAVE_DIR = f"saved_models/{DATASET}"
RESULTS_FILE = f"results_{DATASET}.txt"

os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

# =========================
# 2. Device setup
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# =========================
# 3. Load dataset
# =========================
transform = transforms.ToTensor()

# One line difference between MNIST and Fashion-MNIST
dataset_class = datasets.MNIST if DATASET == "mnist" else datasets.FashionMNIST

train_dataset_full = dataset_class(
    root="./data", train=True, download=True, transform=transform
)
test_dataset_full = dataset_class(
    root="./data", train=False, download=True, transform=transform
)

train_dataset = Subset(train_dataset_full, list(range(TRAIN_SUBSET_SIZE)))
test_dataset = Subset(test_dataset_full, list(range(TEST_SUBSET_SIZE)))

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)


# =========================
# 4. Training function
# =========================
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    return total_loss / len(loader), 100.0 * correct / total


# =========================
# 5. Evaluation function
# =========================
def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    return 100.0 * correct / total


# =========================
# 6. Run experiments
# =========================
results = {}

for model_type in MODEL_TYPES:
    results[model_type] = {}

    for activation_name in ACTIVATIONS:
        print("\n" + "=" * 60)
        print(f"Training {model_type.upper()} | activation: {activation_name} | dataset: {DATASET}")
        print("=" * 60)

        if model_type == "mlp":
            model = MLP(activation_name=activation_name).to(device)

        elif model_type == "transformer_ffn":
            model = TinyTransformerFFN(
                activation=activation_name,
                embed_dim=64,
                num_heads=1,      # 1 head for verifier compatibility
                depth=1,
                mlp_ratio=2.0,
                patch_size=7
            ).to(device)

        elif model_type == "token_mlp":
            model = TokenMLP(
                img_size=28,
                patch_size=7,
                in_channels=1,
                num_classes=10,
                token_dim=32,
                hidden_dim=64,
                activation_name=activation_name
            ).to(device)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

        for epoch in range(EPOCHS):
            train_loss, train_acc = train_one_epoch(
                model, train_loader, criterion, optimizer, device
            )
            test_acc = evaluate(model, test_loader, device)
            print(f"Epoch [{epoch+1}/{EPOCHS}] | "
                  f"Train Loss: {train_loss:.4f} | "
                  f"Train Acc: {train_acc:.2f}% | "
                  f"Test Acc: {test_acc:.2f}%")

        results[model_type][activation_name] = {
            "train_loss": train_loss,
            "train_acc": train_acc,
            "test_acc": test_acc
        }

        model_path = os.path.join(MODEL_SAVE_DIR, f"{model_type}_{activation_name}.pth")
        torch.save(model.state_dict(), model_path)
        print(f"Saved: {model_path}")


# =========================
# 7. Print and save results
# =========================
print("\n" + "=" * 80)
print(f"FINAL COMPARISON — {DATASET.upper()}")
print("=" * 80)

lines = [f"FINAL COMPARISON — {DATASET.upper()}\n", "=" * 80 + "\n"]

for model_type, model_results in results.items():
    print(f"\nMODEL: {model_type.upper()}")
    print("-" * 80)
    lines.append(f"\nMODEL: {model_type.upper()}\n")
    lines.append("-" * 80 + "\n")

    for activation_name, metrics in model_results.items():
        line = (f"{activation_name.upper():<10} | "
                f"Train Loss: {metrics['train_loss']:.4f} | "
                f"Train Acc: {metrics['train_acc']:.2f}% | "
                f"Test Acc: {metrics['test_acc']:.2f}%")
        print(line)
        lines.append(line + "\n")

with open(RESULTS_FILE, "w") as f:
    f.writelines(lines)

print(f"\nSaved results to: {RESULTS_FILE}")
print("Experiment complete!")