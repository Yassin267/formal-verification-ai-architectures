import time
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from models.models.mlp import MLP


# =========================
# 1. Configuration
# =========================
BATCH_SIZE = 1
TEST_SUBSET_SIZE = 100
EPSILON = 0.01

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
# 3. IBP helper functions
# =========================
def linear_bounds(lower, upper, layer):
    W = layer.weight
    b = layer.bias

    W_pos = torch.clamp(W, min=0)
    W_neg = torch.clamp(W, max=0)

    lower_out = lower @ W_pos.t() + upper @ W_neg.t() + b
    upper_out = upper @ W_pos.t() + lower @ W_neg.t() + b

    return lower_out, upper_out


def activation_bounds(lower, upper, activation_name):
    if activation_name == "relu":
        return torch.relu(lower), torch.relu(upper)

    elif activation_name == "gelu":
        return torch.nn.functional.gelu(lower), torch.nn.functional.gelu(upper)

    elif activation_name == "silu":
        return torch.nn.functional.silu(lower), torch.nn.functional.silu(upper)

    else:
        raise ValueError(f"Unsupported activation: {activation_name}")


def certify_sample_ibp(model, image, label, epsilon):
    model.eval()

    x = image.view(1, -1)

    # Input interval
    lower = torch.clamp(x - epsilon, 0, 1)
    upper = torch.clamp(x + epsilon, 0, 1)

    # Propagate through MLP
    lower, upper = linear_bounds(lower, upper, model.fc1)
    lower, upper = activation_bounds(lower, upper, model.activation_name)

    lower, upper = linear_bounds(lower, upper, model.fc2)
    lower, upper = activation_bounds(lower, upper, model.activation_name)

    lower, upper = linear_bounds(lower, upper, model.fc3)

    # Certification check
    true_class_lower = lower[0, label].item()

    for c in range(10):
        if c != label and upper[0, c].item() >= true_class_lower:
            return False

    return True


# =========================
# 4. Run timed evaluation
# =========================
for activation_name in ACTIVATIONS:
    print("\n" + "=" * 70)
    print(f"MLP IBP + TIMING | Activation: {activation_name} | epsilon={EPSILON}")
    print("=" * 70)

    model = MLP(activation_name=activation_name).to(device)
    model.load_state_dict(
        torch.load(f"saved_models/mlp_{activation_name}.pth", map_location=device)
    )
    model.eval()

    certified_count = 0
    total = 0

    start_time = time.perf_counter()

    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        label = labels.item()

        # Only certify correctly classified samples
        with torch.no_grad():
            pred = model(images).argmax(dim=1).item()

        if pred == label and certify_sample_ibp(model, images, label, EPSILON):
            certified_count += 1

        total += 1

    end_time = time.perf_counter()

    certified_acc = 100.0 * certified_count / total
    total_time = end_time - start_time
    avg_time_per_sample = total_time / total

    print(f"Certified Accuracy: {certified_acc:.2f}%")
    print(f"Total Verification Time: {total_time:.4f} seconds")
    print(f"Average Time per Sample: {avg_time_per_sample:.6f} seconds")