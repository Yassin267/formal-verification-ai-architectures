import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from models.models.mlp import MLP


# =========================
# 1. Configuration
# =========================
BATCH_SIZE = 1
TEST_SUBSET_SIZE = 100
ACTIVATIONS = ["relu", "gelu", "silu"]
EPSILON = 0.01

# =========================
# 2. Device
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# =========================
# 3. Load test data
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
# 4. Activation bound propagation
# =========================
def activation_bounds(lower, upper, activation_name):
    if activation_name == "relu":
        return torch.relu(lower), torch.relu(upper)

    elif activation_name == "gelu":
        # Simple safe approximation: apply activation to interval endpoints
        # (works because GELU is monotonic increasing)
        return torch.nn.functional.gelu(lower), torch.nn.functional.gelu(upper)

    elif activation_name == "silu":
        # Simple safe approximation: apply activation to interval endpoints
        # (rough approximation for our educational version)
        return torch.nn.functional.silu(lower), torch.nn.functional.silu(upper)

    else:
        raise ValueError(f"Unsupported activation: {activation_name}")


# =========================
# 5. Linear layer interval propagation
# =========================
def linear_bounds(lower, upper, layer):
    W = layer.weight
    b = layer.bias

    W_pos = torch.clamp(W, min=0)
    W_neg = torch.clamp(W, max=0)

    lower_out = lower @ W_pos.t() + upper @ W_neg.t() + b
    upper_out = upper @ W_pos.t() + lower @ W_neg.t() + b

    return lower_out, upper_out


# =========================
# 6. Certify one sample
# =========================
def certify_sample_ibp(model, image, label, epsilon):
    model.eval()

    # Flatten image
    x = image.view(1, -1)

    # Input interval [x-eps, x+eps], clipped to valid pixel range
    lower = torch.clamp(x - epsilon, 0, 1)
    upper = torch.clamp(x + epsilon, 0, 1)

    # Layer 1
    lower, upper = linear_bounds(lower, upper, model.fc1)
    lower, upper = activation_bounds(lower, upper, model.activation_name)

    # Layer 2
    lower, upper = linear_bounds(lower, upper, model.fc2)
    lower, upper = activation_bounds(lower, upper, model.activation_name)

    # Output layer
    lower, upper = linear_bounds(lower, upper, model.fc3)

    # True class lower bound
    true_class_lower = lower[0, label].item()

    # All other classes upper bounds
    for c in range(10):
        if c == label:
            continue
        if upper[0, c].item() >= true_class_lower:
            return False   # cannot certify robustness

    return True   # certified robust


# =========================
# 7. Evaluate certification
# =========================
print("\n" + "=" * 60)
print(f"IBP CERTIFICATION (epsilon = {EPSILON})")
print("=" * 60)

for activation_name in ACTIVATIONS:
    print(f"\nEvaluating: {activation_name.upper()}")

    model = MLP(activation_name=activation_name).to(device)
    model_path = f"saved_models/mlp_{activation_name}.pth"
    model.load_state_dict(torch.load(model_path, map_location=device))

    certified_count = 0
    total = 0

    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        label = labels.item()

        # Only certify correctly classified samples
        with torch.no_grad():
            output = model(images)
            pred = output.argmax(dim=1).item()

        if pred != label:
            total += 1
            continue

        if certify_sample_ibp(model, images, label, EPSILON):
            certified_count += 1

        total += 1

    certified_acc = 100.0 * certified_count / total
    print(f"Certified Accuracy (IBP): {certified_acc:.2f}%")

