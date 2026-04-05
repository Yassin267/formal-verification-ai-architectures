import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from models.models.mlp import MLP


# =========================
# 1. Configuration
# =========================
BATCH_SIZE = 64
TEST_SUBSET_SIZE = 1000
ACTIVATIONS = ["relu", "gelu", "silu"]
EPSILON = 0.1   # attack strength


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
# 4. FGSM attack function
# =========================
def fgsm_attack(images, epsilon, data_grad):
    # Sign of gradient = direction that increases loss fastest
    sign_data_grad = data_grad.sign()

    # Move image slightly in that "bad" direction
    perturbed_image = images + epsilon * sign_data_grad

    # Keep pixel values valid: MNIST pixels must stay in [0, 1]
    perturbed_image = torch.clamp(perturbed_image, 0, 1)

    return perturbed_image


# =========================
# 5. Clean accuracy function
# =========================
def evaluate_clean(model, loader, device):
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    return 100.0 * correct / total


# =========================
# 6. FGSM evaluation function
# =========================
def evaluate_fgsm(model, loader, device, epsilon):
    model.eval()

    correct = 0
    total = 0
    criterion = nn.CrossEntropyLoss()

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        # IMPORTANT: we need gradients on the input image
        images.requires_grad = True

        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Clear old gradients
        model.zero_grad()

        # Backward pass -> compute gradient of loss wrt input image
        loss.backward()

        # Get gradient on the input
        data_grad = images.grad.data

        # Create attacked image
        perturbed_images = fgsm_attack(images, epsilon, data_grad)

        # Run model on attacked image
        outputs_adv = model(perturbed_images)
        _, predicted_adv = torch.max(outputs_adv, 1)

        total += labels.size(0)
        correct += (predicted_adv == labels).sum().item()

    return 100.0 * correct / total


# =========================
# 7. Evaluate each saved model
# =========================
print("\n" + "=" * 60)
print(f"FGSM EVALUATION (epsilon = {EPSILON})")
print("=" * 60)

for activation_name in ACTIVATIONS:
    print(f"\nEvaluating: {activation_name.upper()}")

    # Rebuild model
    model = MLP(activation_name=activation_name).to(device)

    # Load saved weights
    model_path = f"saved_models/mlp_{activation_name}.pth"
    model.load_state_dict(torch.load(model_path, map_location=device))

    clean_acc = evaluate_clean(model, test_loader, device)
    fgsm_acc = evaluate_fgsm(model, test_loader, device, EPSILON)

    print(f"Clean Accuracy: {clean_acc:.2f}%")
    print(f"FGSM Accuracy : {fgsm_acc:.2f}%")