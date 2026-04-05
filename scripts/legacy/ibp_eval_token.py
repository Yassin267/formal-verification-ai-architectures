import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from models.models.token_mlp import TokenMLP


# =========================
# 1. Configuration
# =========================
BATCH_SIZE = 1
TEST_SUBSET_SIZE = 100
EPSILON = 0.001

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
# 3. Basic IBP helpers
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
        # Monotone approximation (same style as your current IBP)
        return torch.nn.functional.gelu(lower), torch.nn.functional.gelu(upper)

    elif activation_name == "silu":
        # Monotone approximation (same style as your current IBP)
        return torch.nn.functional.silu(lower), torch.nn.functional.silu(upper)

    else:
        raise ValueError(f"Unsupported activation: {activation_name}")


# =========================
# 4. Patch extraction for interval bounds
# =========================
def extract_patches_bounds(lower_img, upper_img, patch_size=7):
    # lower_img, upper_img shape: (1, 1, 28, 28)

    p = patch_size

    lower_patches = lower_img.unfold(2, p, p).unfold(3, p, p)
    upper_patches = upper_img.unfold(2, p, p).unfold(3, p, p)

    # (1, 1, H/p, W/p, p, p)
    lower_patches = lower_patches.contiguous().view(1, 1, -1, p, p)
    upper_patches = upper_patches.contiguous().view(1, 1, -1, p, p)

    # (1, num_patches, 1, p, p)
    lower_patches = lower_patches.permute(0, 2, 1, 3, 4).contiguous()
    upper_patches = upper_patches.permute(0, 2, 1, 3, 4).contiguous()

    # (1, num_patches, patch_dim)
    lower_patches = lower_patches.view(1, -1, p * p)
    upper_patches = upper_patches.view(1, -1, p * p)

    return lower_patches, upper_patches


# =========================
# 5. Apply linear layer to every token
# =========================
def token_linear_bounds(lower_tokens, upper_tokens, layer):
    # lower_tokens, upper_tokens: (1, num_patches, patch_dim or token_dim)

    num_tokens = lower_tokens.shape[1]

    lower_out_list = []
    upper_out_list = []

    for i in range(num_tokens):
        l_i = lower_tokens[:, i, :]
        u_i = upper_tokens[:, i, :]

        l_out, u_out = linear_bounds(l_i, u_i, layer)

        lower_out_list.append(l_out.unsqueeze(1))
        upper_out_list.append(u_out.unsqueeze(1))

    lower_out = torch.cat(lower_out_list, dim=1)
    upper_out = torch.cat(upper_out_list, dim=1)

    return lower_out, upper_out


# =========================
# 6. Flatten token bounds
# =========================
def flatten_token_bounds(lower_tokens, upper_tokens):
    lower_flat = lower_tokens.view(lower_tokens.size(0), -1)
    upper_flat = upper_tokens.view(upper_tokens.size(0), -1)
    return lower_flat, upper_flat


# =========================
# 7. Certify one sample for TokenMLP
# =========================
def certify_sample_ibp_token(model, image, label, epsilon):
    model.eval()

    # Input interval
    lower_img = torch.clamp(image - epsilon, 0, 1)
    upper_img = torch.clamp(image + epsilon, 0, 1)

    # 1) Patch extraction
    lower, upper = extract_patches_bounds(lower_img, upper_img, patch_size=model.patch_size)

    # 2) token_fc on each patch
    lower, upper = token_linear_bounds(lower, upper, model.token_fc)
    lower, upper = activation_bounds(lower, upper, model.activation_name)

    # 3) Flatten all token embeddings
    lower, upper = flatten_token_bounds(lower, upper)

    # 4) Classifier head
    lower, upper = linear_bounds(lower, upper, model.fc1)
    lower, upper = activation_bounds(lower, upper, model.activation_name)

    lower, upper = linear_bounds(lower, upper, model.fc2)
    lower, upper = activation_bounds(lower, upper, model.activation_name)

    lower, upper = linear_bounds(lower, upper, model.fc3)

    # 5) Certification check
    true_class_lower = lower[0, label].item()

    for c in range(10):
        if c != label and upper[0, c].item() >= true_class_lower:
            return False

    return True


# =========================
# 8. Run evaluation
# =========================
for activation_name in ACTIVATIONS:
    print("\n" + "=" * 60)
    print(f"IBP Certification: TOKEN_MLP | Activation: {activation_name}")
    print("=" * 60)

    model = TokenMLP(
        img_size=28,
        patch_size=7,
        in_channels=1,
        num_classes=10,
        token_dim=32,
        hidden_dim=64,
        activation_name=activation_name
    ).to(device)

    model.load_state_dict(
        torch.load(f"saved_models/token_mlp_{activation_name}.pth", map_location=device)
    )

    certified_count = 0
    total = 0

    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        label = labels.item()

        # Only certify correctly classified samples
        with torch.no_grad():
            pred = model(images).argmax(dim=1).item()

        if pred == label and certify_sample_ibp_token(model, images, label, EPSILON):
            certified_count += 1

        total += 1

    certified_acc = 100.0 * certified_count / total
    print(f"Certified Accuracy (IBP, epsilon={EPSILON}): {certified_acc:.2f}%")