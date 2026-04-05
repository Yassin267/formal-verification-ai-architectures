import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.perturbations import PerturbationLpNorm


# =========================================================
# 1) REAL TRANSFORMERFFN MODEL (verifier-aware tiny patches)
# =========================================================
def get_activation(name):
    name = name.lower()
    if name == "relu":
        return nn.ReLU()
    elif name == "gelu":
        return nn.GELU()
    elif name == "silu":
        return nn.SiLU()
    else:
        raise ValueError(f"Unsupported activation: {name}")


class TransformerEncoderBlock(nn.Module):
    def __init__(self, embed_dim=64, num_heads=4, mlp_ratio=2.0, activation="relu", dropout=0.0):
        super().__init__()

        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        self.norm2 = nn.LayerNorm(embed_dim)

        hidden_dim = int(embed_dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            get_activation(activation),
            nn.Linear(hidden_dim, embed_dim)
        )

    def forward(self, x):
        # Self-attention block with residual
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm, need_weights=False)
        x = x + attn_out

        # FFN block with residual
        x_norm = self.norm2(x)
        x = x + self.ffn(x_norm)

        return x


class TinyTransformerFFN(nn.Module):
    def __init__(
        self,
        img_size=28,
        patch_size=7,
        in_channels=1,
        num_classes=10,
        embed_dim=64,
        num_heads=4,
        depth=1,
        mlp_ratio=2.0,
        activation="relu"
    ):
        super().__init__()

        assert img_size % patch_size == 0, "img_size must be divisible by patch_size"

        self.patch_size = patch_size
        self.in_channels = in_channels
        self.num_patches_per_side = img_size // patch_size
        self.num_patches = self.num_patches_per_side * self.num_patches_per_side
        self.patch_dim = in_channels * patch_size * patch_size

        # Patch projection
        self.patch_embed = nn.Linear(self.patch_dim, embed_dim)

        # Learnable CLS token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # Positional embeddings
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))

        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerEncoderBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                activation=activation
            )
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def extract_patches(self, x):
        """
        Verifier-friendly equivalent to non-overlapping unfold patch extraction.
        Replaces x.unfold(...).unfold(...) with reshape/permute patchification.
        """
        B = x.size(0)
        p = self.patch_size

        # x: [B, C, 28, 28]
        # -> [B, C, 4, 7, 4, 7]
        patches = x.reshape(
            B,
            self.in_channels,
            self.num_patches_per_side,
            p,
            self.num_patches_per_side,
            p
        )

        # -> [B, 4, 4, C, 7, 7]
        patches = patches.permute(0, 2, 4, 1, 3, 5)

        # -> [B, 16, 49]
        patches = patches.reshape(B, self.num_patches, self.patch_dim)

        return patches

    def forward(self, x):
        B = x.size(0)

        # 1) Split image into patches
        patches = self.extract_patches(x)

        # 2) Project patches to embeddings
        x = self.patch_embed(patches)

        # 3) Add CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)

        # 4) Add position embeddings
        x = x + self.pos_embed

        # 5) Transformer encoder blocks
        for block in self.blocks:
            x = block(x)

        # 6) Classification from CLS token
        x = self.norm(x)

        # Verifier-friendlier than x[:, 0]
        cls_output = x[:, :1, :].squeeze(1)

        logits = self.head(cls_output)
        return logits


# =========================================================
# 2) CERTIFICATION HELPER
# =========================================================
def certified_from_bounds(lb, ub, pred_class):
    for cls in range(lb.shape[1]):
        if cls == pred_class:
            continue
        if lb[0, pred_class] <= ub[0, cls]:
            return False
    return True


# =========================================================
# 3) LOAD MODEL
# =========================================================
device = torch.device("cpu")

model = TinyTransformerFFN(
    img_size=28,
    patch_size=7,
    in_channels=1,
    num_classes=10,
    embed_dim=64,
    num_heads=4,
    depth=1,
    mlp_ratio=2.0,
    activation="relu"
).to(device)

state_dict = torch.load("saved_models/transformer_ffn_relu.pth", map_location=device)
model.load_state_dict(state_dict)
model.eval()


# =========================================================
# 4) FIND ONE CORRECTLY CLASSIFIED SAMPLE
# =========================================================
transform = transforms.ToTensor()
test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

x = None
y = None
pred = None

with torch.no_grad():
    for x_batch, y_batch in test_loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        logits = model(x_batch)
        pred_batch = logits.argmax(dim=1)

        if pred_batch.item() == y_batch.item():
            x = x_batch
            y = y_batch
            pred = pred_batch
            break

if x is None:
    raise RuntimeError("Could not find a correctly classified sample.")

print("Using correctly classified TransformerFFN sample")
print(f"True label: {y.item()}")
print(f"Pred label: {pred.item()}")


# =========================================================
# 5) WRAP MODEL
# =========================================================
dummy_input = torch.zeros_like(x)
bounded_model = BoundedModule(model, dummy_input, device=device)


# =========================================================
# 6) VERIFY
# =========================================================
epsilon = 0.001
ptb = PerturbationLpNorm(norm=float("inf"), eps=epsilon)
x_bounded = BoundedTensor(x, ptb)

# IBP
start = time.time()
lb_ibp, ub_ibp = bounded_model.compute_bounds(
    x=(x_bounded,),
    method="IBP"
)
time_ibp = time.time() - start
cert_ibp = certified_from_bounds(lb_ibp, ub_ibp, pred.item())

print("\n=== IBP ===")
print(f"Epsilon: {epsilon}")
print(f"Time: {time_ibp:.6f} s")
print(f"Certified: {cert_ibp}")

# CROWN-IBP
start = time.time()
lb_cibp, ub_cibp = bounded_model.compute_bounds(
    x=(x_bounded,),
    method="CROWN-IBP"
)
time_cibp = time.time() - start
cert_cibp = certified_from_bounds(lb_cibp, ub_cibp, pred.item())

print("\n=== CROWN-IBP ===")
print(f"Epsilon: {epsilon}")
print(f"Time: {time_cibp:.6f} s")
print(f"Certified: {cert_cibp}")