import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.perturbations import PerturbationLpNorm


# =========================================================
# 1) TOKENMLP with verifier-friendly approximate GELU
#    IMPORTANT: NOT exact GELU
# =========================================================
class TokenMLP(nn.Module):
    def __init__(
        self,
        img_size=28,
        patch_size=7,
        in_channels=1,
        num_classes=10,
        token_dim=32,
        hidden_dim=64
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
        self.patch_dim = in_channels * patch_size * patch_size  # 49

        # verifier-friendly GELU approximation
        self.act = nn.GELU(approximate="tanh")

        self.token_fc = nn.Linear(self.patch_dim, token_dim)              # 49 -> 32
        self.fc1 = nn.Linear(self.num_patches * token_dim, hidden_dim)    # 512 -> 64
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)                      # 64 -> 64
        self.fc3 = nn.Linear(hidden_dim, num_classes)                     # 64 -> 10

    def extract_patches(self, x):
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
        tokens = self.act(self.token_fc(patches))    # [B, 16, 32]

        x = tokens.reshape(x.size(0), -1)            # [B, 512]
        x = self.act(self.fc1(x))                    # [B, 64]
        x = self.act(self.fc2(x))                    # [B, 64]
        x = self.fc3(x)                              # [B, 10]

        return x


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

model = TokenMLP(
    img_size=28,
    patch_size=7,
    in_channels=1,
    num_classes=10,
    token_dim=32,
    hidden_dim=64
).to(device)

state_dict = torch.load("saved_models/token_mlp_gelu.pth", map_location=device)
model.load_state_dict(state_dict)
model.eval()


# =========================================================
# 4) DATA
# =========================================================
transform = transforms.ToTensor()
test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

# Optional quick sanity check
x0, y0 = test_dataset[0]
x0 = x0.unsqueeze(0).to(device)
with torch.no_grad():
    pred0 = model(x0).argmax(dim=1).item()
print(f"Sanity check (TokenMLP approx GELU) first sample prediction: {pred0}, true label: {y0}")


# =========================================================
# 5) WRAP MODEL
# =========================================================
dummy_input = torch.zeros(1, 1, 28, 28, device=device)
bounded_model = BoundedModule(model, dummy_input, device=device)


# =========================================================
# 6) CERTIFICATION LOOP
# =========================================================
epsilon = 0.001
ptb = PerturbationLpNorm(norm=float("inf"), eps=epsilon)

target_correct = 50
num_correct_used = 0

ibp_certified = 0
cibp_certified = 0

ibp_times = []
cibp_times = []

print(f"\nEvaluating {target_correct} correctly classified TokenMLP GELU(tanh-approx) samples at eps={epsilon}\n")

with torch.no_grad():
    for x, y in test_loader:
        x = x.to(device)
        y = y.to(device)

        logits = model(x)
        pred = logits.argmax(dim=1)

        if pred.item() != y.item():
            continue

        num_correct_used += 1
        pred_class = pred.item()

        x_bounded = BoundedTensor(x, ptb)

        # IBP
        start = time.time()
        lb_ibp, ub_ibp = bounded_model.compute_bounds(
            x=(x_bounded,),
            method="IBP"
        )
        ibp_time = time.time() - start
        ibp_times.append(ibp_time)

        cert_ibp = certified_from_bounds(lb_ibp, ub_ibp, pred_class)
        if cert_ibp:
            ibp_certified += 1

        # CROWN-IBP
        start = time.time()
        lb_cibp, ub_cibp = bounded_model.compute_bounds(
            x=(x_bounded,),
            method="CROWN-IBP"
        )
        cibp_time = time.time() - start
        cibp_times.append(cibp_time)

        cert_cibp = certified_from_bounds(lb_cibp, ub_cibp, pred_class)
        if cert_cibp:
            cibp_certified += 1

        print(
            f"Sample {num_correct_used:2d} | "
            f"label={y.item()} pred={pred_class} | "
            f"IBP={cert_ibp} ({ibp_time:.4f}s) | "
            f"CROWN-IBP={cert_cibp} ({cibp_time:.4f}s)"
        )

        if num_correct_used >= target_correct:
            break


# =========================================================
# 7) SUMMARY
# =========================================================
if num_correct_used == 0:
    raise RuntimeError("No correctly classified samples found.")

avg_ibp = sum(ibp_times) / len(ibp_times)
avg_cibp = sum(cibp_times) / len(cibp_times)

print("\n" + "=" * 78)
print("SUMMARY (TokenMLP GELU tanh-approx, 50 correctly classified samples)")
print("=" * 78)
print("NOTE: This uses nn.GELU(approximate='tanh') with GELU-trained weights.")
print("      This is a verifier-friendly approximation study, NOT exact GELU.")
print(f"Epsilon: {epsilon}")
print(f"Samples used: {num_correct_used}")
print(f"IBP certified: {ibp_certified}/{num_correct_used} = {100.0 * ibp_certified / num_correct_used:.1f}%")
print(f"CROWN-IBP certified: {cibp_certified}/{num_correct_used} = {100.0 * cibp_certified / num_correct_used:.1f}%")
print(f"Avg IBP time/sample: {avg_ibp:.6f} s")
print(f"Avg CROWN-IBP time/sample: {avg_cibp:.6f} s")