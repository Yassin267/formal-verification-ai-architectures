import time
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.perturbations import PerturbationLpNorm

from models.models.transformer_ffn_verifiable import TinyTransformerFFN

ACTIVATION   = "gelu"
DATASET      = "mnist"
EPSILON = 0.0000001
NUM_SAMPLES  = 50

device = torch.device("cpu")

model = TinyTransformerFFN(
    img_size=28, patch_size=7, in_channels=1, num_classes=10,
    embed_dim=64, num_heads=1, depth=1, mlp_ratio=2.0, activation=ACTIVATION
).to(device)

checkpoint_path = f"saved_models/{DATASET}/transformer_ffn_{ACTIVATION}.pth"
state_dict = torch.load(checkpoint_path, map_location=device)
model.load_state_dict(state_dict)
model.eval()
print(f"Loaded: {checkpoint_path}")

transform = transforms.ToTensor()
dataset_class = datasets.MNIST if DATASET == "mnist" else datasets.FashionMNIST
test_dataset = dataset_class(root="./data", train=False, download=True, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

samples = []
with torch.no_grad():
    for x_batch, y_batch in test_loader:
        if len(samples) >= NUM_SAMPLES:
            break
        x_batch = x_batch.to(device)
        pred = model(x_batch).argmax(dim=1).item()
        if pred == y_batch.item():
            samples.append((x_batch, y_batch.item(), pred))

print(f"Collected {len(samples)} correctly classified samples\n")

def certified_from_bounds(lb, ub, pred_class):
    for cls in range(lb.shape[1]):
        if cls == pred_class:
            continue
        if lb[0, pred_class] <= ub[0, cls]:
            return False
    return True

print(f"[TransformerFFN {ACTIVATION.upper()}] {NUM_SAMPLES} samples, eps={EPSILON}, L_inf")
print("-" * 60)

ibp_certified, cibp_certified = 0, 0
ibp_times, cibp_times = [], []

dummy_input = samples[0][0]
bounded_model = BoundedModule(model, dummy_input, device=device)
ptb = PerturbationLpNorm(norm=float("inf"), eps=EPSILON)

for i, (x, true_label, pred_label) in enumerate(samples):
    x_bounded = BoundedTensor(x, ptb)

    t0 = time.time()
    lb_ibp, ub_ibp = bounded_model.compute_bounds(x=(x_bounded,), method="IBP")
    t_ibp = time.time() - t0
    cert_ibp = certified_from_bounds(lb_ibp, ub_ibp, pred_label)

    t0 = time.time()
    lb_cibp, ub_cibp = bounded_model.compute_bounds(x=(x_bounded,), method="CROWN-IBP")
    t_cibp = time.time() - t0
    cert_cibp = certified_from_bounds(lb_cibp, ub_cibp, pred_label)

    ibp_certified  += int(cert_ibp)
    cibp_certified += int(cert_cibp)
    ibp_times.append(t_ibp)
    cibp_times.append(t_cibp)

    print(f"Sample {i+1:3d} | label={true_label} pred={pred_label} | "
          f"IBP={'True' if cert_ibp else 'False'} ({t_ibp:.4f}s) | "
          f"CROWN-IBP={'True' if cert_cibp else 'False'} ({t_cibp:.4f}s)")

print("\nSummary:")
print(f"- IBP certified:       {ibp_certified}/{NUM_SAMPLES} = {100*ibp_certified/NUM_SAMPLES:.1f}%")
print(f"- CROWN-IBP certified: {cibp_certified}/{NUM_SAMPLES} = {100*cibp_certified/NUM_SAMPLES:.1f}%")
print(f"- Avg IBP time:        {sum(ibp_times)/len(ibp_times):.6f} s")
print(f"- Avg CROWN-IBP time:  {sum(cibp_times)/len(cibp_times):.6f} s")
