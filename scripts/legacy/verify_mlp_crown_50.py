
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.perturbations import PerturbationLpNorm

ACTIVATION = "gelu"
DATASET = "mnist"       # change to fashion_mnist for second run
EPSILON = 0.01
NUM_SAMPLES = 50

class MLP(nn.Module):
    def __init__(self, activation_name="gelu"):
        super().__init__()
        if activation_name == "relu":
            self.act = nn.ReLU()
        elif activation_name == "gelu":
            self.act = nn.GELU(approximate='tanh')
        elif activation_name == "silu":
            self.act = nn.SiLU()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(28 * 28, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)

    def forward(self, x):
        x = self.flatten(x)
        x = self.act(self.fc1(x))
        x = self.act(self.fc2(x))
        return self.fc3(x)

device = torch.device("cpu")
model = MLP(activation_name=ACTIVATION).to(device)
state_dict = torch.load(f"saved_models/{DATASET}/mlp_{ACTIVATION}.pth", map_location=device)
model.load_state_dict(state_dict)
model.eval()
print(f"Loaded: saved_models/{DATASET}/mlp_{ACTIVATION}.pth")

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

print(f"Collected {len(samples)} samples\n")

def certified_from_bounds(lb, ub, pred_class):
    for cls in range(lb.shape[1]):
        if cls == pred_class:
            continue
        if lb[0, pred_class] <= ub[0, cls]:
            return False
    return True

dummy_input = samples[0][0]
bounded_model = BoundedModule(model, dummy_input, device=device)
ptb = PerturbationLpNorm(norm=float("inf"), eps=EPSILON)

ibp_certified, cibp_certified = 0, 0
ibp_times, cibp_times = [], []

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
    ibp_certified += int(cert_ibp)
    cibp_certified += int(cert_cibp)
    ibp_times.append(t_ibp)
    cibp_times.append(t_cibp)
    print(f"Sample {i+1:3d} | label={true_label} pred={pred_label} | "
          f"IBP={'True' if cert_ibp else 'False'} ({t_ibp:.4f}s) | "
          f"CROWN-IBP={'True' if cert_cibp else 'False'} ({t_cibp:.4f}s)")

print(f"\nSummary:")
print(f"- IBP certified:       {ibp_certified}/{NUM_SAMPLES} = {100*ibp_certified/NUM_SAMPLES:.1f}%")
print(f"- CROWN-IBP certified: {cibp_certified}/{NUM_SAMPLES} = {100*cibp_certified/NUM_SAMPLES:.1f}%")
print(f"- Avg IBP time:        {sum(ibp_times)/len(ibp_times):.6f} s")
print(f"- Avg CROWN-IBP time:  {sum(cibp_times)/len(cibp_times):.6f} s")
