import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# =========================================================
# CONFIG
# =========================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 64
EPOCHS = 5
LEARNING_RATE = 0.001
MODEL_SAVE_PATH = os.path.join("saved_models", "mlp_hybrid_relu_silu.pth")


# =========================================================
# MODEL: Hybrid MLP (ReLU in fc1, SiLU in fc2)
# =========================================================
class MLPHybridReLUSiLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)

        self.act1 = nn.ReLU()   # first hidden layer
        self.act2 = nn.SiLU()   # second hidden layer

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.act1(self.fc1(x))
        x = self.act2(self.fc2(x))
        x = self.fc3(x)
        return x


# =========================================================
# DATA
# =========================================================
def get_data_loaders():
    transform = transforms.ToTensor()

    train_dataset = datasets.MNIST(
        root="./data",
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.MNIST(
        root="./data",
        train=False,
        download=True,
        transform=transform
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    return train_loader, test_loader


# =========================================================
# TRAIN / EVAL
# =========================================================
def train_model(model, train_loader, criterion, optimizer):
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for x, y in train_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(x)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * x.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)

    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total
    return epoch_loss, epoch_acc


def evaluate_clean(model, test_loader):
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            outputs = model(x)
            preds = outputs.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)

    return 100.0 * correct / total


# =========================================================
# FGSM
# =========================================================
def fgsm_attack(model, test_loader, epsilon=0.1):
    model.eval()
    criterion = nn.CrossEntropyLoss()

    correct = 0
    total = 0

    for x, y in test_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        x.requires_grad = True

        outputs = model(x)
        preds = outputs.argmax(dim=1)

        # Only attack samples that are initially classified correctly
        mask = preds == y
        if mask.sum().item() == 0:
            continue

        x_correct = x[mask].clone().detach().requires_grad_(True)
        y_correct = y[mask]

        outputs_correct = model(x_correct)
        loss = criterion(outputs_correct, y_correct)

        model.zero_grad()
        loss.backward()

        x_adv = x_correct + epsilon * x_correct.grad.sign()
        x_adv = torch.clamp(x_adv, 0, 1)

        adv_outputs = model(x_adv)
        adv_preds = adv_outputs.argmax(dim=1)

        correct += (adv_preds == y_correct).sum().item()
        total += y_correct.size(0)

    return 100.0 * correct / total if total > 0 else 0.0


# =========================================================
# MAIN
# =========================================================
def main():
    print("Training Hybrid MLP (ReLU -> SiLU) on MNIST...")
    print(f"Device: {DEVICE}")

    os.makedirs("saved_models", exist_ok=True)

    train_loader, test_loader = get_data_loaders()

    model = MLPHybridReLUSiLU().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_model(model, train_loader, criterion, optimizer)
        test_acc = evaluate_clean(model, test_loader)

        print(
            f"Epoch [{epoch}/{EPOCHS}] | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.2f}% | "
            f"Test Acc: {test_acc:.2f}%"
        )

    total_time = time.time() - start_time

    clean_acc = evaluate_clean(model, test_loader)
    fgsm_acc = fgsm_attack(model, test_loader, epsilon=0.1)

    torch.save(model.state_dict(), MODEL_SAVE_PATH)

    print("\n" + "=" * 60)
    print("FINAL HYBRID MLP RESULTS")
    print("=" * 60)
    print("Model: MLP Hybrid (ReLU in fc1, SiLU in fc2)")
    print(f"Clean Accuracy: {clean_acc:.2f}%")
    print(f"FGSM Accuracy (eps=0.1): {fgsm_acc:.2f}%")
    print(f"Training Time: {total_time:.2f} s")
    print(f"Saved to: {MODEL_SAVE_PATH}")


if __name__ == "__main__":
    main()