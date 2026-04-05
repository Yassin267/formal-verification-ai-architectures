import time
import torch
import torch.nn as nn
from models.models.transformer_ffn import TinyTransformerFFN
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from ibp_eval import certify_ibp_accuracy

DEVICE = torch.device("cpu")  # keep CPU for consistency with your thesis timing


def get_test_loader(batch_size=1, num_samples=100):
    transform = transforms.ToTensor()
    test_dataset = datasets.MNIST(
        root="./data",
        train=False,
        download=True,
        transform=transform
    )

    # Take first num_samples only for consistency with your previous evaluations
    subset = torch.utils.data.Subset(test_dataset, list(range(num_samples)))

    return DataLoader(subset, batch_size=batch_size, shuffle=False)


def build_model(activation_name):
    model = TinyTransformerFFN(
        img_size=28,
        patch_size=7,
        in_channels=1,
        num_classes=10,
        embed_dim=64,
        num_heads=4,
        depth=1,
        mlp_ratio=2.0,
        activation=activation_name
    )
    return model


def main():
    activations = ["relu", "gelu", "silu"]
    epsilon = 0.001
    num_samples = 100

    test_loader = get_test_loader(batch_size=1, num_samples=num_samples)

    print(f"\n=== Custom IBP Evaluation: TinyTransformerFFN @ epsilon={epsilon} ===\n")

    for act in activations:
        print(f"Evaluating activation: {act}")

        model = build_model(act)
        model_path = f"saved_models/transformerffn_{act}.pth"
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        model.to(DEVICE)
        model.eval()

        start_time = time.time()

        certified_acc = certify_ibp_accuracy(
            model=model,
            dataloader=test_loader,
            epsilon=epsilon,
            device=DEVICE
        )

        total_time = time.time() - start_time
        avg_time_per_sample = total_time / num_samples

        print(f"Certified Accuracy (IBP): {certified_acc:.2f}%")
        print(f"Average Time per Sample: {avg_time_per_sample:.6f} s/sample\n")


if __name__ == "__main__":
    main()