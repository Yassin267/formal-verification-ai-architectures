import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, input_size=784, hidden1=128, hidden2=64, num_classes=10, activation_name="relu"):
        super(MLP, self).__init__()

        self.activation_name = activation_name.lower()
        self.activation = self.get_activation(self.activation_name)

        self.fc1 = nn.Linear(input_size, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.fc3 = nn.Linear(hidden2, num_classes)

    def get_activation(self, name):
        if name == "relu":
            return nn.ReLU()
        elif name == "gelu":
            return nn.GELU(approximate='tanh')
        elif name == "silu":
            return nn.SiLU()
        else:
            raise ValueError(f"Unsupported activation: {name}")

    def forward(self, x):
        x = x.view(x.size(0), -1)   # Flatten [batch, 1, 28, 28] -> [batch, 784]

        x = self.fc1(x)
        x = self.activation(x)

        x = self.fc2(x)
        x = self.activation(x)

        x = self.fc3(x)  # Output logits

        return x