import torch
import torch.nn as nn
 
 
def get_activation(name):
    name = name.lower()
    if name == "relu":
        return nn.ReLU()
    elif name == "gelu":
        return nn.GELU(approximate='tanh')  # tanh approx — verifier compatible
    elif name == "silu":
        return nn.SiLU()
    else:
        raise ValueError(f"Unsupported activation: {name}")
 
 
class TokenMLP(nn.Module):
    def __init__(
        self,
        img_size=28,
        patch_size=7,
        in_channels=1,
        num_classes=10,
        token_dim=32,
        hidden_dim=64,
        activation_name="relu"
    ):
        super().__init__()
        assert img_size % patch_size == 0
 
        self.patch_size = patch_size
        self.num_patches_per_side = img_size // patch_size
        self.num_patches = self.num_patches_per_side ** 2
        self.patch_dim = in_channels * patch_size * patch_size
        self.in_channels = in_channels
 
        # Use module-based activation — consistent, verifier-friendly
        self.act = get_activation(activation_name)
 
        self.token_fc = nn.Linear(self.patch_dim, token_dim)
 
        flattened_dim = self.num_patches * token_dim
        self.fc1 = nn.Linear(flattened_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, num_classes)
 
    def extract_patches(self, x):
        """
        Verifier-friendly patchification using reshape/permute.
        Replaces x.unfold() which produces unsupported graph ops.
        Output is identical to the unfold version.
        """
        B, C, H, W = x.shape
        p = self.patch_size
        h = H // p
        w = W // p
 
        x = x.reshape(B, C, h, p, w, p)
        x = x.permute(0, 2, 4, 1, 3, 5).contiguous()
        x = x.reshape(B, h * w, C * p * p)
        return x
 
    def forward(self, x):
        patches = self.extract_patches(x)          # (B, num_patches, patch_dim)
        tokens  = self.act(self.token_fc(patches)) # (B, num_patches, token_dim)
        x = tokens.reshape(tokens.size(0), -1)     # (B, num_patches * token_dim)
        x = self.act(self.fc1(x))
        x = self.act(self.fc2(x))
        return self.fc3(x)
 