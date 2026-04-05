# models/transformer_ffn.py

import torch
import torch.nn as nn


def get_activation(name):
    name = name.lower()
    if name == "relu":
        return nn.ReLU()
    elif name == "gelu":
        return nn.GELU(approximate='tanh')  # verifier-friendly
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
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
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
        # x shape: (B, C, H, W)
        B, C, H, W = x.shape
        p = self.patch_size

        patches = x.unfold(2, p, p).unfold(3, p, p)
        # shape: (B, C, H/p, W/p, p, p)

        patches = patches.contiguous().view(B, C, -1, p, p)
        # shape: (B, C, num_patches, p, p)

        patches = patches.permute(0, 2, 1, 3, 4).contiguous()
        # shape: (B, num_patches, C, p, p)

        patches = patches.view(B, self.num_patches, -1)
        # shape: (B, num_patches, patch_dim)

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
        cls_output = x[:, 0]
        logits = self.head(cls_output)

        return logits