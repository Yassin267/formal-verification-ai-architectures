# models/transformer_ffn_verifiable.py
#
# Verification-compatible rewrite of TinyTransformerFFN for auto_LiRPA / CROWN-IBP.
#
# Changes vs original:
#   1. nn.MultiheadAttention replaced with manual Q/K/V linear layers + scaled dot-product
#   2. x.unfold() replaced with reshape/permute patchification (same fix as TokenMLP)
#   3. Softmax kept as Option A — auto_LiRPA handles it in recent versions.
#      If verification still fails, set USE_SOFTMAX = False to fall back to
#      uniform attention (Option B), which is fully linear and always verifiable.
#
# Weight compatibility:
#   NOT compatible with original TinyTransformerFFN. Retrain from scratch.
#   Training accuracy should be similar to the original.

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# Toggle this if auto_LiRPA still fails after the manual attention rewrite
USE_SOFTMAX = False   # Set False for Option B (uniform attention, fully linear)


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


class ManualMultiheadAttention(nn.Module):
    """
    Drop-in replacement for nn.MultiheadAttention using explicit linear layers.

    nn.MultiheadAttention exports slice/concat/Gather ops that break auto_LiRPA.
    This version uses plain nn.Linear modules for Q, K, V so the graph is fully
    transparent to the verifier.

    num_heads=1 recommended for verification (simplest graph).
    """

    def __init__(self, embed_dim, num_heads=1, use_softmax=True):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = math.sqrt(self.head_dim)
        self.use_softmax = use_softmax

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=True)

    def forward(self, x):
        B, T, D = x.shape

        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)

        if self.num_heads == 1:
            attn_scores = torch.bmm(Q, K.transpose(1, 2)) / self.scale
            if self.use_softmax:
                attn_weights = F.softmax(attn_scores, dim=-1)
            else:
                # Option B: uniform attention — fully linear, always verifiable
                attn_weights = torch.ones_like(attn_scores) / T
            attn_out = torch.bmm(attn_weights, V)

        else:
            Q = Q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
            K = K.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
            V = V.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
            attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
            if self.use_softmax:
                attn_weights = F.softmax(attn_scores, dim=-1)
            else:
                attn_weights = torch.ones_like(attn_scores) / T
            attn_out = torch.matmul(attn_weights, V)
            attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, D)

        return self.out_proj(attn_out)


class VerifiableTransformerEncoderBlock(nn.Module):
    def __init__(self, embed_dim=64, num_heads=1, mlp_ratio=2.0,
                 activation="relu", use_softmax=True):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = ManualMultiheadAttention(embed_dim, num_heads, use_softmax)
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden_dim = int(embed_dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            get_activation(activation),
            nn.Linear(hidden_dim, embed_dim)
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class TinyTransformerFFN(nn.Module):
    """
    Verification-compatible TinyTransformerFFN.

    Drop-in replacement for the original. Same interface, same forward output shape.
    Internally uses ManualMultiheadAttention and reshape/permute patchification.
    """

    def __init__(
        self,
        img_size=28,
        patch_size=7,
        in_channels=1,
        num_classes=10,
        embed_dim=64,
        num_heads=1,          # Keep at 1 for simplest verifier graph
        depth=1,
        mlp_ratio=2.0,
        activation="relu",
        use_softmax=USE_SOFTMAX
    ):
        super().__init__()
        assert img_size % patch_size == 0
        self.patch_size = patch_size
        self.num_patches_per_side = img_size // patch_size
        self.num_patches = self.num_patches_per_side ** 2
        self.patch_dim = in_channels * patch_size * patch_size

        self.patch_embed = nn.Linear(self.patch_dim, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))

        self.blocks = nn.ModuleList([
            VerifiableTransformerEncoderBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                activation=activation,
                use_softmax=use_softmax
            )
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def extract_patches(self, x):
        """reshape/permute patchification — no unfold, clean verifier graph."""
        B, C, H, W = x.shape
        p = self.patch_size
        h, w = H // p, W // p
        x = x.reshape(B, C, h, p, w, p)
        x = x.permute(0, 2, 4, 1, 3, 5).contiguous()
        x = x.reshape(B, h * w, C * p * p)
        return x

    def forward(self, x):
        B = x.size(0)
        patches = self.extract_patches(x)
        x = self.patch_embed(patches)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = x + self.pos_embed
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        cls_output = x[:, 0]
        return self.head(cls_output)


if __name__ == "__main__":
    print("=== Sanity check: VerifiableTinyTransformerFFN ===\n")
    for act in ["relu", "gelu", "silu"]:
        model = TinyTransformerFFN(activation=act, num_heads=1)
        out = model(torch.randn(4, 1, 28, 28))
        print(f"  {act:5s} | output shape: {out.shape} | mean: {out.mean().item():.4f}")
    total = sum(p.numel() for p in TinyTransformerFFN().parameters())
    print(f"\nTotal parameters: {total:,}")
    print(f"USE_SOFTMAX = {USE_SOFTMAX}")
    print("\nIf verification fails with USE_SOFTMAX=True, set it to False (Option B).")