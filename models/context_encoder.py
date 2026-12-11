import torch.nn.functional as F
from torch import nn


class ContextLayer(nn.Module):
    """Post-normalization Transformer encoder block using PyTorch SDPA."""

    def __init__(self, dim: int, config: dict):
        super().__init__()
        self.heads = config["num_heads"]
        self.head_dim = dim // self.heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.output = nn.Linear(dim, dim)
        self.attention_norm = nn.LayerNorm(dim)
        self.feedforward = nn.Sequential(
            nn.Linear(dim, config["feedforward_dim"]), nn.ReLU(),
            nn.Dropout(config["dropout"]), nn.Linear(config["feedforward_dim"], dim),
        )
        self.feedforward_norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(config["dropout"])

    def forward(self, elements, mask):
        b, n, d = elements.shape
        # [B,N,D] -> three [B,heads,N,head_dim] views. Broadcast the key mask across queries.
        q, k, v = self.qkv(elements).reshape(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask[:, None, None, :],
            dropout_p=self.dropout.p if self.training else 0.0,
        )
        attended = self.output(attended.transpose(1, 2).reshape(b, n, d))
        elements = self.attention_norm(elements + self.dropout(attended))
        elements = self.feedforward_norm(elements + self.dropout(self.feedforward(elements)))
        return elements.masked_fill(~mask.unsqueeze(-1), 0)


class ContextEncoder(nn.Module):
    def __init__(self, dim: int, config: dict):
        super().__init__()
        self.layers = nn.ModuleList(ContextLayer(dim, config) for _ in range(config["num_layers"]))

    def forward(self, elements, mask):
        for layer in self.layers:
            elements = layer(elements, mask)
        return elements
