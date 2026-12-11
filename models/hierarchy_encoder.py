import torch
from torch import nn


class HierarchyEncoder(nn.Module):
    """Apply a learned gated parent residual using the original child embeddings."""

    def __init__(self, dim: int):
        super().__init__()
        self.gate = nn.Linear(2 * dim, dim)
        self.projection = nn.Linear(dim, dim)

    def forward(self, elements, parents, mask):
        n = elements.size(1)
        safe = parents.clamp(0, n - 1)
        valid = mask & (parents >= 0) & (parents < n) & mask.gather(1, safe)
        parent = elements.gather(1, safe.unsqueeze(-1).expand_as(elements))
        residual = self.gate(torch.cat([elements, parent], dim=-1)).sigmoid() * self.projection(parent)
        return (elements + residual.masked_fill(~valid.unsqueeze(-1), 0)).masked_fill(
            ~mask.unsqueeze(-1), 0
        )
