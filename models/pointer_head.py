import torch
from torch import nn


class AdditivePointer(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.element = nn.Linear(dim, hidden)
        self.query = nn.Linear(dim, hidden, bias=False)
        self.score = nn.Linear(hidden, 1, bias=False)

    def forward(self, elements, query, mask):
        combined = self.element(elements) + self.query(query).unsqueeze(1)
        return self.score(torch.tanh(combined)).squeeze(-1).masked_fill(~mask, -torch.inf)
