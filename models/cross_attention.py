from torch import nn


class CrossAttention(nn.Module):
    def __init__(self, dim: int, config: dict):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            dim, config["num_heads"], dropout=config["dropout"], batch_first=True
        )
        self.dropout = nn.Dropout(config["dropout"])
        self.norm = nn.LayerNorm(dim)

    def forward(self, elements, query, element_mask, query_mask):
        attended, _ = self.attention(
            elements, query, query, key_padding_mask=~query_mask, need_weights=False,
        )
        return self.norm(elements + self.dropout(attended)).masked_fill(~element_mask.unsqueeze(-1), 0)
