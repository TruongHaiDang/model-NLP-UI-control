import torch
from torch import nn


class ElementEncoder(nn.Module):
    def __init__(self, config: dict, features: dict, text_dim: int, role_count: int):
        super().__init__()
        self.features = features
        self.categorical = nn.ModuleDict()
        width = text_dim if features["text"] else 0
        for name, count in (("role", role_count), ("clickable", 4), ("enabled", 4)):
            if features[name]:
                dim = config[f"{name}_embedding_dim"]
                self.categorical[name] = nn.Embedding(count, dim, padding_idx=0)
                width += dim
        self.geometry = None
        if features["bbox"]:
            dim = config["bbox_embedding_dim"]
            self.geometry = nn.Sequential(nn.Linear(7, dim), nn.GELU(), nn.Linear(dim, dim))
            width += dim
        self.projection = nn.Linear(width, config["output_dim"])

    def forward(self, batch, text_embeddings):
        parts = []
        if self.features["text"]:
            parts.append(text_embeddings)
        if self.geometry is not None:
            valid = batch["element_bbox_mask"].unsqueeze(-1)
            boxes = batch["element_bbox"].masked_fill(~valid, 0)
            parts.append(self.geometry(torch.cat([boxes, valid.to(boxes.dtype)], dim=-1)))
        for name, embed in self.categorical.items():
            key = "element_roles" if name == "role" else f"element_{name}"
            parts.append(embed(batch[key]))
        return self.projection(torch.cat(parts, dim=-1)).masked_fill(
            ~batch["context_mask"].unsqueeze(-1), 0
        )
