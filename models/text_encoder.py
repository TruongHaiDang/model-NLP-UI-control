from contextlib import nullcontext

import torch
from torch import nn


def pool(hidden: torch.Tensor, mask: torch.Tensor, strategy: str) -> torch.Tensor:
    if strategy == "cls":
        return hidden[:, 0]
    return hidden.masked_fill(~mask.unsqueeze(-1), 0).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)


def load_backbone(name: str, snapshot: dict | None = None):
    from transformers import AutoConfig, AutoModel

    if snapshot is None:
        return AutoModel.from_pretrained(name)
    snapshot = dict(snapshot)
    architecture = snapshot.pop("model_type")
    return AutoModel.from_config(AutoConfig.for_model(architecture, **snapshot))


class SharedTextEncoder(nn.Module):
    def __init__(self, config: dict, backbone=None):
        super().__init__()
        self.backbone = load_backbone(config["name"]) if backbone is None else backbone
        self.hidden_size = self.backbone.config.hidden_size
        self.frozen = config["freeze"]
        self.pooling = config["pooling"]
        self.chunk = config["element_chunk_size"]
        if self.frozen:
            self.backbone.requires_grad_(False).eval()
        if config["gradient_checkpointing"]:
            if not getattr(self.backbone, "supports_gradient_checkpointing", False):
                raise ValueError("The selected backbone does not support gradient checkpointing")
            self.backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

    def train(self, mode: bool = True):
        super().train(mode)
        if self.frozen:
            self.backbone.eval()
        return self

    def forward(self, ids, mask):
        # [B, tokens] -> [B, tokens, hidden_size]
        with torch.no_grad() if self.frozen else nullcontext():
            return self.backbone(input_ids=ids, attention_mask=mask.long()).last_hidden_state

    def elements(self, ids, token_mask, context_mask):
        # Gather only valid candidates, then scatter pooled [valid, H] back to [B, N, H].
        b, n, length = ids.shape
        positions = context_mask.reshape(-1).nonzero(as_tuple=True)[0]
        ids, token_mask = ids.reshape(-1, length), token_mask.reshape(-1, length)
        chunks = []
        for indices in positions.split(self.chunk):
            mask = token_mask.index_select(0, indices)
            hidden = self(ids.index_select(0, indices), mask)
            chunks.append(pool(hidden, mask, self.pooling))
        pooled = torch.cat(chunks)
        return pooled.new_zeros(b * n, self.hidden_size).index_copy(0, positions, pooled).view(b, n, -1)
