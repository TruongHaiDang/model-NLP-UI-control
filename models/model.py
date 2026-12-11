import torch
from torch import nn

from models.context_encoder import ContextEncoder
from models.cross_attention import CrossAttention
from models.element_encoder import ElementEncoder
from models.hierarchy_encoder import HierarchyEncoder
from models.pointer_head import AdditivePointer
from models.text_encoder import SharedTextEncoder, pool

INPUTS = (
    "query_input_ids", "query_attention_mask", "element_input_ids", "element_attention_mask",
    "element_roles", "element_bbox", "element_bbox_mask", "element_clickable", "element_enabled",
    "element_parent_index", "context_mask",
)


def model_inputs(batch: dict, device) -> dict:
    return {key: batch[key].to(device, non_blocking=device.type == "cuda") for key in INPUTS}


class GroundingModel(nn.Module):
    def __init__(self, config: dict, role_count: int, backbone=None):
        super().__init__()
        self.text = SharedTextEncoder(config["text_encoder"], backbone)
        self.use_text = config["features"]["text"]
        dim = config["element_encoder"]["output_dim"]
        self.query_projection = nn.Linear(self.text.hidden_size, dim)
        self.elements = ElementEncoder(
            config["element_encoder"], config["features"], self.text.hidden_size, role_count
        )
        self.hierarchy = HierarchyEncoder(dim) if config["hierarchy"]["enabled"] else None
        self.context = ContextEncoder(dim, config["context_encoder"]) if config["context_encoder"]["enabled"] else None
        self.cross = CrossAttention(dim, config["cross_attention"]) if config["cross_attention"]["enabled"] else None
        self.pointer = AdditivePointer(dim, config["pointer_head"]["hidden_dim"])

    def forward(self, batch: dict) -> torch.Tensor:
        """Map query [B,Lq], element text [B,N,Le], and UI features to logits [B,N]."""
        cm, qm = batch["context_mask"], batch["query_attention_mask"]
        if not bool((cm.any(1) & qm.any(1)).all()):
            raise ValueError("Each sample must have at least one candidate and one valid query token")
        query = self.query_projection(self.text(batch["query_input_ids"], qm))
        text = self.text.elements(
            batch["element_input_ids"], batch["element_attention_mask"], cm
        ) if self.use_text else None
        elements = self.elements(batch, text)
        if self.hierarchy is not None:
            elements = self.hierarchy(elements, batch["element_parent_index"], cm)
        if self.context is not None:
            elements = self.context(elements, cm)
        if self.cross is not None:
            elements = self.cross(elements, query, cm, qm)
        return self.pointer(elements, pool(query, qm, self.text.pooling), cm)

    @torch.inference_mode()
    def predict(self, batch: dict) -> list[dict]:
        """Decode a collated batch in evaluation mode, with candidates in original order."""
        if self.training:
            raise ValueError("Call model.eval() before prediction")
        logits = self(model_inputs(batch, next(self.parameters()).device))
        indices = logits.argmax(dim=-1).cpu().tolist()
        probabilities = logits.float().softmax(dim=-1).cpu()
        return [
            {"index": index, "id": ids[index], "probabilities": row[:len(ids)].tolist()}
            for index, ids, row in zip(indices, batch["element_ids"], probabilities, strict=True)
        ]
