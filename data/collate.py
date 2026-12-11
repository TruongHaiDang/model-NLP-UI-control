import torch


class GroundingCollator:
    def __init__(self, pad_token_id: int):
        self.pad = pad_token_id

    def __call__(self, samples: list[dict]) -> dict:
        b = len(samples)
        n = max(len(s["element_ids"]) for s in samples)
        lq = max(len(s["query_tokens"]) for s in samples)
        le = max((len(ids) for s in samples for ids in (s["element_tokens"] or [])), default=1)
        batch = {
            "query_input_ids": torch.full((b, lq), self.pad, dtype=torch.long),
            "query_attention_mask": torch.zeros(b, lq, dtype=torch.bool),
            "element_input_ids": torch.full((b, n, le), self.pad, dtype=torch.long),
            "element_attention_mask": torch.zeros(b, n, le, dtype=torch.bool),
            "element_bbox": torch.zeros(b, n, 6, dtype=torch.float32),
            "element_bbox_mask": torch.zeros(b, n, dtype=torch.bool),
            "context_mask": torch.zeros(b, n, dtype=torch.bool),
            "element_parent_index": torch.full((b, n), -1, dtype=torch.long),
        }
        for key in ("element_roles", "element_clickable", "element_enabled"):
            batch[key] = torch.zeros(b, n, dtype=torch.long)
        dense = tuple(key for key in batch if key.startswith("element_") and key not in {
            "element_input_ids", "element_attention_mask",
        })
        supervised = "target_index" in samples[0]
        targets = []
        for i, sample in enumerate(samples):
            size = len(sample["element_ids"])
            query = sample["query_tokens"]
            batch["query_input_ids"][i, :len(query)] = torch.tensor(query)
            batch["query_attention_mask"][i, :len(query)] = True
            batch["context_mask"][i, :size] = True
            for j, ids in enumerate(sample["element_tokens"] or []):
                batch["element_input_ids"][i, j, :len(ids)] = torch.tensor(ids)
                batch["element_attention_mask"][i, j, :len(ids)] = True
            for key in dense:
                batch[key][i, :size] = torch.as_tensor(sample[key], dtype=batch[key].dtype)
            if supervised:
                target = sample["target_index"]
                if not 0 <= target < size:
                    raise ValueError(f"Invalid target index for {sample['metadata']}")
                targets.append(target)
        if supervised:
            batch["target_index"] = torch.tensor(targets, dtype=torch.long)
        batch["element_ids"] = [s["element_ids"] for s in samples]
        batch["metadata"] = [s["metadata"] for s in samples]
        batch["truncation"] = {
            "query_sequences": b, "queries_truncated": sum(s["query_truncated"] for s in samples),
            "element_sequences": sum(len(s["element_tokens"] or []) for s in samples),
            "elements_truncated": sum(s["element_truncated"] for s in samples),
        }
        return batch
