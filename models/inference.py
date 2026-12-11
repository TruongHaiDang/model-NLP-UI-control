"""Load a saved grounding model and score a raw query against ordered UI elements."""
from pathlib import Path

from data.collate import GroundingCollator
from data.dataset import prepare_context, prepare_sample
from data.tokenizer import validate_token_limits
from training.checkpoint import load_checkpoint, restore_model, restore_tokenizer
from utils.config import resolve, validate_config
from utils.device import select_device


class GroundingPredictor:
    def __init__(self, checkpoint: str | Path, device: str = "auto"):
        state = load_checkpoint(resolve(checkpoint))
        self.config = validate_config(state["config"])
        self.roles = state["roles"]
        self.tokenizer = restore_tokenizer(state["tokenizer"])
        validate_token_limits(self.tokenizer, self.config["dataset"])
        self.model = restore_model(state, self.config).to(select_device(device)).eval()
        self.collate = GroundingCollator(self.tokenizer.pad_token_id)

    def predict(self, query: str, elements: list[dict]) -> dict:
        dataset = self.config["dataset"]
        context = prepare_context(elements, self.tokenizer, dataset, self.roles, self.model.use_text)
        sample = prepare_sample({"query": query}, context, self.tokenizer, dataset, supervised=False)
        return self.model.predict(self.collate([sample]))[0]
