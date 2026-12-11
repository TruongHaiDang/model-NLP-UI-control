import copy
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

from data.collate import GroundingCollator
from data.dataloader import make_loader
from data.dataset import GroundingDataset, bbox_features, boolean_id
from data.indexing import build_index, connect, mmap_index
from data.sampler import ContextBatchSampler
from data.tokenizer import clean_text, element_text, encode
from data.vocabulary import role_vocabulary
from models.hierarchy_encoder import HierarchyEncoder
from models.model import GroundingModel, model_inputs
from training.checkpoint import load_checkpoint, save_checkpoint
from training.metrics import Totals, evaluate, ranks, size_bucket
from utils.config import load_config, validate_config
from utils.seed import restore_rng, rng_state


class MockTokenizer:
    pad_token_id = 0

    def __call__(self, texts, *, max_length, **kwargs):
        result = {"input_ids": [], "overflow_to_sample_mapping": []}
        for i, text in enumerate(texts):
            words = [3 + sum(map(ord, word)) % 100 for word in text.split()]
            for start in range(0, len(words) or 1, max_length - 2):
                result["input_ids"].append([1, *words[start:start + max_length - 2], 2])
                result["overflow_to_sample_mapping"].append(i)
        return result


class MockBackbone(nn.Module):
    def __init__(self, width=12):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=width)
        self.embeddings = nn.Embedding(128, width)
        self.dropout = nn.Dropout(.5)
        self.rows = 0

    def forward(self, input_ids, attention_mask):
        self.rows += input_ids.size(0)
        return SimpleNamespace(last_hidden_state=self.dropout(self.embeddings(input_ids)))


class Fixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.database = self.root / "contexts.sqlite"
        self.samples = self.root / "train.jsonl"
        self.config = validate_config({
            "dataset": {"root": str(self.root), "index_directory": str(self.root / "index"),
                        "vocabulary_path": str(self.root / "roles.json"), "max_query_tokens": 5},
            "dataloader": {"batch_size": 2, "num_workers": 0},
            "model": {"element_encoder": {"output_dim": 16}, "pointer_head": {"hidden_dim": 8}},
            "evaluation": {"measure_latency": False},
        })
        first = [
            {"id": "12", "text": "<b>Pickup</b>", "role": "button", "bbox": None, "clickable": None},
            {"id": "99", "role": "link", "text": "", "parent_id": "12", "bbox": [-1, 0, 2, 3],
             "enabled": False, "clickable": True},
            {"id": "16", "role": "button", "parent_id": "gone", "bbox": [0, 0, 0, 0]},
        ]
        second = [{"id": "0.1", "role": "generic"}]
        db = sqlite3.connect(self.database)
        with db:
            db.execute("CREATE TABLE contexts (context_id TEXT PRIMARY KEY, payload TEXT NOT NULL, "
                       "element_count INTEGER NOT NULL) WITHOUT ROWID")
            db.executemany("INSERT INTO contexts VALUES (?, ?, ?)", [
                (key, json.dumps({"context": elems}), len(elems))
                for key, elems in (("web", first), ("mobile", second))
            ])
        db.close()
        self.records = [
            {"context_id": "web", "query": "Chọn mục nhận hàng ở đây", "target_id": "99",
             "sample_id": "w", "source": "web", "language": "vi"},
            {"context_id": "mobile", "query": "Mở", "target_id": "0.1", "sample_id": "m",
             "source": "mobile", "language": "vi"},
        ]
        self.write_records()
        self.tokenizer = MockTokenizer()
        self.roles = role_vocabulary(self.samples, self.database, self.root / "roles.json", None)
        self.index = build_index(self.samples, self.database, self.root / "index", None)
        self.source = GroundingDataset(self.samples, self.database, self.index, self.tokenizer, self.config, self.roles)
        self.addCleanup(self.source.close)

    def write_records(self):
        self.samples.write_text("\n\n".join(map(json.dumps, self.records)) + "\n")

    def batch(self):
        return GroundingCollator(0)([self.source[0], self.source[1]])

    def test_sqlite_read_only_retrieval(self):
        db = connect(self.database)
        self.addCleanup(db.close)
        self.assertEqual(db.execute("SELECT element_count FROM contexts WHERE context_id='web'").fetchone(), (3,))
        with self.assertRaises(sqlite3.OperationalError):
            db.execute("DELETE FROM contexts")

    def test_index_offsets(self):
        offsets = mmap_index(self.index)
        self.assertEqual(offsets[:, 1].tolist(), [3, 1])
        with self.samples.open("rb") as stream:
            stream.seek(int(offsets[1, 0]))
            self.assertEqual(json.loads(stream.readline())["sample_id"], "m")
        limited = build_index(self.samples, self.database, self.root / "index", 1)
        self.assertEqual(len(mmap_index(limited)), 1)

    def test_target_mapping_and_invalid_target(self):
        self.assertEqual(self.source[0]["target_index"], 1)
        self.records[0]["target_id"] = "missing"
        self.source.close()
        self.write_records()
        self.source.index_path = build_index(self.samples, self.database, self.root / "index", None)
        with self.assertRaisesRegex(ValueError, r"sample_id='w'.*context_id='web'.*Unknown target"):
            self.source[0]

    def test_roles_deterministic_training_prefix_and_unknown(self):
        self.assertEqual(self.roles, {"button": 2, "generic": 3, "link": 4})
        prefix = role_vocabulary(self.samples, self.database, self.root / "prefix.json", 1)
        self.assertEqual(prefix, {"button": 2, "link": 3})
        self.source.roles = prefix
        self.assertEqual(self.source[1]["element_roles"], [1])

    def test_missing_bbox_and_unclamped_coordinates(self):
        self.assertEqual(bbox_features(None), ([0.] * 6, False))
        self.assertEqual(bbox_features([0, 0, float("inf"), 0]), ([0.] * 6, False))
        self.assertEqual(bbox_features([2, 0, 1, 0]), ([0.] * 6, False))
        self.assertEqual(self.source[0]["element_bbox"][1], [-1., 0., 2., 3., 3., 3.])
        self.assertEqual(self.source[0]["element_bbox_mask"], (False, True, True))

    def test_null_boolean(self):
        self.assertEqual([boolean_id(x) for x in (None, False, True, 0)], [1, 2, 3, 1])
        self.assertEqual(self.source[0]["element_clickable"], [1, 3, 1])

    def test_text_and_label(self):
        self.assertEqual(element_text({"text": " Yes ", "label": "Yes"}, True), "Text: Yes")
        self.assertEqual(element_text({"text": "Pickup", "label": "Type"}, True), "Text: Pickup | Label: Type")
        self.assertEqual(encode(self.tokenizer, [element_text({}, True)], 5), ([[1, 2]], 0))

    def test_html_preserves_ordinary_angle_brackets(self):
        self.assertEqual(clean_text("<span>A &amp; B</span> x < 3 <unknown>", True), "A & B x < 3 <unknown>")
        self.assertEqual(clean_text("<b>A</b>", False), "<b>A</b>")

    def test_padding_and_truncation(self):
        batch = self.batch()
        self.assertEqual(batch["query_input_ids"].shape, (2, 5))
        self.assertEqual(batch["element_input_ids"].shape, (2, 3, 4))
        self.assertEqual(batch["element_bbox"].dtype, torch.float32)
        self.assertEqual(batch["target_index"].dtype, torch.int64)
        self.assertEqual(batch["truncation"]["queries_truncated"], 1)
        self.assertFalse(batch["element_attention_mask"][1, 1:].any())
        self.assertEqual(batch["element_roles"][1, 1:].tolist(), [0, 0])

    def test_parent_mapping(self):
        self.assertEqual(self.batch()["element_parent_index"].tolist(), [[-1, 0, -1], [-1, -1, -1]])

    def test_budgets_and_batch_distribution(self):
        config = {**self.config["dataloader"], "max_context_attention_cost": 25, "batch_size": 3,
                  "max_padded_elements_per_batch": 5, "bucket_size": 5}
        sampler = ContextBatchSampler([4, 1, 2, 3, 1], config, False, 42)
        self.assertEqual(list(sampler), [[1, 4], [2], [3], [0]])
        self.assertEqual(len(sampler), 4)
        with self.assertRaisesRegex(ValueError, "max_context_attention_cost"):
            list(ContextBatchSampler([6], {**config, "max_padded_elements_per_batch": None}, False, 42))
        shuffled = ContextBatchSampler([1] * 21, config, True, 42)
        order = list(shuffled)
        self.assertEqual(order, list(shuffled))
        shuffled.set_epoch(1)
        self.assertNotEqual(order, list(shuffled))

    def test_spawn_workers(self):
        self.config["dataloader"]["num_workers"] = 2
        with make_loader(self.config, "train", self.tokenizer, self.roles, torch.device("cpu")) as loader:
            self.assertEqual(sum(len(b["target_index"]) for b in loader), 2)
            self.assertIsNone(loader.dataset.db)
        self.assertFalse(any(worker.is_alive() for worker in loader._iterator._workers))

    def model(self, config=None):
        return GroundingModel((config or self.config)["model"], len(self.roles) + 2, MockBackbone()).eval()

    @torch.inference_mode()
    def test_forward_and_candidate_shapes(self):
        model = self.model()
        batch = self.batch()
        logits = model(model_inputs(batch, torch.device("cpu")))
        self.assertEqual(logits.shape, (2, 3))
        self.assertEqual(model.text.backbone.rows, 6)  # Two queries and four valid candidates.
        single = GroundingCollator(0)([self.source[1]])
        self.assertEqual(model(single).shape, (1, 1))
        self.assertEqual(model.predict(single)[0], {"id": "0.1", "index": 0, "probabilities": [1.]})
        self.assertFalse(model.train().text.backbone.training)

    @torch.inference_mode()
    def test_context_padding_does_not_change_valid_scores(self):
        model = self.model()
        batch = self.batch()
        expected = model(batch)
        batch["element_bbox"][1, 1:] = 1e10
        batch["element_roles"][1, 1:] = 2
        torch.testing.assert_close(model(batch), expected)
        single = GroundingCollator(0)([self.source[1]])
        torch.testing.assert_close(model(single)[0, 0], expected[1, 0])

    @torch.inference_mode()
    def test_query_attention_mask(self):
        model = self.model()
        batch = self.batch()
        expected = model(batch)
        batch["query_input_ids"][~batch["query_attention_mask"]] = 10
        torch.testing.assert_close(model(batch), expected)

    @torch.inference_mode()
    def test_pointer_masks_and_cross_entropy(self):
        model = self.model()
        batch = self.batch()
        logits = model(batch)
        self.assertTrue(torch.isneginf(logits[1, 1:]).all())
        self.assertEqual(logits.softmax(-1)[1].tolist(), [1., 0., 0.])
        loss = F.cross_entropy(logits, batch["target_index"])
        torch.testing.assert_close(loss, -F.log_softmax(logits[0], dim=-1)[1] / 2)

    def test_ranks_and_metrics(self):
        logits = torch.tensor([[3., 2., 2., 100.], [0., 1., 1., 1.]])
        mask = torch.tensor([[True, True, True, False], [True, False, False, False]])
        scores = ranks(logits, torch.tensor([2, 0]), mask)
        self.assertEqual(scores.tolist(), [3, 1])
        totals = Totals([1, 3, 5], True)
        totals.add(.9, scores[0].item())
        totals.add(.1, scores[1].item())
        self.assertEqual(totals.report(), {"samples": 2, "loss": .5, "top1": .5, "top3": 1.,
                                           "top5": 1., "mrr": (1 / 3 + 1) / 2})
        self.assertEqual(size_bucket(2049), "2049+")

    def test_synthetic_evaluation(self):
        with make_loader(self.config, "train", self.tokenizer, self.roles, torch.device("cpu")) as loader:
            result = evaluate(self.model(), loader, self.config, torch.device("cpu"))
        self.assertEqual(result["samples"], 2)
        self.assertEqual(result["top3"], 1.)
        self.assertEqual(result["groups"]["source"]["mobile"]["samples"], 1)

    @torch.inference_mode()
    def test_ablations_keep_query_encoder(self):
        for feature in ("text", "role", "bbox", "clickable", "enabled", "context_encoder", "cross_attention", "hierarchy"):
            with self.subTest(feature=feature):
                config = copy.deepcopy(self.config)
                if feature in config["model"]["features"]:
                    config["model"]["features"][feature] = False
                else:
                    config["model"][feature]["enabled"] = feature == "hierarchy"
                model = self.model(config)
                self.source.use_text = config["model"]["features"]["text"]
                self.source.cache.clear()
                self.assertEqual(model(self.batch()).shape, (2, 3))
                if feature == "text":
                    self.assertEqual(model.text.backbone.rows, 2)

    @torch.inference_mode()
    def test_hierarchy_residual_excludes_missing_and_padded_parents(self):
        layer = HierarchyEncoder(2)
        layer.gate.weight.zero_()
        layer.gate.bias.zero_()
        layer.projection.weight.copy_(torch.eye(2))
        layer.projection.bias.zero_()
        elements = torch.tensor([[[2., 4.], [1., 1.], [3., 3.], [99., 99.]]])
        masks = torch.tensor([[True, True, True, False]])
        parents = torch.tensor([[-1, 0, 3, -1]])
        expected = torch.tensor([[[2., 4.], [2., 3.], [3., 3.], [0., 0.]]])
        torch.testing.assert_close(layer(elements, parents, masks), expected)

    @torch.inference_mode()
    def test_checkpoint_round_trip(self):
        model = self.model()
        path = self.root / "run" / "best.pt"
        state = rng_state(torch.device("cpu"))
        save_checkpoint(path, {"model": model.state_dict(), "roles": self.roles, "rng": state, "tokenizer": {"tokenizer.json": b"{}"}})
        restored = load_checkpoint(path)
        clone = self.model()
        clone.load_state_dict(restored["model"])
        restore_rng(restored["rng"], torch.device("cpu"))
        self.assertTrue(torch.equal(torch.get_rng_state(), state["cpu"]))
        self.assertEqual(restored["roles"], self.roles)
        batch = self.batch()
        torch.testing.assert_close(clone(batch), model(batch))


class ConfigurationTest(unittest.TestCase):
    def test_defaults_and_validation(self):
        self.assertEqual(load_config()["dataloader"]["batch_size"], 1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text("training:\n  mixed_precision: off\n")
            self.assertEqual(load_config(path)["training"]["mixed_precision"], "off")
        for patch in (
            {"typo": 3}, {"dataset": {"max_elements": 0}}, {"dataloader": {"batch_size": 0}},
            {"training": {"learning_rate": 0}}, {"model": {"context_encoder": {"num_heads": 7}}},
            {"model": {"features": dict.fromkeys(("text", "role", "bbox", "clickable", "enabled"), False)}},
            {"model": {"text_encoder": {"element_chunk_size": -1}}},
        ):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                validate_config(patch)


if __name__ == "__main__":
    unittest.main()
