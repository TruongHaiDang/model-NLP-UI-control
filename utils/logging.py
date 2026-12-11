import csv
import json
from pathlib import Path

import yaml

from utils.files import atomic_write


def write_json(path: Path, payload: dict):
    atomic_write(path, lambda stream: stream.write(
        (json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    ))


class RunLog:
    def __init__(self, directory: Path, config: dict, roles: dict):
        directory.mkdir(parents=True, exist_ok=False)
        self.directory, self.settings = directory, config["logging"]
        (directory / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        write_json(directory / "roles.json", roles)
        self.writer = self.csv_file = self.history = None

    def __enter__(self):
        try:
            self.history = (self.directory / "history.jsonl").open("w", encoding="utf-8")
            if self.settings["csv"]:
                self.csv_file = (self.directory / "metrics.csv").open("w", newline="", encoding="utf-8")
                self.csv = csv.writer(self.csv_file)
                self.csv.writerow(("phase", "step", "metric", "value"))
            if self.settings["tensorboard"]:
                from torch.utils.tensorboard import SummaryWriter

                self.writer = SummaryWriter(str(self.directory))
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def record(self, phase: str, step: int, metrics: dict):
        self.history.write(json.dumps(
            {"phase": phase, "step": step, **metrics}, allow_nan=False
        ) + "\n")
        self.history.flush()
        for metric, value in metrics.items():
            if type(value) not in (float, int):
                continue
            if self.csv_file is not None:
                self.csv.writerow((phase, step, metric, value))
            if self.writer is not None:
                self.writer.add_scalar(f"{phase}/{metric}", value, step)
        if self.csv_file is not None:
            self.csv_file.flush()

    def __exit__(self, *_):
        for stream in (self.history, self.csv_file, self.writer):
            if stream is not None:
                stream.close()
