"""Translate dataset queries with local VinAI inference.

Install with: python -m pip install 'torch>=2.6' 'transformers>=4.48,<5' sentencepiece tqdm
Run on a T4 with a CUDA-enabled PyTorch installation:
    python translate_dataset.py --device cuda
For faster decoding with potentially different translations, add --num-beams 1.
"""

import argparse
from itertools import islice
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from tqdm import tqdm


MODEL = "vinai/vinai-translate-en2vi-v2"
CLICK = re.compile(r'Click the (.*?) described as “(.*)”')
TYPE = re.compile(r'Type “(.*)” into the (.*?) described as “(.*)”')
SELECT = re.compile(r'Select “(.*)” from the (.*?) described as “(.*)”')
RAW_ACTION = re.compile(
    r"\[([^\]]+)\]\s*(.*?)\s*->\s*(CLICK|TYPE|SELECT)(?:\s*:\s*(.*))?"
)
ROLE_NAMES = {
    "button": "nút",
    "checkbox": "ô kiểm",
    "combobox": "hộp chọn",
    "image": "hình ảnh",
    "link": "liên kết",
    "menuitem": "mục menu",
    "option": "tùy chọn",
    "radio": "nút chọn",
    "span": "đoạn văn bản",
    "tab": "thẻ",
    "textbox": "ô nhập văn bản",
    "text": "văn bản",
}


def web_instruction(query):
    """Translate standard actions while preserving text used to identify UI elements."""
    match = CLICK.fullmatch(query)
    if match:
        role, description = match.groups()
        action, value = "CLICK", None
    elif (match := TYPE.fullmatch(query)) or (match := SELECT.fullmatch(query)):
        value, role, description = match.groups()
        action = "TYPE" if query.startswith("Type ") else "SELECT"
    elif match := RAW_ACTION.fullmatch(query):
        role, description, action, value = match.groups()
    else:
        return None

    element = ROLE_NAMES.get(role, f"phần tử {role}")
    if description:
        element += f" có mô tả “{description}”"
    if action == "CLICK":
        return f"Nhấp vào {element}"
    if value is None:
        return f"Nhập vào {element}" if action == "TYPE" else f"Chọn từ {element}"
    if action == "TYPE":
        return f"Nhập “{value}” vào {element}"
    return f"Chọn “{value}” từ {element}"


def resolve_device(torch, device):
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Check the GPU and PyTorch installation or use --device cpu."
        )
    return device


class VinAITranslator:
    def __init__(self, device, local_files_only, num_beams=5):
        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, MBartTokenizer
        except ImportError as exc:
            raise RuntimeError("Install the dependencies listed in the script docstring.") from exc

        self.torch = torch
        self.device = resolve_device(torch, device)
        self.num_beams = num_beams
        self.tokenizer = MBartTokenizer.from_pretrained(
            MODEL, src_lang="en_XX", local_files_only=local_files_only
        )
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            MODEL,
            local_files_only=local_files_only,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
        ).to(self.device).eval()

    def __call__(self, queries):
        try:
            return self.generate(queries)
        except self.torch.cuda.OutOfMemoryError:
            if self.device != "cuda" or len(queries) == 1:
                raise

        # Retry after the failed generation's tensors have gone out of scope.
        self.torch.cuda.empty_cache()
        midpoint = len(queries) // 2
        return self(queries[:midpoint]) + self(queries[midpoint:])

    def generate(self, queries):
        inputs = self.tokenizer(queries, padding=True, return_tensors="pt")
        max_length = self.model.config.max_position_embeddings
        if inputs.input_ids.shape[1] > max_length:
            raise ValueError(f"A query exceeds VinAI's {max_length}-token input limit.")
        with self.torch.inference_mode():
            generated = self.model.generate(
                **inputs.to(self.device),
                decoder_start_token_id=self.tokenizer.lang_code_to_id["vi_VN"],
                max_length=max_length,
                num_beams=self.num_beams,
                early_stopping=self.num_beams > 1,
            )
        translations = self.tokenizer.batch_decode(generated.cpu(), skip_special_tokens=True)
        if any(not translation.strip() for translation in translations):
            raise ValueError("VinAI returned an empty translation.")
        return translations


def translate_batch(rows, translate, cache):
    pending = {}
    for row in rows:
        query = row.get("query")
        if row.get("language", "en") != "en" or not isinstance(query, str) or not query.strip():
            continue
        localized = web_instruction(query) if row.get("source") == "mind2web" else None
        if localized is not None:
            row.update(query=localized, language="vi")
        else:
            pending.setdefault(query, []).append(row)

    missing = [query for query in pending if query not in cache]
    if missing:
        cache.update(zip(missing, translate(missing), strict=True))
    for query, matching_rows in pending.items():
        for row in matching_rows:
            row.update(query=cache[query], language="vi")


def translate_file(source, destination, translate, cache, batch_size, limit):
    temp_path = None
    try:
        with source.open(encoding="utf-8") as reader, NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent, delete=False
        ) as writer:
            temp_path = Path(writer.name)
            lines = islice((line for line in reader if line.strip()), limit)
            with tqdm(desc=source.name, unit="rows") as progress:
                while batch := list(islice(lines, batch_size)):
                    rows = [json.loads(line) for line in batch]
                    translate_batch(rows, translate, cache)
                    for row in rows:
                        writer.write(json.dumps(row, ensure_ascii=False) + "\n")
                    progress.update(len(rows))
        temp_path.replace(destination)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("datasets/final"),
                        help="JSONL file or directory of JSONL splits")
    parser.add_argument("--output", type=Path, default=Path("datasets/final_vi"),
                        help="directory for translated splits")
    parser.add_argument("--batch-size", type=positive_int,
                        help="rows per batch (default: 64 for explicit CUDA, 16 otherwise)")
    parser.add_argument("--num-beams", type=positive_int, default=5,
                        help="decoding beams (default: 5, use 1 for greedy decoding)")
    parser.add_argument("--limit", type=positive_int, help="maximum rows per split")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--local-files-only", action="store_true",
                        help="use cached model files and disable model downloads")
    args = parser.parse_args()
    if args.batch_size is None:
        args.batch_size = 64 if args.device == "cuda" else 16
    if args.device == "cuda":
        try:
            import torch
            resolve_device(torch, args.device)
        except (ImportError, RuntimeError) as exc:
            parser.error(str(exc))

    inputs = sorted(args.input.glob("*.jsonl")) if args.input.is_dir() else [args.input]
    if not inputs or any(not path.is_file() for path in inputs):
        parser.error(f"No input JSONL files found at {args.input}")
    source_dir = inputs[0].parent
    if args.output.resolve() == source_dir.resolve():
        parser.error("--output must differ from the input directory")
    args.output.mkdir(parents=True, exist_ok=True)

    context = source_dir / "contexts.sqlite"
    if context.is_file():
        link = args.output / context.name
        if not os.path.lexists(link):
            link.symlink_to(os.path.relpath(context.resolve(), args.output.resolve()))
        elif link.resolve() != context.resolve():
            parser.error(f"{link} already exists and points to a different context database")

    translator = None

    def translate(queries):
        nonlocal translator
        if translator is None:
            translator = VinAITranslator(args.device, args.local_files_only, args.num_beams)
        return translator(queries)

    cache = {}
    for source in inputs:
        translate_file(source, args.output / source.name, translate, cache,
                       args.batch_size, args.limit)


if __name__ == "__main__":
    main()
