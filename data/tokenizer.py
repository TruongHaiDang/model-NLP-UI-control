"""Text preprocessing shared by the dataset, inference and inspection."""
import os
import re
from html import unescape

# Recognize HTML tags conservatively so comparisons and unknown angle-bracket text survive.
TAGS = (
    "a|abbr|article|aside|b|blockquote|br|button|code|dd|div|dl|dt|em|fieldset|"
    "figcaption|figure|footer|form|h[1-6]|header|hr|i|img|input|label|li|main|"
    "nav|ol|option|p|pre|section|select|small|span|strong|table|tbody|td|"
    "textarea|th|thead|tr|u|ul|html|body|details|summary|svg|path|script|style"
)
MARKUP = re.compile(
    rf"<!--.*?-->|</?(?:{TAGS})(?=\s|/?>)(?:[^<>\x22\x27]|\x22[^\x22]*\x22|\x27[^\x27]*\x27)*>",
    re.IGNORECASE | re.DOTALL,
)
NONVISIBLE = re.compile(r"<(script|style)\b[^<>]*>.*?</\1\s*>", re.I | re.S)


def clean_text(value, sanitize: bool) -> str:
    if not isinstance(value, str):
        return ""
    if sanitize and MARKUP.search(value):
        value = unescape(MARKUP.sub(" ", NONVISIBLE.sub(" ", value)))
    return " ".join(value.split())


def element_text(element: dict, sanitize: bool) -> str:
    text = clean_text(element.get("text"), sanitize)
    label = clean_text(element.get("label"), sanitize)
    fields = []
    if text:
        fields.append(f"Text: {text}")
    if label and label != text:
        fields.append(f"Label: {label}")
    return " | ".join(fields)


def load_tokenizer(name):
    from transformers import AutoTokenizer

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    tokenizer = AutoTokenizer.from_pretrained(name, use_fast=True)
    if not tokenizer.is_fast or tokenizer.pad_token_id is None or tokenizer.padding_side != "right":
        raise ValueError("Use a fast tokenizer with a pad token and right padding")
    return tokenizer


def validate_token_limits(tokenizer, dataset: dict) -> None:
    special = tokenizer.num_special_tokens_to_add(pair=False)
    for key in ("max_query_tokens", "max_element_tokens"):
        value = dataset[key]
        if not special < value <= tokenizer.model_max_length:
            raise ValueError(
                f"dataset.{key}={value} must exceed {special} special tokens and fit "
                f"the tokenizer maximum of {tokenizer.model_max_length}"
            )


def encode(tokenizer, texts: list[str], limit: int) -> tuple[list[list[int]], int]:
    if not texts:
        return [], 0
    result = tokenizer(
        texts, truncation=True, max_length=limit, return_overflowing_tokens=True,
        return_attention_mask=False,
    )
    sequences = [None] * len(texts)
    truncated = set()
    for index, ids in zip(result["overflow_to_sample_mapping"], result["input_ids"], strict=True):
        if sequences[index] is None:
            sequences[index] = ids
        else:
            truncated.add(index)
    if any(not ids for ids in sequences):
        raise ValueError("Tokenizer returned an empty sequence")
    return sequences, len(truncated)
