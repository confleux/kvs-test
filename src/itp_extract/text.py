"""Small text and number helpers shared by the extractor."""

from __future__ import annotations

import re

DIGIT_MAP = {
    "e": "1",
    "ё": "1",
    "|": "1",
    "l": "1",
    "I": "1",
    "!": "1",
    "Z": "2",
    "z": "2",
    "З": "3",
    "з": "3",
    "Ч": "4",
    "S": "5",
    "б": "6",
    "?": "7",
    "В": "8",
    "B": "8",
    "g": "9",
    "о": "0",
    "O": "0",
}


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\u00ad", "")).strip()


def clean_text(text: str) -> str:
    if not text:
        return ""
    return normalize_space(text).strip(" ;,|")


def clean_model(text: str) -> str:
    if not text:
        return ""
    return normalize_space(text).strip(" ;,|")


def parse_number(raw: str, *, repair_digits: bool = False) -> float | int | None:
    if not raw:
        return None
    text = raw.strip().replace(",", ".")
    if repair_digits:
        text = "".join(DIGIT_MAP.get(char, char) for char in text)
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    if not match:
        return None
    value = float(match.group(0))
    return int(value) if value.is_integer() else value


def parse_quantity(raw: str) -> tuple[float | int | None, bool]:
    value = parse_number(raw, repair_digits=True)
    return value, value is not None


UNIT_ALIASES = {
    "шт": "шт",
    "ш т": "шт",
    "wt": "шт",
    "w t": "шт",
    "ыт": "шт",
    "шt": "шт",
    "м": "м",
    "м2": "м2",
    "м3": "м3",
    "кг": "кг",
    "компл": "компл",
    "комплект": "компл",
    "пара": "пара",
    "л": "л",
    "н²": "м2",
    "м²": "м2",
}


def normalize_unit(raw: str) -> str | None:
    text = normalize_space(raw).lower().replace(".", "").strip(" ;,|")
    if not text:
        return None
    return UNIT_ALIASES.get(text, text)
