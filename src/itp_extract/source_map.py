"""Optional per-document page -> sheet/table mapping.

The mapping is data, not business logic.  It only fills ``source.table_id``
for traceability.  Projects without a map use ``page-<number>``.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import yaml


def load_source_map(path: Path) -> dict[int, str]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    pages = raw.get("pages", raw)
    if not isinstance(pages, dict):
        raise ValueError(f"{path}: expected a 'pages' mapping")

    result: dict[int, str] = {}
    for page, table_id in pages.items():
        page_number = int(page)
        if not str(table_id).strip():
            raise ValueError(f"{path}: empty table id for page {page}")
        result[page_number] = str(table_id).strip()
    return result


def table_id_for(page: int, source_map: Mapping[int, str] | None) -> str:
    if source_map and page in source_map:
        return source_map[page]
    return f"page-{page}"
