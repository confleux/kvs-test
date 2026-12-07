"""End-to-end PDF -> ExtractionResult pipeline."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import pymupdf

from .llm_normalizer import normalize_rows_with_llm
from .normalize import build_item, clean_group_name, is_group_header, is_header_or_footer
from .schema import DocumentInfo, EquipmentItem, ExtractionResult, RawRow, SummaryRow
from .source_map import table_id_for
from .table_extract import extract_table_rows


def slug(value: str) -> str:
    value = value.lower().replace("ё", "е")
    value = re.sub(r"[^a-zа-я0-9]+", "-", value)
    return value.strip("-") or "section"


def parse_pages(value: str) -> list[int]:
    pages: list[int] = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            pages.extend(range(int(start), int(end) + 1))
        else:
            pages.append(int(part))
    return sorted(set(pages))


def _section_id(system: str, subsection: str | None) -> str:
    return slug(subsection or system)


def _add_section(sections: dict[str, dict], item: EquipmentItem, page_no: int) -> None:
    section = sections.setdefault(
        item.section_id,
        {
            "id": item.section_id,
            "system": item.system,
            "subsection": item.subsection,
            "source_pages": [],
        },
    )
    if page_no not in section["source_pages"]:
        section["source_pages"].append(page_no)


def _mark_duplicates(items: list[EquipmentItem]) -> None:
    seen: defaultdict[tuple[int, str], list[str]] = defaultdict(list)
    for item in items:
        if item.position:
            seen[(item.source.page, item.position)].append(item.id)
    duplicates = {key: ids for key, ids in seen.items() if len(ids) > 1}
    for item in items:
        key = (item.source.page, item.position or "")
        if item.position and key in duplicates:
            if "duplicate_position" not in item.review.flags:
                item.review.flags.append("duplicate_position")
            item.review.status = "review"


def _summary(items: list[EquipmentItem]) -> list[SummaryRow]:
    entries: dict[tuple[str, str, str], dict] = {}
    for item in items:
        key = (item.section_id, item.system, item.category)
        entry = entries.setdefault(
            key,
            {
                "section_id": item.section_id,
                "system": item.system,
                "category": item.category,
                "items": 0,
                "quantity_by_unit": defaultdict(float),
            },
        )
        entry["items"] += 1
        if item.quantity is not None:
            entry["quantity_by_unit"][item.unit or "шт"] += float(item.quantity)
    return [
        SummaryRow(
            section_id=entry["section_id"],
            system=entry["system"],
            category=entry["category"],
            items=entry["items"],
            quantity_by_unit=dict(entry["quantity_by_unit"]),
        )
        for entry in entries.values()
    ]


def extract_document(
    pdf_path: Path,
    pages: list[int],
    out_dir: Path,
    *,
    dpi: int = 250,
    use_ocr_cache: bool = True,
    source_map: dict[int, str] | None = None,
    project_code: str | None = None,
    object_name: str | None = None,
) -> ExtractionResult:
    work_dir = out_dir / "_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    items: list[EquipmentItem] = []
    sections: dict[str, dict] = {}
    groups: list[dict] = []

    for page_no in pages:
        table_id = table_id_for(page_no, source_map)
        rows, _debug = extract_table_rows(
            pdf_path,
            page_no,
            dpi=dpi,
            work_dir=work_dir,
            use_ocr_cache=use_ocr_cache,
        )

        active_group: str | None = None
        eligible_rows: list[tuple[RawRow, str | None]] = []
        for row in rows:
            if is_group_header(row):
                active_group = clean_group_name(row.name)
                groups.append(
                    {
                        "name": active_group,
                        "page": page_no,
                        "position": row.position or None,
                        "row_index": row.row_index,
                    }
                )
                continue
            if is_header_or_footer(row):
                continue
            row.group = active_group
            eligible_rows.append((row, active_group))

        row_objects = [row for row, _group in eligible_rows]
        llm_results: dict[str, dict] = {}
        if row_objects:
            llm_results = normalize_rows_with_llm(
                row_objects,
                context={
                    "page": page_no,
                    "table_id": table_id,
                    "page_rows": [
                        {
                            "row_id": f"p{row.page}-r{row.row_index}",
                            "position": row.position,
                            "name": row.name,
                            "group": row.group,
                        }
                        for row in row_objects
                    ],
                },
                work_dir=work_dir,
                use_cache=use_ocr_cache,
            )

        for row, group in eligible_rows:
            item_id = f"itm-{len(items) + 1:05d}"
            llm_item = llm_results.get(f"p{row.page}-r{row.row_index}")
            item = build_item(
                row,
                table_id=table_id,
                item_id=item_id,
                section_id="",
                group=group,
                llm_item=llm_item,
            )
            item.section_id = _section_id(item.system, item.subsection)
            if not item.name_raw:
                continue
            items.append(item)
            _add_section(sections, item, page_no)

    _mark_duplicates(items)
    document = DocumentInfo(
        file=pdf_path.name,
        pages=pymupdf.open(pdf_path).page_count,
        project_code=project_code,
        object_name=object_name,
        source_pages=pages,
    )
    result = ExtractionResult(
        document=document,
        sections=list(sections.values()),
        groups=groups,
        items=items,
        summary=_summary(items),
    )
    return result
