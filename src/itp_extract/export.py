"""Write ExtractionResult to the target JSON and review-friendly files."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

from .schema import EquipmentItem, ExtractionResult


@dataclass(frozen=True)
class ExportPaths:
    json_path: Path
    light_json: Path
    review_csv: Path
    summary_csv: Path
    flat_csv: Path
    report_md: Path


def _item_characteristics(item: EquipmentItem) -> str:
    return json.dumps(
        [characteristic.model_dump() for characteristic in item.characteristics],
        ensure_ascii=False,
    )


def write_json(result: ExtractionResult, path: Path) -> Path:
    path.write_text(
        json.dumps(result.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def _light_characteristics(item: EquipmentItem) -> dict[str, str]:
    characteristics: dict[str, str] = {}
    for characteristic in item.characteristics:
        if characteristic.value in (None, ""):
            continue
        value = str(characteristic.value)
        if characteristic.unit:
            value = f"{value} {characteristic.unit}"
        characteristics[characteristic.name] = value
    return characteristics


def write_light_json(result: ExtractionResult, path: Path) -> Path:
    """Minimal consumer format: name, quantity, unit, characteristics."""
    payload = [
        {
            "name": item.name,
            "manufacturer": item.manufacturer
            or item.characteristics_raw.get("Поставщик")
            or None,
            "model": item.model,
            "quantity": item.quantity,
            "unit": item.unit,
            "characteristics": _light_characteristics(item),
        }
        for item in result.items
    ]
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def write_review_csv(result: ExtractionResult, path: Path) -> Path:
    columns = [
        "id",
        "page",
        "position",
        "system",
        "subsection",
        "group",
        "category",
        "name",
        "quantity",
        "unit",
        "flags",
        "name_raw",
        "model",
        "manufacturer",
        "ocr_confidence",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for item in result.items:
            if not item.review.flags:
                continue
            writer.writerow(
                {
                    "id": item.id,
                    "page": item.source.page,
                    "position": item.position or "",
                    "system": item.system,
                    "subsection": item.subsection or "",
                    "group": item.group or "",
                    "category": item.category,
                    "name": item.name,
                    "quantity": item.quantity if item.quantity is not None else "",
                    "unit": item.unit or "",
                    "flags": ",".join(item.review.flags),
                    "name_raw": item.name_raw or "",
                    "model": item.model or "",
                    "manufacturer": item.manufacturer or "",
                    "ocr_confidence": item.source.confidence or "",
                }
            )
    return path


def write_summary_csv(result: ExtractionResult, path: Path) -> Path:
    columns = ["section_id", "system", "category", "items", "quantity_by_unit"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in result.summary:
            writer.writerow(
                {
                    "section_id": row.section_id,
                    "system": row.system,
                    "category": row.category,
                    "items": row.items,
                    "quantity_by_unit": json.dumps(
                        row.quantity_by_unit, ensure_ascii=False
                    ),
                }
            )
    return path


def write_flat_csv(result: ExtractionResult, path: Path) -> Path:
    columns = [
        "id",
        "page",
        "position",
        "system",
        "subsection",
        "group",
        "item_type",
        "category",
        "name",
        "model",
        "manufacturer",
        "quantity",
        "unit",
        "mass_kg",
        "characteristics",
        "normalization",
        "flags",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for item in result.items:
            writer.writerow(
                {
                    "id": item.id,
                    "page": item.source.page,
                    "position": item.position or "",
                    "system": item.system,
                    "subsection": item.subsection or "",
                    "group": item.group or "",
                    "item_type": item.item_type,
                    "category": item.category,
                    "name": item.name,
                    "model": item.model or "",
                    "manufacturer": item.manufacturer or "",
                    "quantity": item.quantity if item.quantity is not None else "",
                    "unit": item.unit or "",
                    "mass_kg": item.mass_kg if item.mass_kg is not None else "",
                    "characteristics": _item_characteristics(item),
                    "normalization": json.dumps(
                        item.normalization, ensure_ascii=False
                    ),
                    "flags": ",".join(item.review.flags),
                }
            )
    return path


def write_report_md(result: ExtractionResult, path: Path) -> Path:
    total = len(result.items)
    review = sum(1 for item in result.items if item.review.flags)
    by_system: dict[str, int] = {}
    by_type: dict[str, int] = {}
    for item in result.items:
        by_system[item.system] = by_system.get(item.system, 0) + 1
        by_type[item.item_type] = by_type.get(item.item_type, 0) + 1

    lines = [
        "# ITP extraction report",
        "",
        f"- file: `{result.document.file}`",
        f"- pages: {result.document.pages}",
        f"- source pages: {', '.join(map(str, result.document.source_pages))}",
        f"- items: {total}",
        f"- items with review flags: {review}",
        "",
        "## By system",
        "",
    ]
    lines.extend(f"- {system}: {count}" for system, count in sorted(by_system.items()))
    lines.extend(["", "## By item type", ""])
    lines.extend(f"- {item_type}: {count}" for item_type, count in sorted(by_type.items()))
    lines.extend(["", "## Review flags", ""])
    flag_counts: dict[str, int] = {}
    for item in result.items:
        for flag in item.review.flags:
            flag_counts[flag] = flag_counts.get(flag, 0) + 1
    if flag_counts:
        lines.extend(f"- {flag}: {count}" for flag, count in sorted(flag_counts.items()))
    else:
        lines.append("- none")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def export_result(result: ExtractionResult, out_dir: Path) -> ExportPaths:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = ExportPaths(
        json_path=out_dir / "equipment.json",
        light_json=out_dir / "equipment_light.json",
        review_csv=out_dir / "review.csv",
        summary_csv=out_dir / "summary.csv",
        flat_csv=out_dir / "equipment_flat.csv",
        report_md=out_dir / "report.md",
    )
    write_json(result, paths.json_path)
    write_light_json(result, paths.light_json)
    write_review_csv(result, paths.review_csv)
    write_summary_csv(result, paths.summary_csv)
    write_flat_csv(result, paths.flat_csv)
    write_report_md(result, paths.report_md)
    return paths
