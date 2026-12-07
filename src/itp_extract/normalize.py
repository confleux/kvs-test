"""Build normalized equipment items from raw OCR rows and LLM output."""

from __future__ import annotations

import re

from .schema import Characteristic, EquipmentItem, RawRow, ReviewInfo, SourceRef
from .text import clean_model, clean_text, normalize_unit, parse_number, parse_quantity

FOOTER_RE = re.compile(
    r"(изм\.|лист|разработал|проверил|н\.?\s*контр|гип\b|примечани|спецификаци|"
    r"санкт-петербург|формат|подпись|дата)",
    re.IGNORECASE,
)
HEADER_RE = re.compile(
    r"(наименование\s+и\s+техническая|поз\.|тип,\s*марка|код\s+продукции|"
    r"поставщик|ед\.?\s*изм|коли-?чество|масса|примечание)",
    re.IGNORECASE,
)
LOW_CONFIDENCE_KEYS = {"position", "name", "type_model", "quantity_raw"}


def is_group_header(row: RawRow) -> bool:
    """Return True for section/group rows such as "1 Щит управления"."""
    name = clean_text(row.name)
    if not name:
        return False
    if clean_text(row.quantity_raw) or clean_text(row.unit):
        return False
    if clean_text(row.type_model) or clean_text(row.code):
        return False
    if len(name) > 160:
        return False
    lower = name.lower().rstrip(":")
    return bool(
        re.match(r"^\d+(?:\.\d+)*\s+\D", name)
        or name.endswith(":")
        or re.search(
            r"(щит управления|кабели и провода|трубы,|изоляционн\w* материал|"
            r"арматура$|приборы и оборудование)",
            lower,
        )
    )


def clean_group_name(name: str) -> str:
    value = clean_text(name).strip(" :")
    value = re.sub(r"^\d+(?:\.\d+)*\s+", "", value)
    return value.strip(" :")


def is_header_or_footer(row: RawRow) -> bool:
    position = clean_text(row.position).lower()
    name = clean_text(row.name)
    if not name and not clean_text(row.type_model) and not clean_text(row.quantity_raw):
        return True
    header_cells = [
        clean_text(row.position),
        name,
        clean_text(row.type_model),
        clean_text(row.quantity_raw),
        clean_text(row.unit),
    ]
    non_empty = [value for value in header_cells if value]
    if len(non_empty) >= 3 and all(re.fullmatch(r"\d{1,2}", value) for value in non_empty):
        return True
    if position in {"поз", "поз.", "изм", "изм."}:
        return True
    if HEADER_RE.search(name) and (not row.quantity_raw or len(name) < 160):
        return True
    if FOOTER_RE.search(name) and not re.match(r"^\d", clean_text(row.position)):
        return True
    return bool(FOOTER_RE.search(position))


def _review_flags(row: RawRow, quantity_ok: bool) -> list[str]:
    flags: list[str] = []
    if not clean_text(row.name):
        flags.append("empty_name")
    if not quantity_ok:
        flags.append("missing_quantity")
    confidence_values = [
        value
        for key, value in row.cell_confidences.items()
        if key in LOW_CONFIDENCE_KEYS and value > 0
    ]
    if confidence_values and min(confidence_values) < 0.4:
        flags.append("low_ocr_confidence")
    if row.mass_raw and parse_number(row.mass_raw) is None and re.search(r"\d", row.mass_raw):
        flags.append("mass_parse_failed")
    return flags


def _llm_characteristics(llm_item: dict) -> list[Characteristic]:
    result: list[Characteristic] = []
    for raw_characteristic in llm_item.get("characteristics") or []:
        if isinstance(raw_characteristic, Characteristic):
            result.append(raw_characteristic)
        elif isinstance(raw_characteristic, dict):
            name = clean_text(str(raw_characteristic.get("name") or ""))
            if not name:
                continue
            result.append(
                Characteristic(
                    name=name,
                    value=raw_characteristic.get("value"),
                    unit=clean_text(str(raw_characteristic["unit"]))
                    if raw_characteristic.get("unit")
                    else None,
                    raw=clean_text(str(raw_characteristic["raw"]))
                    if raw_characteristic.get("raw")
                    else None,
                    source="llm",
                    confidence=0.9,
                )
            )
    return result


def build_item(
    row: RawRow,
    *,
    table_id: str,
    item_id: str,
    section_id: str,
    group: str | None = None,
    llm_item: dict | None = None,
) -> EquipmentItem:
    """Build one EquipmentItem from table facts and an LLM response."""
    name_raw = clean_text(row.name)
    quantity, quantity_ok = parse_quantity(row.quantity_raw)
    flags = _review_flags(row, quantity_ok)
    system = "Не определено"
    subsection = None

    if llm_item:
        system = clean_text(str(llm_item.get("system") or "")) or "Не определено"
        subsection = clean_text(str(llm_item.get("subsection") or "")) or None
        category = clean_text(str(llm_item.get("category") or "")) or "Не определено"
        name = clean_text(str(llm_item.get("name") or "")) or name_raw
        if (
            name
            and category
            and len(name.split()) == 1
            and category.lower().endswith(name.lower())
        ):
            name = category
        model = clean_model(str(llm_item.get("model") or "")) or None
        llm_manufacturer = (
            clean_text(str(llm_item.get("manufacturer") or "")) or None
        )
        source_manufacturer = clean_text(row.supplier) or None
        source_text = " ".join(
            [
                name_raw,
                clean_model(row.type_model),
                clean_text(row.supplier),
                clean_text(row.note),
            ]
        ).lower().replace("ё", "е")
        if (
            llm_manufacturer
            and llm_manufacturer.lower().replace("ё", "е") not in source_text
        ):
            # Do not trust model-world knowledge: Omron vs Oni is a real case.
            manufacturer = source_manufacturer
            flags.append("manufacturer_hallucinated")
        else:
            manufacturer = llm_manufacturer or source_manufacturer
        item_type = clean_text(str(llm_item.get("item_type") or "")) or "unknown"
        characteristics = _llm_characteristics(llm_item)
        if not characteristics:
            flags.append("llm_no_characteristics")
        for flag in llm_item.get("flags") or []:
            flags.append(str(flag))
        normalization = {
            "method": "llm",
            "model": llm_item.get("_model"),
            "prompt_version": llm_item.get("_prompt_version"),
            "llm_flags": llm_item.get("flags") or [],
        }
    else:
        # No rules fallback: keep the row visible as an error record.
        category = group or "Не определено"
        name = name_raw
        model = clean_model(row.type_model) or None
        manufacturer = None
        item_type = "unknown"
        characteristics = []
        flags.append("llm_missing")
        normalization = {"method": "llm", "llm_flags": ["llm_missing"]}

    if category == "Не определено":
        flags.append("missing_category")
    if system == "Не определено":
        flags.append("missing_system")
    if not clean_text(row.position) and not group:
        flags.append("missing_position")

    flags = list(dict.fromkeys(flags))
    return EquipmentItem(
        id=item_id,
        section_id=section_id,
        system=system,
        subsection=subsection,
        group=group,
        position=clean_text(row.position) or None,
        item_type=item_type,
        category=category,
        name=name,
        name_raw=name_raw,
        model=model,
        manufacturer=manufacturer,
        quantity=quantity,
        unit=normalize_unit(row.unit),
        mass_kg=parse_number(row.mass_raw),
        characteristics=characteristics,
        characteristics_raw={
            "Наименование и техническая характеристика": name_raw,
            "Тип, марка": clean_model(row.type_model),
            "Код продукции": clean_text(row.code),
            "Поставщик": clean_text(row.supplier),
            "Примечание": clean_text(row.note),
        },
        normalization=normalization,
        source=SourceRef(
            source_type="specification",
            page=row.page,
            table_id=table_id,
            row_index=row.row_index,
            position=clean_text(row.position) or None,
            bbox=row.bbox,
            confidence=row.confidence,
            cell_confidences=row.cell_confidences,
        ),
        review=ReviewInfo(
            status="review" if flags else "ok",
            flags=flags,
        ),
    )
