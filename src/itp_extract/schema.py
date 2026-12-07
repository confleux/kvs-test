"""Pydantic models for the normalized equipment registry."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Characteristic(BaseModel):
    name: str
    value: str | float | int | None = None
    unit: str | None = None
    raw: str | None = None
    source: str = "llm"
    confidence: float | None = None


class SourceRef(BaseModel):
    source_type: str = "specification"
    page: int
    table_id: str | None = None
    row_index: int | None = None
    position: str | None = None
    bbox: list[float] | None = None
    confidence: float | None = None
    cell_confidences: dict[str, float] = Field(default_factory=dict)


class ReviewInfo(BaseModel):
    status: str = "ok"
    flags: list[str] = Field(default_factory=list)


class EquipmentItem(BaseModel):
    id: str
    section_id: str
    system: str
    subsection: str | None = None
    group: str | None = None
    position: str | None = None
    item_type: str = "equipment"
    category: str
    name: str
    name_raw: str | None = None
    model: str | None = None
    manufacturer: str | None = None
    quantity: float | int | None = None
    unit: str | None = None
    mass_kg: float | None = None
    characteristics: list[Characteristic] = Field(default_factory=list)
    characteristics_raw: dict[str, str] = Field(default_factory=dict)
    normalization: dict[str, Any] = Field(default_factory=dict)
    source: SourceRef
    review: ReviewInfo = Field(default_factory=ReviewInfo)


class DocumentInfo(BaseModel):
    file: str
    pages: int
    project_code: str | None = None
    object_name: str | None = None
    address: str | None = None
    developer: str | None = None
    source_pages: list[int] = Field(default_factory=list)


class SummaryRow(BaseModel):
    section_id: str
    system: str
    category: str
    items: int
    quantity_by_unit: dict[str, float] = Field(default_factory=dict)


class ExtractionResult(BaseModel):
    schema_version: str = "1.0"
    document: DocumentInfo
    sections: list[dict[str, Any]] = Field(default_factory=list)
    groups: list[dict[str, Any]] = Field(default_factory=list)
    items: list[EquipmentItem] = Field(default_factory=list)
    summary: list[SummaryRow] = Field(default_factory=list)


class RawRow(BaseModel):
    page: int
    row_index: int
    bbox: list[float]
    group: str | None = None
    position: str = ""
    name: str = ""
    type_model: str = ""
    code: str = ""
    supplier: str = ""
    unit: str = ""
    quantity_raw: str = ""
    mass_raw: str = ""
    note: str = ""
    confidence: float = 0.0
    cell_confidences: dict[str, float] = Field(default_factory=dict)
