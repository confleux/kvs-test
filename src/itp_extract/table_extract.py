"""Scanned table extraction: deskew, grid detection and OCR-to-cell mapping."""

from __future__ import annotations

import bisect
import math
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pymupdf

from .config import (
    COLUMN_NAMES,
    ELECTRICAL_COLUMN_RATIOS,
    STANDARD_COLUMN_RATIOS,
)
from .ocr_engine import TextLine, ocr_image
from .schema import RawRow


def render_page(
    pdf_path: Path,
    page_no: int,
    dpi: int,
    image_dir: Path,
) -> tuple[np.ndarray, Path]:
    doc = pymupdf.open(pdf_path)
    page = doc[page_no - 1]
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY, alpha=False)
    image = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    image_dir.mkdir(parents=True, exist_ok=True)
    path = image_dir / f"p{page_no:03d}_{dpi}dpi.png"
    cv2.imwrite(str(path), image)
    return image, path


def _cluster(values: list[int], gap: int = 10) -> list[int]:
    if not values:
        return []
    values = sorted(values)
    out: list[int] = []
    current: list[int] = [values[0]]
    for value in values[1:]:
        if value - current[-1] <= gap:
            current.append(value)
        else:
            out.append(int(round(sum(current) / len(current))))
            current = [value]
    if current:
        out.append(int(round(sum(current) / len(current))))
    return out


def deskew(image: np.ndarray) -> tuple[np.ndarray, float]:
    """Estimate and remove small scan skew.  Large rotations are ignored."""
    binary = cv2.adaptiveThreshold(
        image, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(60, image.shape[1] // 40), 1))
    horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    lines = cv2.HoughLinesP(
        horizontal,
        1,
        np.pi / 1800,
        threshold=80,
        minLineLength=max(300, image.shape[1] // 12),
        maxLineGap=20,
    )
    angles: list[float] = []
    if lines is not None:
        for line in lines.reshape(-1, 4):
            x1, y1, x2, y2 = map(int, line)
            if abs(x2 - x1) > 100:
                angles.append(math.degrees(math.atan2(y2 - y1, x2 - x1)))
    if not angles:
        return image, 0.0
    angle = float(np.median(angles))
    if abs(angle) < 0.05 or abs(angle) > 3.0:
        return image, 0.0
    matrix = cv2.getRotationMatrix2D(
        (image.shape[1] / 2.0, image.shape[0] / 2.0), angle, 1.0
    )
    rotated = cv2.warpAffine(
        image,
        matrix,
        (image.shape[1], image.shape[0]),
        flags=cv2.INTER_CUBIC,
        borderValue=255,
    )
    return rotated, angle


def detect_lines(image: np.ndarray) -> tuple[list[int], list[int]]:
    """Return horizontal row lines and vertical column lines in pixels."""
    height, width = image.shape
    binary = cv2.adaptiveThreshold(
        image, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15
    )

    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(60, width // 35), 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(60, height // 35)))
    horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel)
    vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel)

    h_scores = (horizontal > 0).sum(axis=1)
    v_scores = (vertical > 0).sum(axis=0)

    rows = _cluster(
        [int(y) for y, score in enumerate(h_scores) if score > width * 0.22], gap=10
    )
    columns = _cluster(
        [int(x) for x, score in enumerate(v_scores) if score > height * 0.18], gap=10
    )
    columns = [x for x in columns if width * 0.045 <= x <= width * 0.996]
    return rows, columns


def _fallback_columns(page_no: int, width: int) -> list[int]:
    ratios = ELECTRICAL_COLUMN_RATIOS if page_no >= 60 else STANDARD_COLUMN_RATIOS
    return [int(round(width * ratio)) for ratio in ratios]


def _prepare_columns(page_no: int, width: int, detected: list[int]) -> list[int]:
    # The standard form has exactly 9 columns -> 10 boundary lines.
    if len(detected) == 10:
        return detected
    if len(detected) > 10:
        # Remove lines that are very close to a neighbour (stamp/scan artefacts).
        filtered: list[int] = []
        for x in detected:
            if not filtered or x - filtered[-1] > width * 0.015:
                filtered.append(x)
        if len(filtered) == 10:
            return filtered
    return _fallback_columns(page_no, width)


def _cell_text(lines: list[TextLine], numeric: bool = False) -> tuple[str, float]:
    if not lines:
        return "", 0.0
    if numeric:
        # Prefer the most confident line containing a digit.
        scored = [
            (line, line.confidence + (0.25 if re.search(r"\d", line.text) else 0.0))
            for line in lines
        ]
        line = max(scored, key=lambda pair: pair[1])[0]
        return line.text.strip(), line.confidence
    ordered = sorted(lines, key=lambda line: (line.box[1], line.box[0]))
    texts: list[str] = []
    for line in ordered:
        text = " ".join(line.text.split())
        if text and (not texts or texts[-1] != text):
            texts.append(text)
    text = " ".join(texts).strip()
    confidence = min(line.confidence for line in ordered)
    return text, confidence


def _read_numeric_cell(
    image: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    cell_path: Path,
    cache_dir: Path | None,
) -> tuple[str, float]:
    """Second-pass OCR for small numeric cells.

    The full-page detector sometimes reads a single digit as a Cyrillic letter
    (2 -> и).  A cell-level pass is much more reliable for quantity/mass.
    """
    crop = image[y0 + 8 : y1 - 8, x0 + 8 : x1 - 8]
    if crop.size == 0:
        return "", 0.0
    cell_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(cell_path), crop)
    lines = ocr_image(cell_path, cache_dir=cache_dir)
    if not lines:
        return "", 0.0
    best = max(lines, key=lambda line: line.confidence)
    return best.text.strip(), best.confidence


def _map_ocr_to_cells(
    lines: list[TextLine],
    columns: list[int],
    rows: list[int],
) -> dict[tuple[int, int], list[TextLine]]:
    table_left, table_right = columns[0], columns[-1]
    table_top, table_bottom = rows[0], rows[-1]
    cells: dict[tuple[int, int], list[TextLine]] = {}

    for line in lines:
        x0, y0, x1, y1 = line.box
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        if not (table_left <= cx <= table_right and table_top <= cy <= table_bottom):
            continue
        col = bisect.bisect_right(columns, cx) - 1
        row = bisect.bisect_right(rows, cy) - 1
        if col < 0 or col >= len(columns) - 1:
            continue
        if row < 0 or row >= len(rows) - 1:
            continue
        cells.setdefault((row, col), []).append(line)
    return cells


def extract_table_rows(
    pdf_path: Path,
    page_no: int,
    *,
    dpi: int = 250,
    work_dir: Path,
    use_ocr_cache: bool = True,
) -> tuple[list[RawRow], dict[str, Any]]:
    """Extract raw cells from a specification page."""
    image, raw_path = render_page(pdf_path, page_no, dpi, work_dir / "pages")
    deskewed, angle = deskew(image)
    page_path = work_dir / "pages" / f"p{page_no:03d}_{dpi}dpi_deskew.png"
    cv2.imwrite(str(page_path), deskewed)

    rows, detected_columns = detect_lines(deskewed)
    columns = _prepare_columns(page_no, deskewed.shape[1], detected_columns)

    debug = {
        "page": page_no,
        "image": str(raw_path),
        "deskewed_image": str(page_path),
        "skew_angle": angle,
        "rows": rows,
        "detected_columns": detected_columns,
        "columns": columns,
        "column_count": len(columns) - 1,
    }

    if len(rows) < 2 or len(columns) != 10:
        debug["error"] = "table grid not detected"
        return [], debug

    cache_dir = work_dir / "ocr" if use_ocr_cache else None
    ocr_lines = ocr_image(page_path, cache_dir=cache_dir)
    cells = _map_ocr_to_cells(ocr_lines, columns, rows)
    cells_dir = work_dir / "cells"
    debug["ocr_lines"] = len(ocr_lines)
    debug["mapped_cells"] = len(cells)

    raw_rows: list[RawRow] = []
    for row_index in range(len(rows) - 1):
        y0, y1 = rows[row_index], rows[row_index + 1]
        if y1 - y0 < 12:
            continue
        cell_texts: dict[str, str] = {}
        cell_conf: dict[str, float] = {}
        for col_index, column_name in enumerate(COLUMN_NAMES):
            numeric = column_name in {"position", "quantity_raw", "mass_raw"}
            text, confidence = _cell_text(
                cells.get((row_index, col_index), []), numeric=numeric
            )
            if column_name == "quantity_raw" and not re.search(r"\d", text):
                x0, x1 = columns[col_index], columns[col_index + 1]
                fallback_text, fallback_conf = _read_numeric_cell(
                    deskewed,
                    y0,
                    y1,
                    x0,
                    x1,
                    cells_dir / f"p{page_no:03d}_r{row_index:02d}_qty.png",
                    cache_dir,
                )
                if re.search(r"\d", fallback_text):
                    text, confidence = fallback_text, fallback_conf
            cell_texts[column_name] = text
            cell_conf[column_name] = confidence

        positive_conf = [value for value in cell_conf.values() if value > 0]
        raw_row = RawRow(
            page=page_no,
            row_index=row_index,
            bbox=[float(columns[0]), float(y0), float(columns[-1]), float(y1)],
            position=cell_texts["position"],
            name=cell_texts["name"],
            type_model=cell_texts["type_model"],
            code=cell_texts["code"],
            supplier=cell_texts["supplier"],
            unit=cell_texts["unit"],
            quantity_raw=cell_texts["quantity_raw"],
            mass_raw=cell_texts["mass_raw"],
            note=cell_texts["note"],
            confidence=(sum(positive_conf) / len(positive_conf)) if positive_conf else 0.0,
            cell_confidences=cell_conf,
        )
        raw_rows.append(raw_row)

    return raw_rows, debug
