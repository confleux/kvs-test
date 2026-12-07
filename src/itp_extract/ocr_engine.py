"""Local OCR engine.

PaddleOCR 3.x is used with a lightweight multilingual detector and the
Cyrillic PP-OCRv5 recognition model.  The engine is initialised lazily because
model loading is relatively expensive.  OCR output is cached as JSON.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("GLOG_minloglevel", "3")

_ocr_lock = threading.Lock()
_ocr_engine: Any | None = None


@dataclass
class TextLine:
    text: str
    confidence: float
    box: list[float]  # x0, y0, x1, y1


def _get_engine() -> Any:
    global _ocr_engine
    with _ocr_lock:
        if _ocr_engine is None:
            from paddleocr import PaddleOCR

            _ocr_engine = PaddleOCR(
                text_detection_model_name="PP-OCRv5_mobile_det",
                text_recognition_model_name="eslav_PP-OCRv5_mobile_rec",
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
            )
        return _ocr_engine


def _cache_path(cache_dir: Path | None, image_path: Path) -> Path | None:
    if cache_dir is None:
        return None
    digest = hashlib.sha1(image_path.read_bytes()).hexdigest()[:20]
    return cache_dir / f"{image_path.stem}_{digest}.json"


def ocr_image(image_path: Path, cache_dir: Path | None = None) -> list[TextLine]:
    """OCR a single page/cell image and return text lines with boxes."""
    cache = _cache_path(cache_dir, image_path)
    if cache and cache.exists():
        payload = json.loads(cache.read_text(encoding="utf-8"))
        return [TextLine(**line) for line in payload]

    engine = _get_engine()
    result = engine.predict(str(image_path))
    lines: list[TextLine] = []
    for page_result in result:
        texts = page_result.get("rec_texts") or []
        scores = page_result.get("rec_scores") or []
        boxes = page_result.get("rec_boxes")
        if boxes is None:
            continue
        for text, score, box in zip(texts, scores, boxes):
            text = str(text).strip()
            if not text:
                continue
            box_list = [float(v) for v in list(box)[:4]]
            lines.append(
                TextLine(
                    text=text,
                    confidence=float(score),
                    box=box_list,
                )
            )

    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(
            json.dumps([line.__dict__ for line in lines], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return lines
