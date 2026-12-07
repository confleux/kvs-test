"""Text-only LLM normalization through OpenRouter.

The LLM is used only for semantics: category, equipment name, model and the
dynamic list of technical characteristics.  Quantity, unit, mass and source
coordinates remain deterministic and come from the table extractor.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from .schema import Characteristic, RawRow

DEFAULT_MODEL = "deepseek/deepseek-v3.2"
PROMPT_VERSION = "v5"

SYSTEM_PROMPT = """Ты инженер-эксперт по индивидуальным тепловым пунктам (ИТП).
Твоя задача — нормализовать строки спецификации оборудования.

Правила:
1. Не придумывай значения. Используй только текст строки и поля type_model/supplier.
2. name — это тип оборудования без бренда, модели и технических параметров.
   Например: "Балансировочный клапан", "Теплообменник пластинчатый", "Насос циркуляционный".
3. category — краткое каноническое название типа оборудования в именительном падеже,
   единственном числе, без бренда. Для одинаковых типов используй одинаковое название.
   Не сокращай тип до одного слова: не "Кран", а "Шаровой кран"; не "Крон", а "Шаровой кран".
4. Исправляй OCR-ошибки в названии и категории:
   "Шоровой крон" -> "Шаровой кран",
   "Могнитный шломоотделитель" -> "Магнитный шламоотделитель",
   "Болонсировочный клопон" -> "Балансировочный клапан",
   "Теплоовменник" -> "Теплообменник пластинчатый",
   "Носос циркуляционный" -> "Насос циркуляционный".
5. item_type — одно из: equipment, valve, instrument, material, cable, electrical, panel.
6. system — система/раздел: "Отопление", "ГВС", "Материалы", "Электрооборудование",
   "Узлы учета тепловой энергии", "Общестанционное оборудование" или "Не определено".
   Определяй по названию, group, общему составу строк страницы (page_rows) и смыслу,
   а не по номеру страницы. Не меняй систему из-за одного неоднозначного названия,
   если остальные строки страницы относятся к одной системе.
7. subsection — раздел/подраздел из заголовков или group. Если его нет — null.
8. model — значение из поля type_model. Если type_model пустой, верни null.
9. manufacturer — производитель только из поля supplier или из текста строки.
   Не определяй производителя по модели и не используй внешние знания. Если нет — null.
10. characteristics — массив ВСЕХ технических параметров, которые есть в строке.
   Включай диаметр, давление, температуру, Kvs, расход, материал, тип соединения,
   диапазон регулирования, мощность, напряжение, объём, количество пластин и т.п.
11. Не включай в characteristics количество, единицу измерения и массу —
   они уже извлечены из таблицы отдельно.
12. Единицы нормализуй: мм, кгс/см², °C, м3/ч, бар, В, кВт, л, шт.
13. Материалы нормализуй: сталь, углеродистая сталь, нержавеющая сталь, латунь, чугун, бронза.
14. Если параметр является диапазоном, сохраняй диапазон строкой: "0,16-1,8".
15. raw — точный фрагмент исходной строки, откуда взято значение. Допускается исправление очевидных OCR-опечаток в raw.
16. Если параметра нет в тексте — не добавляй его.

Верни строго JSON:
{
  "items": [
    {
      "row_id": "...",
      "category": "...",
      "name": "...",
      "item_type": "...",
      "system": "...",
      "subsection": "..." | null,
      "model": "..." | null,
      "manufacturer": "..." | null,
      "characteristics": [
        {"name": "...", "value": "...", "unit": "..." | null, "raw": "..."}
      ]
    }
  ]
}
"""

EXAMPLE = """Пример:
Вход:
{
  "row_id": "p26-r12",
  "raw_name": "Балансировочный клапан Ballorex, с измерит. портами, с/с, Углерод. сталь, Ру 16, Тмакс=135 с, Δу80, Kvs=69,68м3/4",
  "type_model": "Venturi FODRV",
  "group": "Отопление"
}
Выход:
{
  "row_id": "p26-r12",
  "category": "Балансировочный клапан",
  "name": "Балансировочный клапан",
  "item_type": "valve",
  "system": "Отопление",
  "subsection": null,
  "model": "Venturi FODRV",
  "manufacturer": "Broen",
  "characteristics": [
    {"name": "Тип", "value": "с измерительными портами", "unit": null, "raw": "с измерит. портами"},
    {"name": "Материал", "value": "сталь", "unit": null, "raw": "Углерод. сталь"},
    {"name": "Давление номинальное", "value": "16", "unit": "кгс/см²", "raw": "Ру 16"},
    {"name": "Температура максимальная", "value": "135", "unit": "°C", "raw": "Тмакс=135 с"},
    {"name": "Диаметр", "value": "80", "unit": "мм", "raw": "Δу80"},
    {"name": "Kvs", "value": "69,68", "unit": "м3/ч", "raw": "Kvs=69,68м3/4"}
  ]
}
"""


@dataclass
class LLMConfig:
    api_key: str
    model: str = DEFAULT_MODEL
    base_url: str = "https://openrouter.ai/api/v1"
    timeout: float = 120.0
    batch_size: int = 4
    parallel_requests: int = 4

    @classmethod
    def from_env(cls) -> "LLMConfig | None":
        api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            return None
        return cls(
            api_key=api_key,
            model=os.environ.get("OPENROUTER_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL,
            base_url=os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/"),
            timeout=float(os.environ.get("OPENROUTER_TIMEOUT", "120")),
            batch_size=int(os.environ.get("OPENROUTER_BATCH_SIZE", "4")),
            parallel_requests=int(os.environ.get("OPENROUTER_PARALLEL", "4")),
        )


CHARACTERISTIC_ALIASES = {
    "диаметр условный": "Диаметр",
    "номинальный диаметр": "Диаметр",
    "диаметр номинальный": "Диаметр",
    "максимальная температура": "Температура максимальная",
    "температура max": "Температура максимальная",
    "минимальная температура": "Температура минимальная",
    "номинальное давление": "Давление номинальное",
    "условное давление": "Давление номинальное",
    "тип присоединения": "Тип соединения",
    "присоединение": "Тип соединения",
    "расход воды": "Расход",
    "коэффициент расхода": "Kvs",
}

UNIT_ALIASES = {
    "°c": "°C",
    "°с": "°C",
    "c": "°C",
    "с": "°C",
    "град": "°C",
    "ру": "кгс/см²",
    "py": "кгс/см²",
    "pn": "кгс/см²",
    "кгс/см2": "кгс/см²",
    "кгс/см²": "кгс/см²",
    "ду": "мм",
    "δу": "мм",
    "δy": "мм",
    "dn": "мм",
    "мм": "мм",
    "м3/4": "м3/ч",
    "м3/ч": "м3/ч",
    "м3/ц": "м3/ч",
    "m3/u": "м3/ч",
    "m3/h": "м3/ч",
    "бар": "бар",
    "бор": "бар",
    "в": "В",
    "v": "В",
    "квт": "кВт",
    "kw": "кВт",
    "л": "л",
    "шт": "шт",
}

DROP_CHARACTERISTICS = {
    "количество",
    "количество по проекту",
    "масса",
    "масса единицы",
    "единица измерения",
    "единица",
    "ед. изм.",
    "ед. изм",
}


def _row_id(row: RawRow) -> str:
    return f"p{row.page}-r{row.row_index}"


def _source_text(row: RawRow) -> str:
    text = " ".join(
        [
            row.name,
            row.type_model,
            row.code,
            row.supplier,
            row.quantity_raw,
            row.unit,
            row.mass_raw,
            row.note,
        ]
    )
    text = text.lower().replace("ё", "е")
    return re.sub(r"\s+", " ", text).strip()


def _normalize_characteristic_name(name: str) -> str:
    key = re.sub(r"\s+", " ", name.strip().lower())
    return CHARACTERISTIC_ALIASES.get(key, name.strip())


def _normalize_unit(unit: Any, name: str) -> str | None:
    if unit is None:
        return None
    text = str(unit).strip().lower().replace(".", "")
    if not text:
        return None
    normalized = UNIT_ALIASES.get(text, str(unit).strip())
    # "с" is ambiguous; only treat it as °C for temperature characteristics.
    if normalized == "°C" and "температур" not in name.lower():
        return str(unit).strip()
    return normalized


def _clean_characteristics(raw_items: list[Any], row: RawRow) -> tuple[list[Characteristic], list[str]]:
    source_text = _source_text(row)
    result: list[Characteristic] = []
    flags: list[str] = []
    seen: set[tuple[str, str]] = set()

    for raw_item in raw_items:
        if not isinstance(raw_item, dict):
            continue
        name = _normalize_characteristic_name(str(raw_item.get("name") or ""))
        if not name or name.lower().strip() in DROP_CHARACTERISTICS:
            continue
        value = raw_item.get("value")
        if value is None:
            continue
        if isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False)
        value_text = str(value).strip()
        unit = _normalize_unit(raw_item.get("unit"), name)
        raw_text = str(raw_item.get("raw") or "").strip()

        key = (name.lower(), value_text.lower())
        if key in seen:
            continue
        seen.add(key)

        if value_text and re.search(r"\d", value_text):
            # Check every numeric token separately so ranges like "-20...+150"
            # are validated against "-20 +150" without a false positive.
            source_no_spaces = re.sub(r"\s+", "", source_text)
            for numeric in re.findall(r"-?\d+(?:[.,]\d+)?", value_text):
                token = re.sub(r"\s+", "", numeric.lower().replace("ё", "е"))
                if token and token not in source_no_spaces:
                    flags.append("llm_value_not_found")
                    break

        result.append(
            Characteristic(
                name=name,
                value=value_text,
                unit=unit,
                raw=raw_text or None,
                source="llm",
                confidence=0.9,
            )
        )
    return result, list(dict.fromkeys(flags))


def _parse_json_content(content: str) -> Any:
    content = content.strip()
    content = re.sub(r"^```(?:json)?\s*", "", content)
    content = re.sub(r"\s*```$", "", content)
    return json.loads(content)


def _extract_items(payload: Any) -> list[dict]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        items = payload.get("items")
        if isinstance(items, list):
            return [item for item in items if isinstance(item, dict)]
        if "row_id" in payload:
            return [payload]
    return []


def _cache_key(model: str, rows_payload: list[dict], context: dict) -> str:
    material = json.dumps(
        {"model": model, "prompt": PROMPT_VERSION, "rows": rows_payload, "context": context},
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _request_batch(
    config: LLMConfig,
    rows: list[RawRow],
    context: dict,
) -> tuple[list[dict], dict]:
    payload_rows = [
        {
            "row_id": _row_id(row),
            "raw_name": row.name,
            "type_model": row.type_model,
            "group": row.group,
            "code": row.code,
            "supplier": row.supplier,
            "quantity": row.quantity_raw,
            "unit": row.unit,
            "mass": row.mass_raw,
        }
        for row in rows
    ]
    user_content = (
        f"{EXAMPLE}\n"
        f"Контекст: {json.dumps(context, ensure_ascii=False)}\n"
        f"Строки: {json.dumps(payload_rows, ensure_ascii=False)}"
    )
    request_body = {
        "model": config.model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0,
        "max_tokens": 8192,
        "response_format": {"type": "json_object"},
    }
    headers = {
        "Authorization": f"Bearer {config.api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://localhost/itp-extract",
        "X-Title": "itp-extract",
    }

    last_error: Exception | None = None
    for attempt in range(3):
        try:
            response = httpx.post(
                f"{config.base_url}/chat/completions",
                headers=headers,
                json=request_body,
                timeout=config.timeout,
            )
            if response.status_code in {429, 500, 502, 503, 504} and attempt < 2:
                time.sleep(2 * (attempt + 1))
                continue
            response.raise_for_status()
            data = response.json()
            choice = data["choices"][0]
            message = choice["message"]
            content = message.get("content") or ""
            if not content:
                raise RuntimeError(
                    "empty LLM content "
                    f"(finish_reason={choice.get('finish_reason')}, "
                    f"provider={data.get('provider')})"
                )
            if choice.get("finish_reason") == "length":
                raise RuntimeError("LLM response was truncated (finish_reason=length)")
            return _extract_items(_parse_json_content(content)), data.get("usage", {})
        except Exception as exc:  # noqa: BLE001 - retry boundary
            last_error = exc
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
                continue
    raise RuntimeError(f"OpenRouter request failed: {last_error}")


_usage_lock = threading.Lock()


def _batch_payload(batch: list[RawRow]) -> list[dict]:
    return [
        {
            "row_id": _row_id(row),
            "raw_name": row.name,
            "type_model": row.type_model,
            "group": row.group,
            "code": row.code,
            "supplier": row.supplier,
            "quantity": row.quantity_raw,
            "unit": row.unit,
            "mass": row.mass_raw,
        }
        for row in batch
    ]


def _process_batch(
    config: LLMConfig,
    batch: list[RawRow],
    context: dict,
    cache_dir: Path,
    usage_path: Path,
    use_cache: bool,
) -> tuple[list[dict], dict]:
    payload_rows = _batch_payload(batch)
    cache_path = cache_dir / f"{_cache_key(config.model, payload_rows, context)}.json"
    if use_cache and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        return cached.get("items", []), cached.get("usage", {})

    items, usage = _request_batch(config, batch, context)
    cache_path.write_text(
        json.dumps({"items": items, "usage": usage}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if usage:
        with _usage_lock, usage_path.open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps({"model": config.model, "usage": usage}, ensure_ascii=False)
                + "\n"
            )
    return items, usage


def _items_to_results(
    batch: list[RawRow], items: list[dict], config: LLMConfig
) -> dict[str, dict]:
    by_id = {
        str(item.get("row_id")): item
        for item in items
        if item.get("row_id") is not None
    }
    results: dict[str, dict] = {}
    for row in batch:
        row_id = _row_id(row)
        item = by_id.get(row_id)
        if item is None:
            results[row_id] = {
                "row_id": row_id,
                "flags": ["llm_missing_row"],
                "_model": config.model,
                "_prompt_version": PROMPT_VERSION,
            }
            continue
        characteristics, flags = _clean_characteristics(
            item.get("characteristics") or [], row
        )
        results[row_id] = {
            "row_id": row_id,
            "category": item.get("category"),
            "name": item.get("name"),
            "item_type": item.get("item_type"),
            "system": item.get("system"),
            "subsection": item.get("subsection"),
            "model": item.get("model"),
            "manufacturer": item.get("manufacturer"),
            "characteristics": characteristics,
            "flags": flags,
            "_model": config.model,
            "_prompt_version": PROMPT_VERSION,
        }
    return results


def normalize_rows_with_llm(
    rows: list[RawRow],
    *,
    context: dict,
    work_dir: Path,
    config: LLMConfig | None = None,
    use_cache: bool = True,
) -> dict[str, dict]:
    """Return {row_id: normalized_llm_item}. Empty dict if LLM is unavailable."""
    if not rows:
        return {}
    config = config or LLMConfig.from_env()
    if config is None:
        raise RuntimeError(
            "OPENROUTER_API_KEY is required: this application uses LLM-only normalization"
        )

    cache_dir = work_dir / "llm_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    usage_path = work_dir / "llm_usage.jsonl"
    batches = [
        rows[start : start + config.batch_size]
        for start in range(0, len(rows), config.batch_size)
    ]

    results: dict[str, dict] = {}
    workers = max(1, min(config.parallel_requests, len(batches)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(
                _process_batch,
                config,
                batch,
                context,
                cache_dir,
                usage_path,
                use_cache,
            )
            for batch in batches
        ]
        for batch, future in zip(batches, futures):
            try:
                items, _usage = future.result()
            except Exception as exc:  # noqa: BLE001 - retry with smaller batches
                if len(batch) > 1:
                    midpoint = len(batch) // 2
                    for sub_batch in (batch[:midpoint], batch[midpoint:]):
                        results.update(
                            normalize_rows_with_llm(
                                sub_batch,
                                context=context,
                                work_dir=work_dir,
                                config=config,
                                use_cache=use_cache,
                            )
                        )
                    continue
                raise RuntimeError(f"OpenRouter normalization failed: {exc}") from exc
            results.update(_items_to_results(batch, items, config))
    return results
