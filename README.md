# ITP extract

Извлечение оборудования и характеристик из сканированной документации ИТП.
Результат — структурированный JSON, пригодный для загрузки в учётные системы.

## Как работает

```text
PDF → PyMuPDF → OpenCV (таблица) → PaddleOCR → raw rows
    → LLM (OpenRouter) → EquipmentItem → equipment.json
```

- Таблица, количество и единицы извлекаются детерминированно.
- LLM (OpenRouter, только текст) нормализует систему, подраздел, название,
  категорию, `item_type`, модель, производителя и динамический список характеристик.
- Система определяется по содержимому, названию и группе, а не по номеру страницы.
- LLM обязательна: без `OPENROUTER_API_KEY` приложение не запускается.
- Результат содержит ссылку на страницу, строку и OCR-confidence.

## Установка

Требуется Python 3.12 и [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Для PaddleOCR на Linux может понадобиться системная библиотека:

```bash
sudo apt-get install -y libgl1 libglib2.0-0
```

## LLM

Ключ OpenRouter читается из `OPENROUTER_API_KEY`. Можно положить его в `.env`
(файл исключён из git):

```bash
cp .env.example .env
# вписать ключ в .env
```

Модель по умолчанию — `deepseek/deepseek-v3.2`. Переопределяется через
`OPENROUTER_MODEL` или `--model`.

## Карта листов

`data/source_map.yaml` — необязательный файл:

```yaml
pages:
  26: TM2.CO-sheet6
  27: TM2.CO-sheet2
```

Он заполняет только `source.table_id` для трассировки. На систему, категорию
и характеристики не влияет. Без карты используется `page-<номер>`.

## Запуск

```bash
uv run itp-extract "task-data/ИТП - исходник.pdf" \
  --pages 26-31 \
  --source-map data/source_map.yaml \
  -o output
```

Примеры:

```bash
# другая модель
uv run itp-extract "task-data/ИТП - исходник.pdf" \
  --pages 26-31 --model deepseek/deepseek-v3.2

# карта листов необязательна; без неё table_id = page-<номер>
uv run itp-extract "task-data/ИТП - исходник.pdf" --pages 26-31

# посмотреть карту листов из YAML
uv run itp-extract "task-data/ИТП - исходник.pdf" \
  --source-map data/source_map.yaml --list-pages
```

## Результат

В каталоге `output/`:

- `equipment.json` — полный целевой JSON с трассировкой и review;
- `equipment_light.json` — облегчённый JSON: название, производитель, модель, количество, единица, характеристики;
- `equipment_flat.csv` — плоская таблица для проверки;
- `review.csv` — строки с флагами, требующие внимания;
- `summary.csv` — сводка по системам и категориям;
- `report.md` — краткий отчёт;
- `_work/` — кэш OCR/LLM.

## Флаги

- `low_ocr_confidence` — низкая уверенность OCR;
- `missing_quantity` — не удалось прочитать количество;
- `missing_category` — LLM не вернула категорию;
- `missing_system` — LLM не определила систему;
- `llm_missing` — LLM не вернула строку;
- `llm_no_characteristics` — LLM не вернула характеристики;
- `llm_value_not_found` — LLM вернул число, которого нет в исходнике;
- `manufacturer_hallucinated` — LLM придумала производителя, использован источник;
- `missing_position` — позиция не прочитана и группа не определена;
- `duplicate_position` — повтор позиции на одной странице.
