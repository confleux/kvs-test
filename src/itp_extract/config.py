"""Table extraction constants.

There is deliberately no page -> system/category mapping here.  Page numbers
are traceability data only; semantics come from the LLM.
"""

from __future__ import annotations

# Column ratios measured on the standard 9-column specification form.
# They are used as a fallback when the grid detector cannot find all 10 lines.
STANDARD_COLUMN_RATIOS = [
    0.0547,
    0.1023,
    0.4096,
    0.5504,
    0.6320,
    0.7381,
    0.7850,
    0.8321,
    0.8912,
    0.9860,
]

ELECTRICAL_COLUMN_RATIOS = [
    0.0620,
    0.1080,
    0.4070,
    0.5440,
    0.6240,
    0.7270,
    0.7730,
    0.8190,
    0.8770,
    0.9680,
]

COLUMN_NAMES = [
    "position",
    "name",
    "type_model",
    "code",
    "supplier",
    "unit",
    "quantity_raw",
    "mass_raw",
    "note",
]
