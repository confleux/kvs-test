"""ITP equipment extractor."""

from .cli import main
from .pipeline import extract_document

__all__ = ["main", "extract_document"]
