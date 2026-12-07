"""Command-line interface for the ITP extractor."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from .export import export_result
from .pipeline import extract_document, parse_pages
from .source_map import load_source_map


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="itp-extract",
        description="Extract equipment and characteristics from a scanned ITP PDF.",
    )
    parser.add_argument("pdf", type=Path, help="Path to the source PDF")
    parser.add_argument(
        "-p",
        "--pages",
        default="26-31",
        help="Pages to process, e.g. 26-31 or 26,27,60-61 (default: 26-31)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("output"),
        help="Output directory (default: output)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="Page render DPI (default: 200)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="OpenRouter model id, e.g. deepseek/deepseek-v3.2",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable OCR and LLM cache",
    )
    parser.add_argument(
        "--source-map",
        type=Path,
        default=None,
        help="Optional YAML page -> table_id map for traceability",
    )
    parser.add_argument("--project-code", default=None)
    parser.add_argument("--object-name", default=None)
    parser.add_argument(
        "--list-pages",
        action="store_true",
        help="Print the built-in page map and exit",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)

    source_map = None
    if args.source_map:
        if not args.source_map.exists():
            parser.error(f"Source map not found: {args.source_map}")
        source_map = load_source_map(args.source_map)

    if args.list_pages:
        if not source_map:
            print("No source map provided; use --source-map data/source_map.yaml")
            return 0
        for page, table_id in sorted(source_map.items()):
            print(f"{page:3} | {table_id}")
        return 0

    if not args.pdf.exists():
        parser.error(f"PDF not found: {args.pdf}")

    if args.model:
        os.environ["OPENROUTER_MODEL"] = args.model

    if not os.environ.get("OPENROUTER_API_KEY", "").strip():
        print(
            "ERROR: OPENROUTER_API_KEY is required; this extractor is LLM-only",
            file=sys.stderr,
        )
        return 2

    pages = parse_pages(args.pages)
    print(f"PDF: {args.pdf}")
    print(f"Pages: {pages}")
    print(f"LLM model: {os.environ.get('OPENROUTER_MODEL', 'deepseek/deepseek-v3.2')}")

    result = extract_document(
        args.pdf,
        pages,
        args.output,
        dpi=args.dpi,
        use_ocr_cache=not args.no_cache,
        source_map=source_map,
        project_code=args.project_code,
        object_name=args.object_name,
    )
    paths = export_result(result, args.output)

    print("")
    print(f"Items: {len(result.items)}")
    print(f"Review items: {sum(1 for item in result.items if item.review.flags)}")
    print("Output:")
    for name, path in paths.__dict__.items():
        print(f"  {name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
