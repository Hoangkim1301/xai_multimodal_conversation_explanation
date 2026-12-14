"""Document RAG CLI.

``python -m src.rag ingest <file> --scope global|<model_id>``: parse (PDF), chunk, index one file.
``python -m src.rag rechunk <doc>``: chunk a stored document again from its parsed markdown.
No parser or VLM call is made by ``rechunk``.
"""

import argparse
import sys
from pathlib import Path

from src.rag.core.types import GLOBAL_LABEL, Scope


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m src.rag", description="Document RAG tools.")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="Index one .md, .txt or .pdf file.")
    ingest.add_argument("file", type=Path, help="Path to the .md, .txt or .pdf file.")
    ingest.add_argument(
        "--scope",
        required=True,
        help=f"'{GLOBAL_LABEL}' for every model, or the model id the document belongs to.",
    )
    rechunk = commands.add_parser(
        "rechunk", help="Re-chunk a stored document from its parsed markdown (no VLM calls)."
    )
    rechunk.add_argument("document", help="Document id, or the source file name.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)

    # Imported here so that --help and argument errors never load the Postgres libraries.
    from src.rag import service
    from src.rag.core.ingest import ParserUnavailable

    if args.command == "rechunk":
        return _rechunk(service, args.document)

    scope = Scope.global_only() if args.scope == GLOBAL_LABEL else Scope.for_model(args.scope)
    try:
        result = service.ingest_file(args.file, scope)
    except (ValueError, OSError, service.RagUnavailable, ParserUnavailable) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(
        f"ingested {args.file.name} into scope '{scope.storage_label}': "
        f"{result.chunks} chunks, document {result.document_id}"
    )
    return 0


def _rechunk(service, document: str) -> int:
    try:
        result = service.rechunk_stored_document(document)
    except (ValueError, OSError, service.RagUnavailable) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"re-chunked {document}: {result.chunks} chunks, document {result.document_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
