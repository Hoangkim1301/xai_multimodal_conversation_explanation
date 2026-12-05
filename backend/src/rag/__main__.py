"""``python -m src.rag ingest <file> --scope global|<model_id>``: index one .md or .txt file."""

import argparse
import sys
from pathlib import Path

from src.rag.core.types import GLOBAL_LABEL, Scope


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m src.rag", description="Document RAG tools.")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="Index one .md or .txt file.")
    ingest.add_argument("file", type=Path, help="Path to the .md or .txt file.")
    ingest.add_argument(
        "--scope",
        required=True,
        help=f"'{GLOBAL_LABEL}' for every model, or the model id the document belongs to.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    scope = Scope.global_only() if args.scope == GLOBAL_LABEL else Scope.for_model(args.scope)

    # Imported here so that --help and argument errors never load the Postgres libraries.
    from src.rag import service
    from src.rag.core.ingest import ParserUnavailable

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


if __name__ == "__main__":
    sys.exit(main())
