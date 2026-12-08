"""Manual CLI for migrating legacy Qdrant PDF points to generic source payloads."""

import argparse
from pathlib import Path
import sys

from qdrant_client import QdrantClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings
from app.services.qdrant_migration import migrate_legacy_pdf_points


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the legacy Qdrant migration."""
    parser = argparse.ArgumentParser(
        description="Migrate legacy PDF points in Qdrant to include source_type and source_id."
    )
    parser.add_argument(
        "--qdrant-path",
        default=str(settings.qdrant_path),
        help="Path to the local Qdrant storage directory.",
    )
    parser.add_argument(
        "--collection-name",
        default=settings.qdrant_collection_name,
        help="Qdrant collection name to migrate.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="Number of points to scroll per batch.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Scan and report without modifying Qdrant points.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Execute the legacy Qdrant PDF point migration and print a summary."""
    args = parse_args(argv)
    client = QdrantClient(path=args.qdrant_path)
    try:
        report = migrate_legacy_pdf_points(
            client=client,
            collection_name=args.collection_name,
            batch_size=args.batch_size,
            dry_run=args.dry_run,
        )
    finally:
        client.close()

    mode = "DRY RUN" if report.dry_run else "APPLIED"
    print(f"Qdrant legacy PDF migration ({mode}) - collection '{report.collection_name}':")
    print(f"  Total scanned: {report.total_scanned}")
    print(f"  Migrated:      {report.migrated}")
    print(f"  Skipped:       {report.skipped}")
    print(f"  Failed:        {report.failed}")
    for error in report.errors:
        print(f"  Error: {error}")

    return 1 if report.failed > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
