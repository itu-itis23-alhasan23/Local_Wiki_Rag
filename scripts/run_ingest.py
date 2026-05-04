"""Populate ChromaDB with the entities listed in src/entities.py.

Usage:
    python scripts/run_ingest.py            # incremental (skips cached)
    python scripts/run_ingest.py --force    # re-fetch + re-embed everything
    python scripts/run_ingest.py --limit 2  # debug: 2 people + 2 places
"""
import argparse
import sys
from pathlib import Path

# Allow running as a script from repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ingest import ingest_all  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description="Ingest Wikipedia entities into ChromaDB.")
    p.add_argument("--force", action="store_true",
                   help="Re-fetch from Wikipedia and re-embed everything.")
    p.add_argument("--limit", type=int, default=None,
                   help="Cap entities per category (debugging).")
    args = p.parse_args()

    summary = ingest_all(force=args.force, limit=args.limit)
    print()
    print("=" * 60)
    print(f"Ingestion complete. People: {summary['people']}, "
          f"Places: {summary['places']}, Total chunks added: {summary['chunks']}")
    if summary["errors"]:
        print(f"Errors ({len(summary['errors'])}):")
        for name, err in summary["errors"]:
            print(f"  - {name}: {err}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
