"""Wipe the ChromaDB collection and the SQLite database.

Optionally also clear ``data/raw/`` with ``--purge-raw``.
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, cache, history  # noqa: E402
from src.vector_store import reset as vs_reset  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--purge-raw", action="store_true",
                   help="Also delete cached Wikipedia text under data/raw/.")
    args = p.parse_args()

    print("Dropping ChromaDB collection ...")
    try:
        vs_reset()
    except Exception as exc:
        print(f"  warning: {exc}")

    print("Clearing SQLite tables (cache + history) ...")
    try:
        cache.clear()
        history.clear()
    except Exception as exc:
        print(f"  warning: {exc}")

    if args.purge_raw:
        if config.RAW_DIR.exists():
            print(f"Removing {config.RAW_DIR} ...")
            shutil.rmtree(config.RAW_DIR)

    print("Done. Run `python scripts/run_ingest.py` to repopulate.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
