"""CLI: sync the data.gov.in catalog into Postgres.

py -3.12 -m scripts.sync_catalog --limit 2000
py -3.12 -m scripts.sync_catalog              # full catalog
"""

import argparse
import asyncio
import logging
import sys

from app.catalog.sync import sync_catalog


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sync the data.gov.in dataset catalog.")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="stop after roughly N records (omit to sync the whole catalog)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args(argv)


async def _main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)-5s %(name)s | %(message)s",
    )

    report = await sync_catalog(max_records=args.limit)

    print("\n=== catalog sync report ===")
    print(f"  resources available   : {report.total_available:,}")
    print(f"  pages fetched         : {report.pages:,}")
    print(f"  records seen          : {report.records_seen:,}")
    print(f"  rows upserted         : {report.rows_written:,}")
    print(f"  records skipped       : {report.skipped:,}")
    print(f"  datasets in catalog   : {report.n_docs:,}")
    print(f"  distinct terms (df)   : {report.distinct_terms:,}")
    print(f"  average doc length    : {report.avgdl:.2f} lexemes")
    for error in report.errors:
        print(f"  ERROR: {error}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(_main()))
