#!/usr/bin/env -S uv run python
"""Combine all v2 root tables in one database into thx-metadata-v3.

Stop writers first. ROOT supplies the connection defaults and must have an .id.
All original tables and blob files are preserved. Failed copies retain staging.
"""

import argparse
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from theseus.store import (
    ObjectReader,
    QueryBuilder,
    _METADATA_TABLE,
    _METADATA_TYPES,
    _NODE_KEY,
)


def migrate(
    root: Path, metadata: str | None = None, *, exchange_empty: bool = False
) -> int:
    """Verify each root's row count before publishing a single shared table."""
    quote = QueryBuilder._identifier
    with closing(ObjectReader.local(root, metadata=metadata)) as reader:
        client = reader._client
        assert client is not None
        destination = quote(_METADATA_TABLE)
        existing = client.command(f"EXISTS TABLE {destination}")
        if existing and (
            not exchange_empty or client.command(f"SELECT count() FROM {destination}")
        ):
            raise ValueError(
                f"{destination} already exists. Only an empty table can be exchanged with --exchange-empty."
            )

        sources: dict[str, list[str]] = {}
        types = dict(_METADATA_TYPES)
        for table, name, kind in client.query(
            "SELECT table, name, type FROM system.columns "
            "WHERE database = currentDatabase() AND match(table, '^values_[0-9a-f]{32}$') "
            "ORDER BY table, position"
        ).result_rows:
            if name == "_x_identity" or kind not in {
                "Nullable(String)",
                "Nullable(Bool)",
                "Nullable(Int64)",
                "Nullable(Float64)",
            }:
                raise TypeError(f"Unsupported v2 column {table}.{name}: {kind}")
            scalar = kind.removeprefix("Nullable(").removesuffix(")")
            if types.setdefault(name, scalar) != scalar:
                raise TypeError(
                    f"Conflicting types for {table}.{name}: {types[name]} and {scalar}"
                )
            sources.setdefault(table, []).append(name)
        if not sources:
            raise ValueError("No v2 root tables found in this database")
        for table, names in sources.items():
            missing = {
                "_x_name",
                "_x_nonce",
                "_x_seq",
                "_x_event",
                "_x_write",
                "_x_prc_idx",
            } - set(names)
            if missing:
                raise ValueError(
                    f"{table} is missing required columns {sorted(missing)}"
                )

        staging = f"thx_metadata_v3_migration_{uuid4().hex}"
        print(f"Staging table: {staging}", flush=True)
        columns = ", ".join(
            f"{quote(name)} Nullable({kind})" for name, kind in types.items()
        )
        settings = {"max_query_size": max(262144, len(columns.encode()) * 2 + 4096)}
        client.command(
            f"CREATE TABLE {staging} ({columns}) ENGINE = MergeTree ORDER BY ({_NODE_KEY})",
            settings=settings,
        )
        total = 0
        for table, names in sources.items():
            identity = table.removeprefix("values_")
            fields = ", ".join(map(quote, names))
            expected = int(client.command(f"SELECT count() FROM {table}"))
            client.command(
                f"INSERT INTO {staging} (_x_identity, {fields}) "
                f"SELECT '{identity}', {fields} FROM {table}",
                settings=settings,
            )
            actual = int(
                client.command(
                    f"SELECT count() FROM {staging} WHERE _x_identity = '{identity}'"
                )
            )
            if actual != expected:
                raise RuntimeError(
                    f"Row count mismatch for {table}: expected {expected}, copied {actual}"
                )
            print(f"Verified {table}: {actual:,} rows", flush=True)
            total += actual

        if existing:
            if client.command(f"SELECT count() FROM {destination}"):
                raise RuntimeError(f"{destination} is no longer empty")
            client.command(f"EXCHANGE TABLES {staging} AND {destination}")
            print(f"Previous empty table retained as {staging}")
        else:
            client.command(f"RENAME TABLE {staging} TO {destination}")
        return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="One existing root in the database")
    parser.add_argument(
        "metadata", nargs="?", help="chDB directory/URI or ClickHouse DSN"
    )
    parser.add_argument(
        "--exchange-empty",
        action="store_true",
        help="Exchange an existing empty v3 table and retain it under the staging name",
    )
    args = parser.parse_args()
    count = migrate(args.root, args.metadata, exchange_empty=args.exchange_empty)
    print(f"Migrated {count:,} rows.")
