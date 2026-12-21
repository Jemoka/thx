"""Shared metadata migration across roots in one database."""

import runpy
from pathlib import Path

import pytest

from theseus.store import ObjectReader, ObjectStore
from tests.test_store_clickhouse import clickhouse_server

migrate = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "values_migrate_v2_to_v3.py"))["migrate"]


@pytest.fixture(params=["embedded", "server"])
def database(tmp_path, request):
    metadata = None if request.param == "embedded" else request.getfixturevalue("clickhouse_server")
    (tmp_path / ".id").write_text("a" * 32)
    reader = ObjectReader.local(tmp_path, metadata)
    try:
        for key, metric in [("a", "score"), ("b", "other")]:
            reader._client.command(
                f"CREATE TABLE values_{key * 32} ENGINE = MergeTree ORDER BY tuple() AS SELECT "
                "'same'::Nullable(String) AS _x_name, 'nonce'::Nullable(String) AS _x_nonce, "
                "0::Nullable(Int64) AS _x_seq, 'event'::Nullable(String) AS _x_event, "
                "1::Nullable(Int64) AS _x_write, 0::Nullable(Int64) AS _x_prc_idx, "
                f"7::Nullable(Int64) AS {metric}"
            )
        reader._client.command(f"CREATE TABLE values_{'a'*32}_migration_deadbeef (ignored String) ENGINE = Memory")
    finally:
        reader.close()
    return metadata


def test_merge_preserves_sources_and_rejects_repeat(tmp_path, database):
    store = ObjectStore.local(tmp_path, metadata=database)
    store.close()
    with pytest.raises(ValueError, match="already exists"):
        migrate(tmp_path, database)
    assert migrate(tmp_path, database, exchange_empty=True) == 2
    with pytest.raises(ValueError, match="already exists"):
        migrate(tmp_path, database, exchange_empty=True)
    reader = ObjectReader.local(tmp_path, database)
    try:
        assert reader.query().select() == [{"score": 7}, {"other": 7}]
        assert reader.query().local().select() == [{"score": 7}]
        for key in "ab":
            assert reader._client.command(f"SELECT count() FROM values_{key * 32}") == 1
        assert "ignored" not in reader._schema()
    finally:
        reader.close()


def test_conflicts_fail_before_staging(tmp_path, database):
    reader = ObjectReader.local(tmp_path, database)
    try:
        reader._client.command(f"ALTER TABLE values_{'b'*32} ADD COLUMN score Nullable(String)")
    finally:
        reader.close()
    with pytest.raises(TypeError, match="Conflicting types.*score"):
        migrate(tmp_path, database)
    reader = ObjectReader.local(tmp_path, database)
    try:
        assert len(reader._client.query("SHOW TABLES").result_rows) == 3
    finally:
        reader.close()


def test_count_mismatch_keeps_staging_unpublished(tmp_path, database, monkeypatch):
    connect = ObjectReader.start

    def miscount(self):
        connect(self)
        command = self._client.command

        def incorrect_count(sql, *args, **kwargs):
            if sql.startswith("SELECT count() FROM thx_metadata_v3_migration_"):
                return 0
            return command(sql, *args, **kwargs)

        monkeypatch.setattr(self._client, "command", incorrect_count)

    with monkeypatch.context() as patch:
        patch.setattr(ObjectReader, "start", miscount)
        with pytest.raises(RuntimeError, match="Row count mismatch"):
            migrate(tmp_path, database)
    reader = ObjectReader.local(tmp_path, database)
    try:
        tables = [row[0] for row in reader._client.query("SHOW TABLES").result_rows]
        assert "thx-metadata-v3" not in tables
        assert sum(name.startswith("thx_metadata_v3_migration_") for name in tables) == 1
    finally:
        reader.close()


def test_migrated_blob_without_registered_path(tmp_path, database):
    reader = ObjectReader.local(tmp_path, database)
    try:
        reader._client.command(
            f"ALTER TABLE values_{'b'*32} ADD COLUMN _x_blob Nullable(String) DEFAULT 'blob'"
        )
    finally:
        reader.close()
    assert migrate(tmp_path, database) == 2
    for registered in (False, True):
        if registered:
            ObjectStore.local(tmp_path, metadata=database).close()
        reader = ObjectReader.local(tmp_path, database)
        try:
            with pytest.raises(ValueError, match=f"backing store {'b'*32}.*{'a'*32}") as error:
                reader.query().has("other").select()
            assert str(error.value).endswith("restrict the query with .local().")
            assert bool(reader._client.command("EXISTS TABLE `thx-identities-v0`")) == registered
        finally:
            reader.close()
