# Database Migration

???+ warning "Coming Soon"
    Heyoooo so I ran out of time writing docs as I have to do actual machine learning. I'll eventually catch this up but as of right now here's my friend `gpt-6-astra` who will do the talking.

---

Current stores use a shared ClickHouse table named `thx-metadata-v3`.
Stop writers and cleanup processes before migrating. Keep them stopped until
you verify the result. Run the upgrade once per database before opening a
new writer.

- For per-root ClickHouse tables named `values_<root-id>`, start at
  [Upgrade ClickHouse to v3](#upgrade-clickhouse-to-v3).
- For Delta Lake snapshots, import each root into v2 first.

## Import Delta Lake into v2

Run the importer from a Theseus checkout.

```bash
./scripts/values_migrate_v1_to_v2.py /path/to/root "chdb:///path/to/new.chdb"
```

The script enables the `migrate` dependency group, which supplies `deltalake`.
It is also included in `all` and available as the `libthx[migrate]` package extra.
The progress bar reports copied rows. Use `--batch-size 8192` to set rows per
insert; 8,192 is the default.

For a shared server:

```bash
./scripts/values_migrate_v1_to_v2.py /path/to/root \
  "https://USER:PASSWORD@HOST:8443/theseus"
```

Here `theseus` is an existing database. The account needs permission to create,
insert, select, and rename tables. Percent-encode special characters in
the username and password. Embedded chDB uses filesystem permissions and
allows only one open connection to its directory at a time.

### What moves

The script copies the committed Delta snapshot, preserving event rows, metric
columns, write order, and lineage. It creates `ROOT/.id` atomically if missing
and preserves an existing ID. The importer creates a table named
`values_<root-id>` for each root in the selected database.

Rows first enter `values_<root-id>_migration_<uuid>`. After checking the row
count, the script renames that table to its final name. An existing destination
table is never overwritten. The script prints the staging and destination names
before uploading. Failed or interrupted imports keep their staging tables for
inspection; the script never drops them. A rerun uploads again into a fresh
table, so inspect the retained table before deciding to rerun. There is no
automatic resume.

Blob files stay in `ROOT/objects/blobs`. The old Delta directory stays intact.
This copies metadata; it does not move checkpoints or delete the source.

## Upgrade ClickHouse to v3

Run this from the checkout with one existing root that has a `.id` file.

```bash
./scripts/values_migrate_v2_to_v3.py /path/to/root "chdb:///path/to/new.chdb"
```

For a server, pass the same HTTP(S) database URL used by your workers.
Omit the connection argument for the default embedded database at
`<root>/objects/values/v2`. The directory name stays unchanged.

The script discovers **all** v2 tables in that database with a 32-character
lowercase hexadecimal root ID. It ignores incomplete staging tables. The
account needs access to all source tables and permission to create, insert,
select and rename tables. Check the printed list of verified roots.

The script checks for incompatible column types before copying. Resolve any
reported conflicts in the source schemas before retrying. It copies the union
of columns, filling absent fields with null and setting `_x_identity` from
each source table name. After checking row counts per root, it renames the
staging table to `thx-metadata-v3`. Source tables and blobs stay in place.
Failed copies retain the printed staging table for inspection.

By default an existing v3 table stops the migration. If a writer already
created an empty v3 table, stop all writers and append `--exchange-empty`
to the command. This requires support and permissions for `EXCHANGE TABLES`.
The script rechecks that the destination is empty before swapping the tables
and retains the old table under the printed staging name. A populated v3
table blocks the migration even with this option.

## Use the new database

Set the cluster's `metadata` in `~/.theseus.yaml` to the same destination:

```yaml
clusters:
  my-cluster:
    # Keep the existing root and other cluster settings.
    metadata: "chdb:///path/to/new.chdb"
```

Use the server URL instead for concurrent jobs. Direct Python callers pass the
same value to `ObjectStore.local(root, metadata=...)` or
`ObjectReader.local(root, metadata=...)`. Omitting it selects `<root>/objects/values/v2`;
the root's `.id` identifies its rows in the shared table.

Keep `.id` with the root and verify the migrated runs before resuming work.
See [Experiment DAG and Storage](../Design/dag.md) for the storage layout and
scalar conflict rules.
