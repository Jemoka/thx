# Autoscale ledger migrations

Run `uv run python -m contrib.autoscale daemon` to initialize or upgrade
`~/.theseus/autoscale/ledger.sqlite`. Use `--database PATH` after `daemon`
to select another ledger. Use `--once` for a single tick after migration.

Each migration is a directory containing two UTF-8 SQL scripts.

```text
0000-initial/
    up.sqlite
    down.sqlite
```

Add the next consecutive directory, for example `0004-example/`.
Keep published migrations unchanged. Put forward changes in `up.sqlite`
and their inverse in `down.sqlite`. End statements with semicolons.
Leave transaction control and `PRAGMA user_version` to the runner.

Startup takes a SQLite writer lock before reading the applied migration
count. Version 0 means no migrations have run. Version 1 applies
`0000-initial`, which creates the action queue and resource ledger.
Version 2 applies `0001-jobs` and creates the persistent execution records.
Version 3 applies `0002-preemption-streak` and starts existing jobs with a
zero streak, preserving lifetime counts and scheduled retries.
Version 4 applies `0003-retirement`. It adds `jobs.attempt_log_dir` and
`jobs.missing_since` and marks live single-use allocations with finished
jobs as `terminating`. The next monitor sweep releases their compute.
Previously `ended` allocations stay closed. Older running jobs lack isolated
logs and use the missing-evidence grace period when their handles disappear.
Downgrading maps pending termination to `failed` and removes the monitor
schedule. Finish cleanup before downgrading.

`0004-stop-intent` prevents recovery from relaunching a stopped job after
preemption. Finish outstanding stops before downgrading.

All pending scripts and the version update commit together.
A failed or interrupted upgrade can be retried on the next startup.

Startup never downgrades a newer database. To test a rollback on a
disposable database, call `migrate(connection, target=0)` from
`contrib.autoscale.migrations.runner`. This runs down scripts in reverse order
and deletes the jobs, action queue and resource ledger.
