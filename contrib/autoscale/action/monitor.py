"""Observe workload exits and finish durable compute retirement."""

import re
import sqlite3
import time
from typing import TYPE_CHECKING, Literal

from loguru import logger
from pydantic import PositiveFloat

from contrib.autoscale.action.base import Action
from contrib.autoscale.action.status import load_compute
from contrib.autoscale.compute.capacity import ProvisionedCompute
from contrib.autoscale.paths import worker_log
from contrib.autoscale.status import ComputeLifecycleState as State
from theseus.execute.provider import RunHandle

if TYPE_CHECKING:
    from contrib.autoscale.daemon import Daemon


def mark_terminating(db: sqlite3.Connection, allocation_id: str) -> bool:
    """Block new dispatch until the monitor confirms provider cleanup."""
    return bool(
        db.execute(
            """UPDATE resources SET state = 'terminating'
           WHERE identity = ? AND state != 'ended'
           AND json_extract(handle, '$.allocation_id') = identity""",
            (allocation_id,),
        ).rowcount
    )


def finish_job(
    db: sqlite3.Connection, job_id: int, compute: ProvisionedCompute, error: str | None
) -> None:
    """Commit a terminal result and its single-use release intent together."""
    state = "done" if error is None else "failed"
    with db:
        db.execute(
            "UPDATE jobs SET state = ?, error = ?, missing_since = NULL WHERE id = ?",
            (state, error, job_id),
        )
        if compute.single_use:
            mark_terminating(db, compute.allocation_id)
    logger.info("JOB | {} {} {}", job_id, state, error or "")


def exit_codes(compute: ProvisionedCompute, job: sqlite3.Row) -> list[int | None]:
    """Read only this launch's ranked bootstrap tails, one per worker."""
    directory = job["attempt_log_dir"]
    if not directory:
        return []
    results = compute.execute(f"""
set -o pipefail
log={worker_log(directory, job["dispatch"])}
if test -f "$log"; then
    tail -c 65536 -- "$log" | LC_ALL=C sed -n '/^\\[bootstrap\\] /p'
fi
""")
    codes: list[int | None] = []
    for result in results:
        tail = result.checked_stdout().rsplit("[bootstrap] dispatch nonce=", 1)[-1]
        matches = re.findall(
            r"(?m)^\[bootstrap\] cleanup started with exit code (\d+)$", tail
        )
        codes.append(int(matches[-1]) if matches else None)
    return codes


class MonitorAction(Action):
    type: Literal["monitor"] = "monitor"
    backoff: PositiveFloat = 15
    log_grace_seconds: PositiveFloat = 60

    def execute(self, daemon: "Daemon") -> None:
        db = daemon.connection
        cursor = db.cursor()
        rows = cursor.execute(
            """SELECT j.*, r.kind, r.handle FROM jobs j JOIN resources r
               ON j.allocation_id = r.identity WHERE j.state = 'running'
               AND j.run_handle IS NOT NULL AND r.state = 'ready'"""
        ).fetchall()
        for values in rows:
            job = sqlite3.Row(cursor, values)
            try:
                compute = load_compute(job["kind"], job["handle"], State.READY)
                if RunHandle.restore(job["run_handle"]).exists():
                    if job["missing_since"] is not None:
                        with db:
                            db.execute(
                                "UPDATE jobs SET missing_since = NULL WHERE id = ?",
                                (job["id"],),
                            )
                    continue
                codes = exit_codes(compute, job)
                # A lost worker may look like an exit. Leave recovery to ExecuteAction.
                if compute.status([compute]) != [State.READY]:
                    continue
                failure = next((code for code in codes if code), None)
                if failure is not None:
                    finish_job(
                        db, job["id"], compute, f"Worker exited with code {failure}"
                    )
                elif codes and None not in codes:
                    finish_job(db, job["id"], compute, None)
                elif job["missing_since"] is None:
                    with db:
                        db.execute(
                            "UPDATE jobs SET missing_since = ? WHERE id = ?",
                            (time.time(), job["id"]),
                        )
                elif time.time() - job["missing_since"] >= self.log_grace_seconds:
                    finish_job(
                        db,
                        job["id"],
                        compute,
                        "Run ended without a confirmed exit status",
                    )
            except Exception as error:
                logger.warning("MONITOR | job {} deferred: {}", job["id"], error)

        # The intent is durable before the first delete. A restart repeats only
        # idempotent termination, even when the group is already gone.
        with db:
            db.execute(
                """UPDATE jobs SET state = 'failed', error = 'Allocation ended'
                   WHERE state IN ('ready', 'running') AND allocation_id IN (
                       SELECT identity FROM resources WHERE state IN ('terminating', 'ended')
                   )"""
            )
        retiring = db.execute(
            "SELECT kind, identity, handle FROM resources WHERE state = 'terminating'"
        ).fetchall()
        for kind, identity, handle in retiring:
            try:
                compute = load_compute(kind, handle, State.TERMINATING)
                compute.terminate()
                with db:
                    db.execute(
                        "UPDATE resources SET state = 'ended' WHERE kind = ? AND identity = ? AND state = 'terminating'",
                        (kind, identity),
                    )
                logger.info("MONITOR | released {}", identity)
            except Exception as error:
                logger.warning("MONITOR | release of {} deferred: {}", identity, error)
