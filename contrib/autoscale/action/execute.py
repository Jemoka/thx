"""Reconcile the head of each allocation's execution queue."""

import sqlite3
import time
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from loguru import logger
from pydantic import PositiveFloat

from contrib.autoscale.action.base import Action
from contrib.autoscale.action.monitor import finish_job
from contrib.autoscale.action.status import load_compute
from contrib.autoscale.compute.capacity import ProvisionedCompute
from contrib.autoscale.config import AutoscaleConfig
from contrib.autoscale.paths import LOG_DIR
from contrib.autoscale.status import ComputeLifecycleState as State
from theseus.execute.dispatch import DispatchSpec

if TYPE_CHECKING:
    from contrib.autoscale.daemon import Daemon


class ExecuteAction(Action):
    type: Literal["execute"] = "execute"
    backoff: PositiveFloat = 15
    short_attempt_seconds: PositiveFloat = 300

    def execute(self, daemon: "Daemon") -> None:
        db = daemon.connection
        cursor = db.cursor()
        rows = cursor.execute(
            """SELECT j.*, r.kind, r.handle, r.state AS compute_state
               FROM resources r JOIN jobs j ON j.id = (
                   SELECT id FROM jobs WHERE allocation_id = r.identity
                   AND state IN ('running', 'ready')
                   ORDER BY state = 'running' DESC, id LIMIT 1
               ) WHERE r.state = 'failed' OR (r.state = 'ready' AND j.state = 'ready')
               ORDER BY j.id"""
        ).fetchall()
        for values in rows:
            job = sqlite3.Row(cursor, values)
            try:
                compute = load_compute(job["kind"], job["handle"], job["compute_state"])
                if compute.state is State.FAILED:
                    self._recover(db, job, compute)
                elif job["state"] == "ready":
                    self._dispatch(daemon, job, compute)
            except Exception as error:
                db.rollback()
                logger.warning("EXECUTE | {} deferred: {}", job["allocation_id"], error)
                db.execute(
                    "UPDATE jobs SET error = ? WHERE id = ?", (str(error), job["id"])
                )
            db.commit()

    def _dispatch(
        self, daemon: "Daemon", job: sqlite3.Row, compute: ProvisionedCompute
    ) -> None:
        db = daemon.connection
        job_id = job["id"]
        dispatch = DispatchSpec.model_validate_json(job["dispatch"])
        compute.validate_dispatch(dispatch)
        storage = AutoscaleConfig.load(daemon.config_path).storage.get(job["storage"])
        if storage is None:
            raise ValueError(f"Unknown storage root {job['storage']!r}")
        if not storage.ready:
            storage.setup()
            if not storage.ready:
                return
        storage.attach(compute)
        # Retrying keeps the nonce. Give each launch its own exit evidence.
        log_dir = str(LOG_DIR / uuid4().hex)
        # Persist occupancy before launch. An interrupted launch must not run twice.
        with db:
            claimed = db.execute(
                """UPDATE jobs SET state = 'running', started_at = ?,
                   attempt_log_dir = ?, error = NULL
                   WHERE id = ? AND state = 'ready'
                   AND EXISTS (SELECT 1 FROM resources WHERE identity = jobs.allocation_id AND state = 'ready')
                   AND NOT EXISTS (
                       SELECT 1 FROM actions WHERE finished_at IS NULL
                       AND json_extract(action, '$.type') = 'stop'
                       AND json_extract(action, '$.allocation_id') = jobs.allocation_id
                       AND json_extract(action, '$.job') = json_extract(jobs.dispatch, '$.name')
                       AND json_extract(action, '$.nonce') = json_extract(jobs.dispatch, '$.nonce')
                   )""",
                (time.time(), log_dir, job_id),
            )
        if not claimed.rowcount:
            return
        logger.info(
            "EXECUTE | launching {} on {}", dispatch.name, compute.allocation_id
        )
        try:
            result = compute.run(dispatch, log_dir=log_dir)
        except (NotImplementedError, ValueError) as error:
            finish_job(db, job_id, compute, str(error))
            return
        if not result.ok:
            finish_job(
                db,
                job_id,
                compute,
                result.remote.stderr or "Provider rejected execution",
            )
        elif result.run_handle is None:
            db.execute(
                "UPDATE jobs SET error = 'Launch outcome unknown' WHERE id = ?",
                (job_id,),
            )
            logger.warning(
                "EXECUTE | {} has no run handle; keeping allocation busy", dispatch.name
            )
        else:
            db.execute(
                "UPDATE jobs SET run_handle = ?, error = NULL WHERE id = ?",
                (result.run_handle.model_dump_json(), job_id),
            )

    def _recover(
        self, db: sqlite3.Connection, job: sqlite3.Row, compute: ProvisionedCompute
    ) -> None:
        job_id = job["id"]
        retry_at = job["retry_at"]
        streak = job["consecutive_preemptions"]
        if retry_at is None:
            started = job["started_at"]
            observed = time.time()
            if not compute.preempted(started):
                logger.debug(
                    "EXECUTE | {} awaiting preemption confirmation",
                    compute.allocation_id,
                )
                return
            # Freeze the streak before draining so slow cleanup or a restart
            # cannot lengthen the attempt or count the same interruption twice.
            if started is not None and observed - started < self.short_attempt_seconds:
                streak += 1
            else:
                streak = 0
            with db:
                db.execute(
                    "UPDATE jobs SET retry_at = 0, consecutive_preemptions = ? WHERE id = ?",
                    (streak, job_id),
                )
            retry_at = 0
        if job["stop_requested"] and compute.single_use:
            finish_job(db, job_id, compute, "Stopped during preemption")
            return
        if retry_at == 0 and not compute.drain():
            return
        if retry_at == 0 and not job["stop_requested"]:
            delay = self.backoff * 2 ** min(streak - 2, 2) if streak >= 2 else 0
            retry_at = time.time() + delay
            with db:
                db.execute(
                    """UPDATE jobs SET state = 'ready', run_handle = NULL, started_at = NULL,
                       missing_since = NULL, attempt_log_dir = NULL,
                       preemptions = preemptions + 1, retry_at = ?, error = NULL WHERE id = ?""",
                    (retry_at, job_id),
                )
            logger.info(
                "EXECUTE | requeued job {} after preemption, delay {}s", job_id, delay
            )
        if job["stop_requested"] or time.time() >= retry_at:
            if not db.execute(
                "SELECT 1 FROM resources WHERE identity = ? AND state = 'failed'",
                (compute.allocation_id,),
            ).fetchone():
                return
            compute.restore()
            db.execute(
                "UPDATE resources SET state = 'admitted' WHERE identity = ? AND state = 'failed'",
                (compute.allocation_id,),
            )
            db.execute("UPDATE jobs SET retry_at = NULL WHERE id = ?", (job_id,))
            if job["stop_requested"]:
                finish_job(db, job_id, compute, "Stopped during preemption")
