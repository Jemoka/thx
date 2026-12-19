"""Signal one run, leaving exit observation and retirement to the monitor."""

from typing import TYPE_CHECKING, Literal

from loguru import logger
from pydantic import PositiveInt

from contrib.autoscale.action.base import Action
from contrib.autoscale.action.monitor import finish_job, mark_terminating
from contrib.autoscale.action.status import load_compute
from contrib.autoscale.compute.capacity import AllocationId
from theseus.execute.provider import RunHandle

if TYPE_CHECKING:
    from contrib.autoscale.daemon import Daemon


class StopAction(Action):
    type: Literal["stop"] = "stop"
    backoff: None = None
    allocation_id: AllocationId
    job: str | None = None
    nonce: str | None = None
    job_id: PositiveInt | None = None

    def execute(self, daemon: "Daemon") -> None:
        db = daemon.connection
        if self.job is None:
            # An in-flight provision publishes its handle before this action runs.
            mark_terminating(db, self.allocation_id)
            return
        row = db.execute(
            """SELECT j.id, j.state, j.run_handle, r.kind, r.handle, r.state, j.retry_at
               FROM jobs j JOIN resources r ON r.identity = j.allocation_id
               WHERE j.allocation_id = ? AND json_extract(j.dispatch, '$.name') = ?
               AND json_extract(j.dispatch, '$.nonce') = ? AND (? IS NULL OR j.id = ?)
               AND j.state IN ('ready', 'running') AND r.state NOT IN ('terminating', 'ended')""",
            (self.allocation_id, self.job, self.nonce, self.job_id, self.job_id),
        ).fetchone()
        if row is None:
            return
        job_id, state, handle, kind, payload, compute_state, retry_at = row
        # During drain the old worker may already be unreachable. Recovery
        # finishes the stop once all ranks are gone.
        if retry_at is not None:
            db.execute("UPDATE jobs SET stop_requested = 1 WHERE id = ?", (job_id,))
            return
        if state == "ready":
            compute = load_compute(kind, payload, compute_state)
            finish_job(db, job_id, compute, "Stopped before launch")
            return
        if handle is None:
            raise RuntimeError(
                f"No run handle for {self.job!r} on {self.allocation_id}"
            )
        logger.info("STOP | {} on {}", self.job, self.allocation_id)
        RunHandle.restore(handle).terminate()
        db.execute("UPDATE jobs SET stop_requested = 1 WHERE id = ?", (job_id,))
