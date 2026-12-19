"""Exercise the durable action loop with offline provider observations."""

import sqlite3
from contextlib import closing
from unittest.mock import Mock

import pytest

from contrib.autoscale.action.status import StatusAction
from contrib.autoscale.compute.tpu.capacity import TPUProvisionedCompute
from contrib.autoscale.daemon import Daemon
from contrib.autoscale.migrations.runner import migrate
from contrib.autoscale.queue import ActionQueue
from contrib.autoscale.status import ComputeLifecycleState as State
from theseus.base.chip import SUPPORTED_CHIPS


@pytest.fixture
def db(tmp_path):
    with closing(sqlite3.connect(tmp_path / "test.sqlite")) as connection:
        yield connection


@pytest.fixture
def handle():
    return TPUProvisionedCompute(
        project="demo", zone="us-east5-a", owner="owner",
        vm_count=1, allocation_id="a", chip=SUPPORTED_CHIPS["tpu-v6e"], count=4,
    )


def insert_allocation(db, handle):
    with db:
        db.execute(
            "INSERT INTO resources (kind, identity, handle, state) VALUES (?, ?, ?, ?)",
            ("tpu", handle.allocation_id, handle.model_dump_json(exclude={"state"}), handle.state),
        )


def test_status_batch_and_recovery(db, handle, monkeypatch):
    worker = Daemon(db)
    insert_allocation(db, handle)
    insert_allocation(db, handle.model_copy(update={"allocation_id": "b"}))
    insert_allocation(db, handle.model_copy(update={"allocation_id": "c", "state": State.ENDED}))
    poll = Mock(side_effect=[[State.READY, None], [State.FAILED, State.READY]])
    monkeypatch.setattr(TPUProvisionedCompute, "status", poll)
    worker.tick()
    assert [item.allocation_id for item in poll.call_args.args[0]] == ["a", "b"]
    assert db.execute("SELECT state FROM resources ORDER BY identity").fetchall() == [
        (State.READY,), (State.ADMITTED,), (State.ENDED,)
    ]
    assert db.execute("SELECT schedule, attempts FROM actions ORDER BY id").fetchall() == [("status.tpu", 1), ("execute", 0), ("monitor", 0)]
    due, = db.execute("SELECT available_at FROM actions WHERE schedule = 'status.tpu'").fetchone()
    worker = Daemon(db)
    assert worker.queue.claim() is None
    assert db.execute("SELECT available_at FROM actions WHERE schedule = 'status.tpu'").fetchone() == (due,)
    with db:
        db.execute("UPDATE actions SET available_at = 0 WHERE schedule = 'status.tpu'")
    assert worker.queue.claim() is not None
    assert not db.in_transaction
    worker = Daemon(db)
    worker.tick()
    assert poll.call_args.args[0][0].state is State.READY
    assert db.execute("SELECT identity FROM resources WHERE state = 'ready'").fetchall() == [("b",)]
    assert db.execute("SELECT attempts FROM actions WHERE schedule = 'status.tpu'").fetchall() == [(3,)]


def test_client_submissions_and_idle(db, monkeypatch):
    worker = Daemon(db)
    worker.tick()
    action = StatusAction(kind="tpu")
    path = db.execute("PRAGMA database_list").fetchone()[2]
    with closing(sqlite3.connect(path)) as client:
        queue = ActionQueue(client)
        first, second = queue.enqueue(action), queue.enqueue(action)
        assert first != second
        worker.tick()
        assert client.execute(
            "SELECT id, finished_at IS NOT NULL FROM actions WHERE schedule IS NULL ORDER BY id"
        ).fetchall() == [(first, 1), (second, 0)]
        worker.tick()
        assert queue.claim() is None
    sleep = Mock()
    monkeypatch.setattr("contrib.autoscale.daemon.time.sleep", sleep)
    worker.tick()
    sleep.assert_called_once_with(0.25)


def test_poll_error_preserves_state_and_schedule(db, handle, monkeypatch):
    worker = Daemon(db)
    insert_allocation(db, handle)

    def unavailable(items):
        assert not db.in_transaction
        raise RuntimeError("provider unavailable")

    monkeypatch.setattr(TPUProvisionedCompute, "status", staticmethod(unavailable))
    worker.tick()
    assert db.execute("SELECT state FROM resources").fetchone() == (handle.state,)
    assert db.execute("SELECT error, started_at, finished_at FROM actions").fetchone() == (
        "provider unavailable", None, None
    )
    assert worker.queue.claim() is None
    worker.queue.enqueue(StatusAction(kind="tpu"))
    worker.tick()
    assert db.execute("SELECT error FROM actions WHERE finished_at IS NOT NULL").fetchone() == (
        "provider unavailable",
    )


def test_status_skips_empty_and_terminal_batches(db, handle, monkeypatch):
    worker = Daemon(db)
    poll = Mock()
    monkeypatch.setattr(TPUProvisionedCompute, "status", poll)
    action = StatusAction(kind="tpu")
    action.execute(worker)
    insert_allocation(db, handle.model_copy(update={"state": State.ENDED}))
    action.execute(worker)
    poll.assert_not_called()


def test_batch_write_is_atomic(db, handle, monkeypatch):
    worker = Daemon(db)
    insert_allocation(db, handle)
    poll = Mock(return_value=[State.READY, State.READY])
    monkeypatch.setattr(TPUProvisionedCompute, "status", poll)
    with pytest.raises(ValueError), db:
        StatusAction(kind="tpu").execute(worker)
    assert db.execute("SELECT state FROM resources").fetchone() == (handle.state,)


def test_release_during_poll_wins(db, handle, monkeypatch):
    worker = Daemon(db)
    insert_allocation(db, handle)

    def release(items):
        with db:
            db.execute("UPDATE resources SET state = 'ended'")
        return [State.READY]

    monkeypatch.setattr(TPUProvisionedCompute, "status", staticmethod(release))
    StatusAction(kind="tpu").execute(worker)
    assert db.execute("SELECT state FROM resources").fetchone() == (State.ENDED,)


def test_queue_migration_down(db):
    migrate(db)
    migrate(db, target=0)
    assert db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall() == []
    migrate(db)
    assert ActionQueue(db).claim() is None


def test_status_tracks_failed_group_until_terminating(db, handle, monkeypatch):
    worker = Daemon(db)
    insert_allocation(db, handle)
    poll = Mock(side_effect=[[State.FAILED], [State.ENDED]])
    monkeypatch.setattr(TPUProvisionedCompute, "status", poll)
    action = StatusAction(kind="tpu")
    action.execute(worker)
    action.execute(worker)
    assert poll.call_args.args[0][0].state is State.FAILED
    action.execute(worker)
    assert poll.call_count == 2
    assert db.execute("SELECT state FROM resources").fetchone() == (State.TERMINATING,)


def test_retirement_upgrade_only_releases_finished_single_use(db, handle):
    migrate(db, target=3)
    for name, state, single_use, job in (
        ("completed", State.READY, True, "done"),
        ("rejected", State.READY, True, "failed"),
        ("reusable", State.READY, False, "done"),
        ("active", State.READY, True, "running"),
        ("unused", State.READY, True, None),
        ("closed", State.ENDED, True, "failed"),
    ):
        insert_allocation(db, handle.model_copy(update={
            "allocation_id": name, "single_use": single_use, "state": state,
        }))
        if job:
            with db:
                db.execute("INSERT INTO jobs (allocation_id, storage, dispatch, state) VALUES (?, 'data', '{}', ?)",
                           (name, job))
    migrate(db)
    assert dict(db.execute("SELECT identity, state FROM resources")) == {
        "completed": "terminating", "rejected": "terminating", "reusable": "ready",
        "active": "ready", "unused": "ready", "closed": "ended",
    }
    migrate(db, target=3)
    assert db.execute("SELECT count(*) FROM resources WHERE state = 'failed'").fetchone() == (2,)


@pytest.mark.parametrize("outcome", ["ready", "failed"])
def test_storage_setup_transitions(db, monkeypatch, outcome):
    from contrib.autoscale.action.status import IMPLEMENTATIONS
    from contrib.autoscale.status import StorageLifecycleState as StorageState
    from contrib.autoscale.storage.base import StorageProvider

    class TestVolume(StorageProvider):
        def setup(self):
            with db:
                db.execute("UPDATE resources SET state = 'provisioning' WHERE identity = ? AND state = 'admitted'", (self.name,))

        @classmethod
        def status(cls, items):
            assert [item.state for item in items] == [StorageState.PROVISIONING]
            return [StorageState(outcome)]

        def attach(self, compute):
            raise AssertionError("Polling must not attach storage")

    worker = Daemon(db)
    monkeypatch.setitem(IMPLEMENTATIONS, "volume", TestVolume)
    root = TestVolume(name="scratch")
    with db:
        db.execute("INSERT INTO resources VALUES ('volume', ?, ?, ?)",
                   (root.name, root.model_dump_json(exclude={"state"}), root.state))
    root.setup()
    root.setup()
    StatusAction(kind="volume").execute(worker)
    assert db.execute("SELECT state FROM resources").fetchone() == (outcome,)
