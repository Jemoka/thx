"""Record publication retries preserve payloads and surface permanent failures."""
import errno
from contextlib import contextmanager
from pathlib import Path
from queue import Queue
from unittest.mock import Mock

import pytest
from flax import serialization

from theseus.base import Node
from theseus.store import ObjectStore, RecordStore


@pytest.mark.parametrize("operation", ("write_bytes", "replace", "blob"))
def test_record_retries_transient_io(tmp_path, monkeypatch, operation):
    store = object.__new__(RecordStore)
    store._record_queue = Queue()
    store._record_error = None
    published = []
    attempts = []
    error = OSError(errno.EIO, "Input/output error")

    @contextmanager
    def blob(node, description):
        if operation == "blob" and not attempts:
            attempts.append(True)
            raise error
        yield tmp_path
        published.append((node, description))

    store.blob = blob
    if operation != "blob":
        original = getattr(Path, operation)

        def fail_once(path, *args, **kwargs):
            attempts.append(True)
            if len(attempts) == 1:
                raise error
            return original(path, *args, **kwargs)

        monkeypatch.setattr(Path, operation, fail_once)
    sleep = Mock()
    monkeypatch.setattr("theseus.store.sleep", sleep)
    node = Node(name="retry", nonce="abcdef", seq=3)
    store._record_queue.put((node, "validation", {"step": 4}, {"value": 7}))
    store._record_queue.put(None)
    store._write_records()
    store._raise_record_error()
    assert serialization.msgpack_restore((tmp_path / "validation.msgpack").read_bytes()) == {"value": 7}
    assert published == [(node, {"step": 4})]
    sleep.assert_called_once_with(5)


@pytest.mark.parametrize("number", (errno.EIO, errno.ENOSPC, errno.EACCES))
def test_record_retry_limit_and_nontransient_errors(tmp_path, monkeypatch, number):
    store = object.__new__(RecordStore)
    store._record_queue = Queue()
    store._record_error = None
    error = OSError(number, "write failed")
    calls = Mock(side_effect=error)
    monkeypatch.setattr(Path, "write_bytes", calls)
    sleep = Mock()
    monkeypatch.setattr("theseus.store.sleep", sleep)
    published = []

    @contextmanager
    def blob(node, description):
        yield tmp_path
        published.append(node)

    store.blob = blob
    store._record_queue.put((Node(name="retry"), "validation", {}, {"value": 7}))
    store._record_queue.put(None)
    store._write_records()
    with pytest.raises(RuntimeError, match="record writer failed") as raised:
        store._raise_record_error()
    assert raised.value.__cause__ is error
    assert calls.call_count == (3 if number == errno.EIO else 1)
    assert [args.args[0] for args in sleep.call_args_list] == ([5, 10] if number == errno.EIO else [])
    assert not published


def test_nodespec_close_failure_leaves_identity_retryable(tmp_path, monkeypatch):
    store = object.__new__(ObjectStore)
    store.root = lambda: tmp_path
    store.value = Mock()
    monkeypatch.setattr("theseus.store.jax.process_index", lambda: 0)
    node = Node(name="retry", nonce="abcdef", seq=3)
    original = Path.open
    failed = []

    @contextmanager
    def fail_close(path, *args, **kwargs):
        with original(path, *args, **kwargs) as stream:
            yield stream
        if path.name.startswith(".nodespec.") and not failed:
            failed.append(True)
            raise OSError(errno.EIO, "close failed")

    monkeypatch.setattr(Path, "open", fail_close)
    with pytest.raises(OSError):
        with store.blob(node):
            pass
    directory = tmp_path / "blobs" / node.serialize()
    assert not (directory / "nodespec.json").exists()
    store.value.assert_not_called()
    with store.blob(node):
        pass
    assert Node.model_validate_json((directory / "nodespec.json").read_text()) == node
    store.value.assert_called_once()
    assert not list(directory.glob(".nodespec.*.tmp"))
