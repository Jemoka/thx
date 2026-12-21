"""Storage setup and dispatch boundaries."""

from pathlib import Path
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from contrib.autoscale.compute.capacity import ProvisionedCompute
from contrib.autoscale.config import AutoscaleConfig
from contrib.autoscale.status import StorageLifecycleState
from contrib.autoscale.storage.juicefs import JuiceFSStorageProvider
from theseus.base.chip import SUPPORTED_CHIPS


def test_manual_root(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    entry = "  data:\n    type: juicefs\n    metadata_url: redis://:secret@localhost/1\n"
    path.write_text("storage:\n" + entry)
    root = AutoscaleConfig.load(path).storage["data"]
    assert isinstance(root, JuiceFSStorageProvider)
    assert root.poll_interval is None
    assert root.state is StorageLifecycleState.READY
    assert JuiceFSStorageProvider.status([]) == []
    assert all(state is StorageLifecycleState.READY for state in JuiceFSStorageProvider.status([root, root]))
    assert root.ready
    root.setup()
    root.setup()
    assert root.ready
    assert root.metadata_url.get_secret_value() == "redis://:secret@localhost/1"
    assert "secret" not in repr(root) + root.model_dump_json()
    path.write_text("storage:\n" + entry * 2)
    with pytest.raises(ValueError, match="duplicate keys"):
        AutoscaleConfig.load(path)


@pytest.mark.parametrize("fields", [
    {"name": "data"},
    {"name": "  ", "metadata_url": "redis://localhost"},
    {"name": "data", "metadata_url": ""},
    {"name": "data", "metadata_url": "redis://localhost", "gib": 50},
    {"name": "data", "metadata_url": "redis://localhost", "all_squash": "1000:100;id"},
])
def test_storage_fields(fields) -> None:
    with pytest.raises(ValidationError):
        JuiceFSStorageProvider.model_validate(fields)


def test_attach_protects_credentials_and_checks_every_worker():
    from theseus.execute.provider.utils import RunResult

    compute = Mock(spec=ProvisionedCompute)
    root = JuiceFSStorageProvider(name="data", metadata_url="redis://:secret@localhost/1")
    success = RunResult(0, "", "")
    compute.execute.return_value = [success, success]
    root.attach(compute)
    script = compute.execute.call_args.args[0]
    assert "META_PASSWORD=secret juicefs mount -d --umask=0000 --all-squash 23296:100 redis://localhost/1" in script
    assert "mountpoint -q" in script and "juicefs umount" in script
    assert "/mnt/theseus/root" in script
    assert "format" not in script
    compute.execute.return_value = [success, RunResult(1, "", "secret")]
    with pytest.raises(RuntimeError, match="Failed to mount") as exc:
        root.attach(compute)
    assert "secret" not in str(exc.value)


def test_mount_identity_includes_squash_mapping(tmp_path):
    compute = Mock(spec=ProvisionedCompute)
    compute.execute.return_value = [Mock(ok=True)]
    path = tmp_path / "config.yaml"
    markers = set()
    for mapping in ('"23296:100"', '"1000:1000"', 'null'):
        path.write_text(f"""storage:
  data:
    type: juicefs
    metadata_url: redis://localhost
    all_squash: {mapping}
""")
        root = AutoscaleConfig.load(path).storage["data"]
        root.attach(compute)
        script = compute.execute.call_args.args[0]
        if mapping == "null":
            assert "--all-squash" not in script
        else:
            assert f"--all-squash {root.all_squash} " in script
        markers.add(next(line for line in script.splitlines() if 'test "$volume"' in line))
    assert len(markers) == 3


@pytest.mark.parametrize("client", ["preinstalled", "curl", "wget", "broken", "missing"])
def test_attach_installs_juicefs_only_when_missing(tmp_path, client, monkeypatch):
    import shutil
    import subprocess

    from theseus.execute.provider.utils import RunResult

    # Run the worker script with a writable stand-in for ROOT and no network tools.
    monkeypatch.setattr("contrib.autoscale.storage.juicefs.ROOT", tmp_path)
    commands = tmp_path / "bin"
    commands.mkdir()
    for name in ("mkdir", "sh", "chmod", "id", "cat"):
        (commands / name).symlink_to(shutil.which(name))
    binary = '#!/bin/sh\necho "$1" >> "$HOME/events"\n'
    scripts = {
        "sudo": 'if [ "$2" = tee ]; then cat >/dev/null; fi',
        "mountpoint": "exit 1",
        "findmnt": "echo 42",
    }
    if client == "preinstalled":
        scripts["juicefs"] = binary
    elif client == "broken":
        scripts["curl"] = "exit 22"
    elif client == "missing":
        scripts["curl"] = "echo true"
    else:
        scripts[client] = f"""echo download >> "$HOME/events"
cat <<'INSTALL'
cat > "$1/juicefs" <<'BINARY'
{binary}
BINARY
chmod +x "$1/juicefs"
INSTALL"""
    for name, body in scripts.items():
        path = commands / name
        path.write_text("#!/bin/sh\n" + body + "\n")
        path.chmod(0o755)

    def execute(script):
        result = subprocess.run(
            ["/bin/bash", "-se"], input=script, text=True, capture_output=True,
            env={"HOME": str(tmp_path), "PATH": str(commands)},
        )
        return [RunResult(result.returncode, result.stdout, result.stderr)]

    compute = Mock(spec=ProvisionedCompute)
    compute.execute.side_effect = execute
    storage = JuiceFSStorageProvider(name="data", metadata_url="redis://:secret@localhost/1")
    if client in ("broken", "missing"):
        with pytest.raises(RuntimeError, match="Failed to mount"):
            storage.attach(compute)
        assert not (tmp_path / "events").exists()
        return
    storage.attach(compute)
    storage.attach(compute)
    events = (tmp_path / "events").read_text().splitlines()
    assert events == ([] if client == "preinstalled" else ["download"]) + ["mount", "mount"]
