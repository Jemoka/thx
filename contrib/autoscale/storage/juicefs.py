"""An existing JuiceFS volume managed outside autoscale."""

from hashlib import sha256
from shlex import quote
from typing import Literal, Self
from urllib.parse import unquote, urlsplit

from contrib.autoscale.compute.capacity import ProvisionedCompute
from contrib.autoscale.paths import ROOT

from pydantic import Field, SecretStr

from contrib.autoscale.status import LifecycleState, StorageLifecycleState
from contrib.autoscale.storage.base import StorageProvider


class JuiceFSStorageProvider(StorageProvider):
    metadata_url: SecretStr = Field(min_length=1)
    all_squash: str | None = Field(default="23296:100", pattern=r"^[0-9]+:[0-9]+$")

    state: Literal[StorageLifecycleState.READY] = StorageLifecycleState.READY

    @classmethod
    def status(cls, items: list[Self]) -> list[LifecycleState | None]:
        return [StorageLifecycleState.READY] * len(items)

    def setup(self) -> None:
        """Leave the existing filesystem and its metadata untouched."""

    def attach(self, compute: ProvisionedCompute) -> None:
        """Reuse our mount or replace it on idle workers without formatting data."""
        url = self.metadata_url.get_secret_value()
        options = "--umask=0000"
        if self.all_squash is not None:
            options += f" --all-squash {self.all_squash}"
        fingerprint = sha256(f"{options}\0{url}".encode()).hexdigest()
        parsed = urlsplit(url)
        password = ""
        if parsed.password is not None:
            password = unquote(parsed.password)
            authority = parsed.netloc.rsplit("@", 1)[1]
            if parsed.username:
                authority = f"{parsed.username}@{authority}"
            url = parsed._replace(netloc=authority).geturl()

        script = f"""
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
if ! command -v juicefs >/dev/null; then
    mkdir -p "$HOME/.local/bin"
    if command -v curl >/dev/null; then
        installer=$(curl -fsSL https://d.juicefs.com/install)
    else
        installer=$(wget -qO- https://d.juicefs.com/install)
    fi
    sh -s "$HOME/.local/bin" <<< "$installer"
    command -v juicefs >/dev/null
fi

root={ROOT}
marker=/run/theseus/juicefs
sudo -n mkdir -p /run/theseus
if mountpoint -q "$root"; then
    id=$(findmnt -rn -M "$root" -o ID)
    read -r previous volume < "$marker"
    test "$previous" = "$id"
    if test "$volume" = {fingerprint}; then
        test -w "$root"
        exit 0
    fi
    juicefs umount "$root"
fi
sudo -n install -d -o "$(id -u)" -g "$(id -g)" "$root"
META_PASSWORD={quote(password)} juicefs mount -d {options} {quote(url)} "$root"
id=$(findmnt -rn -M "$root" -o ID)
echo "$id {fingerprint}" | sudo -n tee "$marker" >/dev/null
test -w "$root"
"""
        results = compute.execute(script)
        if not results or any(not result.ok for result in results):
            # JuiceFS diagnostics may include the metadata URL.
            raise RuntimeError(
                f"Failed to mount JuiceFS root {self.name!r} on all workers"
            )
