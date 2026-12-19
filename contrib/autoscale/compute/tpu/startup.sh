#!/bin/bash
set -euo pipefail

work={work}
mkdir -p "$work"
if ! mountpoint -q "$work"; then
    mount -t tmpfs -o size={ramfs_gib}G,mode=1777 tmpfs "$work"
fi
