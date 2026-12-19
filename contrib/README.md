# contrib

Out-of-tree tools that depend on `theseus` but aren't shipped as part
of the `theseus` package. Each subdirectory is a self-contained tool
with its own README.

Contrib code uses theseus only via documented public surfaces (with
loud contract banners on both ends). New theseus features don't
require contrib changes; contrib changes don't touch theseus internals.

## Tools

| Name | What it does | README |
|---|---|---|
| [`autoscale/`](autoscale/README.md) | Automatic infrastructure provisioning and watchdog API. | [autoscale/README.md](autoscale/README.md) |


## Adding a new contrib tool

1. Pick a kebab-case directory name; create `contrib/<name>/`.
2. Add `__init__.py` (and `__main__.py` if it has a CLI entry point).
3. Write `contrib/<name>/README.md` covering: what it does, install / run, configuration, common workflows, and what theseus surfaces it depends on.
4. List the contracts you depend on at the top of the entry-point file as a banner comment; pair with a banner in the theseus side if you've added a hook.
5. Add an entry to the tools table.

Contrib code is subject to the same pre-commit hygiene (ruff + mypy
strict) as theseus itself.
