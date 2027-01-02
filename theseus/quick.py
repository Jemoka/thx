"""
Interactive job sessions for fresh runs, branching, and resumption.

Fresh job:
    with quick("/path/to/theseus") as q:
        q.build(MyTrainer, "experiment")  # registered job names also work
        q.config.training.per_device_batch_size = 16
        job = q.create()  # construct and set up state once; ready to inspect
        job()  # run the prepared job

Continue a saved job:
    with quick("/path/to/theseus") as q:
        q.find().spec(run="source").checkpoint().resume()
        # resume() loads the selected checkpoint's config immediately.
        q.config.optimization.lr = 1e-5
        q.build()  # from_node: saved job class + edited config; constructs now
        job = q.create()
        job()  # continues with the prepared resume state

Branch from a saved job:
    with quick("/path/to/theseus") as q:
        q.find().spec(run="source").checkpoint().branch()
        q.config.optimization.lr = 3e-5
        q.build(name="new-experiment")  # constructs the saved class with a new name
        job = q.create()
        job()  # runs the new branch

Time travel debugging (a checkpoint from a base trainer):
    import jax
    import matplotlib.pyplot as plt
    import seaborn as sns
    from theseus.model.attention import SelfAttention

    with quick("/path/to/theseus") as q:
        q.find().spec(run="source").checkpoint().resume()
        q.build()
        job = q.create()

        paths = job.find(SelfAttention)
        with job.debug(paths[0]) as (layer, inputs):
            x = inputs.x
            print("Captured input:", x.shape, x[0, 0, :8])
            projected = layer.projector.c_attn(x)  # GPT SelfAttention's existing projection
            ax = sns.heatmap(jax.device_get(projected[0]))
            ax.set(xlabel="QKV feature", ylabel="Token", title="Checkpoint projection")
            plt.show()
        # Debugger closes here, restoring JIT/config and discarding exploration.
        # find()/debug() replay the saved batch at the checkpoint sequence.
        # Training advances once before consuming the next batch.
        job()  # continue training after inspection

Selection and lifecycle:
    Each find() returns an independent query. Chain filters on that builder;
    separate find() calls never accumulate filters. build() leaves held query
    builders intact. all()/select() consume and reset their builder's filters.

    Queries default to ascending sequence order; branch()/resume() take the last
    match (highest seq). Use latest() for the most recently written checkpoint,
    or sort(...) to override the order. branch()/resume()
    merge saved configuration into q.config, overriding overlaps while keeping
    extra keys. Selecting a different checkpoint resets inherited fields
    to the explicit job's defaults before loading the new values. A missing
    saved config leaves the previous selection intact. Select before
    create(), and make config edits AFTER selection, before job construction.

    build(job, name) preserves base/resume selection and existing config values,
    adding the class's missing defaults. Explicit config overrides take precedence.
    An explicit class can be built before or after checkpoint selection.
    build(job=None) requires a selected node and calls RestoreableJob.from_node
    with q.config plus any explicit config overrides. Resume restores saved job
    identity; branch accepts a new name/project/group (default name: "local").
    create() sets up that instance's saved state without running training.
    Call job() on the returned instance to run with the prepared branch/resume
    mode and any interactive state edits. q() is shorthand for creating and
    running the cached job with the selected mode. setup() is idempotent:
    subsequent setup calls preserve prepared state.
    Config edits after construction do
    not reconfigure the instance. Repeating identical build() arguments preserves
    the instance; changed arguments finish it while preserving selection/config.

    q.shard(tp=2, fsdp=False, zero=True) configures the next job before create().

    q.spec() snapshots a built session as a Combobulation without creating or
    running a job. Extend it with branch()/resume(), set resources with gpu()
    or cpu(), and pass it as DispatchSpec(job=...). DispatchSpec supplies the
    execution name/project/group and hardware; checkpoint bases must be
    accessible from the dispatch's root. Live in-memory job state is not exported.

    To submit through the CLI's hardware solver and configured providers:
        OmegaConf.save(q.spec().gpu(2).serialize(), "train.yaml")
        # uv run theseus submit experiment train.yaml

    init(root) opens the same session without a context manager; call close()
    afterward. close() finishes the live job, clears selection/config/sharding,
    and restores the prior config context. Root defaults to $THESEUS_ROOT or ".".
    Queries need no active job.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Generator, TYPE_CHECKING, cast

from omegaconf import DictConfig, OmegaConf, open_dict

from theseus.base import ExecutionSpec, Node, ShardingPolicy
from theseus.config import (
    build,
    _current_config,
    merge_config,
    job_components,
    field_values,
)
from theseus.execute.combobulator import Combobulation, Step
from theseus.job import RestoreableJob
from theseus.registry import JOBS
from theseus.store import ObjectReader, ObjectStore, QueryBuilder


if TYPE_CHECKING:
    from contextvars import Token


class QuickJob:
    """Query a root and optionally configure and run one active job."""

    def __init__(
        self, root_dir: str | Path | None = None, *, metadata_cnx: str | None = None
    ) -> None:
        self._root_dir = str(root_dir or os.environ.get("THESEUS_ROOT") or ".")
        self._metadata_cnx = (
            metadata_cnx
            if metadata_cnx is not None
            else os.environ.get("THESEUS_METADATA")
        )
        self._store = ObjectStore.local(self._root_dir, metadata=self._metadata_cnx)
        self._instance: Any = None
        self._config: DictConfig | None = None
        self._config_token: Token[Any] | None = None
        self._build_args: tuple[Any, ...] | None = None
        self.base: Node | None = None
        self._resume = False
        self._sharding = ShardingPolicy()
        self._checkpoint_job: type[Any] | None = None
        self._checkpoint_config: DictConfig | None = None

    #### session lifecycle ####

    def build(
        self,
        job: Any | str = None,
        name: str | None = None,
        project: str | None = None,
        group: str | None = None,
        config: DictConfig | None = None,
    ) -> QuickJob:
        """Configure a job; identical arguments preserve the active session.

        Builds preserve selection, queries, and existing config values, adding
        missing defaults. Explicit config overrides win. Argument comparison uses
        a detached snapshot of supplied
        overrides, so editing ``q.config`` does not rebuild the job.

        Omit job after branch()/resume() to construct the saved job immediately.
        Pass config overrides here; create() returns the restored instance.
        """
        args: tuple[Any, ...]
        if job is None:
            if self.base is None:
                raise RuntimeError(
                    "Select a node with branch() or resume() before build()."
                )
            args = (
                None,
                self._sharding,
                self.base,
                self._resume,
                name,
                project,
                group,
                OmegaConf.to_container(config, resolve=False)
                if config is not None
                else None,
            )
            if self._build_args == args:
                return self
            spec = ExecutionSpec.local(
                self._root_dir,
                name=name or "local",
                project=project,
                group=group,
                shard=self._sharding,
                metadata=self._metadata_cnx,
            )
            runtime_cfg = OmegaConf.create(
                OmegaConf.to_container(self.config, resolve=False)
            )
            if config is not None:
                selected = (self._checkpoint_job,) if self._checkpoint_job else ()
                runtime_cfg = merge_config(runtime_cfg, config, *selected)
            instance: RestoreableJob[Any]
            self._store.close()
            instance, cfg = RestoreableJob.from_node(
                self.base, spec, runtime_cfg=runtime_cfg, resume=self._resume
            )
            self._replace_config(cfg)
            self._instance = instance
            self._job_cls = type(instance)
            self._build_args = args
            return self

        if name is None:
            raise ValueError("Provide a name when building an explicit job.")
        job_cls: Any
        if isinstance(job, str):
            if job not in JOBS:
                raise ValueError(f"Job '{job}' not found in registry.")
            job_cls, job_name = JOBS[job], job
        else:
            job_cls = job
            job_name = next((n for n, cls in JOBS.items() if cls is job), "unknown")

        overrides = (
            OmegaConf.to_container(config, resolve=False)
            if config is not None
            else None
        )
        args = (job_cls, job_name, name, project, group, overrides, self._sharding)
        if self._build_args == args:
            return self

        # Validate the replacement before closing a working session.
        cfg = build(*job_components(job_cls))
        selected = (self._checkpoint_job,) if self._checkpoint_job else ()
        for source in (self._config, config):
            if source is not None:
                with open_dict(cfg):
                    cfg = merge_config(cfg, source, job_cls, *selected)
        OmegaConf.set_struct(cfg, True)

        self._replace_config(cfg)
        self._job_cls = job_cls
        self._name = name
        self._project = project
        self._group = group
        self._build_args = args
        return self

    @property
    def config(self) -> DictConfig:
        """Editable config from build() or the selected checkpoint."""
        if self._config is None:
            raise RuntimeError(
                "Call build(job, name) or select a checkpoint before accessing configuration."
            )
        return self._config

    def _selection_config(self) -> DictConfig:
        """Keep session settings that the previous checkpoint did not supply."""
        if self._checkpoint_config is None:
            return (
                self.config.copy() if self._config is not None else OmegaConf.create({})
            )
        if self._build_args is None:
            return OmegaConf.create({})

        jobs = (
            (self._job_cls, self._checkpoint_job)
            if self._checkpoint_job
            else (self._job_cls,)
        )
        fields = field_values(self._checkpoint_config, *jobs)

        def local_values(
            current: DictConfig, saved: DictConfig, prefix: str = ""
        ) -> dict[Any, Any]:
            # A dictionary field belongs to one checkpoint. A section can also
            # contain session settings alongside the saved fields.
            local = dict(current.items_ex(resolve=False))
            for key, old in saved.items_ex(resolve=False):
                path = f"{prefix}{key}"
                value = local.pop(key, None)
                if (
                    path not in fields
                    and isinstance(old, DictConfig)
                    and isinstance(value, DictConfig)
                ):
                    children = local_values(value, old, f"{path}.")
                    if children:
                        local[key] = children
            return local

        defaults = build(*job_components(self._job_cls))
        local = OmegaConf.create(local_values(self.config, self._checkpoint_config))
        with open_dict(defaults):
            return merge_config(defaults, local, *jobs)

    def _replace_config(self, cfg: DictConfig) -> None:
        """Release the previous instance and install config without resetting selection."""
        if self._instance is not None:
            self._instance.finish()
            self._instance = None
        if self._config_token is not None:
            _current_config.reset(self._config_token)
        self._config = cfg
        self._config_token = _current_config.set(cast(OmegaConf, cfg))

    def close(self) -> None:
        """Finish the live job, reset the session, and restore the prior config context."""
        try:
            if self._instance is not None:
                self._instance.finish()
        finally:
            if self._config_token is not None:
                _current_config.reset(self._config_token)
            self._config_token = None
            self._config = None
            self._build_args = None
            self._instance = None
            self.base = None
            self._resume = False
            self._checkpoint_job = None
            self._checkpoint_config = None
            self._sharding = ShardingPolicy()
            self._store.close()

    #### job execution ####

    def spec(self) -> Combobulation:
        """Snapshot the built job, config, lineage, and sharding for dispatch.

        Call build() first. The returned execution is independent of this
        session and includes config edits made up to this call. It describes
        execution from the selected checkpoint, not the live instance's state.
        """
        if self._config is None or self._build_args is None:
            raise RuntimeError("Call build() before exporting an execution spec.")
        node = self.base
        step = Step.new(
            self._job_cls,
            base=(lambda query: query.node(node)) if node is not None else None,
            resume=self._resume,
        )
        return Combobulation.model_validate(
            {
                "steps": (step,),
                "sharding": self._sharding,
                "config": OmegaConf.to_yaml(self.config, resolve=False),
            }
        )

    def shard(
        self,
        tp: int = 1,
        fsdp: bool = False,
        zero: bool = True,
        activation_checkpointing: bool = False,
        ep: int = 1,
    ) -> "QuickJob":
        """Configure parallelism before creating the job.

        Args:
            tp: Devices that split each tensor within a replica.
            fsdp: Shard stored parameters across replicas. Requires `zero=True`.
            zero: Shard optimizer state across replicas.
            activation_checkpointing: Recompute activations during backpropagation.
            ep: Replicas that share a set of experts. Use 1 to keep all
                experts on each replica.

        Returns:
            This session with the requested sharding settings.

        Raises:
            RuntimeError: If the job already exists and the settings change.
            ValueError: If the sharding settings are invalid.
        """
        policy = ShardingPolicy(
            tp=tp,
            ep=ep,
            fsdp=fsdp,
            zero=zero,
            activation_checkpointing=activation_checkpointing,
        )
        if self._instance is not None and policy != self._sharding:
            raise RuntimeError("Configure sharding before creating the job")
        self._sharding = policy
        return self

    def create(self) -> Any:
        """Create and set up the configured job without running it.

        The node and lineage mode selected by :meth:`find` are applied to the
        instance. Repeated calls preserve the prepared state and run node.
        """
        if self._config is None or self._build_args is None:
            raise RuntimeError("Call build(job, name) before creating the job.")
        if self._instance is None:
            self._store.close()
            self._instance = self._job_cls.local(
                self._root_dir,
                base=self.base,
                name=self._name,
                project=self._project,
                group=self._group,
                shard=self._sharding,
                metadata=self._metadata_cnx,
            )
            self._instance._resume_required = self._resume
        self._instance.setup(resume=self._resume)
        return self._instance

    def find(self) -> "QuickQuery":
        """Query the root, with or without an active job.

        The query reads the object store rooted at this quick job's output path.
        Each call returns an independent builder with no accumulated filters.
        Use all()/select() for reads. To select an execution base, call branch()
        or resume() before create(). Selection loads checkpoint configuration;
        call build() without a job to construct the saved job after editing it.
        """
        store = getattr(self._instance, "store", self._store)
        store.start()
        return QuickQuery(self, store)

    def __call__(self) -> Any:
        """Create and run the job with the selected resume mode."""
        return self.create()(resume=self._resume)


class QuickQuery(QueryBuilder):
    """Select a checkpoint, ordered by sequence unless explicitly overridden."""

    def __init__(self, quick_job: QuickJob, store: ObjectReader) -> None:
        super().__init__(store)
        self.sort("_x_seq")
        self.quick_job = quick_job

    def branch(self) -> QuickJob:
        """Select a branch base and load its saved configuration."""
        return self._select(resume=False)

    def resume(self) -> QuickJob:
        """Select a resume base and load its saved configuration."""
        return self._select(resume=True)

    def _select(self, resume: bool) -> QuickJob:
        if self.quick_job._instance is not None:
            raise RuntimeError("Select a base before creating the job.")
        nodes = self.local().all()
        if not nodes:
            raise LookupError("No nodes matched the quick job query.")
        node = nodes[-1]
        values = (
            self.store.query()
            .local()
            .node(node)
            .select(raw=True, keys=["blob", "_x_job"])
        )
        blob = values[0].get("blob") if values else None
        if not isinstance(blob, Path) or not (blob / "config.yaml").is_file():
            raise ValueError(f"No saved configuration for node={node.serialize()}")
        cfg = OmegaConf.load(blob / "config.yaml")
        if not isinstance(cfg, DictConfig):
            raise ValueError("Checkpoint configuration must be a mapping")
        key = values[0].get("_x_job")
        job = JOBS.get(key) if isinstance(key, str) else None
        session = self.quick_job
        prior = session._selection_config()
        owners = [job] if job else []
        if session._build_args is not None:
            owners.append(session._job_cls)
        with open_dict(prior):
            merged = merge_config(prior, cfg, *owners)
        OmegaConf.set_struct(merged, True)
        session._replace_config(merged)
        session._checkpoint_job = job
        session._checkpoint_config = cfg
        session.base = node
        session._resume = resume
        return session


@contextmanager
def quick(
    root_dir: str | Path | None = None, *, metadata_cnx: str | None = None
) -> Generator[QuickJob, None, None]:
    """Open a query/run session and close its active job on context exit."""
    session = init(root_dir, metadata_cnx=metadata_cnx)
    try:
        yield session
    finally:
        session.close()


def init(
    root_dir: str | Path | None = None, *, metadata_cnx: str | None = None
) -> QuickJob:
    """Open a session at root_dir, defaulting to $THESEUS_ROOT or ".".

    metadata_cnx selects a chDB directory or ClickHouse HTTP(S) connection.
    Omission reads $THESEUS_METADATA, then defaults to objects/values/v2 under
    the root. An explicit empty string selects the root-local default.
    Queries are available immediately. Call build(job, name, ...) before editing
    config or executing a job, and close() when finished.
    """
    return QuickJob(root_dir, metadata_cnx=metadata_cnx)
