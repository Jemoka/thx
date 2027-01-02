from dataclasses import dataclass
from typing import Any

import pytest
from omegaconf import OmegaConf

import theseus.registry as registry
from theseus.base import ShardingPolicy, ExecutionSpec, Node
from theseus.config import build, configuration, configure, current_config, field
from theseus.execute import Combobulation, DispatchSpec
from theseus.job import BasicJob
from theseus.quick import QuickQuery, init, quick
from theseus.store import ObjectStore
from tests.test_store_clickhouse import clickhouse_server


@pytest.fixture(autouse=True)
def isolate_quick_metadata(monkeypatch):
    monkeypatch.delenv("THESEUS_METADATA", raising=False)


@dataclass
class QuickConfig:
    value: int = field("quick/value", default=1)


class FakeJob:
    @classmethod
    def config(cls) -> type[QuickConfig]:
        return QuickConfig

    @classmethod
    def local(
        cls,
        root_dir: str,
        base: Node | None = None,
        **kwargs: Any,
    ) -> "FakeJob":
        job = cls()
        job.root_dir = root_dir
        job.base = base
        job.kwargs = kwargs
        job.config_value = configure(QuickConfig).value
        job._resume_required = False
        job.called_resume: bool | None = None
        return job

    def setup(self, resume: bool = False) -> None:
        self.setup_resume = resume

    def __call__(self, resume: bool = False) -> bool:
        self.called_resume = resume
        return resume

    def finish(self) -> None:
        self.finished = True


class QuickSpecJob(FakeJob, BasicJob[QuickConfig]):
    run = FakeJob.__call__
    state_init = FakeJob.setup
    state_restore = FakeJob.setup


@dataclass(kw_only=True)
class AnalysisConfig(QuickConfig):
    label: str = field("analysis/label", default="default")
    sequence: str = field("analysis/sequence")
    weights: dict[str, float] = field("analysis/weights", default_factory=dict)


class AnalysisJob(FakeJob):
    @classmethod
    def config(cls) -> type[AnalysisConfig]:
        return AnalysisConfig


def register_fake_job(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(registry, "ensure_registered", lambda: None)
    monkeypatch.setitem(registry.JOBS, "tests/quickx", FakeJob)


def seed_nodes(root: str, metadata_cnx: str | None = None) -> list[Node]:
    hardware = ExecutionSpec.local(root, metadata=metadata_cnx).hardware
    store = ObjectStore(hardware)
    nodes = [
        Node(name="source", nonce="abcdef", seq=1),
        Node(name="source", nonce="abcdef", seq=3),
        Node(name="source", nonce="abcdef", seq=2),
    ]
    for node in nodes:
        with store.blob(
            node,
            {
                "_x_checkpoint": True,
                "_x_job": "tests/source",
                "eval/score": node.seq / 10,
            },
        ) as path:
            OmegaConf.save(
                OmegaConf.create({"quick": {"value": 5}}), path / "config.yaml"
            )
    store.close()
    return nodes


def test_quick_resumes_last_matching_node(tmp_path, monkeypatch) -> None:
    register_fake_job(monkeypatch)
    nodes = seed_nodes(str(tmp_path))

    with quick(tmp_path) as q:
        q.build("tests/quickx", "target")
        selected = q.find().name("source").nonce("abcdef").checkpoint().resume()
        q.config.quick.value = 7
        result = q()
        instance = q.create()
        assert q.base == nodes[1]

    assert selected is q
    assert result is True
    assert instance.base == nodes[1]
    assert instance.config_value == 7
    assert instance._resume_required is True
    assert instance.called_resume is True


def test_init_branches_and_marks_created_job(tmp_path, monkeypatch) -> None:
    register_fake_job(monkeypatch)
    nodes = seed_nodes(str(tmp_path))
    q = init(tmp_path)
    q.build("tests/quickx", "target")
    try:
        query = q.find().name("source").nonce("abcdef")
        assert isinstance(query, QuickQuery)
        assert query.branch() is q

        job = q.create()

        assert q.base == nodes[1]
        assert job.base == nodes[1]
        assert job._resume_required is False
        assert job.setup_resume is False
        assert job() is False
    finally:
        q.close()


def test_repeated_find_builds_independent_queries(tmp_path, monkeypatch) -> None:
    register_fake_job(monkeypatch)
    nodes = seed_nodes(str(tmp_path))

    with quick(tmp_path) as q:
        q.build("tests/quickx", "target")
        first = q.find().name("missing")
        second = q.find().nonce("abcdef").job("tests/source")

        assert first is not second
        assert first.all() == []
        assert second.all() == sorted(nodes, key=lambda n: n.seq)
        assert q.find().seq(3).checkpoint().resume() is q
        assert q.base == nodes[1]


@pytest.mark.parametrize("ordering", ["sequence", "latest", "custom"])
def test_find_selection_order(tmp_path, monkeypatch, ordering) -> None:
    register_fake_job(monkeypatch)
    store = ObjectStore.local(str(tmp_path))
    older = Node(name="source", nonce="aaaaaa", seq=9)
    newer = Node(name="source", nonce="zzzzzz", seq=1)
    for node in (older, newer):
        with store.blob(node, {"_x_checkpoint": True}) as path:
            OmegaConf.save(
                OmegaConf.create({"quick": {"value": 5}}), path / "config.yaml"
            )
    store.close()

    with quick(tmp_path) as q:
        q.build("tests/quickx", "target")
        query = q.find().name("source").checkpoint()
        if ordering == "latest":
            query.latest()
        elif ordering == "custom":
            query.sort("_x_seq", ascending=False)
        query.resume()

        assert q.base == (older if ordering == "sequence" else newer)


def test_find_requires_a_match_before_creation(tmp_path, monkeypatch) -> None:
    register_fake_job(monkeypatch)
    seed_nodes(str(tmp_path))

    with quick(tmp_path) as q:
        q.build("tests/quickx", "target")
        assert not hasattr(q, "restore")
        with pytest.raises(LookupError, match="No nodes matched"):
            q.find().name("missing").resume()

        q.create()
        assert q.find().name("source").all()
        with pytest.raises(RuntimeError, match="before creating"):
            q.find().branch()


def test_query_only_session_and_build_guards(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("THESEUS_ROOT", str(tmp_path))
    before = current_config()
    with quick() as q:
        assert q.find().all() == []
        assert (tmp_path / "objects" / "values" / "v2").is_dir()
        assert current_config() is before
        with pytest.raises(RuntimeError, match="build"):
            _ = q.config
        with pytest.raises(RuntimeError, match="build"):
            q()
    q.close()
    assert current_config() is before


@pytest.mark.parametrize("selection", ["branch", "resume"])
def test_build_preserves_selection_config_and_queries(tmp_path, monkeypatch, selection):
    register_fake_job(monkeypatch)
    nodes = seed_nodes(str(tmp_path))
    with quick(tmp_path) as q:
        getattr(q.find().name("source"), selection)()
        assert q.base == nodes[1]
        selected_query = q.find().name("source").seq(2)
        missing_query = q.find().name("missing")

        q.build(FakeJob, "target")
        assert q.base == nodes[1]
        assert q._resume is (selection == "resume")
        assert q.config.quick.value == 5
        assert q.find().all() == sorted(nodes, key=lambda n: n.seq)
        assert missing_query.all() == []
        assert selected_query.branch() is q
        assert q.base == nodes[2]

        getattr(q.find().name("source"), selection)()
        instance = q.create()
        assert instance.base == nodes[1]
        assert instance._resume_required is (selection == "resume")


@pytest.mark.parametrize("selection", ["branch", "resume"])
@pytest.mark.parametrize("select_first", [False, True])
def test_explicit_build_and_selection_keep_analysis_keys(
    tmp_path, monkeypatch, selection, select_first
):
    register_fake_job(monkeypatch)
    nodes = seed_nodes(str(tmp_path))
    with quick(tmp_path) as q:
        if select_first:
            getattr(q.find().name("source"), selection)()
        q.build(AnalysisJob, "analysis")
        q.config.analysis.label = "kept"
        if not select_first:
            q.config.quick.value = 99
            getattr(q.find().name("source"), selection)()

        assert q.config.quick.value == 5
        assert q.config.analysis.label == "kept"
        assert OmegaConf.is_missing(q.config.analysis, "sequence")
        q.config.analysis.sequence = "new sequence"
        q.config.analysis.weights.train = 0.75
        getattr(q.find().name("source"), selection)()
        q.config.analysis.weights.test = 0.25
        assert q.config.analysis.weights == {"train": 0.75, "test": 0.25}
        assert OmegaConf.is_struct(q.config)
        with pytest.raises(AttributeError):
            q.config.analysis.typo = "invalid"
        instance = q.create()
        assert instance.base == nodes[1]
        assert instance.config_value == 5
        assert instance._resume_required is (selection == "resume")

        # Rebuilding with fewer defaults must retain analysis config and edits.
        q.config.quick.value = 7
        extra = OmegaConf.create(
            {"report": {"split": "test"}, "quick": {"split": "${report.split}"}}
        )
        q.build(FakeJob, "other", config=extra)
        assert q.config.report.split == "test"
        assert instance.finished
        assert q.config.quick.value == 7
        assert q.config.analysis.label == "kept"
        assert q.config.analysis.sequence == "new sequence"

        getattr(q.find().name("source"), selection)()
        assert q.config.quick.value == 5
        assert q.config.quick.split == "test"
        assert q.config.analysis.sequence == "new sequence"
        assert q.base == nodes[1]
        assert current_config() is q.config


@pytest.mark.parametrize(
    "job,saved_job",
    [(AnalysisJob, "gpt/train/pretrain"), ("gpt/train/pretrain", "tests/unregistered")],
)
def test_legacy_checkpoint_replaces_transferred_scales_and_maps(tmp_path, job, saved_job):
    store = ObjectStore.local(str(tmp_path))
    scaled = OmegaConf.from_dotlist([
        "optimization.parameterization.activation_scale.residual=0.5",
        "optimization.parameterization.activation_scale.readout=0.25",
        "optimization.parameterization.activation_scale.query=0.7",
        "optimization.parameterization.initialization_multipliers.mlp_up=0.01",
        "optimization.lr=0.001", "optimization.parameterization.lr_multipliers.norm=0",
    ])
    for name, config in [("scaled", scaled), ("legacy", {"optimization": {"lr": 0.002}})]:
        node = Node(name=name, nonce="abcdef", seq=1)
        with store.blob(node, {"_x_checkpoint": True, "_x_job": saved_job}) as path:
            OmegaConf.save(OmegaConf.create(config), path / "config.yaml")
    store.close()
    with quick(tmp_path) as q:
        q.build(job, "target")
        if job is AnalysisJob:
            q.config.analysis.label = "kept"
        else:
            q.config.optimization.parameterization.lr_multipliers = {"mlp_up": 0.0}
        q.find().name("scaled").branch()
        assert q.config.optimization.parameterization.activation_scale.readout == 0.25
        assert q.config.optimization.parameterization.lr_multipliers == {"norm": 0}
        q.find().name("legacy").resume()
        assert q.config.optimization.lr == 0.002
        if job is AnalysisJob:
            assert "parameterization" not in q.config.optimization
            assert q.config.analysis.label == "kept"
        else:
            settings = q.spec().config.optimization.parameterization
            scales = settings.activation_scale
            assert scales.readout == scales.residual == scales.query == 1.0
            defaults = build(*registry.JOBS[job].config()).optimization.parameterization
            assert settings.initialization_multipliers == defaults.initialization_multipliers
            assert settings.lr_multipliers == defaults.lr_multipliers


def test_close_clears_selection_config_instance_and_sharding(tmp_path, monkeypatch):
    from unittest.mock import Mock

    register_fake_job(monkeypatch)
    seed_nodes(str(tmp_path))
    before = current_config()
    q = init(tmp_path)
    try:
        q.build(AnalysisJob, "analysis").shard(tp=2)
        q.find().name("source").resume()
        instance = q.create()
        instance.finish = Mock()
        q.close()
        q.close()
        instance.finish.assert_called_once_with()
        assert q.base is None
        assert q._resume is False
        assert q._instance is None
        assert q._sharding == ShardingPolicy()
        assert current_config() is before
        with pytest.raises(RuntimeError, match="build"):
            q.create()

        q.build(FakeJob, "fresh")
        assert q.config.quick.value == 1
        assert "analysis" not in q.config
        fresh = q.create()
        assert fresh.base is None
        assert fresh._resume_required is False
    finally:
        q.close()


def test_identical_build_preserves_edits_selection_and_instance(tmp_path, monkeypatch):
    register_fake_job(monkeypatch)
    seed_nodes(str(tmp_path))
    overrides = OmegaConf.create({"quick": {"value": 3}})
    with quick(tmp_path) as q:
        q.build("tests/quickx", "target", config=overrides)
        q.find().name("source").resume()
        q.config.quick.value = 7
        instance = q.create()
        config = q.config

        assert q.build(FakeJob, "target", config=OmegaConf.create(overrides)) is q
        assert q.config is config
        assert current_config() is config
        assert q.create() is instance
        assert q.config.quick.value == 7
        assert q.base is instance.base
        assert q._resume is True
        assert not getattr(instance, "finished", False)

        # Mutating the caller's original config must count as changed arguments.
        overrides.quick.value = 9
        q.build(FakeJob, "target", config=overrides)
        assert instance.finished
        assert q.config.quick.value == 9
        assert q.base is instance.base
        assert q._resume is True


@pytest.mark.parametrize("changed", ["job", "name", "project", "group", "config"])
def test_changed_build_replaces_instance_and_preserves_session(tmp_path, monkeypatch, changed):
    register_fake_job(monkeypatch)
    seed_nodes(str(tmp_path))

    class OtherJob(FakeJob):
        pass

    outer = OmegaConf.create({"outer": True})
    with configuration(outer):
        with quick(tmp_path) as q:
            q.build(FakeJob, "target")
            q.find().name("source").resume()
            first = q.create()
            args = {"job": FakeJob, "name": "target"}
            args[changed] = {
                "job": OtherJob,
                "name": "second",
                "project": "project",
                "group": "group",
                "config": OmegaConf.create({"quick": {"value": 8}}),
            }[changed]
            q.build(**args)
            assert first.finished
            assert q.base is first.base
            assert q._resume is True
            assert q.config.quick.value == (8 if changed == "config" else 5)
            assert current_config() is q.config
            second = q.create()
            assert second is not first
            assert second.base is first.base
            assert second._resume_required is True
        assert second.finished
        assert current_config() is outer
        q.close()
        assert current_config() is outer


def test_close_and_exception_restore_context_and_allow_rebuild(tmp_path, monkeypatch):
    register_fake_job(monkeypatch)
    before = current_config()
    with pytest.raises(ValueError, match="failure"):
        with quick(tmp_path) as q:
            q.build(FakeJob, "target")
            first = q.create()
            raise ValueError("failure")
    assert first.finished
    assert current_config() is before
    with pytest.raises(RuntimeError, match="build"):
        _ = q.config
    try:
        q.build(FakeJob, "target")
        assert q.create() is not first
    finally:
        q.close()
    assert current_config() is before


@pytest.mark.parametrize("selection", ["branch", "resume"])
def test_build_without_job_restores_selected_node(tmp_path, monkeypatch, selection):
    from theseus.job import RestoreableJob
    from unittest.mock import Mock

    nodes = seed_nodes(str(tmp_path))
    instance = FakeJob()
    cfg = OmegaConf.create({"quick": {"value": 7}})
    restore = Mock(return_value=(instance, cfg))
    monkeypatch.setattr(RestoreableJob, "from_node", restore)
    before = current_config()
    with quick(tmp_path) as q:
        getattr(q.find().name("source"), selection)()
        assert q.config.quick.value == 5
        q.config.quick.value = 7
        assert q.build() is q
        assert q.base == nodes[1]
        assert q._resume == (selection == "resume")
        assert q.create() is instance
        assert instance.setup_resume == (selection == "resume")
        assert q.config is cfg
        assert current_config() is cfg
        assert q.build() is q
        restore.assert_called_once()
        assert restore.call_args.args[0] == nodes[1]
        assert restore.call_args.kwargs["resume"] == (selection == "resume")
        assert restore.call_args.kwargs["runtime_cfg"].quick.value == 7
        assert q() == (selection == "resume")
    assert instance.finished
    assert current_config() is before


def test_build_without_job_requires_selected_node(tmp_path):
    with quick(tmp_path) as q:
        with pytest.raises(RuntimeError, match="branch.*resume"):
            q.build()


def test_build_from_node_passes_overrides_and_keeps_session_on_failure(
    tmp_path, monkeypatch
):
    from theseus.job import RestoreableJob
    from unittest.mock import Mock

    register_fake_job(monkeypatch)
    metadata_cnx = str(tmp_path / "restore.chdb")
    seed_nodes(str(tmp_path), metadata_cnx=metadata_cnx)
    with quick(tmp_path, metadata_cnx=metadata_cnx) as q:
        q.build(FakeJob, "original")
        q.find().name("source").branch()
        original_config = q.config
        restore = Mock(side_effect=ValueError("missing saved config"))
        monkeypatch.setattr(RestoreableJob, "from_node", restore)
        overrides = OmegaConf.create({"quick": {"value": 9}})
        with pytest.raises(ValueError, match="missing saved config"):
            q.build(name="branch", config=overrides)
        assert q.config is original_config
        assert current_config() is original_config
        assert restore.call_args.args[1].name == "branch"
        assert restore.call_args.args[1].hardware.hosts[0].cluster.metadata == metadata_cnx
        assert restore.call_args.kwargs["runtime_cfg"] == overrides


@pytest.mark.parametrize("selection", ["branch", "resume"])
def test_checkpoint_selection_loads_config_before_build(
    tmp_path, monkeypatch, selection
):
    register_fake_job(monkeypatch)
    seed_nodes(str(tmp_path))
    outer = OmegaConf.create({"outer": True})
    with configuration(outer):
        with quick(tmp_path) as q:
            getattr(q.find().name("source"), selection)()
            assert q.config.quick.value == 5
            assert current_config() is q.config
            with pytest.raises(RuntimeError, match="build"):
                q.create()
            q.config.quick.value = 9
            # A new selection reloads the saved baseline rather than carrying edits.
            getattr(q.find().name("source"), selection)()
            assert q.config.quick.value == 5
        assert current_config() is outer


@pytest.mark.parametrize("saved", [None, "[1, 2]", "quick: [invalid yaml"])
def test_invalid_checkpoint_config_preserves_session(tmp_path, monkeypatch, saved):
    register_fake_job(monkeypatch)
    nodes = seed_nodes(str(tmp_path))
    bad = Node(name="bad", nonce="badcfg", seq=1)
    store = ObjectStore.local(str(tmp_path))
    with store.blob(bad, {"_x_checkpoint": True}) as path:
        if saved is not None:
            (path / "config.yaml").write_text(saved)
    store.close()
    with quick(tmp_path) as q:
        q.find().name("source").resume()
        cfg = q.config
        with pytest.raises(Exception):
            q.find().name("bad").branch()
        assert q.base == nodes[1]
        assert q._resume is True
        assert q.config is cfg
        assert current_config() is cfg


def test_call_reuses_prepared_job(tmp_path, monkeypatch):
    register_fake_job(monkeypatch)
    with quick(tmp_path) as q:
        q.build(FakeJob, "local")
        assert q() is False
        instance = q.create()
        assert q() is False
        assert q.create() is instance


def test_shard_configures_creation_and_rejects_live_changes(tmp_path, monkeypatch):
    register_fake_job(monkeypatch)
    with quick(tmp_path) as q:
        q.shard(tp=2, fsdp=True, activation_checkpointing=True).build(FakeJob, "sharded")
        instance = q.create()
        assert instance.kwargs["shard"] == ShardingPolicy(tp=2, fsdp=True, activation_checkpointing=True)
        assert q.shard(tp=2, fsdp=True, activation_checkpointing=True) is q
        with pytest.raises(RuntimeError, match="before creating"):
            q.shard(tp=4)
        assert q.create() is instance


@pytest.mark.parametrize("selection", [None, "branch", "resume"])
def test_spec_snapshots_session_for_dispatch(tmp_path, selection):
    nodes = seed_nodes(str(tmp_path))
    with quick(tmp_path) as q:
        q.build(QuickSpecJob, "export").shard(tp=2)
        if selection is not None:
            getattr(q.find().name("source"), selection)()
        q.config.quick.value = 7
        execution = q.spec()
        assert q._instance is None
        assert execution.jobs == (QuickSpecJob,)
        assert execution.sharding == ShardingPolicy(tp=2)
        assert execution.steps[0].resume == (selection == "resume")
        if selection is None:
            assert execution.steps[0].base is None
        else:
            assert q._store.query(execution.steps[0].base).all() == [nodes[1]]
        q.config.quick.value = 9
        assert execution.config.quick.value == 7
        execution.config.quick.value = 11
        assert q.config.quick.value == 9

    dispatch = DispatchSpec(
        name="export", project="tests", group="quick", job=execution.gpu(2)
    )
    restored = DispatchSpec.model_validate_json(dispatch.model_dump_json())
    assert restored.job.config.quick.value == 11
    assert restored.job.gpus == 2
    for snapshot in (restored.job, Combobulation.deserialize(execution.serialize())):
        assert snapshot.jobs == execution.jobs
        assert snapshot.steps[0].base == execution.steps[0].base
        assert snapshot.steps[0].resume == execution.steps[0].resume
    assert execution.branch(QuickSpecJob).steps[-1].base == "previous"


def test_spec_uses_restored_job_class(tmp_path, monkeypatch):
    from unittest.mock import Mock
    from theseus.job import RestoreableJob

    seed_nodes(str(tmp_path))
    instance = QuickSpecJob.__new__(QuickSpecJob)
    monkeypatch.setattr(
        RestoreableJob,
        "from_node",
        Mock(return_value=(instance, OmegaConf.create({"quick": {"value": 8}}))),
    )
    with quick(tmp_path) as q:
        q.find().name("source").resume().build()
        assert q.spec().jobs == (QuickSpecJob,)
        assert q.spec().config.quick.value == 8
        assert q.spec().steps[0].resume


def test_spec_requires_build(tmp_path):
    seed_nodes(str(tmp_path))
    with quick(tmp_path) as q:
        with pytest.raises(RuntimeError, match="build"):
            q.spec()
        q.find().name("source").branch()
        with pytest.raises(RuntimeError, match="build"):
            q.spec()
        q.build(QuickSpecJob, "export")
    with pytest.raises(RuntimeError, match="build"):
        q.spec()


def test_checkpoint_selection_only_reads_blob_and_schema_identity(tmp_path):
    from unittest.mock import patch
    from theseus.store import QueryBuilder

    seed_nodes(str(tmp_path))
    with patch.object(
        QueryBuilder, "select", autospec=True, side_effect=QueryBuilder.select
    ) as select:
        with quick(tmp_path) as q:
            q.find().name("source").resume()
            assert q.config.quick.value == 5
        assert select.call_count == 1
        assert select.call_args.kwargs == {"raw": True, "keys": ["blob", "_x_job"]}


class MetadataQuickJob(BasicJob[QuickConfig]):
    @classmethod
    def config(cls):
        return QuickConfig

    def state_init(self):
        pass

    def state_restore(self, state):
        pass

    def run(self):
        self.store.value(self.node, {"value": self.args.value})


@pytest.mark.parametrize("backend", ["default", "empty", "path", "server"])
@pytest.mark.parametrize("entry", ["quick", "init"])
def test_metadata_connection_reaches_real_job(tmp_path, request, backend, entry):
    from contextlib import closing
    from theseus.store import ObjectReader

    metadata_cnx = {
        "default": None,
        "empty": "",
        "path": str(tmp_path / "custom.chdb"),
    }.get(backend)
    if backend == "server":
        metadata_cnx = request.getfixturevalue("clickhouse_server")
    scope = quick(root_dir=tmp_path, metadata_cnx=metadata_cnx) if entry == "quick" else closing(init(root_dir=tmp_path, metadata_cnx=metadata_cnx))
    with scope as q:
        assert q.find().all() == []
        q.build(MetadataQuickJob, "metadata")
        job = q.create()
        assert all(host.cluster.metadata == metadata_cnx for host in job.spec.hardware.hosts)
        # The live job owns the embedded connection; queries reuse it.
        assert q.find().store is job.store
        q()
        node = job.node
    reader = ObjectReader.local(tmp_path, metadata=metadata_cnx)
    try:
        assert reader.query().node(node).select(keys=["value"]) == [{"value": 1}]
    finally:
        reader.close()
    if backend in {"path", "server"}:
        assert not (tmp_path / "objects" / "values" / "v2").exists()


@pytest.mark.parametrize("entry", ["quick", "init"])
@pytest.mark.parametrize("override", [None, "explicit", ""])
def test_metadata_environment_and_explicit_precedence(tmp_path, monkeypatch, entry, override):
    from contextlib import closing
    from theseus.store import ObjectReader

    environment = str(tmp_path / "environment.chdb")
    explicit = str(tmp_path / "explicit.chdb") if override == "explicit" else override
    expected = environment if override is None else explicit
    monkeypatch.setenv("THESEUS_ROOT", str(tmp_path))
    monkeypatch.setenv("THESEUS_METADATA", environment)
    scope = quick(metadata_cnx=explicit) if entry == "quick" else closing(init(metadata_cnx=explicit))
    with scope as q:
        # Resolve the environment once, so queries and execution cannot diverge.
        monkeypatch.setenv("THESEUS_METADATA", str(tmp_path / "changed.chdb"))
        q.build(MetadataQuickJob, "environment")
        job = q.create()
        assert job.spec.hardware.hosts[0].cluster.metadata == expected
        q()
        node = job.node
    reader = ObjectReader.local(tmp_path, metadata=expected)
    try:
        assert reader.query().node(node).select(keys=["value"]) == [{"value": 1}]
    finally:
        reader.close()
    assert not (tmp_path / "changed.chdb").exists()
    if override is not None:
        assert not (tmp_path / "environment.chdb").exists()


@pytest.mark.parametrize("action", ["branch", "resume"])
def test_quick_selects_local_checkpoint_in_shared_database(tmp_path, action):
    metadata = str(tmp_path / "shared.chdb")
    nodes = seed_nodes(str(tmp_path), metadata)
    other = tmp_path / "other"
    other.mkdir()
    seed_nodes(str(other), metadata)
    store = ObjectStore.local(other, metadata=metadata)
    with store.blob(nodes[1].next(), {"_x_checkpoint": True}):
        pass
    store.close()

    with quick(tmp_path, metadata_cnx=metadata) as q:
        getattr(q.find().name("source").checkpoint(), action)()
        assert q.base == nodes[1]
