# Autoscale

Autoscale is theseus' managed infrastructure system. It helps you provision compute and babysits your job through preemptions. You can even have it tear down the compute when the job finishes. It's pretty cool.

## Should you use this?

- **NO** if your compute comes from a fixed place and is always on anyways (even with a cloud provider), or from a thing that already does scheduling for you, like Volcano K8s or SLURM
- **YES** if your compute comes from a managed cloud provider and is in general ephemeral and preemptable

## Get yourself up

The autoscale system reads `~/.theseus/autoscale/config.yaml` and returns two mappings telling us where we can provision things. It looks something like this:

```yaml
compute:
  training:
    type: tpu
    project: example-project
    zone: us-east5-a
    chip: tpu-v6e
    topologies: [2x2, 2x4, 4x4, 4x8, 8x8]
    start_policy: flex-start
    ramfs_gib: 50

storage:
  shared:
    type: juicefs
    metadata_url: redis://metadata.example.org/1
    all_squash: "23296:100"
```

A tricky thing: **compute is provisioned by us, storage is provisioned by you**. The configuration asks you for projects from which autoscale will *buy compute*, whereas it will ask for an *existing storage pool*. This is because the former is ephemeral and the latter is not.

### Compute Providers

#### `tpu`

Log in with `gcloud auth login` on the machine running the daemon. For each provider, tell us:

- `project` and `zone` — where to buy compute
- `chip` — `tpu-v6e`, `tpu-v5e` or `tpu-v5p`
- `topologies` — the slice shapes you can get in that zone. A `4x4` is 16 chips.
- `start_policy` — `flex-start`, `spot`, `on-demand` or `reserved`. For `reserved`, give us the `reservation` name too.

Each VM gets a temporary, RAM-backed `work` directory (`ramfs_gib`, default 50 GiB). Flex-start VMs get `max_run_hours` hours (default 4). You can also override `service_account`, `network`, `subnetwork`, `image_project` and `image_family`.

### Storage Providers

#### `juicefs`

Give us the `metadata_url` of an existing JuiceFS volume your VMs can reach. We'll mount it as the theseus `root` on each VM when your job starts. Put things you'd like to keep here!

By default, everyone writes as the same user (`all_squash: "23296:100"`). Make sure that user can write to the volume, including any existing `logs/` directory. Set `all_squash: null` to use each user's own IDs.

## General Workflow

Let's start the daemon and leave it running in one terminal.

```sh
uv run python -m contrib.autoscale daemon
```

### Provision compute

In another terminal, let's get some boxes to make hot.

```sh
uv run python -m contrib.autoscale provision train-01 training tpu-v6e 16
```

We just asked `training` (the provider we configured above) for 16 v6e chips. That picks the `4x4` slice. We made up the name `train-01` so we can refer to this **allocation** later.

### Submit a job

Grab `out.yaml` from [step 1 of the remote tutorial](../../docs/Tutorials/remote.md#step-1-formalize-our-run), using `.chip("tpu-v6e").gpu(16)` when you build your Combobulation.

```sh
uv run python -m contrib.autoscale submit pretrain train-01 shared out.yaml
```

You can do this right away! Once `train-01` is ready, autoscale mounts `shared` and runs `pretrain`. Submit another job to the same allocation and it'll wait its turn.

### Inspect allocations and runs

```sh
uv run python -m contrib.autoscale status
uv run python -m contrib.autoscale status alloc train-01
uv run python -m contrib.autoscale status run pretrain
```

Add `--watch` to watch things change or `--all` to see finished runs and allocations.

While the job is running, let's peek at the last 50 lines from each worker.

```sh
uv run python -m contrib.autoscale log pretrain --tail 50
```

Add `--rank 0` for just the first worker. Two jobs named `pretrain`? Pick one with `-a train-01` or `--nonce` and the dispatch nonce from `status`.

### Clean up

`delete run` stops the job and leaves the allocation available for the next one.

```sh
uv run python -m contrib.autoscale delete run pretrain
```

**Idle boxes still cost money.** When you're done, delete the allocation. This also stops anything running on it.

```sh
uv run python -m contrib.autoscale delete alloc train-01
```

### What if I just want to run one job?

Use `run` instead of `provision` and `submit`.

```sh
uv run python -m contrib.autoscale run pretrain train-02 training tpu-v6e 16 shared out.yaml
```

This buys a new slice, runs `pretrain` and tears down `train-02` whether the job succeeds or fails. You keep `shared`.

## Lifecycles
I heard people like diagrams so here are some cool ones Codex drew.

### Storage


```text
┌──────────────┐              ┌──────────────┐                ┌──────────────┐
│   admitted   ├── setup() ──►│ provisioning ├─── success ───►│    ready     │
└──────────────┘              └──────┬───────┘                └──────────────┘
                                     │ setup error
                                     ▼
                              ┌──────────────┐
                              │    failed    │
                              └──────────────┘
```

### Compute

```text
        ┌──────────────┐
        │    queued    │   request in the action queue
        └──────┬───────┘
               │ provider accepts
               ▼
        ┌──────────────┐
  ┌────►│   admitted   │
  │     └──────┬───────┘
  │            │ workers start
  │            ▼
  │     ┌──────────────┐                         ┌──────────────┐
  │     │ provisioning ├─── capacity loss ──────►│    failed    │
  │     └───┬──────▲───┘                         └──────▲──┬────┘
  │         │      │ repair                             │  │
  │         ▼      │                                    │  │
  │     ┌──────────┴───┐                                │  │
  │     │    ready     ├─── preemption or loss ─────────┘  │
  │     └──────┬───────┘                                   │
  └────────────┼──── preemption, drain, backoff if needed ─┘
               │ single-use job done or failed
               ▼
        ┌──────────────┐
        │ terminating  │◄── MIG missing in any live state
        └──────┬───────┘    retry here on partial cleanup
               │ terminate() succeeds
               ▼
        ┌──────────────┐
        │    ended     │   provider cleanup complete
        └──────────────┘
```

A queued group stays `admitted` while its members wait for capacity.
Google can report [a pending stockout](https://docs.cloud.google.com/compute/docs/instance-groups/getting-info-about-migs)
even as the topology says `ACTIVATING`. The first VM starting moves the
group to `provisioning`, even if `lastAttempt` still reports the previous
stockout. Bulk placement can report `VM_MIN_COUNT_NOT_REACHED` alongside
a stockout. A missing worker count alone still surfaces as an error.
A poll can skip intermediate states. All requested VMs must be usable
before the allocation is `ready`. Healthy compute stays `ready` during
execution. A `failed` allocation still has a group and remains under
observation for possible recovery.

If a MIG disappears from a listing, the provider confirms its absence
with a direct lookup. An error preserves the previous state. Confirmed
absence moves even reusable compute to `terminating`. Any unfinished
jobs on that allocation fail. New submissions, dispatch and status
polling stop.

[MonitorAction](action/monitor.py) retries `terminate()` on every sweep
until the group, policy and template are gone. If cleanup is interrupted,
the next sweep resumes from `terminating`. Only successful cleanup moves
compute to `ended`. Neither state deletes persistent storage.


### Execution lifecycle

The return arrow from `running` to `ready` requires confirmed preemption
and a fully drained group. An explicit stop prevents this retry.

```text
  ┌──────────────┐
  │    ready     ├─── stop before launch ──────────────┐
  └──▲───┬───────┘                                     │
     │   │ dispatch starts                             │
     │   ▼                                             ▼
  ┌──┴───────────┐                             ┌──────────────┐
  │   running    ├─── rejection or failure ───►│    failed    │
  └──────┬───────┘                             └──────────────┘
         │ success confirmed
         ▼
  ┌──────────────┐
  │     done     │
  └──────────────┘
```


## Platform Notes

### TPU

- **Spot preemption.** The [multi-host TPU slice](https://docs.cloud.google.com/compute/docs/tpus/tpus-and-migs)
  fails as a unit. Its MIG remains. A failed slice needs explicit recovery
  even if the group still has the requested target size.
- **Provider repair.** During [slice reactivation](https://docs.cloud.google.com/compute/docs/instance-groups/getting-info-about-migs),
  the same attempt returns to `provisioning`. Wait for healthy VMs and an
  active topology before dispatching. Repair does not establish whether
  an interrupted workload survived.
- **Single-host loss.** Spot MIGs use the default stop action. Only Flex-start sets a runtime limit and requests deletion.
  A deleted VM can leave a [managed entry without an instance status](https://docs.cloud.google.com/compute/docs/reference/rest/v1/instanceGroupManagers/listManagedInstances).
  Before readiness this can also mean creation is pending.

The template leaves [automatic restart](https://docs.cloud.google.com/compute/docs/tpus/tpus-and-migs)
enabled for multi-host Flex-start and standard slices. Spot always disables it.

A `failed` observation alone cannot authorize a retry. For an allocation
with pending work, the daemon looks for a completed
[`compute.instances.preempted` operation](https://docs.cloud.google.com/compute/docs/instances/create-use-spot)
matching a group member since the group and run started. If evidence
is unavailable, the job waits. A missing group starts termination.

On confirmation, the daemon records recovery before resizing the owned
MIG to zero. Once the workers are gone, it requests the original size
immediately unless consecutive attempts were preempted within five minutes
of launch. The second short attempt triggers a 15-second delay, the third
30 seconds and subsequent ones 60 seconds. An attempt lasting at least
five minutes resets the streak. **Confirmed preemptions retry indefinitely and can
incur charges.** The allocation ID, job position and nonce stay the same.
