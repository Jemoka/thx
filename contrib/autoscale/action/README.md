# Autoscale actions

The [daemon](../daemon.py) claims one due action per tick. Each [action](base.py)
stores its instructions and optional polling interval. SQLite tracks attempts,
deadlines and errors in `actions`. Compute and job state live in separate rows.

| Action | When it runs | What it owns |
| --- | --- | --- |
| [ProvisionAction](provision.py) | Once per compute request | Check the allocation ID, provision or recover the slice, and save the compute handle in `resources.handle`. |
| [SubmitAction](submit.py) | Once per submission | Check the allocation, chip requirements and single-use limit. Save the storage name and serialized `DispatchSpec` in a new `jobs` row. |
| [StatusAction](status.py) | Every 10 seconds for TPUs | Batch live handles by implementation and update `resources.state`. Inconclusive observations preserve the previous state. JuiceFS has no periodic poll. |
| [ExecuteAction](execute.py) | Every 15 seconds | Select one unfinished job per allocation, attach storage, launch and recover confirmed preemptions. A rejected launch fails the job. |
| [StopAction](stop.py) | Once per stop request | Signal a running job through its handle, fail an unstarted job, or retire a provision that was already in flight. |
| [MonitorAction](monitor.py) | Every 15 seconds | Poll run handles, resolve job exits and retry cleanup of `terminating` allocations. |

The `run` CLI queues provisioning and submission together as two ordered actions. The daemon
registers three recurring actions, `status.tpu`, `execute` and `monitor`.

## Who changes each state?

Each box groups the states for one allocation or one job.
Dashed arrows show conditions that connect the two. Compute stays
`ready` while a job runs.

```mermaid
flowchart TB
    subgraph compute["Compute · resources.state"]
        Q["Queued request in actions"] -->|ProvisionAction accepts| A[Admitted]
        A -->|StatusAction sees VMs starting| P[Provisioning]
        P -->|StatusAction verifies every worker| C[Ready]
        C -->|StatusAction sees repair| P
        P -->|StatusAction sees capacity loss| F[Failed]
        C -->|StatusAction sees capacity loss| F
        F -->|ExecuteAction restores workers when due| A
        L["Any live allocation"] -->|StatusAction confirms group missing| T[Terminating]
        L -->|delete alloc or deferred StopAction| T
        T -->|MonitorAction retries partial deletion| T
        T -->|MonitorAction confirms termination| E[Ended]
    end

    subgraph jobs["Execution · jobs.state"]
        S["Submitted request in actions"] -->|SubmitAction accepts| J[Ready]
        J -->|ExecuteAction attaches storage and reserves slot| R[Running]
        J -->|StopAction before launch| X[Failed]
        R -->|StopAction signals the process| R
        R -->|ExecuteAction sees launch rejection| X
        R -->|MonitorAction sees failure or exit evidence times out| X
        R -->|MonitorAction verifies all ranks exited zero| B[Done]
        R -->|Interrupted| D{"ExecuteAction confirms preemption?"}
        D -->|Confirmed and stopped| X
        D -->|Confirmed, drain workers and retry| J
        U["Any unfinished job"] -->|MonitorAction sees lost allocation| X
    end

    C -. permits launch .-> R
    F -. triggers check .-> D
    T -. prevents further dispatch .-> U
    B -. single use .-> T
    X -. single use .-> T
```

Status polls can skip intermediate states. A rejected request leaves an error
on its action row. A failed compute observation alone leaves the job in place.
After confirmed preemption, `ExecuteAction` drains the group, clears the old
run handle and keeps the same job, nonce and queue position. It records
the retry deadline in `jobs.retry_at`. Confirmed preemptions have no retry limit.

The daemon measures elapsed time from `jobs.started_at` to the preemption
check, excluding drain time. It saves `jobs.consecutive_preemptions` before
draining. The first attempt under five minutes retries immediately, then
delays rise to 15, 30 and at most 60 seconds. An attempt lasting at least
five minutes or a preemption before launch resets the streak. The lifetime
count in `jobs.preemptions` survives resets.

## Retirement

A stop during confirmed preemption prevents another launch. For reusable
compute, recovery restores the drained group for the next job. Single-use
compute retires directly. SQLite retains the stop intent across restarts.

A stop signal leaves a running job in its slot. The monitor checks exit
evidence as usual. A nonzero exit or a missing marker after the grace
period results in `failed`. The same retirement policy applies to all exits.
If a provider refuses the stop, the one-shot action records the error.

Both launch rejection and a terminal workload result commit the single-use
allocation’s `terminating` state in the same transaction as the job outcome.
Reusable compute stays available for the next job. Confirmed external group
loss also starts termination and fails any unfinished jobs. Preemption with
a surviving group follows recovery instead.

The monitor calls `terminate()` outside SQLite transactions. Failed deletion
leaves `terminating` durable, including across daemon restarts. Only a successful
return advances the allocation to `ended`. The monitor never deletes storage.

## Handles and logs

Before launch, `ExecuteAction` commits `running` so a restart cannot launch
the same job twice. It stores the returned handle as JSON in `jobs.run_handle`
and `MonitorAction` calls `RunHandle.restore(...).exists()` on subsequent
sweeps. An unknown launch outcome without a handle keeps the slot occupied.
Provider errors defer the decision until a later sweep.

Before each launch, `ExecuteAction` creates a unique path under
[LOG_DIR](../paths.py) on the persistent root and records it in
`jobs.attempt_log_dir`. The allocation sets `ClusterConfig.log` to this
path so the provider and [bootstrap](../../../theseus/execute/bootstrap.sh)
use the same directory.
Each worker writes `<project>-<group>-<job>-<nonce>.<machine-index>.log`
there, so an earlier attempt cannot supply the exit code for a retry.

```text
[bootstrap] dispatch nonce=abc123 log=...
[bootstrap] cleanup started with exit code 0
```

After the handle disappears, the monitor reads the last 64 KiB of each
rank’s log for the same exit marker used by the [Theseus UI](../../../theseus/cli/interface/status.py).
It rechecks compute health before deciding. Any nonzero exit fails the job.
All workers must report zero for success. Missing evidence starts a
60-second grace period in `jobs.missing_since`. If evidence remains
incomplete, the monitor records an unconfirmed failure.
