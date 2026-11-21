# gpufarm

English | [中文](README.zh-CN.md)

Hold GPUs, run a queue of tasks on them without ever giving the cards back between tasks, and bring killed jobs back on their own. gpufarm works on Slurm clusters and on GPU servers with no scheduler. It needs only the Python standard library (3.8+) and has no third-party dependencies.

It grew out of several months of long training campaigns on shared clusters, where cards that are released for a moment get taken by other users, administrators cancel jobs in bulk, GPUs fault, and login nodes kill detached processes. **No host name, user name or path appears in the code.** Everything that differs between clusters lives in one configuration file.

## What it does

| Feature | Command | What it does |
|---|---|---|
| **Task farm** | `gpufarm add` / `worker` | Each worker holds a card for its whole allocation and loops *claim → run → commit → claim next* inside one process, so the card is never handed back to the scheduler between tasks |
| **Never exits on failure or idle** | `worker` | Keeps the card when a task fails, the queue is empty, the fleet is paused, inputs are not ready yet, or the GPU is faulted. Exits only when drained, when the allocation is about to end (a queued successor takes over) or on SIGTERM |
| **Auto-claim GPUs** | `claim` / `daemon start claim` | Keeps enough workers running to hold `target_gpus` cards, plus `standby` successors pending behind them. Counts GPUs, not jobs |
| **Killed jobs come back** | `job add` / `daemon start keepalive` | Registered jobs that disappear (cancelled by an admin, walltime, node reboot) are resubmitted and resume from their checkpoint. Seven guards prevent restarts from zero, two writers on one run directory, and crash loops |
| Cross-site watchdog and migration | `watch` / `migrate` (run on a workstation) | Restarts dead daemons on each site, and moves a job that has been pending too long to a fallback site with free cards |
| Operations | `status` `stalls` `gpu-health` `orphans` `dedup` | Stall detection calibrated to each task's own pace, faulted-GPU detection, orphan-process sweep, duplicate-job cleanup |

## Install

```bash
rsync -a --exclude .git ~/gpufarm/ <site>:gpufarm/    # no pip install needed
ssh <site> python3 gpufarm/bin/gpufarm -h             # any python3 >= 3.8
# optional: pip install -e ~/gpufarm, then call `gpufarm` directly
```

Deploy the same config file to every machine as `~/.config/gpufarm/config.json` (or point to it with `--config` / `$GPUFARM_CONFIG`). Each process picks its own section with `--site` (or `$GPUFARM_SITE`, or `default_site`). Start from [`examples/config.example.json`](examples/config.example.json); `gpufarm config` prints the resolved configuration.

```bash
gpufarm --site clusterA init        # create the state directories and CONTROL.json
```

## Usage 1: task farm + auto-claim

```bash
# Add a task.  The command goes after --, or use --spec task.json.
# {placeholders} are expanded with the site's vars.
gpufarm add band_gap --priority 10 --est 6h --requires '{data}/band_gap.parquet' \
    -- bash '{code}/run_task.sh' '{name}'

# Hold 16 cards with 2 successors queued
gpufarm control --target 16 --standby 2
gpufarm claim --dry-run             # see what would be submitted
gpufarm daemon start claim          # keep topping up every fleet.interval seconds

gpufarm status                      # queue, claims, jobs, daemons, kept-alive jobs
gpufarm control --pause             # claim nothing new, but keep the cards
gpufarm control --preempt band_gap  # stop it and hand it back to the queue (not a failure)
gpufarm control --drain <worker-id> # this worker exits after its current task
gpufarm requeue band_gap            # re-enable a task parked after max_attempts, once fixed
```

`CONTROL.json` is re-read on every pass, so **changing the fleet size needs no restart**. `control` re-reads the file after writing it and prints the values that are actually on disk.

**Contract for task commands** (template: [`examples/run_task.sh`](examples/run_task.sh)):

| Exit code | Meaning | What the worker does |
|---|---|---|
| 0 | done | writes `done/`, claims the next task |
| 130 | stopped at a checkpoint on request | releases it, no attempt counted |
| 75 | transient failure | releases it and retries later, no attempt counted |
| anything else | failure | `attempts + 1`; parked after `max_attempts`; the worker carries on with other tasks |

A task stopped by SIGTERM, preemption or a stall is **released, never failed**, so a task must be able to resume from its own checkpoint.

**Debugging a task**: when the task fails, the node is not released; you fix the code and it continues from its checkpoint.

```bash
gpufarm add mytask --max-attempts 1 -- bash '{code}/run_task.sh' '{name}'   # 1: park on failure, no automatic retry
gpufarm control --target 1 && gpufarm claim                                   # start one worker
# ...it fails: the worker log says the task is parked, and the card stays held
tail -f ~/gpufarm-state/logs/tasks/mytask.log                                 # read the error
# ...edit the code (the script is started afresh each time; the worker needs no restart).
#    To change the command or its flags: gpufarm add mytask --replace ...
gpufarm requeue mytask                                                        # runs again within one idle_poll
```

This relies on two things: the script resumes from its checkpoint (see `examples/run_task.sh`), and `idle_policy` is `hold` (the default; under `match-work` an idle worker exits after `idle_exit_minutes`). The default `max_attempts` is 3, and the worker retries at once, so all three attempts are gone before you have finished the fix. Use 1 while debugging. A `job add` kept-alive job does not fit this case: when it fails, its scheduler job ends and the node is released.

**Multi-GPU tasks**: `gpufarm task submit <task> --gpus 4 --time 2-00:00:00` first holds the task (so no worker can claim it), then registers it as a kept-alive job that claims and runs it with `task exec`. The queue still has exactly one owner and one result, and the job comes back if it is killed.

## Usage 2: long jobs that come back when killed

For jobs where each job is one training run with its own checkpoint, on a cluster where they can be cancelled in bulk:

```bash
gpufarm job add kvrh-f3 --gpus 1 --time 14:00:00 \
    --done-when '{runs}/arm/fold-3/test_predictions.json' \
    --resume-from '{runs}/arm/fold-3/last-state.pt' --fresh \
    --fingerprint-file '{runs}/arm/ARGS.txt' --expect 'ARGS: ...' \
    --sync '{runs}/arm/fold-3' --verify '{data}/graphs.npz' \
    --submit -- bash '{code}/train.sh' --fold 3
# or: gpufarm job add --spec examples/job.example.json --submit

gpufarm daemon start keepalive      # resident; one pass every keepalive.interval seconds
gpufarm job list                    # each job's state and its latest decision
gpufarm keepalive tick --dry-run    # what this pass would do
```

**From now on, submit long jobs on that site with `job add --submit` only.** A hand-written `sbatch` is not in the registry, so once it is killed it never comes back.

Each pass runs every job through these guards, in order:

1. The done marker exists → skip.
2. A job with that name is already queued (R/PD/CG) → skip. Two copies must never write one run directory.
3. The job was migrated to another site → skip.
4. No checkpoint: if the job is not marked `fresh` → **refuse** (it would restart from zero). If a checkpoint was seen before and is now gone → **refuse**.
5. The fingerprint file (e.g. the first line of ARGS.txt) does not match → **refuse** (drifted arguments make the results incomparable).
6. N resubmissions in a row without the checkpoint moving, or too many within 24 h → **refuse** (crash loop).
7. The first time a job is seen missing, wait one pass before resubmitting (debounce: on NFS a job can leave the queue before its done marker becomes visible).

Only then is the job resubmitted, always with a **finite time limit**. Once the cause of a refusal is fixed, `gpufarm job reset <name>` clears it. A pass holds a lock, so a manual tick and the daemon never submit at the same time. If duplicates exist anyway, the oldest is kept and the rest are cancelled (only for names in the registry).

## Usage 3: a GPU server with no scheduler

Set `"scheduler": "local"` and list the usable cards in `local.gpus`. The commands are the same as in usages 1 and 2:

- `claim` starts one worker per free card (a worker that dies is replaced on the next pass);
- `job add --submit` puts a job on a free card, and keepalive brings it back after a kill or a reboot;
- free cards are tracked by **reservation**: every launched job records the cards it was given. Looking at `memory.used` alone is not enough, because a trainer takes tens of seconds to allocate memory, and during that window the same card looks free and goes to a second job;
- jobs are launched with a setsid double fork, so they survive the ssh session and leave no zombie behind holding a reservation.

## Usage 4: workstation watchdog + cross-site migration

```bash
gpufarm watch                              # foreground, or as a systemd user service (examples/gpufarm-watch.service)
gpufarm watch --ticks 1 --dry-run          # look, do not touch
gpufarm migrate kvrh-f3 --from clusterA --to box --dry-run
gpufarm remote clusterA -- status          # run any gpufarm command on a site
```

On every pass, for each site in `watch.sites`, the watchdog restarts any daemon whose heartbeat is stale. It migrates a registered job when all of these hold: the job has been pending longer than `pending_limit`, it has a `migrate.sync` list, and a site in `fallback` has enough free cards. Migration goes like this:

1. Every input in `migrate.verify` must have the same md5 on both sites. A rebuilt cache can differ subtly, and resuming on different data silently changes the training data.
2. The job is cancelled on the source and marked as migrated first, so the source keepalive does not resubmit it and two machines never train the same run. The watchdog then confirms the job has left the source queue.
3. The `migrate.sync` paths are copied with rsync through the workstation (sites often cannot reach each other).
4. The same spec is registered on the target and ticked at once. Its `{placeholders}` expand with each site's own vars, so one spec names the right paths on both machines.

Pending time is computed on the site itself, because squeue prints the controller's local time.

## Operations

```bash
gpufarm status [--json] [--html page.html --loop 120]   # the HTML page checks its own age in the browser
gpufarm stalls                    # claimed tasks whose output has stopped moving
gpufarm gpu-health [--jobs]       # --jobs: check the card inside each of our jobs
gpufarm orphans --all-nodes [--kill]   # our ppid-1 processes matching orphans.patterns
gpufarm dedup [--dry-run]         # keep only the oldest of same-name duplicate jobs
gpufarm gpus --json               # free cards on this site (on Slurm, also checks for free CPUs)
gpufarm daemon check|stop keepalive
```

## Key configuration

| Key | Purpose |
|---|---|
| `scheduler` | `slurm` / `local` / `auto` |
| `root` | State directory: `queue/` (task farm), `jobs/` (keepalive registry), `logs/`, `locks/`. Must be on a filesystem every node can see |
| `ssh`, `remote_cmd` | How the workstation reaches a site and invokes gpufarm there |
| `vars` | Values for `{placeholders}` in specs, one set per site; a spec can add its own `vars` (e.g. `arm`, `fold`). Write literal braces as `{{` `}}`; `${VAR}` is left untouched |
| `env_setup` | Shell snippet run at the top of every job script (activate an environment, etc.) |
| `slurm.allow_cpus_per_task` / `allow_mem` | Set to false on clusters whose submit filter rejects these flags |
| `slurm.default_time` / `allow_unlimited_time` | The default must be a finite limit: an UNLIMITED job is never backfilled, and it stops the scheduler from planning other users' large jobs around it |
| `slurm.cpus_per_gpu_job` | Count node CPUs when counting free cards (a node with every CPU allocated cannot start a job on an idle card) |
| `daemons.mode` | `detach` (setsid), or `in-job`: on login nodes that kill whatever an ssh session leaves behind, the loop runs inside one of our own single-GPU jobs via `srun --overlap` |
| `fleet.idle_policy` | `hold`: keep the cards even with nothing to run. `match-work`: never more workers than tasks, and idle workers exit after `idle_exit_minutes` |
| `fleet.term_grace` | SIGTERM-to-SIGKILL grace; must be shorter than Slurm's KillWait (30 s by default) |
| `fleet.stall_action` | `report` only reports; `restart` kills a stalled task and releases it, and records a failure after too many restarts |
| `queue.est_seconds_cap` | Cap on estimated runtimes. Uncalibrated estimates can make every task look longer than any worker's remaining time, and then nobody claims anything |

Every default, with an explanation per key, is in `DEFAULT_SITE` in [`gpufarm/config.py`](gpufarm/config.py).

## Layout

```
bin/gpufarm             entry point (no install needed)
gpufarm/queue.py        NFS-safe task queue (atomic mkdir claims, heartbeats, rename to steal stale claims)
gpufarm/worker.py       pilot worker: holds the card, process groups, health gate, stall detection, exec_task
gpufarm/claim.py        auto-claim (pure plan() + tick())
gpufarm/control.py      live control via CONTROL.json
gpufarm/jobs.py         keepalive registry and the guards of each pass
gpufarm/daemon.py       resident loops: liveness by lock heartbeat, stop file, detach / in-job launch
gpufarm/watch.py        workstation watchdog and migration
gpufarm/backends/       slurm.py, local.py; a new scheduler is one more backend
gpufarm/gpu.py procs.py status.py
examples/               config, task, job, runner template, systemd unit
docs/lessons.md         the incident behind each design rule (in Chinese)
tests/                  python3 -m unittest (run inside tests/), includes a fake Slurm
```

## Tests

```bash
cd tests && python3 -m unittest -v      # 55 tests, ~45 s; needs neither a GPU nor Slurm
```

The suite covers:

- **Queue**: with 12 processes racing for 40 tasks, each task runs exactly once; stale claims are stolen; holds and multi-GPU execution; attempt counting, parking and re-enabling.
- **Worker**: keeps going after failures; holds the card without claiming when paused or when inputs are missing; on SIGTERM or preemption, releases the claim and kills every grandchild; restarts stalled tasks, then records a failure.
- **Keepalive**: every guard; concurrent passes submit once.
- **Claim**: planning by GPU count.
- **Local backend**: card reservation, double-fork launch, and cleanup of finished jobs.
- **End to end**: a full *register → killed → resume from checkpoint* run from the command line against fake sbatch/squeue/scancel; the watchdog migrating a stuck job from a (fake) Slurm site to a local site, and refusing when the inputs differ.
