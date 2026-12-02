# Architecture

The design follows one rule: deterministic code does all the waiting and makes every mechanical
decision, and the model is called only for what needs judgment. This page describes the parts and names the file
that implements each. A *sweep* is a set of training runs launched together, a *task* is one run of
it, and the *sweep folder* is the directory on your machine that holds its state.

## One supervisor per sweep

`scripts/rx/supervisor.py` runs one process per sweep on your own machine, started detached by
`rx.py start`. Every interval (five minutes by default for a cluster, 60 seconds for a local sweep)
it makes one pass under a lock in the sweep folder:

1. **Poll.** Ask the backend what changed.
2. **Park and triage.** Every anomaly becomes a *parked item*: one file in `attention/` that waits
   until someone closes it. An item the triage table can fix by script is fixed in the same pass; the
   rest are marked as judgment calls.
3. **Launch.** Start or submit what is pending, so a task reset in step 2 is relaunched at once.
4. **Resolve.** Close items whose condition was not observed again.
5. **Breakers.** A *breaker* is a rule that halts the sweep when failures pile up. On SLURM sweeps
   the supervisor halts if at least half of the first wave of tasks (capped at 8) crashes, if five
   tasks crash within ten minutes, or if more than 20 error items are open in `attention/`. Only
   crashes that need judgment count, not tasks that were requeued automatically. Local sweeps do not
   halt. After three instant launch failures in a row they stop launching new runs (the manifest
   field `launch_hold`), and only a session clears that pause. A second pause, which applies while at
   least three runs have crashed and none has finished, clears itself.
6. **Record.** Write `state.json` and a heartbeat.

Outside the lock it decides whether a model run is due. The supervisor exits when the sweep is
done, when it is stopped, when a breaker halts it, or after three failed passes in a row. Only
`rx.py resume` from a user session restarts a halted or crashed one; a halted one needs
`--acknowledge-halt`.

## Two backends

A backend observes, launches and applies fixes. The loop above is written once for both.

- **SLURM** (`scripts/rx/backends/slurm.py`). A login node must not host a long-running process,
  so every contact with the cluster is one short ssh call: up to 240 seconds for the status pass and
  a helper verb, 60 for a read-only call such as the quota read, 30 for a log excerpt and up to 600
  for an rsync of the runner scripts and sbatch files (project code moves by git). The exception is
  the environment build on an `env_build: login` cluster, one `uv sync` stopped on the cluster
  after 30 minutes. The pass itself runs
  on the cluster: `skills/slurm-experiments/scripts/slurm_tick.py` submits pending tasks, reconciles
  `squeue` with `sacct`, marks finished tasks and prints one status line. The manifest on the
  cluster's shared filesystem is the source of truth and is written only by that script and its
  helper (`manifest_helper.py`), both under `flock`. The backend parses the status line and treats an
  ssh failure as a transport problem, never as a crash. It requeues a preempted task up to three
  times and a node-failed task once, unchanged; a second node failure is retried once more with that
  node excluded. In a preemptible sweep (`"preemptible": true` in the manifest) it requeues nothing,
  because SLURM requeues the job itself. That mode needs a `preemption:` block with `requeue: true`
  in the cluster recipe; no shipped recipe has one, and `TEMPLATE.yaml.example` shows the block.
- **Local** (`scripts/rx/backends/local.py`). Launches pending runs onto free GPUs and checks
  running ones through `skills/run-experiments/scripts/check.sh`, which combines the process, its
  GPU memory and the age of its log. A run that is alive but silent for too long is flagged as
  stalled. Three instant launch failures in a row pause further launches, because they usually
  share one cause.

## Parked items

`scripts/rx/outbox.py` keeps everything that needs attention as a file, `attention/<key>.json`,
in the sweep folder. The key is derived from the condition (`crashed-<task>-a<attempt>`), so
the same condition seen twice lands on the same file. An item survives the death of any process
and is removed by `rx.py resolve`, by the pass that fixed it or saw a transient condition clear, or
by `rx.py edit` / `rx.py resume` closing its corresponding crash or halt item. An item records
when its condition was last seen and when its content last changed; only a change of content makes
it news again.

Each item carries a *kind*, which says what kind of work it asks for: **R1** a crash with a
traceback to root-cause; **R2** a question from the triage table to answer, after which the fix is
applied or the item escalated; **R3** a finished sweep whose `report.md` is to be written; **R4** an
event to describe, with no fix to apply.

## The triage table

`scripts/rx/triage.py` holds the table of crash classes and the fix each allows; `rx.py
triage-table` prints it. For each item the planner reads the log tail, the manifest entry and the
log of earlier fixes, and returns one of two things: a scripted plan (a new sbatch file with a
changed directive, an excluded node, a corrected flag spelling, a retry once GPU memory is free
again), or a judgment item with its question spelled out. Retries are bounded per crash class. A
fix never changes a hyperparameter.

## Headless check-ins

A *check-in* is one bounded `claude -p` run for the open judgment items. `scripts/rx/checkin.py`
starts it only if check-ins are enabled for the sweep, which they are not by default in this
distribution (`scripts/rx/site_defaults.py`). The run gets the items, may read one log tail, may
apply only what the triage rules allow, and writes a note. It resolves the items it finished; an
item it did not finish stays open, so a run that is capped or killed costs a run and never a
finding. `scripts/rx/checkin_guard.py` is a hook inside that run which denies commands and file
writes outside its bounds; [SECURITY.md](../SECURITY.md) lists them. The note is delivered to the
Claude Code session that owns the sweep, or stays in `checkins/` in the sweep folder.

## The survey

A supervisor that died cannot report its own death. `rx.py survey`, installed as a cron line by
`rx.py watchdog-install`, walks the registered sweeps of the machine every 15 minutes. It restarts
a dead supervisor without a model run (spawning a check-in only if that restart fails and check-ins
are enabled), never restarts a halted or crashed one, and records an alert in the sweep's event log.
No verb removes the cron line; delete it with `crontab -e`. `rx.py registry --forget DIR` removes
one sweep from the registry the survey walks.

## Ownership

`scripts/sweep_owner.py` records which Claude Code session launched a sweep; `--claim` makes the
current session the owner, and `rx.py owner` prints whether the current session owns it. Notes go to
that session, and another session asked about the sweep reports on it without acting, unless it takes
the sweep over explicitly. This prevents two sessions from answering the same event.

## The launch gates

Before anything is submitted the skill runs, in order: a transport check, the *drift gate*
(`rx.py code-sync`), a dry run with `sbatch --test-only`, and a quota estimate from the site's own
tool. The drift gate requires the code in the cluster checkout to be the code you tested. It pushes
your local branch when it is only ahead, fast-forwards it when it is only behind (unless a local
sweep runs from it), and runs `git pull --ff-only` in the cluster checkout. Uncommitted files are
reported but never block. The skill then shows a plan table and waits for approval. A quota estimate
that is over, or cannot be read, needs the literal word `override-quota`, and unsynced code needs
`override-drift`. The sbatch files of a sweep are an audit trail: a fix is always a new file, never
an edit of a submitted one.

## Sites with short-lived logins

Some sites issue ssh certificates that last a few hours and cannot be renewed without a browser.
No supervisor can poll such a cluster between your logins. For such a cluster (`access.operating_mode: courier` in its
recipe, as in the Deucalion and MUSICA recipes) *courier mode* applies: `rx.py start` and
`rx.py resume` refuse, the skill prepares the sweep, and each pass is a one-line ssh command that
you run while your login is valid.

## Tests

`bash scripts/rx/tests/run_all.sh` is the gate. It runs the unit tests of the `rx` package, the
hook tests, the local runner's selftest and the hermetic part of the SLURM selftest. The suites
replace ssh, the GPU and the `claude` binary by stubs, and they pin the formats that separate
processes exchange: the status line of the cluster-side pass, the helper's verbs and exit codes,
and the fields of the files in the sweep folder.
