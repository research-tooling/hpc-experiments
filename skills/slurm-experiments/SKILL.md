---
name: slurm-experiments
description: >-
  Launch, monitor, and tune ML/RL experiments on SLURM clusters from the user's
  own machine — gates on git drift, quota, and `sbatch --test-only`, submits job
  arrays with a durable audit trail, then runs a laptop-side supervisor daemon
  that drives the cluster in short ssh bursts, requeues transient failures
  within budget, and parks judgment calls.
when_to_use: >-
  Use when the work targets a cluster: "run on SLURM", "submit to the cluster",
  "launch on" a cluster that has a file in this skill's `resources/clusters/`,
  "sbatch sweep", "job array", "preemptible / resumable sweep", "tune on the
  cluster", "scancel", "stop the slurm sweep", or any request naming a cluster
  node, partition or project account. A local workstation launch belongs to
  run-experiments; a pure status ask ("check squeue", "are my cluster jobs
  done") is the run-experiments skill's status check, which covers both runners.
user-invocable: true
argument-hint: "run ppo sweep on mycluster, submit the array, check slurm experiments"
---

# SLURM Experiments

$ARGUMENTS

Two deterministic layers own a sweep: cluster-side `slurm_tick.py` and the laptop-side
supervisor (`rx.py start`, one per sweep). All interaction goes through
`python3 ${CLAUDE_PLUGIN_ROOT}/scripts/rx.py <verb> --sweep-dir <mirror>` (resources write `python3 $RX`, and `<plugin>` for `${CLAUDE_PLUGIN_ROOT}`; `$RX` is `${CLAUDE_PLUGIN_ROOT}/scripts/rx.py`).

## Invariants

Other files cite these numbers, so they stay fixed; a gap is a retired rule.

1. **Login-node policy.** Every cluster command is a seconds-long ssh burst, except Step 1.6b's
   `env_build_login.sh` build (up to 30 minutes, bounded by a `timeout` on the login node); no
   `nohup`/`setsid`/`&` on the login node, nothing outlives its ssh session. Never run `python`
   trainers, `uv`, or Claude on a login node, except Step 1.6b's `uv sync` on a cluster whose YAML
   sets `env_build: login`.
2. **Confirmation gate**: present the plan table (`setup.md` Step 3.7) and wait for approval.
   An over-quota or unknown-quota estimate needs the literal `override-quota`, unsynced code drift the literal
   `override-drift` — not "yes".
3. **Remote manifest single-writer**: only `slurm_tick.py` and `manifest_helper.py` write it,
   serialized on `<log_dir>/tick.lock`. No ad-hoc heredoc edits over ssh.
4. **Audit trail**: never edit a submitted sbatch file. A fix is a new
   `stage/sbatch/<id>__attempt<N+1>.sh`, pushed up, landed via `rx.py edit reset --sbatch …`.
5. **Transport ≠ failure**: ssh exit 255 / timeout is transient — never finalize, flag, or
   retry-submit because of it.
7. **GPU placement is SLURM's job**: `--gres=gpu:N` is the only selector. Never export
   `CUDA_VISIBLE_DEVICES`; remove a task command's `--gpu`/`--device` arg before submission.
8. **Liveness is `inspect.sh`** (cluster-side squeue+sacct reconcile, driven by the tick). Never
   second-guess it with raw `squeue`.
9. **No `uv run` in a task command**: under `env_strategy: uv` it calls the venv's interpreter
   or console script by absolute path.
12. A change to what a baseline or comparator arm measures (batch size, lr, model size), or a source
    fix that changes existing results, needs explicit user approval, and so does any such change by a
    headless check-in — Tier-1 fixes are sbatch/CLI-level only. In a user or study session, a fix on
    an arm that runs new work on an opt-in path is the session's.
13. **Unique app-output path per cell**: checkpoints/renders go to a per-cell path, or
    concurrent cells clobber each other on the shared FS — `setup.md` Step 3.1.
14. **A headless check-in may run exactly:** `rx.py owner`/`status`/`attention`/`triage-table`/`resolve` (step 3), one
    `rx.py remote tail` (or the `remote squeue` read `adopt` needs), `rx.py remote throttle`, `rx.py report --save` without its quota read, `rx.py resume` of a dead
    supervisor on a `running` sweep,
    a new-attempt sbatch + `rx.py push` for a Tier-1 row changing only `#SBATCH` directives or a
    flag spelling (never partition/QoS/account, `--time` only via crash.md's `timeout` row, never a
    hyperparameter — Invariant 12),
    read-only local-checkout inspection (file reads, one entry-point `--help` — the printed
    `tyro` row), `rx.py edit reset --sbatch|escalate|adopt --jobid`, `rx.py fetch
    --what manifest|fixlog`, `rx.py tick
    --no-submit` (post-halt pull only), and, into the mirror,
    the `done` report (`resources/report.md`) and `diagnosis_<exp_id>.md`; for one R1 item, the `run-experiments` `crash.md`
    *Diagnosis* reads (frames, `git log -p`); no agent. Everything else the
    triage resources prescribe becomes a note line for a user session.
15. **Frozen checkout under a live job**: no `git pull`, checkout, edit or `uv sync` in
    `<remote_project_root>` while a job from it is in squeue, save, on the user's yes, a non-preemptible sweep's own Tier-2 fix;
    newer code runs from a separate clone.
16. **Compute in GPU-hours.** Every compute figure the user reads is GPU-h: GPUs held × hours, a
    whole-node job holding every GPU on its nodes. Add the share of the remaining budget in
    percent, computed in the quota tool's unit; unmetered: GPUs held at once out of those
    reachable. Never show a native unit (node-h, gpu-core-hours, billing-hours, tokens,
    `floor(B)`), not even beside the GPU-h: they differ per cluster.

## Check-in reads

A log read is one tail: `rx.py remote tail --sweep-dir <mirror> --path <remote log>`. `--path`
is the item's `err` (stderr, where a traceback lands) or its `log`, both copied from the
manifest, never reconstructed. Courier sweep (`owner` prints
`courier cluster, no clock`) outside a live cert window: no `fetch`/`remote tail` — the user's
paste-backs (`resources/alternate-modes.md` *Courier Mode* step 5).

## Intent routing

| User says | Do |
|---|---|
| run / launch / submit a sweep on SLURM | Launch workflow (`resources/setup.md`) |
| where should this sweep run, nothing submitted yet | `python3 $RX where` with the sizing flags you know; show its table and recommend one row, weighed as in `setup.md` Step 1.2 |
| check experiments / status / are jobs done | this session owns the sweep → Check-in workflow step 1; else run-experiments' `status.md` on the mirror dir |
| resume / supervisor died / laptop rebooted | Check-in workflow step 1 |
| stop / cancel / scancel, or give a sweep up for good | Cancel Mode (`resources/alternate-modes.md`); a sweep given up with nothing left to cancel, or with no access to its cluster → on the user's word, `rx.py registry --forget <mirror>` |
| results / analyze | `rx.py fetch`, then analyse the fetched logs |
| write the report | `resources/report.md` |
| no promptless ssh path, or an `access.operating_mode: courier` cluster (for example a site reached through short-lived ssh certificates) | Courier Mode (`resources/alternate-modes.md`) |

## Launch workflow

1. Work through `resources/setup.md` in order: discovery → sizing → staging → remote gates →
   plan table (Invariant 2).
2. On approval: `push --with-manifest` → `tick` → `start`, at once unless a build job is
   unfinished (setup.md Step 3.8).
3. **Hand off.** Say what the sweep tests, what was submitted and who gets the notes (`rx.py
   owner`'s line, verbatim). Then end the turn. Courier: no `start`/heartbeat — hand off the tick
   one-liner and step 5's down-sync; nothing notifies the user (`resources/alternate-modes.md`
   *Courier Mode* 4–5).

## Check-in workflow — any fresh session, a session a note reached, and the headless `claude -p` run

One event, one pass (`resources/supervision.md` *Check-in contract*). In order:

1. **Who owns the sweep and the clock.** First `rx.py owner --sweep-dir <mirror>` (mirror via
   `rx.py registry` if unnamed). A user
   session (any other session, the owner session a note reached included) acts on the verdict as
   `resources/supervision.md`, *pointer.json & limits* defines it; `claim` is
   `python3 ${CLAUDE_PLUGIN_ROOT}/scripts/sweep_owner.py --sweep-dir <mirror> --claim`. Then `rx.py status`,
   and do what its `next:` line says (a `<breaker>_halt`: also `resources/supervision.md`'s halt
   row; a courier cluster: Courier Mode). Items on an `in flight:` line are with a check-in that
   is running: a user session reports them and ends the turn.
2. **Read before triaging.** `rx.py attention --sweep-dir <mirror>` and the newest `<mirror>/checkins/<stamp>.md`
   (`resources/supervision.md` *Check-in contract (both runners)*).
3. Per open item: a `crashed-*` key → `resources/crash.md`; any other key →
   `resources/supervision.md` § *Parked items the supervisor generates*. Then
   `rx.py resolve --sweep-dir <mirror> --item <key>` **only where the item's instruction says to
   close it** — the CLI's refusals are not the boundary. A user session also takes up
   each entry on `rx.py status`'s `waiting fixes:` line (escalated, its `diagnosis_<exp_id>.md`
   written): `resources/crash.md` *Tier-2+*.
4. A parked `done` → `resources/report.md`, after this run's diagnoses: fill the report's SLOTs, resolve the item.
5. **End the turn.** `check-ins off` on a running sweep (the default in this distribution) is the user's call — report it,
   never turn them on yourself (`rx.py checkin --enable`).

Monitoring never runs a submitting `rx.py tick`; use `status --refresh`. With the clock dead its
counts date from `last_tick_at`: report them as of then. Newer numbers need `resume`, or one `rx.py tick --no-submit` (user
session; headless: only the pull its halt item names). Mirror missing → the remote is canonical: `rx.py register` a new mirror at the same
`remote_log_dir`, then `resume`.
