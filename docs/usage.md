# Using hpc-experiments

This page covers a sweep from request to shutdown, what the tool does on a cluster, and the
optional headless check-ins. The [README](../README.md) explains what the tool is for, and
[architecture.md](architecture.md) describes how its parts work.

Below, `rx.py` is `python3 ~/.claude/skills/hpc-experiments/scripts/rx.py`, the command-line tool of
the supervisor, and `DIR` is the sweep folder.

## What a sweep looks like

**What you type.** In Claude Code, from your project: "run the sweep in `configs/ppo/` on
`mycluster`". Claude finds the entry point and the configs, sizes the tasks, runs the *launch gates*
(the checks before anything is submitted: the ssh connection, whether the cluster has the code you
tested, an `sbatch --test-only` dry run and a quota estimate) and shows the plan table.

**When you do not name a cluster.** Claude runs `rx.py where`, which prints one row per cluster and
grant: GPU model and memory, time limit, budget left, grant end date, free GPUs, other users and
alerts. It also
marks the rows that cannot take this sweep, for example a time limit shorter than one task or a
grant that ends before the sweep would finish. The table ranks nothing. Claude recommends one row
and you choose. The GPU and time-limit columns come from the cluster files. Budget, grant end, free
GPUs and alerts come from
[hpc-compute](https://github.com/research-tooling/hpc-compute)'s `hpc` command when it is installed; without it
they stay empty, and the quota check before launch still reads the grant. A runner cluster file is
matched to `hpc`'s server by its `ssh_host` alias first and by its name second, so the two tools may
name a cluster differently as long as the ssh alias agrees.

**The plan table.** No task of the sweep is submitted before you approve it; the first time you
use a cluster, a self-test submits four short jobs first. For a SLURM sweep the skill
(`skills/slurm-experiments/resources/setup.md`, Step 3.7) fills this template:

```markdown
## Plan — <name> (<cluster>)

- Question: <the one variable under test>
- Control: <arm> in this sweep, differs only in <variable> | ... | n/a — <reason>
- Decision: <metric, window, test> · <outcome> → <next step>; <outcome> → <next step>
- Runs: <N> cells = <axes>, in <T> tasks (<k> per GPU)
- Time: ~<expected> per task, walltime <--time> · est. start <EST_START>
- Cost: ~<expected> GPU-h (worst <worst> GPU-h) = up to <p>% of <account>'s remaining budget
- Command (task 0): <root>/.venv/bin/python <root>/run_ppo.py --seed 0 --env bigfish
- <one line per row that is not a plain pass>
- Other checks pass: <names>

Reply **yes** to submit, or describe a change.
```

The first three lines say what the sweep is meant to decide: the variable under test, the run it is
compared with, and the rule that turns the result into a next step. Launch gates that passed
appear only on the `Other checks pass` line. If the quota estimate says the sweep is over budget
or cannot be read, the last line asks for the literal word `override-quota` instead of "yes". If the code on the cluster differs from the code you tested, it asks for `override-drift`. The
`run-experiments` skill shows a shorter table without the cluster rows.

**What appears on disk.** After approval the skill writes a sweep folder and starts the supervisor.
For a local sweep it is `logs/<date>_<name>/` in your project. For a SLURM sweep it is a local mirror
at `experiments/slurm-sweeps/<name>/`; the authoritative manifest and sbatch files live in a log
directory on the cluster. The files in the sweep folder:

| Path | Content |
|---|---|
| `manifest.json` (local) or `pointer.json` (SLURM mirror) | the tasks and their commands; for SLURM, where the sweep lives on the cluster |
| `state.json`, `heartbeat` | the supervisor's state and a timestamp it refreshes every few seconds |
| `events.jsonl`, `supervisor.log` | one line per event; the supervisor's own output |
| `attention/` | one JSON file per parked item |
| `checkins/`, `checkins.jsonl` | notes of headless check-ins, if switched on |
| `stage/`, `remote_manifest.json`, `fix_log.json`, `logs/`, `fetched/` (SLURM) | sbatch files waiting to be pushed (a fix is always a new file) and copies of cluster-side files |
| `report.md` | the final report, written when the sweep is done |


**Checking the sweep.** Say "check the sweep", or run `rx.py status --sweep-dir DIR` (no model is
involved). It prints, in this order: the sweep name, backend and
folder; for SLURM the cluster and remote directory; `sweep_status`, the number of passes and the age of
the last pass; the heartbeat age, the supervisor's process id and whether it is alive; the last status
line from the cluster; the open parked items, one line each with category, severity and age; the last
check-in, if any; and a `next:` line saying what to do. `--json` prints the same facts as JSON, and
`--refresh` first makes one observation: on SLURM a read-only look at the cluster's manifest; on a
local sweep one pass that launches nothing but finalizes runs that have ended (and, with
`stall_autokill` set, stops a confirmed hang).

**Stopping.**

- `rx.py stop --sweep-dir DIR` stops the supervisor only. Running jobs and processes continue.
- `rx.py stop --cancel` (SLURM only) also runs `scancel` on the sweep's own active job IDs. Claude asks
  you first. After a cancel, `--close-out` reads the cluster's state once more and settles the tasks
  whose job no longer exists: a queued task is handed to you for a decision (`escalated`), and a
  crashed one is marked failed.
- `rx.py registry --forget DIR` removes a finished or abandoned sweep from this machine's list of
  sweeps, so the cron watchdog and the session hooks stop reporting it. The folder stays.
- The cron watchdog (`rx.py watchdog-install`, optional) adds one line to your crontab. There is no
  uninstall verb: `rx.py watchdog-install --print` shows the line, and you delete it with `crontab -e`.
- To uninstall the plugin, stop your sweeps, forget them, remove the cron line, and delete
  `~/.claude/skills/hpc-experiments`. The registry and self-test records stay in `~/.claude/state/`
  (`sweeps.json`, the `survey.*` files, `slurm-experiments/`); delete them too for a clean removal.

**Restarting.** When a breaker halts a sweep, its jobs keep running and its parked items stay. Read
them with `rx.py attention --sweep-dir DIR`, fix the cause, then run
`rx.py resume --sweep-dir DIR --acknowledge-halt`. A supervisor that crashed after three failed
passes restarts with `rx.py resume --sweep-dir DIR`.

**Ownership and reports.** The Claude Code session that launched a sweep is its *owner session*.
`rx.py owner --sweep-dir DIR` prints whether the current session owns the sweep, and
`python3 ~/.claude/skills/hpc-experiments/scripts/sweep_owner.py --sweep-dir DIR --claim` makes the current session the owner. Another
session that is asked about the sweep reports on it and leaves it alone. When a SLURM sweep is done,
`rx.py report` fetches fresh data and prints the final report with every number filled in and the
narrative parts left as marked slots for the model; `--save` writes it to `report.md`.

## What it does on your cluster

- **Short ssh calls only.** Every remote action is one non-interactive `ssh` call (`BatchMode=yes`,
  15 s connect timeout). A status pass runs every 300 s by default and may take up to 240 s, as may a helper verb.
  A read-only call such as the quota read is capped at 60 s, a log excerpt at 30 s and an rsync of
  the runner scripts and sbatch files at 600 s (your project code moves by git, below). The one
  longer call is the environment build on a cluster whose file sets `env_build: login`: one
  `uv sync` in the foreground, stopped on the cluster after 30 minutes.
- **Nothing stays running on the login node.** The pass is a short `python3 slurm_tick.py` under
  `flock`. The runner scripts are copied into the sweep's log directory on the cluster. Nothing is
  started with `nohup` or left in the background; the login build above ends with its ssh call.
- **What it submits.** `sbatch` job arrays, after you approve the plan table. The launch is gated on
  a quota estimate, on `sbatch --test-only`, and on the code in the cluster checkout matching the code
  you tested. The last check is the *drift gate*. Going over quota or launching with unsynced code
  needs the literal word `override-quota` or `override-drift`.
- **What it resubmits by itself.** A preempted task up to three times, unchanged. A node failure
  once, unchanged; a second node failure is retried once more with that node excluded. A crash the
  triage table knows (for example an out-of-memory kill with a safe `#SBATCH` fix) gets a new sbatch
  file. Hyperparameters are never changed without you.
- **What it cancels.** Only the sweep's own job IDs, and only when you ask (`rx.py stop --cancel`).
- **Git.** The drift gate pushes your local branch when it is only ahead, fast-forwards your local
  branch when it is only behind (unless a local sweep runs from it), and runs `git pull --ff-only` in
  the cluster checkout. Uncommitted files are reported but do not block. It never stashes, resets,
  rebases or force-pushes.
- **Breakers.** On SLURM sweeps the supervisor halts when at least half of the first wave of tasks
  (capped at 8) crashes, when five tasks crash within ten minutes, or when more than 20 error items
  are open in `attention/`. Only crashes that need judgment count, not tasks that were requeued
  automatically. Repeated ssh failures are treated as a transport problem: nothing is marked as
  crashed because of them, and a warning is parked after six in a row. On local sweeps, launches
  pause after three instant launch failures in a row, and only a session clears that pause; a second
  pause applies while at least three runs have crashed and none has finished, and clears itself.
- **Courier mode.** Some sites issue ssh certificates that last a few hours and need a browser to
  renew, so no supervisor can run. Their recipes mark them with
  `access.operating_mode: courier`. There `rx.py start` and `resume` refuse; Claude
  prepares the sweep and hands you the ssh lines to run while your login is valid.
- **Preemptible sweeps.** With `"preemptible": true` in the manifest, SLURM requeues a preempted job
  itself and the supervisor does not. This needs a `preemption:` block with `requeue: true` in the
  cluster recipe (`TEMPLATE.yaml.example` shows it; no shipped recipe has one), and a trainer that
  accepts `--resume_checkpoint_minutes`.
- **Model runs happen on your machine, never on the cluster.** They are off by default in this
  distribution; see below.

## Headless check-ins (off by default)

A *check-in* is one bounded `claude -p` run that the supervisor starts when a parked item needs
judgment or the sweep is done. Switch it on for a sweep with `rx.py checkin --enable --sweep-dir DIR`.
The run is bounded: 40 turns, 30 minutes, at least 10 minutes between runs (a halt starts one at once), at most 12 a day per
sweep and 24 a day per machine. It runs without permission prompts. It may read the sweep folder, the project and the
plugin's skill folders and run `rx.py`; anything else only where your own permission rules allow it.
It runs inside a guard hook that
confines file writes to the sweep folder and denies, among other things, raw `ssh`, `scancel` and
`git push`. It may apply only the fixes the triage table allows and otherwise
writes a note. [SECURITY.md](../SECURITY.md) lists what the guard does and does not protect.

Without check-ins, parked items wait in `attention/` until you ask Claude to check the sweep.
