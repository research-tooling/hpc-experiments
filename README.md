# hpc-experiments

[![CI](https://github.com/research-tooling/hpc-experiments/actions/workflows/ci.yml/badge.svg)](https://github.com/research-tooling/hpc-experiments/actions/workflows/ci.yml)

Claude Code skills and a small supervisor process for running ML experiment sweeps on SLURM
clusters and GPU workstations. You ask Claude to launch a sweep and approve its plan. From then on
a supervisor process on your own machine watches the sweep: it submits tasks, requeues transient
failures and applies scripted fixes by itself, and it calls the model only when something needs
judgment.

This is the setup its authors use for their own research, published as a reference
implementation and provided as is. It submits jobs that spend your allocation, so read
[docs/usage.md](docs/usage.md#what-it-does-on-your-cluster) and [SECURITY.md](SECURITY.md) before
you use it. For a read-only view of the same clusters, see the companion tool
[hpc-compute](https://github.com/research-tooling/hpc-compute).

> [!IMPORTANT]
> **Check your site's rules first.** HPC centers differ on coding agents: some have no rule, some
> allow supervised use from your own machine, and some forbid agents on login nodes or any agent
> that submits jobs by itself. The cluster files describe how the authors use these machines. The
> sites have not endorsed them. Read your site's acceptable-use policy or ask its support before the
> first sweep.

![An example session: Claude picks a cluster, launches a six-task job array after the user approves the plan, and reports what the supervisor and the check-ins did](docs/img/demo.svg)

A real Claude Code session, replayed. The user asks to test their cluster pipeline before the real runs,
approves the plan and later asks how it went; they type no command. Claude picks MeluXina from the cluster
table, runs the launch checks and submits a six-task job array. The supervisor resubmits a preempted task on
its own. Two headless check-ins report the run that diverged and write the report; when their notes arrive
in the session, Claude diagnoses the divergence. The cluster is simulated on a laptop (its preemption is injected), the fleet is invented, and
tool output is cut to four lines.

## How it works

A *sweep* is a set of training runs launched together, for example a grid over learning rates and
seeds; a *task* is one run of it. Waiting for a queue is a poor use of a Claude Code session: polling
costs a model turn every few minutes and stops when the session ends, and most events in a sweep
(a preempted job, a failed node, a full queue) need no judgment. The work is therefore split by who
can do it:

| Who | Does what |
|---|---|
| Scripts on the cluster (`slurm_tick.py`, a few seconds per pass) | submit pending tasks, reconcile `squeue` and `sacct`, mark finished tasks, flag anomalies |
| The supervisor on your machine (one process per sweep) | run that pass every five minutes over ssh, requeue preempted and node-failed tasks within a budget, apply scripted fixes for known crash types, halt the sweep when failures pile up |
| Files in the sweep folder (`attention/`) | hold every *parked item*, a finding that needs judgment, until someone closes it, so a killed process never loses one |
| The model | only the parked items: diagnose a traceback, decide whether a guarded fix applies, write the final report |
| You | approve the launch plan, anything that changes what an experiment measures, and every cancellation |

```mermaid
flowchart LR
  subgraph you[Your machine]
    S[Supervisor<br/>one process per sweep]
    A[(attention/<br/>parked items)]
    C[Headless check-in<br/>optional, off by default]
    U[Your Claude Code session]
  end
  subgraph cluster[Cluster login node]
    T[slurm_tick.py<br/>one short pass]
    Q[SLURM]
  end
  S -- "ssh, a few seconds, every 5 min" --> T
  T -- "sbatch, squeue, sacct" --> Q
  T -- "one status line" --> S
  S -- "scripted fix" --> T
  S -- "needs judgment" --> A
  A -. "only with check-ins on" .-> C
  C -- "note" --> U
  A -- "you ask: check the sweep" --> U
  U -- "rx.py verbs" --> S
```

[docs/usage.md](docs/usage.md) walks through a sweep from request to shutdown, and
[docs/architecture.md](docs/architecture.md) describes each part.

## What it will and will not do

- **No task of a sweep is submitted before you approve a plan table.** Before the plan is shown,
  the launch is checked against the site's quota tool, an `sbatch --test-only` dry run, and whether
  the cluster has the code you tested. Going over quota or launching with unsynced code needs a
  literal override word, not a "yes". The first time you use a cluster, a self-test submits four
  short jobs (each cluster file states their cost; about 0.01 node-hours on one site) before the plan.
- **Only short ssh calls.** Every remote action is one non-interactive `ssh` call, and nothing keeps
  running on the login node. The one long call is the environment build on a cluster whose file sets
  `env_build: login`: a `uv sync` in the foreground, stopped on the cluster after 30 minutes.
- **Resubmission is limited to transient failures.** A preempted task is resubmitted up to three
  times; after a node failure it is resubmitted once, and once more with that node excluded. A
  scripted fix for a known crash type never changes a hyperparameter, partition or account.
- **Cancelling needs you.** Only the sweep's own jobs are cancelled, and only when you ask.
- **Model runs without you are off by default.** A *headless check-in* is one bounded `claude -p` run
  that the supervisor can start for a parked item. You switch it on per sweep, and a guard hook
  confines what it may do ([SECURITY.md](SECURITY.md)).

## Install

Requirements: Linux, Python 3.11 or newer, `git`, `ssh` and `rsync` on your machine (and PyYAML
there to run every test); `PyYAML` and
`flock` on the cluster's login node, and a git clone of your project there that tracks the same
remote; `nvidia-smi` for local sweeps; an ssh alias for each cluster
that logs in without a prompt; and [Claude Code](https://code.claude.com/docs) (tested with
2.1.334).

Clone the repository into the skills folder of your Claude Code configuration:

```sh
git clone https://github.com/research-tooling/hpc-experiments ~/.claude/skills/hpc-experiments
```

Claude Code loads it in place at the start of every session (`claude plugin list` shows
`hpc-experiments@skills-dir` as loaded), and the skills are available as
`/hpc-experiments:slurm-experiments` and `/hpc-experiments:run-experiments`. Update with
`git pull --rebase --autostash`, which keeps your edits to the cluster files. Do not use
`claude plugin install`: it copies the plugin into a versioned cache folder, which breaks the
absolute paths the supervisor holds and loses your cluster files on an update.

## Quick start

**On a SLURM cluster:**

1. Open your site's file in `skills/slurm-experiments/resources/clusters/`, fill in the `YOUR-...`
   placeholders that its first comment lists, and define the ssh alias it names in `ssh_host`.
   Files for seven SLURM clusters at five European HPC centers ship with the repository, and
   `TEMPLATE.yaml.example` describes every field for any other site (a site whose quota tool has
   no parser in `skills/slurm-experiments/scripts/lib.sh` needs one added there).
2. Check the connection:
   `python3 ~/.claude/skills/hpc-experiments/scripts/rx.py transport-check --cluster <name> --ssh-host <alias>`.
3. In Claude Code, from your project: "run the sweep in `configs/ppo/` on `<name>`", or leave out
   the cluster and choose from the table Claude shows. Approve the plan table when it is right.
4. Later, ask "check the sweep".

**On a local GPU workstation:** "run the sweep in `configs/ppo/` on GPUs 0 and 1", then "check the
sweep".

## Repository layout

- `skills/slurm-experiments/`: the SLURM skill, with its sbatch templates, cluster-side scripts and
  cluster files.
- `skills/run-experiments/`: the same workflow for local GPUs.
- `scripts/rx.py` and `scripts/rx/`: the supervisor, its SLURM and local backends, the table of
  scripted fixes, the check-in wrapper and its guard.
- `hooks/` and `scripts/hooks/`: two Claude Code session hooks ([SECURITY.md](SECURITY.md#session-hooks)).
- `scripts/sweep_owner.py`: which Claude Code session owns a sweep; `scripts/detach.sh`: starts a
  process that outlives the session.
- `docs/`: [usage](docs/usage.md) and [architecture](docs/architecture.md).

## Tests

```sh
bash scripts/rx/tests/run_all.sh
```

The suites replace ssh, the GPU and the `claude` binary by stubs, so they need no cluster and make
no model call. They take a few minutes and print one line per suite at the end. The checks of the
cluster-side scripts need PyYAML for the `python3` on your PATH (`pip install pyyaml`); without it
they are skipped. CI runs everything on Python 3.11, 3.12 and 3.13.

## Limits

- It is built around the authors' workflow: Python projects with a `uv` environment, one command per
  task, logs on a shared filesystem. Other setups may need changes to the templates.
- Headless check-ins were tested with a Claude subscription login only.
- Linux only. The cluster files describe the sites as the authors found them; sites change.

## License

MIT, see [LICENSE](LICENSE).
