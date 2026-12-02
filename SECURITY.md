# Security and safety notes

This software acts on your behalf on shared machines and, if you switch on check-ins, can start
model runs. This page says what it can do and where its protections end.

## What can spend your allocation

- **Submitting jobs.** Every task of a sweep is submitted only after you approve a plan table in a
  Claude Code session. Two kinds of job can come before the plan without a separate question: the
  first time you use a cluster, the SLURM skill's self-test submits four short jobs (each cluster file
  states their cost; about 0.01 node-hours on one site) and cancels one of them; and with `env_strategy: uv` in the cluster file, one CPU-only
  job builds the project's environment, which the plan table then lists with its cost. Where the
  cluster file sets `env_build: login` (the shipped Deucalion and Meluxina recipes), that build is
  one `uv sync` in the foreground of an ssh call to the login node instead, stopped on the cluster after 30 minutes. After approval the supervisor submits the approved tasks, resubmits a preempted task
  up to three times and resubmits a node failure once (a second node failure once more, with that
  node excluded).
- **Scripted fixes.** The triage table (`python3 scripts/rx.py triage-table`) lists every fix the
  supervisor may apply without a model. On SLURM each is a new attempt of the task: with `--mem`
  raised by half after the node ran out of memory, with the failed node excluded, or with the same
  sbatch file after a submission timed out. On a local sweep each is a change to the manifest: a
  relaunch, dropping a GPU, a corrected flag spelling, or a wait for free GPU memory. None changes a
  partition, QOS, account or hyperparameter.
- **Fixes by a check-in.** If you switch check-ins on, a check-in may apply a fix from the crash
  table that needs judgment, such as one `--time` increase after a timeout, and resubmit the
  corrected sbatch file. `rx.py` accepts that file only when it equals the task's previous sbatch
  file apart from its `--time`, `--mem` and `--exclude` lines, so the command, account, partition,
  QOS and GPU request stay the ones you approved.
- **The quota gate** is an estimate from the site's own tool. Several sites do not enforce a grant's
  limit in SLURM, so on those the gate is the only brake. Going over it needs the literal word
  `override-quota` from you.
- **Cluster files are code.** A cluster file's `quota_command` runs as written on the cluster, in a
  login shell when `quota_command_shell: true`. Use cluster files from a source you trust.

## Headless check-ins

A check-in is a `claude -p` run started by the supervisor with `--permission-mode dontAsk`. It is
**off by default** in this distribution and is switched on per sweep
(`rx.py checkin --enable --sweep-dir DIR`). Its bounds: 40 turns, 30 minutes, one run at a time per
sweep, at least 10 minutes between runs (a halt starts one at once), 12 runs a day per sweep, 24 a day per machine. The run is
ended with SIGTERM and a grace period. It runs on the sweep's `checkin.model`, `opus` by default,
and has no dollar cap: a run stopped at a cap would have paid for its work and lost its note.

What confines it:

- a per-run settings file that allows `Edit` and `Write` only under the sweep folder, reading only the
  sweep folder, the project and the two skill folders, and running only `rx.py` (spelled as the prompt
  gives it), and denies a list of commands. Anything else a check-in can do only where your own
  `permissions.allow` rules approve it;
- a `PreToolUse` hook (`scripts/rx/checkin_guard.py`) that inspects every Bash command and every
  file-writing tool call (`Edit`, `Write`, `MultiEdit`, `NotebookEdit`): on both backends it denies
  raw `ssh`/`scp`/`sftp`/`rsync`, process-killing verbs (`kill`/`pkill`/`killall`), GPU resets
  (`nvidia-smi -r/--gpu-reset`, `fuser -k`), `git push`, and writes outside the sweep folder or to
  the runner's own state files, to the files a push sends to the cluster (`stage/runner/`,
  `stage/manifest.json`) and to `CLAUDE.md` or `.claude/` files that later sessions would load;
  it also denies the commands that start a process outside the check-in (`tmux`, `screen`,
  `systemd-run`, `crontab`, `at`, `batch`, `nohup`, `setsid`, `disown`, `daemonize`); on SLURM
  sweeps it additionally denies `scancel`, `scontrol`, `manifest_helper.py fail` /
  `rx.py edit fail`, and `override-*`;
- the `rx.py` verbs themselves: inside a check-in they refuse a submitting pass, stopping or
  cancelling a sweep, code sync, resuming a sweep that is not running, toggling check-ins
  (`--enable`/`--disable`), clearing the pause on local launches (`launch_hold`), marking a SLURM
  entry permanently failed, changing the program a task runs (its interpreter, script or module;
  its other flags and their values may change), changing the manifest keys `env`,
  `project_root`, `gpus`, `max_per_gpu` and `stall_autokill`, pushing anything to the cluster but
  new sbatch files (never the runner scripts or the manifest), registering a sweep, installing the
  cron watchdog, reading a remote file outside the sweep's log and project folders, and acting on
  any sweep but the check-in's own. The verbs know they run in a check-in, and for which sweep, from
  an environment variable the wrapper sets, and on Linux also from the same variable in the
  processes above them (the `claude` process and its parents); the guard denies any command that
  names that variable,
  clears the environment (`env -i`, `env -u`, `exec -c`) or starts a process outside the check-in.

Where that protection ends:

- **Your own permission rules still apply.** `dontAsk` runs what your `permissions.allow` rules
  approve. With a broad rule such as `Bash(*)`, the guard hook and the deny list are the only
  barrier for shell commands.
- **The guard matches command strings; it is a heuristic, not a boundary.** It catches `ssh`,
  `scp`, `sftp` and `rsync` typed as a command, also after `&&`, `;`, `|`, `sudo` or `env`. It does
  not catch them when the name is quoted or escaped (`"ssh"`, `s\sh`), handed to another program
  (`xargs ssh`, `find -exec ssh`, `python3 -c`), or run inside `bash -c "..."` or `eval`. The kill
  verbs are matched anywhere in the command, so only an escaped name or another program
  (`xargs`, `python3 -c`) gets past. The same limit applies to the environment variable that makes
  `rx.py` refuse, but on Linux an empty or rebuilt environment no longer lifts a refusal: `rx.py`
  also reads the variable from the processes above it, and a double fork or `setsid` inside the
  check-in stays below `claude`. What remains is asking a process outside the check-in's process
  tree to run the command (`ssh` to localhost, `systemd-run --user`, `at`, a tmux server that was
  already running). Processes a check-in leaves behind are sent SIGTERM when it ends; one that
  ignores SIGTERM survives and is logged. Without `/proc` (for example macOS) the variable in the environment is all there is. A
  check-in inherits your ssh agent and configuration, and `curl` and `wget` are not denied.
- **A check-in starts in the project folder.** `claude -p` loads that project's
  `.claude/settings.json`, its hooks and its `CLAUDE.md` without a trust prompt.
- **Bash file writes are not inspected by the path guard.** The `--allow-dir` and runner-file checks
  inspect `Edit`, `Write`, `MultiEdit`, and `NotebookEdit` only; shell redirections or `python -c`
  writes inside a `Bash` call are not checked by the path guard. Such a write outside the sweep
  folder, for example to `~/.claude/settings.json`, persists into later sessions.
- **The guard fails open.** If the hook itself crashes, the tool call is allowed. It is a
  safeguard against mistakes of the model, not a sandbox against hostile input.
- **Logs are untrusted input.** A check-in reads the tail of job logs. Text in a log could try to
  instruct the model. Keep check-ins off for sweeps that run code you do not trust, and for projects
  whose files you do not trust.

## Session hooks

The plugin registers two hook scripts, in `hooks/hooks.json`. Both first look at the file
`~/.claude/state/sweeps.json`, the list of sweeps registered on this machine. If it is empty, they
exit at once without starting Python. Apart from the session-name update described below, they
never change a sweep, and neither imports or runs a file from the project.

The stop hook (`scripts/hooks/stop_guard.sh`) runs when Claude is about to end a turn. It reads the
registry and the heartbeat of each sweep whose folder is under the current working directory. If a
sweep that this session owns, or that nobody owns, is running with a dead supervisor, it blocks the
stop once and prints the command that restarts the supervisor. A supervisor counts as dead after 5
minutes without a heartbeat on a local sweep, or three poll intervals (15 minutes by default) on
SLURM; the hook does not block while a check-in is running. When the session was renamed, it also
updates the stored session name in the sweep's `manifest.json` or `pointer.json`.

The context hook (`scripts/hooks/resume_context.sh`) runs after a conversation is compacted and when
a session starts by resume, fork or compaction. For the sweeps under the working directory it prints
their state into the session: notes to stay away from sweeps owned by another session, and the claim
command for a sweep that has no owner. It prints nothing when there is nothing to report.

## Credentials

The software stores no credentials. It uses your ssh configuration as it is and never asks for a
password or a one-time code: where a site needs two-factor login, you open the connection and the
tool uses it while it lasts. The supervisor's ssh calls never forward your ssh agent, open no port
forwards and run no `LocalCommand` from your ssh configuration; they use the agent for login only
when a sweep opts in. A failed ssh call is treated
as a transport problem and never retried in a tight loop.

## Reporting a vulnerability

Please do not open a public issue for a security problem. Use GitHub's private vulnerability
reporting on this repository (the Security tab, then "Report a vulnerability"). Include the commit
you installed, what you did and what happened. Reports of anything else go to the
[issue tracker](https://github.com/research-tooling/hpc-experiments/issues).
