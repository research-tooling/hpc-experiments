---
name: run-experiments
description: >-
  Launch, monitor, and tune ML/RL experiments on the local machine or workstation
  GPU — discovers configs and entry points, checks GPU availability, presents an
  execution plan, launches with logging, auto-fixes mechanical failures (OOM,
  CUDA errors), and reports when runs finish.
when_to_use: >-
  Use when runs need to be started, resumed, or tuned: "run experiments", "start
  training", "launch runs", "schedule runs", "run sweep", "resume the sweep",
  "tune the learning rate" — one round of cells, grid or sampled, however many.
  Cluster submission belongs to slurm-experiments. Also a pure status ask on
  either runner ("are experiments done", "experiment status", "check the
  sweep", "is training still running", "how are experiments").
user-invocable: true
argument-hint: "run configs/ppo/, tune learning rate, check experiment status"
---

# Run Experiments

$ARGUMENTS

## Routing

- Launch/run/start, or tune a hyperparameter → **Run Mode**, fresh: `resources/setup.md`.
- Stop/cancel/kill, with or without a log dir → *Stopping a sweep* (`resources/alternate-modes.md`).
- Continue/resume, or the argument is an existing `logs/.../` directory → **Run Mode**, resume (`resources/launch.md` Phase 0; skip `setup.md`).
- Status/monitor/done/results, local or SLURM → `resources/status.md`.
- The argument string starts with "headless check-in" → the **Check-in workflow** below, never Run Mode.

## Critical Rules

Other files cite these numbers, so they stay fixed; a gap is a retired rule.

1. **Confirmation gate**: present the plan table and wait for explicit approval before launching the sweep; the calibration run (`resources/setup.md` Phase 2) is the one launch before the gate.
2. **Experiment isolation**: an edit to a file that a running process still reads (a config or data file, a module it imports later) waits until those runs finish; an edit to a command line, or to code the running processes loaded at start, applies at once. A running experiment the fix is relevant to restarts only on the user's yes (`resources/crash.md`, *Applying the fix*).
5. **Monitoring**: Once created, the manifest and `fix_log.json` are written only by `rx.py` verbs and `sweep_owner.py` (both in `${CLAUDE_PLUGIN_ROOT}/scripts/`, which the resource files write as `<plugin>/scripts/`), which take `tick.lock`: never by the Edit tool or a heredoc, which race the supervisor's pass. The one exception is a manifest `rx.py` cannot load (it no longer parses, or names no `gpus`): while no supervisor is alive, a user session repairs the JSON by hand, never replacing it with a new one, then runs `rx.py resume`. Never delete `tick.lock`.
11. **GPU placement**: select GPUs only through `CUDA_VISIBLE_DEVICES`, which `launch.sh` sets from the chosen GPU. A script-level `--gpu`/`--device` flag overrides it and silently lands runs on the wrong GPU: it must be removed from the script.
12. **Liveness is a multi-signal verdict**: `scripts/check.sh --match <token> --log <log> --gpu <gpu>` rules alive/dead/contradictory from the token-matched process, GPU memory and log mtime. Never mark an experiment terminal on a lone `ps -p`/`kill -0`: that marks live runs dead and the relaunch collides with them. Log content is progress only.

---

## Run Mode

**Hand off** — the supervisor takes the clock and the turn ends (step numbers are cited elsewhere and stay fixed):

1. Start the supervisor, alone in its own foreground Bash call, never `run_in_background`:
   ```bash
   python3 ${CLAUDE_PLUGIN_ROOT}/scripts/rx.py start --sweep-dir <abs log dir>
   ```
3. Tell the user what is running (the counts of `rx.py status --sweep-dir <log dir>`) and what it tests, when it should finish, and who hears about a crash or the end (`rx.py owner`'s responder line). A missing link leads the message: a responder other than `here` (`name=none`: this session has no name, and `/rename` repairs it), a supervisor that `rx.py status` does not show `alive=yes`, check-ins off (the default in this distribution, or the user's opt-out: name it, never turn them on yourself), `stall_autokill` not set (name it; at hand-off it is a flag, not an edit).

Then end the turn.

## Check-in workflow

`python3 ${CLAUDE_PLUGIN_ROOT}/scripts/rx.py attention --sweep-dir <logdir>` lists the open items. Do those items and what step 1's `next:` line
says, and nothing else; a user session adds step 5's diagnosed fixes.

1. **Who owns the sweep and the clock.** A user session settles the sweep first (`resources/launch.md` Phase 0 step 4).
   Then `rx.py status --sweep-dir <logdir>`, and do what its `next:` line says.
2. **Read before triaging**: the item, `rx.py status` (last tick line, last check-in),
   `<logdir>/checkins.jsonl` and the newest note under `<logdir>/checkins/`.
3. **Do each item by its kind and guard**; a crash item → read `resources/crash.md` first. `R1`: a headless run root-causes at most one R1 item itself
   (`resources/crash.md`, *Diagnosis*) and describes the rest, leaving their items open for a user session: no later headless run is handed them.
4. **Close what you finished.**
   - a `crashed` item you acted on → `rx.py edit escalate|fail|reset --sweep-dir <logdir> --id <exp>
     [--fix "…"]`, which closes its `crashed-<exp>-*` items itself.
   - `done`, or another item handed to you whose question does not say to leave it open → `python3
     ${CLAUDE_PLUGIN_ROOT}/scripts/rx.py resolve --sweep-dir <logdir> --item <KEY>`, after the report
     (`resources/report.md`).
5. **Diagnosed fixes, then deliver and end the turn.** A user session first takes up each entry
   on `rx.py status`'s `waiting fixes:` line (escalated, its `diagnosis_<id>.md` written):
   `resources/crash.md`, *Escalation (Tier-2+)*.
   A session a note reached checks
   with `rx.py attention` that the items the note reports closed are gone.

## Check-in bounds

**Never**: kill any process (report the PID in the note), source edits or `git push`, new
experiments, *Stopping a sweep* (`rx.py stop`), or a question — nobody answers. Writes stay
under `<logdir>`, by Edit or through Bash.
