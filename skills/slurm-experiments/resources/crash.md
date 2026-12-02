# Crash & escalation — triaging parked `crashed-*` items

Act on a crash item once per `(id, attempt)`.

**Re-read before acting** (the rail: the run-experiments skill's `crash.md` *Arbitration*): the
item gone from `rx.py attention`, or the entry no longer `crashed` in `<mirror>/remote_manifest.json`
after `rx.py fetch --what manifest` → another responder took it: report it, change nothing. An R1
item, or an R4 item whose `triage.acted` records the escalation, is the exception: the supervisor
escalated its entry before parking it, so `escalated` is expected — R1 → *Tier-2+*, R4 → describe
it; then `rx.py edit escalate` closes the item. Otherwise now `cancelled`/`failed`/`escalated` → say which,
leave the item parked for a user session. A headless check-in never `reset`s an `escalated` entry.

---

## Tier-1 fix flow (audit trail, Invariant 4)

1. Author `<mirror>/stage/sbatch/<exp_id>__attempt<N+1>.sh` (`assets/single-task.sbatch.template`;
   a packed or co-located entry retries only its failed runs instead — `sbatch-templates.md` →
   *Retrying part of an entry*; `{LOG_DIR}` absolute remote; `N` = the item's `attempt`),
   filling the template's `#SBATCH` values and env lines from the entry's submitted sbatch (local copy:
   `<mirror>/stage/sbatch/<basename of submission_script_path>`); change only what the row names.
2. `python3 $RX push --sweep-dir <mirror>` → lands in `<log_dir>/sbatch/`.
3. Land it (the helper appends `fix_log.json` itself — never by hand):

   ```
   python3 <plugin>/scripts/rx.py edit reset --sweep-dir <mirror> --id <exp_id> \
       --sbatch <log_dir>/sbatch/<exp_id>__attempt<N+1>.sh \
       --error-type <reason> --fix "<one-line description>"
   ```

## Tier-1 table (match the item's `reason`)

`python3 $RX triage-table --backend slurm` prints the table. What the printed rows leave out:

- **`tyro`.** A preemptible sweep with `code_drift` open, or a flag that is valid at `git_hash` →
  the checkout moved under a requeue: a user session restores the code (the printed
  `resume_mismatch` row), no command edit.
- **`preempted`, `node_fail`.** Within the auto-requeue budget (a preemptible sweep has none)
  the supervisor requeues the entry verbatim before
  anything is parked; where no supervisor runs, that requeue is `alternate-modes.md` *Courier
  Mode* step 5's `requeue-verbatim` line. The printed rows apply once the budget is spent.
- **`submit_timeout`.** The submission state is unknown and sbatch is not idempotent: reconcile,
  never resubmit. `python3 $RX remote squeue --sweep-dir <mirror>` → one job whose name holds the
  entry's id: `rx.py edit adopt --id <exp_id> --jobid <jid>`; none, and no job with this sbatch's job
  name queued: `reset` with the unchanged `--sbatch` path, `--error-type submit_timeout`. Jobs with the
  sbatch's job name queued but none named for the entry (every array element), or two named for it:
  a user session matches squeue's array job ids against the remote manifest's, then `adopt
  --array-jobid <a> --taskid <t>` or `reset`; a headless check-in leaves the item open and says so.
- **`timeout`.** Dead-GPU shape or node → *Dead GPU node* below; its steps don't count here. A
  `preemptible: true` cell → `reset` onto its unchanged sbatch. A no-resume cell gets one
  `--time` increase, B = 1.3 × A × total steps ÷ the lowest last-logged step in the sbatch's
  timed-out items' `out_tail`; array cells share one new sbatch (*Bulk re-point* step 1), each
  `reset` onto it with `--fix "--time A→B"`; a sibling already holds that fix (`fix_log.json`) →
  `reset` onto its sbatch. Escalate when B is outside
  1–2× A, exceeds the walltime-fit cap (`setup.md` Step 2.4), either step count is unknown, the
  manifest sets `quota_override`, or the entry already sits on a `--time`-increased sbatch. Its
  not-yet-started cells: *Bulk re-point*, user session.

**Safety rails:** ≤3 retries per experiment per error class, counted from the fetched manifest's `attempts[]` (what each tried: `fix_log.json`) — the rest: the `run-experiments` skill's `crash.md`, *Safety rails*.

## Clustered failures = shared cause

- **Dead GPU node** (shapes and tell: the printed `dead_gpu` row). Fix: (1) Tier-1 flow, a new
  attempt appending `<badnode>` to the sbatch's `--exclude`
  → `reset`; (2) protect the live array's queued tasks —
  `ssh <alias> 'scontrol update jobid=<arrayjob> ExcNodeList=<existing>,<badnode>'`;
  (3) user session: add it to the list the sweep reads (`default_exclude`; preemptible:
  `preemption.exclude`), tagged `dead-GPU` and dated. An exclude leaving no usable node → none of
  these; escalate to the user.

## Bulk re-point onto a corrected sbatch

1. Author the corrected sbatch from the **submitted** file — directives only (plus the `oom`
   row's `{ENV_LINES}` cap); `TASK_COMMANDS` (packed template: every `TASK_COMMANDS_<i>` array)
   byte-identical, since resubmission is by array index. Its `--array` `%MAX` is the
   `REPOINT_MAX` that `python3 $RX remote throttle --sweep-dir <mirror>` prints (`none`: no `%`).
   `rx.py push`.
2. `ssh <alias> 'scancel --state=PENDING <arrayjobid>'` — never a computed `_[range]`.
3. First `python3 $RX remote squeue --sweep-dir <mirror>`: an element
   still listed started after step 2 (the manifest lags a tick) — leave it. Per other entry with `status == queued` or `pending` and the old `submission_script_path`:
   `rx.py edit escalate --id E --fix "re-point"`, then `rx.py edit reset --id E --sbatch <new>`.

## Concurrency after a repair

The approved cap (setup.md Step 2.2) is per-array, so a repair's arrays and single-task requeues
add to it. After the tick that submits a repair, and again as stragglers drain: `python3 $RX
remote throttle --sweep-dir <mirror>`. A user session runs each `scontrol
update …` line it prints (`ssh <alias> '<line>'`), a headless check-in copies them into its note.
`--cap N` only when the user approved another cap than the sbatch files' `%MAX`.

## Tier-2+ — escalate

The tier boundary, the diagnosis and who applies the fix: the `run-experiments` skill's
`crash.md`, *Escalation (Tier-2+)* and *Diagnosis*. Traceback paths are remote, at the attempt's
`git_head`: read frames at that commit (`git -C <root> show <git_head>:<file>`). An R1 item's
write-up, headed `log=<remote log> attempt=<N> code=<git_head>`, is saved to
`<mirror>/diagnosis_<exp_id>.md` before the escalate (an R2 escalation needs none):

```
python3 <plugin>/scripts/rx.py edit escalate --sweep-dir <mirror> --id <exp_id> --fix "<symptom>"
```

**Bringing an applied fix to this sweep (a user session).** The fix can reach the sweep only
while the local checkout is still at the manifest's `git_hash`, with no local round running from
it: commit there, so it sits directly on the sweep's code. While the sweep has jobs in squeue
the sync is the user's decision, since it moves code under the queued jobs and cancels the
running ones the bug affects: ask, naming those running jobs with the GPU-h they have used, and
the queued tasks that will start into the bug while the question is open. Then
`rx.py code-sync … --allow-sweep <remote log dir>`; each reset's `--fix` names the new
`REMOTE_HEAD`, which its pending cells also run. Per affected entry: `queued`/`running` → cancel
first (`ssh <alias> 'cd <root> && bash <log_dir>/runner/scripts/cancel.sh --manifest
<log_dir>/manifest.json --jobid <jid>'`), then a
new attempt via the Tier-1 flow.

No sync for a preemptible sweep (Invariant 15), on `blocked`, or from a checkout that has moved
past `git_hash`: publish the commit without touching the cluster checkout (`rx.py code-sync
--local-root <project>`), and the affected cells rerun as a new sweep from a separate clone,
under the Launch workflow's rerun rule (`setup.md` Step 1.6) and plan gate; their entries here
stay `escalated`. The same after a no, unless the sweep's jobs have ended by then. Where the
`run-experiments` file ends in `failed`, that is `rx.py edit fail --sweep-dir <mirror> --id E
--fix "<why>"` from a user session.
