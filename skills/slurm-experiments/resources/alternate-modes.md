# Alternate modes — Cancel, Courier

---

## Cancel Mode

`scancel` is irreversible: confirm explicitly, however specific the request.

**Never `scancel` by metric.** Pruning underperformers is a kill rule pre-registered before launch
and applied at a round boundary (a staged search, one sweep per round), never a mid-array judgment of
yours or a check-in's (Invariant 12). When the user asks for it, say that the runs left over
become a selected sample, then go on to the gate below.

**Stop the clock only** (the jobs keep running) → step 0 alone; tell the user that nothing
ticks, requeues or reports until `rx.py resume`.

**Whole sweep:**

0. `python3 $RX stop --sweep-dir <mirror>` — stops the supervisor (SLURM jobs untouched) so no tick
   races the cancellation.
1. `python3 $RX fetch --sweep-dir <mirror> --what manifest`; list entries `queued`/`running`, and count those still
   `pending` (the finalizing tick cancels them) and `crashed` (closed at step 6).
2. Confirmation gate: a table of the queued/running entries (experiment, JobID, SLURM state,
   node), headed by the active + manifest-pending counts, then ask for a yes. A reply that
   plainly confirms cancelling exactly the jobs shown counts ("yes", "ok, do it"); one that
   hedges, asks something, adds a condition or names other jobs does not, and nothing is
   cancelled (step 3).
3. No confirmation → undo step 0 unless it printed `no supervisor running` or
   `sweep_status=halted`: `python3 $RX resume --sweep-dir <mirror>`, and say the clock is back. Once the user has
   declined, never end the turn on a `stopped` sweep.
4. On the confirmation: `python3 $RX stop --sweep-dir <mirror> --cancel`, which cancels every active
   job and then runs one finalizing tick.
5. `CANCEL finalizing_tick=missing`, or a non-zero exit with no `CANCEL` line → the
   cancel did not finish: re-run step 4 (idempotent; over ~50 active elements can need a second
   run).
6. Close out — the cluster is the verdict, not the tools' lines: `python3 $RX stop --sweep-dir
   <mirror> --close-out`, then the step its `CLOSEOUT` line names. `stray-jobs` → the jobids under
   `stray=` belong to no queued or running entry and were not in the table the user confirmed:
   *Single job* step 2's gate for them, its step 3 burst per jobid, then this step. The same
   verdict twice in a row with the same `listed=`, `pending=`,
   `open=`, `stray=` and `reason=` → report it and stop.
   Report "cancelled" only on `verdict=clean`, and say those rows read `escalated`/`failed`, not
   `cancelled`.

**Single job** ("kill exp_003" — the sweep keeps running):

1. `python3 $RX fetch --sweep-dir <mirror> --what manifest` and read the entry. `queued`/`running` → its jobid is
   `<slurm_array_jobid>_<slurm_array_taskid>`, or `slurm_jobid` when `slurm_array_jobid` is null —
   a bare array jobid cancels every element. `pending` → no job exists: `python3 $RX edit fail
   --sweep-dir <mirror> --id E --fix "cancelled by user"`. Terminal → say so, change nothing.
2. The confirmation table for that one row, and the same gate.
3. One burst — `ssh <alias> 'cd <root> && bash <log_dir>/runner/scripts/cancel.sh --manifest
   <log_dir>/manifest.json --jobid <jid>'` (a raw-host pointer needs `-p <ssh_port>`).
   `FINALIZED=<jid>` → closed. Otherwise the next tick closes a running one off sacct (a
   `halted`/`stopped` sweep: run one `python3 $RX tick --no-submit --sweep-dir <mirror>`).

Cancel Mode never resubmits, never crosses sweep boundaries, and never glob-cancels.

---

## Courier Mode — no supervisor, transport by hand

**A live certificate makes you the transport.** On a cert-gated cluster whose cert (read locally)
covers the launch work with ≥1 h to spare (our default, not a site limit), run every burst of `setup.md` and steps
2–5 yourself, first tick(s) via `rx.py tick` and step 5's reads via `rx.py fetch` included; step
4's handover still applies, and between cert windows nobody ticks. Otherwise (no cert, a lapsed
one, or `Permission denied (publickey)`: the cert lapsed) state advances only through the paste
lines of steps 1–5.

1. **Stage locally** as in `setup.md` Phases 1–3.3. Without a live cert, skip `transport-check`;
   every other agent-run ssh burst of Phases 1–2 becomes a one-liner the user runs and pastes
   back; for the code-sync probe, `rx.py code-sync --print-probe` prints the line and `--parse-probe
   <file>` reads the pasted output. Create the mirror with plain `rx.py register` (nothing ssh's).
2. **Hand over the up-sync** (placeholders resolved; bash syntax):

   ```bash
   LOG=<remote_project_root>/logs/<ts>_<name>
   S=<plugin>/skills/slurm-experiments
   ssh <host> "mkdir -p $LOG/runner/scripts $LOG/runner/resources/clusters $LOG/sbatch"
   rsync -az $S/scripts/{lib.sh,slurm_tick.py,submit.sh,inspect.sh,quota.sh,dry_run.sh,cancel.sh,manifest_helper.py,selftest.sh} <host>:$LOG/runner/scripts/
   rsync -az $S/resources/clusters/<cluster>.yaml <host>:$LOG/runner/resources/clusters/
   rsync -az <mirror>/stage/sbatch/ <host>:$LOG/sbatch/
   ```

3. **Gates:** `setup.md` Step 3.6's `dry_run.sh` / `quota.sh` one-liners and disk gate;
   decode the KEY=VALUE output and present the plan table as usual.
4. **On approval — manifest once, then the tick one-liner** (the user's clock now). An unfinished
   env-build job holds the tick line (`setup.md` Step 3.8). Hand the line over with `$LOG` expanded.

   ```bash
   rsync -az <mirror>/stage/manifest.json <host>:$LOG/manifest.json
   mv <mirror>/stage/manifest.json <mirror>/stage/manifest.pushed.json
   ssh <host> "cd <remote_project_root> && flock -w 30 -E 75 $LOG/tick.lock python3 $LOG/runner/scripts/slurm_tick.py --manifest $LOG/manifest.json"
   ```

   The user re-runs the ssh line for progress and pastes the `TICK …` output back. Parse it as
   the supervisor would (`crash.md`, after step 5's err scan; the other lines per `python3 $RX
   triage-table --backend slurm`), with helper one-liners for the user, step 5's
   `requeue-verbatim` line included: no supervisor requeues here. After a tick that submitted or
   crashed something: step 5's manifest line.
5. **Down-sync & remote reads — the mode's only path back.** Every rule that says "the fetched
   manifest", "`fix_log.json`", or "one remote tail" reads these copies instead. Hand the user the
   lines they need, `$LOG` expanded, remote globs quoted:

   ```bash
   rsync -az "<host>:$LOG/manifest.json" <mirror>/remote_manifest.json    # after a submitting or crashing tick
   rsync -az "<host>:$LOG/fix_log.json" <mirror>/fix_log.json             # fixes + status edits
   rsync -az --include='*.out' --include='*.err' --exclude='*' "<host>:$LOG/" <mirror>/logs/   # report, metric analysis
   rsync -az "<host>:$LOG/wandb" <mirror>/fetched/                        # internet.compute: false
   ssh <host> 'grep -m1 -aE "Falling back to cpu|CUDA_ERROR_UNKNOWN|Unable to initialize backend .cuda." <err>; tail -n 50 <err>'   # err scan; <err> = the entry's err, else log, from remote_manifest.json
   ssh <host> "cd <remote_project_root> && bash $LOG/runner/scripts/quota.sh --cluster <c> --account <a> --estimate-node-hours 0"   # closing quota
   ssh <host> "cd <remote_project_root> && python3 $LOG/runner/scripts/manifest_helper.py requeue-verbatim --manifest $LOG/manifest.json --id <E> --reason <node_fail|preempted>"   # the supervisor's requeue, by hand
   ```

Status in this mode = the last pasted TICK line, or with none pasted in this session the newest
`<mirror>/remote_manifest.json` and its mtime; say which in check-in answers.
