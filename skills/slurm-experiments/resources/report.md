# Final report

`<mirror>/report.md` is the report and the only copy. Code writes it (`rx/slurm_report.py`):
every number comes from a fresh fetch of the manifest and `fix_log.json`, and what needs judgment
is left as `<!-- SLOT: … -->` comments.

- **`report.md` with a SLOT left** → fill each (*Rules for filling the template*).
- **No `report.md`** (the supervisor's fetch failed, or it never reached `done`) →
  `python3 $RX report --sweep-dir <mirror> --save`. Exit 1: a fetch failed: put the error verbatim in the note, never a report built from mirror
  state or memory. Exit 3 names
  entries still `pending`/`queued`/`running`/`crashed`: don't finalize, re-run the Check-in
  workflow (headless: name those entries in the note, leave `done` open, stop).
- **`report.md` with no SLOT left** is finished: leave it alone and point the note at it.

**Budget lines, quota-bound clusters.** They need one closing quota read, a user session's:
`python3 $RX report --sweep-dir <mirror> --closing-quota --save` fills the lines that read `not
read (…)` and changes nothing else. A headless check-in leaves them as they are and names that
command in its note as the user session's step. When another
sweep ran on the account between launch and that read, add "approximate: another sweep ran on
<account>" to the Budget share line: the code cannot know it.

Courier sweep outside a live cert window (`resources/alternate-modes.md` *Courier Mode*): the
user's step-5 rsynced copies stand in for both fetches, and their pasted `quota.sh` output for
the closing read (`--quota-file <file>`).

---

## Rules for filling the template

**Fill rule — every slot, one source.** A SLOT's input comes from the fetched manifest,
`fix_log.json`, a `diagnosis_<id>.md`, or the one read the SLOT names — nothing else. Not on
file → "not recorded". Never estimate a number, and never infer a cause from an item's `reason`
field.

- Replace each SLOT by its text and change no other line, the Budget share label above
  excepted: a number that looks wrong is reported in the note with its source, not corrected in
  the file.

## Save & close out

An offline cluster (`internet.compute: false`), user session: `python3 $RX fetch --sweep-dir <mirror> --what path
--path <log_dir>/wandb`, then `wandb sync <mirror>/fetched/wandb/offline-run-*` from this machine.

3. User session, when cell commands carry `--resume_checkpoint_minutes`, clean up the `resume/`
   dirs that `failed` and `cancelled` entries left: one path per distinct run dir across an entry's attempts, each built from that
   attempt's sbatch command (its task slot; the manifest `command` is the push-time one) and chdir
   (`setup.md` Step 3.1), never a glob or a guess. Run dir unknown, or the entry can still be reset
   (`crashed`, `escalated`) → skip and name it. Read `du -sh` of the list before deleting. The
   fetched manifest's `cleanup_resume`: `true` (the approved plan's Cleanup row) is the yes —
   delete, then append the paths, sizes and total to `<mirror>/report.md` and print them; `false`
   → delete nothing, list the paths there; null/absent → show the list, saying deleting ends a
   `failed`/`cancelled` entry's escalate-then-reset revival (`crash.md`), and delete only on a yes
   to it — an earlier "clean up" is not one. Never final/best checkpoints or logs unless the user names them; a
   `resume/` inside the remote log dir is deletable, the dir itself never. Headless: a note line
   only. Then `python3 $RX resolve --sweep-dir <mirror> --item done`. A user resolve without a report is
   recorded as `report=absent`.
4. Close out per the `run-experiments` skill's `report.md`, *Close-out (both runners)*. Here the
   ledger rows come from the Results table's Run times and the task command's step count,
   skipping entries with `restarts` > 0 (their Run includes restores and replayed steps) and, on a
   preemptible sweep, entries with more than one attempt carrying a `slurm_jobid` (a later attempt
   resumed; `restarts` counts only SLURM requeues); "never
   delete" covers the mirror and the remote log dir.
