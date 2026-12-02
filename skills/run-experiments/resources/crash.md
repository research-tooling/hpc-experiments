# Run-Experiments — Crash & Escalation

The pass fixes only what is mechanical — the rows of `python3 <plugin>/scripts/rx.py
triage-table --backend local`, each logged in `fix_log.json` as `by: "tick"` and closing its own
item — and parks everything else with the guard question it needs answered. Every write is an
`rx.py edit … --sweep-dir <logdir>` verb; `--set` replaces the whole value, so an `env` edit passes the
full dict.

**Arbitration — one responder per item.** Re-read the entry before acting: no longer `crashed`
→ someone took it; one line in the note, no fix, no reset. A `by: "tick"` line in `fix_log.json` is the pass's own act,
not another responder's: an R1 or R4 crash item arrives with its entry already `escalated` by the
pass (the item's `triage.acted`), which is its expected state. Do the item; `rx.py edit escalate`
then closes it.

**From a headless check-in, a rail stops at the note when its next step would kill a process,
free or reset a device, or clear the `launch_hold` latch** — those are user-session actions, and
the sandbox refuses their usual commands. The steps before it stand, the item stays open, and the note
names the PID/GPU and the action needed. Never do the steps after it (a reset without the kill
relaunches on top of the live worker), and never substitute another manifest edit for it.

---

**`CRASHED=<id> attempt=<n> reason=<hint>`** — the run died (status `crashed`). Read `tail -n 20`
of its `log` (`grep -a`: wandb's ANSI/emoji output masks plain grep) and match it against the
printed table: a row's last column is its fix, or the question to answer before one.

A fix is `rx.py edit reset --sweep-dir <logdir> --id <exp> [--command …] --fix "<what changed>"`
(or `drop-gpu`). No matching row, a rail spent (*Safety rails*), or a Tier-2+ failure → escalate
(*Escalation (Tier-2+)*).

**Memory-gated reset (shared GPUs).** Saturated is
under 20 % of the card free, a card nothing can read, or less free than the run preallocates (JAX:
its `XLA_PYTHON_CLIENT_MEM_FRACTION`, 0.75 when unset); nothing records a run's peak, so never
estimate one. Saturated → no reset: hand the wait to the supervisor with `rx.py edit wait-memory --sweep-dir <logdir>
--id <exp> [--free <fraction the run preallocates>] --fix "<why>"`; freeing the card is a
user-session action.

**`STALLED=<id> idle=<s> util=<%> step=<n>`** — process up, log frozen longer than `stall_idle_s`;
the entry stays `running`. `util` ≈ 0 and `step` unchanged over two supervisor passes (the entry's `stall_passes` ≥ 2) → a hang. Kill its workers (the `WORKERS=` pids
from `bash <plugin>/skills/run-experiments/scripts/check.sh --match <token> --log <log>`, not
the stored `pid`); the next pass records the entry `crashed`, and the `killed` row relaunches
it. Hangs again after a clean relaunch → escalate.

**Safety rails (escalate by provenance) — both runners.** Read `fix_log.json` before any fix (`by`: `tick` the pass, `user` a session, `checkin` a
headless run): a fix recorded there that did not hold is never re-applied.

---

**Escalation (Tier-2+) — both runners.** Tier-2 is a missing import or an indexing/syntax bug,
Tier-3 a divergence, an algorithmic bug or a hang. Diagnose and write up first, edit the manifest
last. Root-cause the failure (*Diagnosis* below): root cause, diff and verification plan.

**Applying the fix (a user session).** First settle whose decision it is. Three things are the
user's: ask with the write-up and wait, or with nobody to answer leave them undone and name them.
- A fix that changes what a baseline or comparator arm measures (a hyperparameter, the algorithm,
  the data); on a new-work arm it is yours.
- A fix that changes the numbers of runs already `completed` (the write-up's *Affected runs*;
  unknown counts as changes). Rerunning those runs is the user's call too: it spends their
  compute again.
- Killing a run that is still training, which loses the compute it has spent (a confirmed
  hang, *STALLED* above, is not one).

A no to the fix itself → `failed`. A no to a rerun or a kill leaves the fix in for the entries
that crashed. Every other fix is yours to apply without asking:

- Verify before any relaunch (on the CPU or a GPU no run holds): where the verification plan has
  a command that fails before the fix, show that failure on a pre-fix copy (*Diagnosis*, last
  bullet), then the pass on the fix. Nothing verifies the fix → `failed`.
- Commit on the branch the sweep runs from and publish it the way a launch does (`rx.py
  code-sync`, which never pulls under a running sweep). Then reset the `crashed`/`escalated`
  entries the fix covers; each `--fix` names the commit and any `completed` runs the fix leaves
  stale, and the message to the user names them too.
- A sweep that had already finished: move its `report.md` to `report.before-fix.md`, resolve an
  open `done` item, and restart the supervisor (`SKILL.md` *Hand off* step 1; SLURM: `rx.py
  resume`), so the re-run entries reach a new `done` and a new report.

**From a headless check-in the arc stops at the write-up**, for the one R1 item `SKILL.md`
*Check-in workflow* step 3 allows. Save the diagnosis to
`<logdir>/diagnosis_<experiment_id>.md` (never under `checkins/`, whose newest `.md` is the note)
before composing the note, so a run that times out loses the note, not the diagnosis. That file
already there (an earlier run timed out) → it is the diagnosis: take root cause and diff from it
and read no source again (the session that applies the fix verifies it). Then `rx.py edit
escalate`, then the note with diagnosis and diff, then delivery.

### Diagnosis

- **Bounded reads:** one log, the frames its traceback names, the configs they read; when the run
  worked before, `git -C <root> log -p -3 -- <file>`; the package installed in the project venv
  for any API you blame. Never a sweep's other `*.out` files. SLURM: the excerpt is pre-fetched;
  at most one `python3 <plugin>/scripts/rx.py remote tail --sweep-dir <mirror> --path <err or
  log> -n 200`, and none when the item already carries its tail.
- No diff for a symptom you cannot point to in the log: stop at the root cause and say so.
- Never `git checkout`/`switch`, `stash`, `pull` or otherwise move the working tree while a run
  of the sweep is running or pending: running jobs and relaunches read it. Show a pre-fix
  failure from a separate `git worktree add` checkout. The applied fix's own commit is the one
  change (*Escalation*).

The write-up, in `diagnosis_<id>.md` and in the note:

```
============================================================
CRASH DIAGNOSIS — <experiment id> (<what the run varies>) | <error_type>
============================================================
ROOT CAUSE: <class: source bug | config/data-dependent | training pathology> — <one or two sentences, ending in file:line>
EVIDENCE:   <log lines and code lines that prove it>
CONFIDENCE: certain | likely | speculative — <what would settle it>

── Proposed diff ──────────────────────────────────────────
<unified diff, paths relative to the project root>

── Verification plan ──────────────────────────────────────
<command that fails pre-fix and passes post-fix>

── Affected runs ──────────────────────────────────────────
<entries the fix restarts; completed runs whose numbers the fix changes (they ran <file:line>), or "none: <why>"; unknown counts as changes>
============================================================
```
