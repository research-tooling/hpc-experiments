# Supervision contract — the clock, parked items, ownership, check-ins

## Which stream an excerpt shows

An item's excerpt is the `.err` tail only when `excerpt_source` is `err` — otherwise stderr is
unread: never call that item traceback-free or give it a `--time` increase.

## Parked items the supervisor generates

Each item carries its own instruction (`python3 $RX triage-table --backend slurm` prints them all). A headless run acts on its item's
instruction and nothing more: a raw remote read or edit, or an `rx.py` verb that Invariant 14 does
not list, is a user session's, and a headless run writes it as a note line. A user session also
takes the user-session steps the instruction names, and these:

| Key | A user session |
|---|---|
| `<breaker>_halt` | Stop a shared cause first: fast-failing tasks recycle slots in seconds (a source edit: crash.md *Tier-2+*). Pull the casualties with one `rx.py tick --no-submit` and triage them by crash.md's Tier-1 table, the `CRASHED` lines that tick printed included: with the supervisor stopped they are not parked, so no item exists to find or `resolve`. Only with the cause fixed: `rx.py resume --sweep-dir <mirror> --acknowledge-halt`, which closes the halt item. Ask before that resume only when the fix needs clearly more compute than the approved plan: a longer `--time`, more GPUs per run, more runs, or reruns that repeat much of the compute already spent. |
| `cancelled` | Not cancelled by this session → ask the user whether to revive those elements (escalate-then-reset, `crash.md`) or leave them cancelled (close-out then deletes their `resume/` where the plan's Cleanup row was approved, `report.md` step 3), then `rx.py resolve`. Left open, the item pages again only on a further rise. |

## Queued-too-long entries

An entry is never escalated or reset while SLURM still lists its job (pending or held, whatever
the reason): escalated, it turns terminal while SLURM keeps the job, and a later `reset` submits
a second one. Where it has to be escalated or reset, its job is cancelled first
(`alternate-modes.md` Cancel Mode, *Single job*).

## pointer.json & limits

**Owner fields** (`owner_session_id`, `owner_session_name`): `sweep_owner.py` is their only writer.

**Verdict, per sweep, per session** — read by a session with a session id of its own. A headless
check-in has none: it reads `foreign` on every owned sweep, so it acts on the items it was handed
(slurm-experiments Invariant 14), never on the verdict, and never claims.

`own` — triage and push freely · `foreign` — report events, never triage, never claim · `claim` —
nobody owns it, so `--claim` takes it. `claim_alive` on the `owner` line decides between the last
two: `yes` (another live session) and `unknown` (unconfirmable — another host, a session the
registry lost) read `foreign`, since two owners means two responders on the same crash; `no` (the
owner died, or claimed before this machine's last boot) reads `claim`, which a user session takes
with `--claim`, no `--takeover` needed.

`--takeover` moves the claim off a live or unconfirmable owner — the user's call, never inferred.

**Check-in contract (both runners)** — One event, one pass: the supervisor's pass lands what a
script can; the model run takes only the items handed to it, and ends. Read the newest
`checkins/<stamp>.md` first: an item it already covered is not diagnosed again. An outcome other than `ok` (`error:*`, `timeout*`, `lost:*`,
`failed:no-binary`) means that event was NOT handled — its items stay open and are handed again,
up to three hands; a run that died after closing items leaves one `checkin_lost` item.

**Check-in sandbox** — code refuses part of what Invariant 14 forbids: a PreToolUse hook
(`<plugin>/scripts/rx/checkin_guard.py`, in the `<mirror>/checkin.settings.json` that every spawn
regenerates) and, under the `RX_SLURM_CHECKIN=1` marker (or when an ancestor process carries it, on Linux), `rx.py` itself. Not everything is
refused (a write through Bash passes): Invariant 14 is the bound, not the refusals.
