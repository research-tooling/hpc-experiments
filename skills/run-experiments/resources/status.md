# Run-Experiments — Sweep Status (both runners)

## Step 1: Local sweeps (run-experiments)

1. `python3 <plugin>/scripts/rx.py status --sweep-dir <dir> --json` is the one read.
3. Manifest newer than `last_tick_at` → add `--refresh`, once per status read, and report its `refreshed:` line: it runs one pass that launches nothing, but finalizes dead runs in the manifest and applies `stall_autokill` where the sweep sets it, and a second one within the same read would count as the second pass that confirms a hang.

## Step 2: SLURM sweeps (slurm-experiments)

1. `python3 <plugin>/scripts/rx.py status --sweep-dir <mirror> --json`, without `--refresh` — read as in Step 1; a mirror adds `cluster` and `remote`.
3. `--refresh` only when staleness is suspected (old heartbeat on an unfinished sweep, or counts contradicting what the user reported). It is one read-only ssh snapshot of the remote manifest, which only a tick writes: with the clock dead those counts date from `last_tick_at` — report them as of then.

## Step 3: Alerting stack (per sweep)

- **Check-ins** — the enabled state is the `check-ins on|off` tail of the `python3 <plugin>/scripts/rx.py owner --sweep-dir <dir>` line. Check-ins off on a non-terminal sweep is a deliberate opt-out → under Needs action; re-enabling is the user's call (`rx.py checkin --sweep-dir <dir> --enable`).
- **Open items** — `rx.py attention --sweep-dir <dir>`: what the stack parked for a human.

## Rules

- During the read, never run `rx.py tick` (on a cluster it submits pending work), `start`, `resume`, `fetch`, `edit` or `resolve`, never fix, requeue or cancel a job, and never write `manifest.json`, `state.json` or `attention/` files — the supervisor owns them. Needed action goes under "Needs action". Acting on its Needs action lines is the next step, and only for a sweep this session owns.
- Echo `last_tick_line` and flag lines verbatim; never recompute their counts.
