# Run-Experiments — Alternate Modes (Stop)

## Stopping a sweep

"Stop" names two acts: stopping the clock leaves every run training; killing the runs ends the
sweep and its partial results. Ambiguous phrasing ("stop the experiments") → ask which before
touching anything.

**Stop the clock only** → `python3 <plugin>/scripts/rx.py stop --sweep-dir <logdir>`, which
returns once the supervisor prints `sweep_status=stopped`.

**Kill the runs** (only on an explicit yes to ending the sweep) → stop the clock first, so no pass
or check-in races the kills. Then `rx.py edit fail --sweep-dir <logdir> --id <exp>` on every
non-terminal entry, pending included, and only then TERM the running ones' workers (the `WORKERS=`
pids from `bash <plugin>/skills/run-experiments/scripts/check.sh --match <token> --log <log>`,
not the stored `pid`). Terminal first: a killed run that is still non-terminal is
finalized `crashed` with reason `killed`, and the supervisor relaunches it.
