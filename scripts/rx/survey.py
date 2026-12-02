#!/usr/bin/env python3
"""The survey — the cron rung that watches the watchers.

    */15 * * * * python3 <plugin>/scripts/rx.py survey >> ~/.claude/state/survey.log 2>&1

Every fifteen minutes this walks THIS host's registry rows and answers one question per row: is
anything still turning the clock on that sweep? It is the only rung that can see a supervisor that
died, because a dead supervisor cannot report its own death — and it is deliberately the CHEAPEST
one. v1's watchdog answered a dead clock by spawning the paid wrapper; here a dead supervisor is
restarted in-process for $0 (`rx.py start`), and only a restart that FAILED with nothing else alive
is worth a model run.

What it may do, per row, in this order:

    corrupt manifest   alert + park `manifest_corrupt` R4, and stop looking at that row
    terminal/stopped   prune the registry row (`supervisor.TERMINAL_SWEEP`); no alert
    halted / crashed   alert only, deduplicated at REALERT_SECS — NEVER restarted
    heartbeat stale    `rx.py start` for $0, park `supervisor_dead` R4 saying which way it went,
                       alert; only `restart failed` with nothing alive spawns a check-in
    anything else      silent

An "alert" here is one `kind="alert"` line in that sweep's own events.jsonl plus this module's dedup
stamp, and nothing else: never a message (that is a model turn, and this rung has no model), never an
enqueue. `rx.py start` is the sole authority on whether a restart is allowed — it refuses a
foreign host, a halted sweep and a held `supervisor.lock` itself, so a row it will not start
simply comes back here as `restart failed`.

HOST SCOPING: machines may share `$HOME` over NFS, so every row comes from
`registry.active_sweeps()`, which filters on `sweep_owner.LOCAL_MACHINE_ID` and on the sweep's own
recorded `owner_host`, and the dedup state is per machine
(`registry.survey_state_path()` = `~/.claude/state/survey.<host>.json`). v1's `check_local` had no
such gate and could spawn a paid check-in for a sweep running on the other machine.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time

from rx import checkin, common, outbox, paths, registry, supervisor, triage
from rx.backends import local

# ---------------------------------------------------------------- the cron line

# Byte-exact, and spelled once, in `paths.layout`. `~` rather than an expanded path: the same line is
# installed on every machine that shares this home, and cron expands it per user.
CRON_LINE = paths.CRON_LINE

# This stack's line, and the only thing that counts as "the survey is installed". `install` drops
# every line matching it before appending CRON_LINE, so an install REPLACES an older generation of
# this job instead of stacking a second clock beside it; `warn_if_no_cron` looks for the same thing.
CRON_OURS = re.compile(r"rx\.py survey")

# The test seam. Tests point it at a stub that serves a canned `-l` and records what was written;
# the real `crontab` is never run by a test with anything but `-l`.
CRONTAB_SEAM = "RX_CRONTAB_BIN"

INSTALL_HINT = paths.INSTALL_HINT

# ---------------------------------------------------------------- bounds

LOCK_NAME = "survey.lock"
LOCK_SECS = 0  # ONE attempt: the next cron run in 15 minutes is the retry, so waiting buys nothing
CRONTAB_TIMEOUT_S = 20
# `rx.py start` waits up to START_WAIT_SECS for the child's first beat; the rest covers process
# startup and a slow filesystem. A restart that outlives this is a failed restart.
RESTART_TIMEOUT_S = supervisor.START_WAIT_SECS + 20

RESTARTED = "restarted"
RESTART_FAILED = "restart failed"


# ---------------------------------------------------------------- crontab (the install verb)


def crontab_bin() -> str:
    return os.environ.get(CRONTAB_SEAM) or "crontab"


def read_crontab():
    """This user's crontab as text, "" when there is none, or None when it could not be read.

    A non-zero rc whose stderr says "no crontab" is how cron reports an empty crontab (the wording
    differs between cron implementations, so it is matched loosely). Any other non-zero rc, a timeout
    or a failed spawn is a read error: the crontab may exist, and `install` must not overwrite it.
    """
    try:
        proc = subprocess.run([crontab_bin(), "-l"], capture_output=True, text=True, timeout=CRONTAB_TIMEOUT_S, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode == 0:
        return proc.stdout
    return "" if "no crontab" in (proc.stderr or "").lower() else None


def write_crontab(text: str):
    """Replace the whole crontab with `text` (`crontab -` on stdin). Returns (ok, detail)."""
    try:
        proc = subprocess.run(
            [crontab_bin(), "-"], input=text, capture_output=True, text=True, timeout=CRONTAB_TIMEOUT_S, check=False
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)
    if proc.returncode != 0:
        return False, (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()
    return True, "ok"


def install(print_only: bool = False) -> int:
    """`rx.py watchdog-install`: put CRON_LINE in this user's crontab, idempotently.

    Read, drop every line of this job, append ours, write the whole thing back. Running it twice
    leaves a byte-identical crontab, which is what makes it safe to run on every deploy — and the
    drop is what stops an older copy of the line and this one from both firing.
    """
    if print_only:
        print(CRON_LINE)
        return 0
    current = read_crontab()
    if current is None:
        print("watchdog-install failed: `crontab -l` could not be read; the crontab was left unchanged", file=sys.stderr)
        return 1
    lines = current.splitlines()
    kept = [line for line in lines if not CRON_OURS.search(line)]
    dropped = len(lines) - len(kept)
    kept.append(CRON_LINE)
    ok, detail = write_crontab("\n".join(kept) + "\n")
    if not ok:
        print(f"watchdog-install failed: {detail}", file=sys.stderr)
        return 1
    print(f"installed: {CRON_LINE}")
    if dropped:
        print(f"replaced {dropped} older survey line(s)")
    return 0


def warn_if_no_cron(sweep_dir=None) -> None:
    """One stderr line after a successful `rx.py start` when this machine has no survey installed.

    A started sweep must never fail because of this, so every failure path here is silent: a missing
    crontab program, an unreadable crontab and an unexpected exception all mean "cannot tell", and a
    warning nobody can act on is worse than none.
    """
    try:
        current = read_crontab()
        if current is None or CRON_OURS.search(current):
            return
        print(
            "note: no survey line is installed on this machine, so a dead supervisor would go "
            f"unnoticed until you look. Install it with: {INSTALL_HINT}",
            file=sys.stderr,
        )
    except Exception:  # noqa: BLE001 — see docstring: this may never break a start
        return


# ---------------------------------------------------------------- the walk


def stale_after(row) -> float:
    """How much supervisor silence is a dead clock on this row: 5 min local, 3 polls on SLURM
    (`common.stale_secs`, the rule `rx.py status` reads too)."""
    return common.stale_secs(row.get("kind"), row.get("poll_secs"))


def classify(row, sweep_status):
    """(verdict, detail) for one row. Verdicts, in the order they are tested:

    corrupt   the bookkeeping file cannot be read — nothing else about the row is knowable
    terminal  the sweep is over: state.json says so, or every local experiment is terminal
    stopping  a stop is in flight (`supervisor.stop` is on disk, not yet consumed) — silent
    halted    a breaker stopped the supervisor by design; a human resumes it, never the survey
    crashed   the supervisor gave up after three failed passes
    dead      the heartbeat is stale or missing while the sweep still has work
    ok        something is beating
    """
    if row.get("kind") == "local" and row.get("status") == "corrupt":
        return "corrupt", "manifest unreadable"
    if sweep_status in supervisor.TERMINAL_SWEEP:
        return "terminal", f"sweep_status={sweep_status}"
    if row.get("kind") == "local" and row.get("status") == "done":
        return "terminal", "every experiment is terminal"
    if row.get("stopped"):
        return "stopping", "a stop is in flight"
    if sweep_status == "halted":
        return "halted", "sweep_status=halted"
    if sweep_status == "crashed":
        return "crashed", "sweep_status=crashed"
    age = row.get("daemon_age_s")
    if age is None:
        return "dead", "missing"
    if float(age) > stale_after(row):
        return "dead", f"{int(float(age) / 60)} min old"
    return "ok", common.age_text(age)


def dead_body(row, detail: str) -> str:
    """The alert a dead clock gets. The two vantage points differ, so the wording does too: a local
    sweep's clock is what LAUNCHES, a cluster supervisor's is what watches jobs that keep running."""
    key = "slurm_dead" if row.get("kind") == "slurm" else "local_dead"
    return common.alert_body(key, detail=detail)


class Survey:
    """One survey run. Built, `run()`, thrown away — all its memory is the dedup state on disk."""

    def __init__(self, state_dir: str, json_mode: bool = False) -> None:
        self.state_dir = state_dir
        self.json_mode = json_mode
        self.now = time.time()
        doc = common.read_json(registry.survey_state_path(state_dir))
        doc = doc if isinstance(doc, dict) else {}
        self.old_alerts = doc.get("alerts") if isinstance(doc.get("alerts"), dict) else {}
        self.spawned = dict(doc.get("checkin_spawned_at") or {})
        self.alerts: list[tuple] = []  # (key, title, body, sweep_dir), fired after the whole walk
        self.report = {
            "host": registry.LOCAL_HOST,
            "at": round(self.now, 2),
            "rows": [],
            "alerts": [],
            "pruned": [],
            "restarted": [],
            "spawned": [],
            "errors": [],
        }

    # -- output ---------------------------------------------------------------

    def log(self, line: str) -> None:
        """One line of the survey log. Under `--json` the log goes to stderr so that stdout stays
        exactly one parseable object — nothing is dropped, it just moves."""
        print(f"{time.strftime('%FT%T')} {line}", file=sys.stderr if self.json_mode else sys.stdout, flush=True)

    # -- the walk -------------------------------------------------------------

    def run(self) -> dict:
        rows = registry.active_sweeps(self.state_dir)
        self.prune_gone(rows)
        for row in rows:
            try:
                self.report["rows"].append(self.visit(row))
            except Exception as exc:  # noqa: BLE001 — one broken sweep may not hide the others
                self.report["errors"].append(f"{row.get('logdir')}: {exc}")
                self.log(f"ERROR {row.get('logdir')} :: {exc}")
        self.fire_alerts()
        self.save(rows)
        return self.report

    def prune_gone(self, rows) -> None:
        """A registry row whose directory is gone, and one whose facts could not be built.

        `registry.active_sweeps` skips both by design (it is on the hooks' critical path and never
        raises); pruning the first and reporting the second is exactly the survey's job.
        """
        seen = {row["logdir"] for row in rows}
        for row in registry.rows(state_dir=self.state_dir):
            if not os.path.isdir(row["dir"]):
                registry.remove(row["dir"], self.state_dir)
                self.report["pruned"].append(row["dir"])
                self.log(f"PRUNE {row['dir']} :: the directory is gone")
            elif row["dir"] not in seen:
                self.report["errors"].append(f"{row['dir']}: registered but its facts could not be read")
                self.log(f"ERROR {row['dir']} :: registered but its facts could not be read")

    def visit(self, row) -> dict:
        sweep_dir = row["logdir"]
        status = supervisor.read_state(sweep_dir).get("sweep_status")
        verdict, detail = classify(row, status)
        entry = {
            "dir": sweep_dir,
            "backend": row.get("kind"),
            "name": row.get("name"),
            "sweep_status": status,
            "beat_age_s": row.get("daemon_age_s"),
            "verdict": verdict,
            "detail": detail,
            "alert": None,
            "actions": [],
        }
        if verdict == "corrupt":
            self.on_corrupt(row, entry)
        elif verdict == "terminal":
            self.on_terminal(row, entry)
        elif verdict in ("halted", "crashed"):
            self.on_halted(row, entry, verdict)
        elif verdict == "dead":
            self.on_dead(row, entry)
        return entry

    # -- the four conditions ---------------------------------------------------

    def on_corrupt(self, row, entry) -> None:
        """Nothing readable says what this sweep wants, so: say so, and describe it for a human."""
        self.park(row, entry, "manifest_corrupt", "manifest_unreadable", f"the survey could not read {row.get('manifest')}")
        self.queue_alert(row, entry, "corrupt", common.alert_body("manifest_corrupt"))

    def on_terminal(self, row, entry) -> None:
        """The sweep is over: drop the row so the next survey has one less thing to walk. No alert —
        a finished sweep's announcement is its own `done` item, delivered by its supervisor."""
        if registry.remove(row["logdir"], self.state_dir):
            entry["actions"].append("pruned")
            self.report["pruned"].append(row["logdir"])
            self.log(f"PRUNE {row['logdir']} :: {entry['detail']}")

    def on_halted(self, row, entry, verdict: str) -> None:
        """A halt is a decision, and a crash after three failed passes is one the supervisor already
        recorded: both wait for a human. Restarting either would undo the safety stop."""
        if verdict == "halted":
            body = common.alert_body("slurm_halted" if row.get("kind") == "slurm" else "local_halted")
        else:
            body = common.alert_body("supervisor_crashed")
        self.queue_alert(row, entry, verdict, body)

    def on_dead(self, row, entry) -> None:
        """The one condition the sweep's own clock cannot report. $0 first, a model run only if that
        failed and nothing is alive to try again."""
        body = dead_body(row, entry["detail"])
        outcome = self.restart(row, entry)
        self.park(row, entry, "supervisor_dead", "heartbeat_stale", f"last sign of life: {entry['detail']}; {outcome}")
        self.queue_alert(row, entry, "dead", body)
        if outcome == RESTARTED:
            return
        alive, _beat = supervisor.supervisor_alive(row["logdir"])
        if not alive:
            self.spawn(row, entry)

    # -- the three acts --------------------------------------------------------

    def restart(self, row, entry) -> str:
        """`rx.py start --sweep-dir D` in a subprocess: the whole $0 answer to a dead supervisor.

        `start` owns every refusal (foreign host, halted sweep, a held supervisor.lock,
        an unreadable manifest), so there is no gate to copy here — a row it will not start comes
        back as `restart failed` and the caller decides whether that is worth a model run.
        """
        argv = local.start_argv(checkin._load_any(row["logdir"]))
        try:
            proc = subprocess.run(argv, capture_output=True, text=True, timeout=RESTART_TIMEOUT_S, check=False)
        except (OSError, subprocess.SubprocessError) as exc:
            self.log(f"RESTART {row['logdir']} :: {RESTART_FAILED} ({exc})")
            entry["actions"].append(RESTART_FAILED)
            return RESTART_FAILED
        said = (proc.stdout or proc.stderr or "").strip().splitlines()
        outcome = RESTARTED if proc.returncode == 0 else RESTART_FAILED
        self.log(f"RESTART {row['logdir']} rc={proc.returncode} :: {outcome} :: {said[0] if said else ''}")
        entry["actions"].append(outcome)
        self.report["restarted"].append({"dir": row["logdir"], "rc": proc.returncode, "outcome": outcome})
        return outcome

    def park(self, row, entry, category: str, reason: str, excerpt: str) -> None:
        """One R4 item in the sweep's outbox, with its category's instruction (`triage.clock_guard`).

        The key is the category itself — one dead supervisor per sweep, one corrupt manifest per
        sweep — so a condition that persists is upserted rather than duplicated, and only a CHANGED
        excerpt (a restart that went the other way) counts as news and re-triages.
        """
        sw = self.handle(row)
        item, _created = outbox.park(sw, outbox.Flag(category, key=category, reason=reason, excerpt=excerpt, severity="error"))
        guard = triage.clock_guard(sw, category)
        if item.get("kind") != "R4" or item.get("guard") != guard:
            outbox.mark(sw, item, kind="R4", guard=guard)
        entry["actions"].append(f"parked {category} R4")

    def spawn(self, row, entry) -> None:
        """The survey's own model run: build the sweep's supervisor and let IT decide.

        Not a copy of `maybe_spawn`'s gates — the gates themselves. The constructor loads the backend
        and reads state.json; it takes no lock and writes nothing, so building one for a sweep whose
        supervisor is gone is safe. One spawn per sweep per REALERT_SECS on top of that, the same
        cadence as the alert it accompanies.
        """
        sweep_dir = row["logdir"]
        if self.now - (self.spawned.get(sweep_dir) or 0) <= common.REALERT_SECS:
            entry["actions"].append("check-in skipped (one per 12 h)")
            return
        try:
            sup = supervisor.Supervisor(sweep_dir)
        except Exception as exc:  # noqa: BLE001 — a broken sweep may not break the survey
            self.log(f"CHECKIN skip {sweep_dir} :: {exc}")
            entry["actions"].append(f"check-in skipped ({exc})")
            return
        stamp = sup.maybe_spawn()
        if not stamp:
            entry["actions"].append("check-in not spawned (the sweep's own gates said no)")
            return
        self.spawned[sweep_dir] = self.now
        entry["actions"].append(f"check-in spawned stamp={stamp}")
        self.report["spawned"].append({"dir": sweep_dir, "stamp": stamp})
        self.log(f"CHECKIN spawn {sweep_dir} stamp={stamp}")

    # -- alerts ----------------------------------------------------------------

    def queue_alert(self, row, entry, condition: str, body: str) -> None:
        """Collect the alert; the dedup and the per-run ceiling are applied once, after the walk."""
        sweep_dir = row["logdir"]
        title = f"{row.get('kind')} sweep {row.get('name')}"
        entry["alert"] = f"{row.get('kind')}:{sweep_dir}:{condition}"
        self.alerts.append((entry["alert"], title, body, sweep_dir))

    def fire_alerts(self) -> None:
        """v1's rule, kept: a condition re-alerts at most every REALERT_SECS, at most
        MAX_ALERTS_PER_RUN per run, and only a RECORDED alert is stamped — a sweep dir that could not
        be written retries on the next run instead of going quiet for twelve hours. A key absent this
        run is dropped, so a condition that recovers and breaks again alerts immediately.
        """
        fresh: dict[str, float] = {}
        fired = 0
        for key, title, body, sweep_dir in self.alerts:
            last = common._epoch(self.old_alerts.get(key)) or 0.0
            if self.now - last <= common.REALERT_SECS or fired >= common.MAX_ALERTS_PER_RUN:
                fresh[key] = last  # still true, not due for a repeat
                continue
            fired += 1
            err = common.event(sweep_dir, "alert", body)
            fresh[key] = last if err else self.now
            self.report["alerts"].append({"key": key, "body": body, "recorded": not err})
            self.log(f"ALERT {key} :: {title}: {body} :: {'RECORD ok events.jsonl' if not err else 'RECORD fail ' + err}")
        self.old_alerts = fresh

    # -- state -----------------------------------------------------------------

    def handle(self, row):
        """The light sweep handle for parking and alerting: works for either backend and never
        raises on the broken manifest that is itself the thing being reported."""
        return checkin._load_any(row["logdir"])

    def save(self, rows) -> None:
        """The dedup state, one file per MACHINE. A spawn stamp for a sweep that is no longer walked
        is dropped, so a re-registered sweep may spawn again at once rather than waiting out 12 h."""
        seen = {row["logdir"] for row in rows}
        common.ensure_private_dir(self.state_dir)
        common.atomic_write_json(
            registry.survey_state_path(self.state_dir),
            {
                "last_run_ts": self.now,
                "alerts": self.old_alerts,
                "checkin_spawned_at": {k: v for k, v in self.spawned.items() if k in seen},
            },
        )


# ---------------------------------------------------------------- the verb


def command(args) -> int:
    """`rx.py survey [--json] [--state-dir D]`. 0 when the walk ran, 3 when another survey holds the lock.

    The lock is what keeps a 15-minute cron from stacking two surveys on a slow NFS home; it is taken
    with a zero deadline because the next run in fifteen minutes is a better retry than a wait.
    """
    state_dir = getattr(args, "state_dir", None) or common.default_state_dir()
    json_mode = bool(getattr(args, "json", False))
    common.ensure_private_dir(state_dir)
    try:
        with common.lock(os.path.join(state_dir, LOCK_NAME), LOCK_SECS):
            report = Survey(state_dir, json_mode).run()
    except common.LockBusy:
        print(f"survey: another survey holds {LOCK_NAME} — skipping this run", file=sys.stderr)
        return 3
    if json_mode:
        print(json.dumps(report, indent=1, sort_keys=True))
    return 0
