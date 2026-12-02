#!/usr/bin/env python3
"""The supervisor: one process per sweep, one pass per interval, every residue parked as an item.

WHY one loop for both backends: v1 ran two daemons in two languages (a bash
local clock and a Python SLURM one) that duplicated every mechanism — lock, heartbeat, stop
file, crash path, check-in trigger — and drifted. Here the loop is written once; a backend only
observes, launches and applies. Nothing here polls a session, holds a timer for one, or reasons
about spend beyond the two daily caps and the min-gap that DELAY a model run and never drop it.

One pass (`Supervisor.pass_once`), under `<dir>/tick.lock`:
    poll -> park + triage every flag -> launch -> park + triage those too -> auto-resolve what was
    not re-derived -> digest -> (done: skeleton, park `done`) -> breakers -> flush state.json -> heartbeat
then, outside the lock, `maybe_spawn` decides whether a model run is due. Triage (`_triage`)
happens in the same breath as the park: `triage.plan` classifies the item, a scriptable plan is
applied through the backend BEFORE the launch half runs — so a local reset relaunches in the pass
that saw the crash, for $0 — and every judgment call is marked with its kind and guard. Nothing
else classifies an item; an item the pass fixed is resolved by the pass (it never survives its fix).

Exit paths, no queue: done -> final spawn (blocking on `checkin.lock`), exit 0 · `supervisor.stop`
-> `sweep_status=stopped`, no spawn, exit 0 · halt -> `sweep_status=halted`, park `<breaker>_halt`,
final spawn, exit 0 · three consecutive pass failures -> `sweep_status=crashed`, alert, final spawn,
exit 1 · unreadable manifest -> the crashed path at once, exit 4, the manifest never written.
Nobody restarts a crashed, stopped or halted supervisor but `rx.py resume` from a user session.

Files: `state.json` (supervisor-owned), `heartbeat` (`common.write_heartbeat`),
`supervisor.{log,stop,lock}`, `tick.lock`, `checkin.lock` (probed only), `events.jsonl`,
`attention/`. Registration in the machine registry happens HERE, at `_run` start, and nowhere else.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import signal
import subprocess
import sys
import time
import traceback

from rx import backends, common, nextstep, outbox, paths, registry, triage
from rx.backends import ManifestUnreadable, local

DEFAULT_INTERVAL = 60  # local; a SLURM sweep's default is its pointer's poll_secs (`SlurmSweep.poll_secs`)
BEAT_SECS = 5.0  # the heartbeat stays fresh through any interval, and a stop file is noticed this fast
STRIKES_MAX = 3  # consecutive pass failures before the crashed path
TRANSPORT_PARK_AT = 6  # transport verdicts in a row before a `transport` item is parked; a pointer's knob overrides it
START_WAIT_SECS = 10.0  # `start` waits this long for the child's first beat
STOP_WAIT_SECS = 15.0  # `stop` waits this long for the loop to consume the stop file
STATUS_REFRESH_LOCK_SECS = 30  # `status --refresh` waits for a pass this long, not ten minutes
TERMINAL_SWEEP = {"done", "stopped"}  # state.json verdicts `registry --prune` removes
RX_PY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rx.py")
HEADLESS_HALT_REFUSAL = "a headless check-in may not acknowledge a halt"
# v1's stopped-resume refusal, verbatim: a deliberate stop is the user's to undo.
HEADLESS_STOPPED_REFUSAL = (
    "sweep was deliberately STOPPED; a headless check-in may not restart it (Invariant 14). "
    "Note that the sweep is waiting for a user session."
)
HEADLESS_CRASHED_REFUSAL = (
    "sweep CRASHED (its supervisor gave up on it); a headless check-in may not restart it (Invariant 14). "
    "Note that the sweep is waiting for a user session."
)
HEADLESS_DONE_REFUSAL = (
    "sweep is DONE; a headless check-in may not restart it (Invariant 14). Note that the sweep is waiting for a user session."
)
# A headless check-in's one restart is a dead supervisor on a `running` sweep (Invariant 14). `start` refuses it these statuses, and so every `resume`, which ends in `start`. `halted`
# is not in the table because it keeps its own refusals: `start` refuses it for everyone, and `resume`
# refuses its acknowledgment headless.
HEADLESS_RESTART_REFUSALS = {
    "stopped": HEADLESS_STOPPED_REFUSAL,
    "crashed": HEADLESS_CRASHED_REFUSAL,
    "done": HEADLESS_DONE_REFUSAL,
}
# The Popen of the child `start` detached last. Kept so a test in the same process can wait on the
# object (which is how it learns the exit; a dropped Popen of a live child warns at finalization).
LAST_CHILD = None

# The `done` item's guards (done-kind rule): R3 while there is narrative to write, R4 once
# `report.md` exists without SLOT lines. `SLOT_MARK` is the skeleton's own slot syntax.
SLOT_MARK = common.SLOT_MARK
SLOT_GUARD = "fill the SLOT lines in report.md — the narrative only; every number is already in"
NO_REPORT_GUARD = (
    "write report.md per the skill's resources/report.md — the Template it presents, then the Fill rule "
    "under it — only if that file does not exist"
)
# A mirror with no report.md: the supervisor's fetch failed on the pass that finished the sweep. Code renders the
# report there too (`rx.py report`), so the instruction is that command, never a report written by hand.
NO_REPORT_GUARD_SLURM = (
    "no report.md yet: run `" + paths.RX_CMD + " report --sweep-dir <dir> --save`, then fill the SLOT "
    "lines it leaves (the skill's resources/report.md). Exit 1 -> its error verbatim in the note and no report. "
    "Exit 3 -> name the unfinished entries and leave this item open"
)
REPORTED_GUARD = "report.md exists — describe the outcome and deliver it; nothing is left to write"


def default_state() -> dict:
    return {
        "sweep_status": "running",
        "ticks": 0,
        "counts": {},
        "last_tick_line": None,
        "last_tick_at": None,
        "last_spawn_at": None,
        "backend": {},
    }


def read_state(sweep_dir: str) -> dict:
    """state.json over the defaults: a missing or torn file reads as a fresh supervisor's state."""
    state = default_state()
    stored = common.read_json(os.path.join(sweep_dir, "state.json"))
    if isinstance(stored, dict):
        state.update(stored)
    return state


# The two markers a headless check-in exports, one per backend (`checkin.BACKENDS`). A check-in may restart a
# dead supervisor (`start`), and the supervisor it detaches must not inherit them: every `headless()` check in
# that process, and in every experiment and model run it launches, would read true for the rest of the sweep.
# A check-in's own run sets its marker after the scrub (`checkin._run_locked`), so dropping both there takes
# nothing from it.
HEADLESS_MARKERS = ("RX_LOCAL_CHECKIN", "RX_SLURM_CHECKIN")


def headless() -> bool:
    """A headless check-in exports exactly one of these markers (the sandbox contract, kept verbatim).
    Presence is what counts, not truthiness: `RX_SLURM_CHECKIN= rx.py ...` sets the marker to the empty string
    and is still a check-in."""
    return any(marker in os.environ for marker in HEADLESS_MARKERS)


def checkin_binding() -> str | None:
    """The sweep directory a check-in is bound to by its own environment: the marker's value when it is an
    absolute path (the check-in wrapper sets it to its own sweep's directory), else None (a bare marker such as
    "1" binds nothing). The CLI uses `caller_binding`, which also reads the ancestors' markers."""
    for marker in HEADLESS_MARKERS:
        value = os.environ.get(marker)
        if value and os.path.isabs(value):
            return os.path.realpath(value)
    return None


# ---------------------------------------------------------------- check-in identity by process ancestry
# A program a check-in starts with its own environment (`subprocess.run([...], env={})`) drops the marker from
# `os.environ`, but not from the exec-time environment of the `claude` process above it. `checkin.run_claude`
# makes `claude` a child subreaper, so even a double fork or `setsid` inside the check-in stays below it. The CLI
# asks `checkin_caller()`; the supervisor's own behavior keeps the env-only `headless()`: a supervisor that a
# check-in restarted is a descendant of `claude` until `claude` exits, and must not turn headless.
_ANCESTRY_MAX_STEPS = 4096  # a safety cap only: reaching it counts as "caller", never as "not a caller"
_ANCESTRY_RETRIES = 3  # restarts of the walk when a link vanishes mid-scan, before it counts as "caller"
_ancestry_cache: list = []  # [(caller, binding)] of the ancestors, once computed: one `rx.py` run does not change them


class _ProcReader:
    """Reads `/proc`. A test passes a fake with the same four methods.
    ppid / markers / owner raise `ProcessLookupError` when the process is gone and `PermissionError` when unreadable."""

    def ppid(self, pid: int) -> int:
        """Field 4 of `/proc/<pid>/stat` (parse after the last `)`, as `common.proc_start_ticks`)."""
        try:
            with open(f"/proc/{pid}/stat") as f:
                return int(f.read().rsplit(")", 1)[1].split()[1])
        except FileNotFoundError as exc:
            raise ProcessLookupError(pid) from exc
        except (IndexError, ValueError, OSError) as exc:  # a short or garbled read: treat the link as lost
            raise ProcessLookupError(pid) from exc

    def markers(self, pid: int) -> dict:
        """{marker: value} from `/proc/<pid>/environ` (the exec-time environment)."""
        try:
            with open(f"/proc/{pid}/environ", "rb") as f:
                data = f.read()
        except FileNotFoundError as exc:
            raise ProcessLookupError(pid) from exc
        except PermissionError:
            raise
        except OSError as exc:
            raise ProcessLookupError(pid) from exc
        found = {}
        for entry in data.split(b"\0"):
            key, sep, value = entry.partition(b"=")
            if sep and key.decode("utf-8", "replace") in HEADLESS_MARKERS:
                found[key.decode()] = value.decode("utf-8", "replace")
        return found

    def owner(self, pid: int) -> int:
        """uid owning `/proc/<pid>`: the process's own user, or root for a process that made itself non-dumpable."""
        try:
            return os.stat(f"/proc/{pid}").st_uid
        except OSError as exc:
            raise ProcessLookupError(pid) from exc


def _bound_value(markers) -> str | None:
    for marker in HEADLESS_MARKERS:
        value = markers.get(marker)
        if value and os.path.isabs(value):
            return os.path.realpath(value)
    return None


def _walk_ancestors(reader, start: int):
    """One walk from `start` to the top. (caller, binding) after a clean walk (pid 1 or a process without a
    parent reached), or None when a link vanished (the caller restarts) ."""
    caller, binding = False, None
    seen = {start}
    pid = start
    for _ in range(_ANCESTRY_MAX_STEPS):
        try:
            pid = reader.ppid(pid)
        except (ProcessLookupError, PermissionError):
            return None
        if pid <= 1:
            return caller, binding  # clean end of the chain
        if pid in seen:
            return True, binding  # a cycle cannot exist in a real process tree: fail closed
        seen.add(pid)
        try:
            found = reader.markers(pid)
        except ProcessLookupError:
            return None
        except PermissionError:
            try:
                mine = reader.owner(pid) == os.getuid()
                top = reader.ppid(pid) <= 1  # the session manager (`systemd --user`) is unreadable for its own user
            except ProcessLookupError:
                return None
            if mine and not top:
                return True, binding  # our own user's ancestor whose marker cannot be read: fail closed
            continue  # another user's (root's sshd, systemd), or the user's session manager: never a check-in, skipped
        if found:
            caller = True
            if binding is None:
                binding = _bound_value(found)
    return True, binding  # the safety cap: fail closed


def _scan_ancestors(reader=None, start: int | None = None) -> tuple:
    """(any ancestor carries a marker, the nearest ancestor's absolute marker value or None).

    "Not a caller" needs a clean walk to pid 1. A link that vanishes mid-walk restarts the walk from the
    current process; after `_ANCESTRY_RETRIES` restarts it counts as "caller"."""
    if reader is None:
        if not os.path.isdir("/proc/self"):
            return False, None  # no /proc (macOS): the marker in the environment is all there is
        reader = _ProcReader()
    start = os.getpid() if start is None else start
    for _ in range(_ANCESTRY_RETRIES + 1):
        result = _walk_ancestors(reader, start)
        if result is not None:
            return result
    return True, None


def _ancestors() -> tuple:
    if not _ancestry_cache:
        _ancestry_cache.append(_scan_ancestors())
    return _ancestry_cache[0]


def _own_markers() -> dict:
    return {m: os.environ[m] for m in HEADLESS_MARKERS if m in os.environ}


def checkin_caller() -> bool:
    """Is this process a headless check-in, or a descendant of one? True when a marker is in its own
    environment (presence counts, as in `headless()`) or in the exec-time environment of any ancestor. This is
    what every CLI refusal and the `by` identity ask; the user's own session is never a descendant of a check-in.
    The ancestors are scanned once per process; the own environment is read each time."""
    return bool(_own_markers()) or _ancestors()[0]


def caller_binding() -> str | None:
    """The sweep a check-in caller is bound to: its own marker's value when absolute, else the nearest
    ancestor's absolute value, else None."""
    return _bound_value(_own_markers()) or _ancestors()[1]


def supervisor_env() -> dict:
    """The detached supervisor's environment: the Claude session markers scrubbed (`common.scrub_claude_env`)
    and the check-in markers dropped, whoever ran `start`."""
    env = common.scrub_claude_env()
    for marker in HEADLESS_MARKERS:
        env.pop(marker, None)
    return env


def supervisor_alive(sweep_dir: str):
    """(alive, heartbeat): the heartbeat's pid is alive AND its start ticks match (a reused pid is not us)."""
    beat = common.read_heartbeat(sweep_dir)
    if not beat or not isinstance(beat.get("pid"), int):
        return False, beat
    return common.proc_start_ticks(beat["pid"]) == beat.get("start_ticks") and beat.get("start_ticks") is not None, beat


def lock_busy(path: str) -> bool:
    """One non-blocking probe, released at once: is someone holding `path`?"""
    try:
        with common.lock(path, 0):
            return False
    except common.LockBusy:
        return True


def wait_heartbeat(sweep_dir: str, since: float, proc, timeout: float = START_WAIT_SECS) -> bool:
    """A beat from the started child `proc` (by pid), stamped at or after `since`, within `timeout`.

    Only the child's own beat counts: a start that lost the lock race sees the winner's beats while its
    own child exits with "another supervisor holds the lock". A child that has exited ends the wait at
    once; the beat is read after that check, so a child that beat and finished in between still counts.
    """
    deadline = time.time() + timeout
    while True:
        exited = proc.poll() is not None
        beat = common.read_heartbeat(sweep_dir)
        if beat and beat.get("pid") == proc.pid and float(beat.get("ts") or 0) >= since:
            return True
        if exited or time.time() >= deadline:
            return False
        time.sleep(0.3)


# ---------------------------------------------------------------- the spawn seam


def _spawn_unavailable(sw, items, final: bool):
    """The stand-in for `rx.checkin.spawn` while that module is not on disk: nothing is handed (no run
    is in flight), one `checkin_skipped` event says which items were due, and None comes back."""
    keys = ",".join(str(item.get("id")) for item in items)
    sw.event("checkin_skipped", f"wrapper not available items={keys}")
    return None


spawn = None  # module attribute on purpose: None = resolve at call time; tests patch it with a recorder


def _resolve_spawn():
    """The wrapper to call: `rx.checkin.spawn` when that module is on disk, else the stand-in.

    Resolved at CALL time, never at import, so `rx.checkin` may import this module freely and a
    test's `mock.patch.object(supervisor, "spawn", ...)` wins whenever it is set.
    """
    if spawn is not None:
        return spawn
    try:
        from rx import (
            checkin,  # noqa: PLC0415 — optional module; a partial install may not have it
        )
    except ImportError:
        return _spawn_unavailable
    return checkin.spawn


# ---------------------------------------------------------------- the loop


@contextlib.contextmanager
def sliced_lock(path: str, beat, deadline_secs: float, slice_secs: float = BEAT_SECS):
    """A lock acquired in <=5 s slices with a heartbeat between attempts, up to the deadline — a
    supervisor waiting behind a long agent-side edit or a running check-in must not read as dead.
    LockBusy at the deadline is the caller's to handle."""
    end = time.time() + deadline_secs
    acquired = False
    while True:
        try:
            with common.lock(path, min(slice_secs, max(0.0, end - time.time()))) as fd:
                acquired = True
                yield fd
            return
        except common.LockBusy:
            if acquired or time.time() >= end:
                raise
            beat()


def tick_lock(sw, beat, deadline_secs: float = 600.0):
    """`tick.lock` for the whole pass; LockBusy at the deadline is a pass failure (the strike policy)."""
    return sliced_lock(sw.path("tick.lock"), beat, deadline_secs)


def done_residue(report_path: str, written, backend: str = "local") -> tuple[str, str]:
    """The `done` item's (kind, guard) from what `report_skeleton` returned plus the file's content —
    the one rule for both backends. `written` (a path) = the skeleton was just written -> R3; else a
    report with SLOT lines still in it -> R3; a report without them -> R4; no report at all -> R3: on a
    mirror the command that renders it (P24: the fetch failed or an entry is unfinished), locally the
    resource that shapes it."""
    if written:
        return "R3", SLOT_GUARD
    state = common.report_state(report_path)
    if state == "absent":
        if backend == "slurm":
            return "R3", NO_REPORT_GUARD_SLURM.replace("<dir>", os.path.dirname(os.path.abspath(report_path)))
        return "R3", NO_REPORT_GUARD
    if state == "slots":
        return "R3", SLOT_GUARD
    return "R4", REPORTED_GUARD


@dataclasses.dataclass
class PassBudget:
    """The bound on remote-writing acts in one pass: ONE burst per pass, and none once half the
    interval has gone — the heartbeat around each act keeps the supervisor alive, the bound keeps the
    pass shorter than the poll. Local acts are `free` and never wait. `next_pass` is what a deferred
    item is stamped with (`next_attempt_after`)."""

    now: float
    deadline: float
    next_pass: float
    acts_remote: int = 0


class Supervisor:
    """The `_run` child. Built once per process; `run()` is the loop, `pass_once()` one pass."""

    def __init__(self, sweep_dir: str, interval: float | None = None, backend=None) -> None:
        self.backend = backend or backends.for_dir(sweep_dir)
        self.sw = self.backend.load(sweep_dir)
        # The interval: the CLI's when given, else the sweep's own default — a SLURM handle carries its
        # pointer's `poll_secs` (300 by default), a local one has none and gets DEFAULT_INTERVAL.
        self.interval = float(interval if interval is not None else getattr(self.sw, "poll_secs", None) or DEFAULT_INTERVAL)
        self.state = read_state(self.sw.dir)
        # A backend with between-pass facts of its own keeps them in `state.json["backend"]`:
        # bound here, in memory only — the constructor takes no lock and writes nothing.
        bind = getattr(self.backend, "bind_state", None)
        if callable(bind):
            bind(self.sw, self.state)
        park_at = getattr(self.sw, "transport_park_at", None)
        self.transport_park_at = int(park_at) if isinstance(park_at, int) and park_at > 0 else TRANSPORT_PARK_AT
        self.strikes = 0
        self.transport_streak = 0
        self.term_requested = False
        self._alerts_this_pass = 0
        self._new_error_items: list[tuple] = []  # (key, category) of the error items this pass CREATED
        self._last_skipped = None
        self._on_done_skipped = False

    # -- plumbing -----------------------------------------------------------

    def flush(self) -> None:
        common.atomic_write_json(self.sw.path("state.json"), self.state)

    def beat(self) -> None:
        pid = os.getpid()
        common.write_heartbeat(self.sw.dir, pid, common.proc_start_ticks(pid), int(self.state["ticks"]))

    def log(self, line: str) -> None:
        print(line, flush=True)  # stdout is supervisor.log in the detached child

    def alert(self, body: str) -> None:
        """One alert line, bounded per pass: a machine-wide breakage may not flood a sweep's events."""
        if self._alerts_this_pass >= common.MAX_ALERTS_PER_RUN:
            return
        self._alerts_this_pass += 1
        self.sw.event("alert", body)

    def _remember_owner(self) -> None:
        """Copy the owner's id and name into `state.json["owner"]` after a poll that read the bookkeeping file.

        The claim lives in the manifest (a mirror: pointer.json). Once that file cannot be read, the check-in
        spawned for exactly that can no longer read whom to send its note to, and the note would reach
        nobody; `checkin._load_any` falls back to this copy. A file that cannot be read here leaves the copy
        as it is; a readable file without a claim removes it."""
        owner_mod = registry.sweep_owner
        if owner_mod is None:
            return
        path, _mode = owner_mod.owner_file(self.sw.dir)
        doc = owner_mod.read_json(path) if path else None
        if not isinstance(doc, dict):
            return
        owner = owner_mod.owner_from(doc)
        if owner.get("session_id") or owner.get("name"):
            self.state["owner"] = {"session_id": owner.get("session_id"), "name": owner.get("name")}
        else:
            self.state.pop("owner", None)

    def stop_requested(self) -> bool:
        return os.path.exists(self.sw.path("supervisor.stop"))

    def wait(self, seconds: float) -> bool:
        """Sleep the interval in <=BEAT_SECS slices, beating between them; True when a stop or a SIGTERM
        cut it short (the loop top handles both). Tests override this to drive passes without sleeping."""
        end = time.time() + seconds
        while True:
            if self.stop_requested() or self.term_requested:
                return True
            remaining = end - time.time()
            if remaining <= 0:
                return False
            time.sleep(min(BEAT_SECS, remaining))
            self.beat()

    # -- one pass ----------------------------------------------------

    def _park(self, flag, seen: set, budget: PassBudget | None = None):
        """Park one flag and — given a `budget` — triage it at once: plan, apply a scriptable plan, mark
        the residue. An exception anywhere in that is quarantined as `supervisor_error-<key>` and the
        pass goes on with the next flag (ruling: one poison item may not take the pass down). Returns
        (item, created); (None, False) when the park itself failed. No budget = park only (the
        transport warning: nothing to classify)."""
        try:
            item, created = outbox.park(self.sw, flag)
            seen.add(item["id"])
            if created and item.get("severity") == "error":
                self._new_error_items.append((item["id"], item.get("category")))
            if created and item.get("category") == "cancelled":
                # A WARNING never enters `_new_error_items`, so the `flags` alert cannot carry this one
                # (and that path's error-only rule stays as it is): the cancelled item alerts once here,
                # on creation, the way `_park_done` alerts on the `done` item. A later rise re-triages
                # the item as news but raises no second alert.
                extra = flag.extra or {}
                self.alert(common.alert_body("cancelled", delta=extra.get("delta"), count=extra.get("cancelled_count")))
            if budget is not None:
                self._triage(item, budget)
            return item, created
        except Exception:  # noqa: BLE001 — quarantine, by design
            key = f"supervisor_error-{flag.key}"
            try:
                self._park_described(
                    outbox.Flag(
                        "supervisor_error",
                        key=key,
                        experiment_id=flag.experiment_id,
                        reason=flag.category,
                        excerpt=traceback.format_exc(),
                        severity="error",
                    )
                )
                seen.add(key)
            except Exception as exc:  # noqa: BLE001 — the outbox itself is broken: say so, keep going
                self.sw.event("supervisor_error", f"{key}: {exc}")
            return None, False

    def _triage(self, item: dict, budget: PassBudget) -> None:
        """The dispatch for one parked item.

        Re-planned only when it is NEWS — no triage yet, content changed since the last one, or a hold
        that has run out; an item under a live hold is skipped, a judged one is left alone (v1's DIFF:
        the same condition is not news twice). Then: `transport` -> nothing is known, ask next pass;
        `act` -> apply now (a `burst` counts against the pass's one remote act, local acts are free),
        mark what happened, and an ok act with no residue CLOSES the item — an item never survives
        its own fix; `hold` -> `hold_until` one interval out with `since` kept across re-plans;
        `residue` -> kind + guard. The act history rides along: `triage=` replaces the record, so the
        previous `acted` entries are carried into the new one before `acted=` appends.
        """
        now = time.time()
        hold_until = common._epoch(item.get("hold_until"))
        if hold_until is not None and hold_until > now:
            return
        prior = item.get("triage") if isinstance(item.get("triage"), dict) else None
        if prior is not None:
            stale = (common._epoch(prior.get("at")) or 0.0) < (common._epoch(item.get("changed_at")) or 0.0)
            expired_hold = prior.get("verdict") == "hold" and hold_until is not None and hold_until <= now
            if not stale and not expired_hold:
                return
        history = list((prior or {}).get("acted") or [])
        # A memory wait a session handed to the pass (`rx.py edit wait-memory`) that ends with the item a
        # judgment again (run past HOLD_MAX_SECS, a reset that did not land, the retries spent) is NEWS: the
        # run that asked for the wait already has a finished record for the item, and `outbox.handed` would
        # count it handed-and-done forever. `changed_at` is what that rule reads.
        news = {"changed_at": now} if triage.requested_wait(item) is not None else {}
        plan = triage.plan(self.sw, item, now=now)
        if plan.decision == "transport":
            return
        if plan.decision == "act":
            if plan.cost == "burst" and (budget.acts_remote >= 1 or now > budget.deadline):
                outbox.mark(self.sw, item, next_attempt_after=budget.next_pass)  # ONE remote-writing act per pass
                return
            self.beat()
            ok, detail = self.backend.apply(self.sw, plan, by="tick", locked=True)
            self.beat()
            budget.acts_remote += plan.cost == "burst"
            if ok is None:
                # The third state: a burst that did not connect. Nothing landed and nothing is
                # known, so the item stays UNMARKED — no `triage=`, no `acted` — and the next pass
                # re-plans it; the pass's one burst is spent all the same.
                self.sw.event("triage", f"{item['id']} {plan.action} transport {detail}")
                return
            if ok and not plan.residue_after:
                kind, guard = None, None
            elif ok:
                kind, guard = plan.residue_after, plan.guard
            else:
                kind = "R2"
                guard = (
                    f"the supervisor's {plan.action} did not land ({detail}) — apply it by hand with `rx.py edit` or escalate"
                )
            outbox.mark(
                self.sw,
                item,
                acted={"action": plan.action, "ok": ok, "detail": detail},
                kind=kind,
                guard=guard,
                triage={"row": plan.row, "verdict": "act", "why": plan.why, "acted": history},
                **(news if kind else {}),
            )
            self.sw.event("triage", f"{item['id']} {plan.action} ok={ok} {detail}")
            if ok and not plan.residue_after:
                outbox.resolve(self.sw, item["id"], by="supervisor")
            return
        if plan.decision == "hold":
            outbox.mark(
                self.sw,
                item,
                hold_until=now + self.interval,
                triage={
                    "row": plan.row,
                    "verdict": "hold",
                    "since": plan.params.get("since", now),
                    "why": plan.why,
                    "acted": history,
                },
            )
            return
        outbox.mark(
            self.sw,
            item,
            kind=plan.kind,
            guard=plan.guard,
            triage={"row": plan.row, "verdict": "residue", "why": plan.why, "acted": history},
            **news,
        )

    def _alert_new_items(self) -> None:
        """v1's `flags` alert: one line per pass naming the kinds of the error items CREATED this pass and
        STILL OPEN after triage — a crash the pass fixed and closed itself is provenance (fix_log, the
        resolved item), not news, and a re-parked item is the same news. Categories with their own body
        (`manifest_corrupt` etc.) would use it; local's four flag kinds share v1's wording."""
        still_open = {item["id"] for item in outbox.open_items(self.sw)}
        words = getattr(self.backend, "FLAG_KIND_WORDS", None)
        if not isinstance(words, dict):
            words = local.FLAG_KIND_WORDS
        kinds = sorted({words.get(c, c) for key, c in self._new_error_items if c and key in still_open})
        if kinds:
            self.alert(common.alert_body("flags", kinds=",".join(kinds)))
        self._new_error_items = []

    def _park_done(self, line: str) -> None:
        """The sweep's announcement IS its `done` item. The backend writes the SLOT skeleton once (slurm: from
        the fetched manifest; nothing when the fetch fails, P24), and `done_residue` reads the kind off that
        plus the file: R3 while there is narrative to write, R4 once report.md exists without SLOT lines.
        The `done` alert once, on the item's creation."""
        written = self.backend.report_skeleton(self.sw)
        kind, guard = done_residue(self.sw.path("report.md"), written, self.sw.backend)
        item, created = outbox.park(self.sw, outbox.Flag("done", key="done", reason="done", excerpt=line, severity="info"))
        if item.get("kind") != kind or item.get("guard") != guard:
            outbox.mark(self.sw, item, kind=kind, guard=guard)
        if created:
            counts = self.state.get("counts") or {}
            tally = ", ".join(f"{counts[k]} {k}" for k in ("completed", "failed", "escalated") if counts.get(k))
            self.alert(common.alert_body("done", tally=tally or "all experiments terminal"))

    def _park_described(self, flag) -> dict:
        """Park one of the clock's own items (a halt, a failing tick, a pass that raised, an unreadable
        manifest, an item whose handling raised): kind R4, with its category's instruction
        (`triage.clock_guard`), which the check-in prompt prints beside the item. No triage pass sees these
        items, so nothing else would write it."""
        item, _created = outbox.park(self.sw, flag)
        guard = triage.clock_guard(self.sw, flag.category)
        if item.get("kind") != "R4" or item.get("guard") != guard:
            outbox.mark(self.sw, item, kind="R4", guard=guard)
        return item

    def halt(self, breaker: str, excerpt: str = "", parked: bool = False) -> None:
        """The halt: `sweep_status=halted`, park `<breaker>_halt` R4 (forced by its suffix), write the
        `halt` event, record the breaker's alert body (`<breaker>_halt` in common.ALERT_BODIES — v1's
        wording; locally nothing halts). `parked=True` means the pass already parked the breaker's own
        item — the error verdict parks `tick_error`, the thing that happened — so no second item is made
        for the same news (the fold: one event, one item, one alert)."""
        self.state["sweep_status"] = "halted"
        category = f"{breaker}_halt"
        body = common.ALERT_BODIES.get(category)
        if not parked:
            self._park_described(
                outbox.Flag(category, key=category, reason=breaker, excerpt=excerpt or body or "", severity="error")
            )
        self.sw.event("halt", breaker)
        if body:
            self.alert(common.alert_body(category))

    def pass_once(self) -> None:
        sw, backend = self.sw, self.backend
        seen: set = set()
        self._alerts_this_pass = 0
        self._new_error_items = []
        with tick_lock(sw, self.beat):
            obs = backend.poll(sw)  # observe + finalize; NO launches; raises ManifestUnreadable
            self._remember_owner()  # lands with whichever flush this pass ends in
            if obs.verdict == "transport":  # rc 255 / timeout: nothing is known — no park, resolve or aging
                self.transport_streak += 1
                if self.transport_streak >= self.transport_park_at:
                    self._park(
                        outbox.Flag("transport", key="transport", reason="transport", excerpt=obs.detail, severity="warning"),
                        seen,
                    )
                self.flush()
                self.beat()
                return
            if obs.verdict == "busy":  # the remote lock was held: another session mid-tick — equally soft,
                self.flush()  # but not a transport failure, so the streak is untouched; not a tick either
                self.beat()
                return
            self.transport_streak = 0
            if obs.verdict == "error":
                # `tick_error` is the thing that happened; the halt parks no second item for it (the fold)
                self._park_described(
                    outbox.Flag("tick_error", key="tick_error", reason="tick_error", excerpt=obs.detail, severity="error")
                )
                self.halt("tick_error", obs.detail, parked=True)
                self.flush()
                self.beat()
                return
            now = time.time()
            budget = PassBudget(now=now, deadline=now + 0.5 * self.interval, next_pass=now + self.interval)
            for flag in obs.flags:
                self._park(flag, seen, budget)  # park + triage: a local reset is in the manifest before launch
            launch_flags = backend.launch(sw)  # local: the launch loop, same pass; slurm: no-op
            for flag in launch_flags:
                self._park(flag, seen, budget)  # a launch-half act lands now and relaunches next pass
            outbox.auto_resolve(sw, seen, lambda experiment_id: backend.terminal(sw, experiment_id))
            verdict, line = backend.digest(sw)
            flags = list(obs.flags) + list(launch_flags)
            self.state["ticks"] = int(self.state.get("ticks") or 0) + 1
            self.state["last_tick_line"] = backends.tick_line(verdict, line, flags)
            self.state["last_tick_at"] = round(time.time(), 2)
            self.state["counts"] = _counts(line)
            self._alert_new_items()
            if verdict == "done":
                # A finished sweep has nothing left for a breaker to protect: a halt here would
                # overwrite `done` and park an item asking a human to resume a sweep with no work.
                self._park_done(line)
                self.state["sweep_status"] = "done"
            else:
                breaker = backend.breakers(sw, outbox)
                if breaker:
                    self.halt(breaker)
            self.flush()
            self.beat()
        self.log(self.state["last_tick_line"])

    # -- the spawn decision ----------------------------------------

    def _last_spent(self, records) -> float:
        finished = [common._epoch(r.get("finished_at")) or 0.0 for r in records if _spent(r)]
        return max(finished) if finished else 0.0

    def _daily_cap(self, now: float) -> None:
        """`daily_cap` at most once per 24 h, deduplicated by the last alert event carrying the body."""
        body = common.alert_body("daily_cap")
        last = _last_alert_ts(self.sw, body)
        if last is not None and now - last < common.DAY_SECS:
            return
        self.sw.event("alert", body)

    def _fresh_limits(self) -> dict:
        """The check-in block as the file says NOW: `rx.py checkin --enable/--disable` must reach a live
        supervisor (v1 re-read pointer.json at every call site). A file that cannot be read this moment
        keeps the last good block — a torn read may not cost a spawn decision."""
        try:
            self.sw.limits = self.backend.load(self.sw.dir).limits
        except Exception:  # noqa: BLE001 — see docstring
            pass
        return self.sw.limits

    def maybe_spawn(self, final: bool = False):
        """Spawn a model run for the open judgment items not yet with a run — or decide not to, and say
        nothing was lost: every gate here DELAYS (items stay open and due). Returns spawn's result."""
        sw = self.sw
        limits = self._fresh_limits()
        if not limits.get("enabled"):
            return None
        checkin_lock = sw.path("checkin.lock")
        if final:
            # The sweep is over, so no later pass can retry: block on a running check-in instead of
            # skipping past it, for as long as such a run may legitimately take.
            try:
                with sliced_lock(checkin_lock, self.beat, float(limits["timeout_secs"]) + common.HANDED_GRACE_SECS):
                    pass
            except common.LockBusy:
                return None
        now = time.time()
        records = sw.records()
        if not final:
            if any(_in_flight(item, records, now, limits) for item in outbox.open_items(sw)):
                return None
            if lock_busy(checkin_lock):
                return None
        due = outbox.due(sw, now, records)
        if not due:
            return None
        if not limits.get("on_done") and all(item.get("category") == "done" for item in due):
            # v1's rule: a request that is only `done` is dropped when on_done is false — the finished
            # sweep gets no check-in. The item stays open for a human, and the drop is said once.
            if not self._on_done_skipped:
                self._on_done_skipped = True
                sw.event("checkin_skipped", "on_done false — the finished sweep gets no check-in")
            return None
        if (
            common.daily_count(sw.dir, now) >= int(limits["max_per_day"])
            or registry.machine_daily_count(now) >= common.MAX_PER_DAY_MACHINE
        ):
            self._daily_cap(now)
            return None
        forced = any(common.is_forced(item.get("category")) for item in due)
        if not final and not forced and now - self._last_spent(records) < float(limits["min_gap_secs"]):
            return None
        target = _resolve_spawn()
        keys = tuple(item["id"] for item in due)
        if target is _spawn_unavailable and keys == self._last_skipped:
            return None  # stand-in only: one `checkin_skipped` line per due-set, not one per pass
        self._last_skipped = keys
        result = target(sw, due, final)
        if result:
            self.state["last_spawn_at"] = round(now, 2)
        return result

    def _safe_spawn(self, final: bool = False) -> None:
        """A broken spawn path may not fail the clock (v1's rule): it is parked once, never a strike."""
        try:
            self.maybe_spawn(final)
        except Exception:  # noqa: BLE001 — see docstring
            self._park_described(
                outbox.Flag(
                    "supervisor_error",
                    key="supervisor_error-spawn",
                    reason="spawn",
                    excerpt=traceback.format_exc(),
                    severity="error",
                )
            )

    # -- the pass policy: strikes and the crashed path -----------------------

    def _strike(self, tb: str):
        """A pass that raised: park `supervisor_error-pass` R4 (count bumps on repeats), NO heartbeat,
        retry next pass; the third consecutive one is the crashed path."""
        self.strikes += 1
        self.log(tb.rstrip())
        self._park_described(
            outbox.Flag("supervisor_error", key="supervisor_error-pass", reason="pass", excerpt=tb, severity="error")
        )
        if self.strikes < STRIKES_MAX:
            return None
        self.state["sweep_status"] = "crashed"
        self.sw.event("alert", common.alert_body("clock_crash", rc=1))
        self.flush()
        self._safe_spawn(final=True)
        self.flush()
        self.log(f"supervisor: {STRIKES_MAX} consecutive pass failures — stopping (running experiments are untouched)")
        return 1

    def _crash_manifest(self, exc: ManifestUnreadable) -> int:
        """`ManifestUnreadable` from a poll: the crashed path AT ONCE, and the manifest is never written."""
        self.sw.event("alert", common.alert_body("manifest_unreadable"))
        self._park_described(
            outbox.Flag("manifest_corrupt", key="manifest_corrupt", reason=exc.reason, excerpt=exc.detail, severity="error")
        )
        self.state["sweep_status"] = "crashed"
        self.flush()
        self._safe_spawn(final=True)
        self.flush()
        self.log(f"supervisor: {exc.detail} — stopping; fix the manifest and `rx.py resume`")
        return 4

    def tick(self):
        """One pass under the strike policy. None = keep looping; an int = the loop's exit code."""
        try:
            self.pass_once()
        except ManifestUnreadable as exc:
            return self._crash_manifest(exc)
        except Exception:  # noqa: BLE001 — the strike policy IS the handler
            return self._strike(traceback.format_exc())
        self.strikes = 0
        if self.state["sweep_status"] in ("done", "halted"):
            self._safe_spawn(final=True)
            self.flush()
            self.log(f"supervisor: sweep {self.state['sweep_status']} — exiting")
            return 0
        self._safe_spawn()
        return None

    # -- the loop -----------------------------------------------------------

    def _stopped(self) -> int:
        try:
            os.remove(self.sw.path("supervisor.stop"))
        except OSError:
            pass
        self.state["sweep_status"] = "stopped"
        self.flush()
        self.sw.event("supervisor", "stop file seen — exiting (running experiments are untouched)")
        self.log("supervisor: stop file seen — exiting (running experiments are untouched)")
        return 0

    def _terminated(self) -> int:
        self.flush()  # sweep_status unchanged: a TERM is not a stop
        self.sw.event("supervisor", f"SIGTERM received pid={os.getpid()} — exiting (running experiments are untouched)")
        self.log("supervisor: SIGTERM received — exiting (running experiments are untouched)")
        return 0

    def _run_locked(self) -> int:
        registry.register(self.sw.dir, self.backend.name, self.sw.name)  # registration happens HERE and only here
        self.state["sweep_status"] = "running"
        self.flush()
        self.beat()  # startup beat: liveness is confirmable before a possibly long first pass
        self.sw.event("supervisor", f"started pid={os.getpid()} interval={int(self.interval)}s")
        self.log(f"supervisor: started pid={os.getpid()} interval={int(self.interval)}s dir={self.sw.dir}")
        while True:
            if self.stop_requested():
                return self._stopped()
            if self.term_requested:
                return self._terminated()
            rc = self.tick()
            if rc is not None:
                self._drop_unread_stop()
                return rc
            self.wait(self.interval)

    def _drop_unread_stop(self) -> None:
        """The loop is ending for another reason (a halt, the sweep done, the crashed path) while a stop file is
        on disk: `rx.py stop` wrote it during the pass, which reads it only at the loop's next turn. Nobody else
        reads it once this process is gone, and a file left behind makes the cron watchdog read the sweep as
        stopping for good, silent about a halted or crashed sweep. So it is removed here and the exit's own status kept:
        the supervisor stops, which is what the stop asked for, and a halt or a crash stays the news it is."""
        path = self.sw.path("supervisor.stop")
        if not os.path.exists(path):
            return
        with contextlib.suppress(OSError):
            os.remove(path)
        detail = f"stop file seen at exit with sweep_status={self.state.get('sweep_status')} — removed, the status kept"
        self.sw.event("supervisor", detail)
        self.log(f"supervisor: {detail}")

    def run(self) -> int:
        """The `_run` child: signals, the supervisor.lock for life, the loop. Returns the exit code."""
        signal.signal(signal.SIGHUP, signal.SIG_IGN)

        def _on_term(_signum, _frame) -> None:
            self.term_requested = True  # finish the current pass; the loop top exits

        signal.signal(signal.SIGTERM, _on_term)
        try:
            lock = common.lock(self.sw.path("supervisor.lock"), 0)
            lock.__enter__()
        except common.LockBusy:
            print("another supervisor holds the lock", file=sys.stderr)
            return 1
        try:
            return self._run_locked()
        finally:
            lock.__exit__(None, None, None)


def _counts(line: str) -> dict:
    counts = {}
    for token in line.split()[2:]:
        key, _sep, value = token.partition("=")
        if value.isdigit():
            counts[key] = int(value)
    return counts


def _spent(record: dict) -> bool:
    return str(record.get("outcome", "")).split(":")[0] in common.SPENT_OUTCOMES


def _in_flight(item: dict, records, now: float, limits: dict) -> bool:
    """A run has this item and has not written its record yet."""
    stamp = item.get("handed_stamp")
    if not stamp:
        return False
    if any(isinstance(r, dict) and r.get("stamp") == stamp for r in records):
        return False
    return outbox.handed(item, records, now, limits)


def _last_alert_ts(sw, body: str):
    """Epoch of the last `alert` event whose detail is `body`, or None."""
    last = None
    try:
        with open(sw.path("events.jsonl")) as f:
            for line in f:
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if ev.get("kind") == "alert" and ev.get("detail") == body:
                    last = common._epoch(ev.get("ts"))
    except OSError:
        return None
    return last


# ---------------------------------------------------------------- the verbs


def run(sweep_dir: str, interval: float | None = None) -> int:
    try:
        sup = Supervisor(sweep_dir, interval)
    except ManifestUnreadable as exc:  # `start` validated the manifest; it broke in between
        print(f"supervisor: {exc.detail} — not starting", file=sys.stderr)
        return 4
    return sup.run()


def _close_stop_causes(sw, was: str) -> list:
    """Close the open items that say why this sweep's clock stopped, for the user session that restarts it.

    A crashed clock leaves `supervisor_error-pass` or `manifest_corrupt` open, a halt its `<breaker>_halt` item
    or `tick_error`; a headless check-in may only describe them (`common.cause_item`). The session that restarts
    the sweep has fixed the cause, so the restart closes them. Left open for a separate `rx.py resolve`, they
    are still open at the new supervisor's first pass, which hands them to one more check-in (which then finds the item closed
    seconds later and has nothing to do). A cause that is
    not fixed parks its item again when a pass fails on it. A child that dies before its first pass parks
    nothing: `start` then returns 1 with the log tail, which is where the session that ran it reads the cause."""
    closed = []
    for item in outbox.open_items(sw):
        key, category = str(item.get("id") or ""), str(item.get("category") or "")
        if was == "crashed":
            hit = key == "supervisor_error-pass" or category == "manifest_corrupt"
        else:
            hit = category.endswith("_halt") or category == "tick_error"
        if hit and outbox.resolve(sw, key, by="user"):
            closed.append(key)
    return closed


def start(sweep_dir: str, interval: float | None = None, restarted_from: str | None = None) -> int:
    """Validate in the foreground, then detach `_run` exactly as v1's `spawn_supervisor` did: Popen with
    start_new_session, stdin from /dev/null, stdout+stderr appended to supervisor.log, the Claude session
    markers and the check-in markers scrubbed from the env (`supervisor_env`) — and wait for the child's first
    heartbeat. No `&`, no nohup, no setsid.
    `interval=None` leaves the child on the sweep's own default (local 60 s, a mirror its poll_secs).
    A headless check-in starts only a sweep whose status is `running` (HEADLESS_RESTART_REFUSALS). The check
    lives here, not in `resume`, because a local sweep restarts with `start` and every resume ends here.
    A restart of a crashed sweep, or of a halted one (`restarted_from="halted"`, from `resume`: the only caller
    that may start a halted sweep), closes the items that named the cause (`_close_stop_causes`) once nothing
    refuses the start, before the child exists. A halted sweep's status becomes `running` at that same point, so
    a refused restart leaves it halted with its item open."""
    sweep_dir = os.path.abspath(sweep_dir)
    try:
        backend = backends.for_dir(sweep_dir)
        sw = backend.load(sweep_dir)
    except ManifestUnreadable as exc:
        print(f"refused: {exc.detail}", file=sys.stderr)
        return 4
    if not backend.supervisable:
        print("refused: this sweep is not supervisable (courier mode)", file=sys.stderr)
        return 1
    refusal = getattr(backend, "refusal", None)
    why = refusal(sw) if callable(refusal) else None
    if isinstance(why, str) and why:
        print(f"refused: {why}", file=sys.stderr)
        return 1
    if registry.foreign(sweep_dir, registry.LOCAL_HOST):
        print(f"refused: this sweep belongs to another host (owner_host={sw.owner.get('host')})", file=sys.stderr)
        return 1
    status = read_state(sweep_dir).get("sweep_status")
    if status == "halted" and restarted_from != "halted":
        print("refused: the sweep is halted — `rx.py resume --acknowledge-halt` after fixing the cause", file=sys.stderr)
        return 1
    if headless() and status in HEADLESS_RESTART_REFUSALS:
        print(f"refused: {HEADLESS_RESTART_REFUSALS[status]}", file=sys.stderr)
        return 1
    project_root = local.project_root(sw) if backend is local else None
    if project_root and not os.path.isdir(project_root):
        print(f"refused: project_root is not a directory: {project_root}", file=sys.stderr)
        return 1
    if lock_busy(sw.path("supervisor.lock")):
        alive, beat = supervisor_alive(sweep_dir)
        who = f"pid={beat['pid']}" if alive and beat else "pid unknown (no fresh heartbeat yet)"
        print(f"refused: already running {who}", file=sys.stderr)
        return 1
    try:
        os.remove(sw.path("supervisor.stop"))  # a stale request from a stop that found nobody to stop
    except OSError:
        pass
    if status == "halted":  # acknowledged by `resume`; written only now, with nothing left to refuse the start
        state = read_state(sweep_dir)
        state["sweep_status"] = "running"
        common.atomic_write_json(os.path.join(sweep_dir, "state.json"), state)
    if status in ("crashed", "halted") and not headless():
        closed = _close_stop_causes(sw, status)
        if closed:
            print(f"closed with the restart: {', '.join(closed)}")
    since = time.time() - 0.01  # the beat's ts is rounded to 2 decimals; never miss it by the rounding
    argv = [sys.executable, RX_PY, "_run", "--sweep-dir", sweep_dir]
    if interval is not None:
        argv += ["--interval", str(interval)]
    log_path = sw.path("supervisor.log")
    global LAST_CHILD
    with open(log_path, "ab") as logf:
        LAST_CHILD = proc = subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=logf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            cwd=project_root or sweep_dir,
            env=supervisor_env(),
        )
    if wait_heartbeat(sweep_dir, since, proc, START_WAIT_SECS):
        print(f"supervisor_pid={proc.pid} log={log_path}")
        return 0
    print(f"start failed: no heartbeat from the child pid={proc.pid} (child rc={proc.poll()}). Log tail:", file=sys.stderr)
    for line in local.tail(log_path) or []:
        print(f"  {line}", file=sys.stderr)
    return 1


def stop(sweep_dir: str) -> int:
    """Touch `supervisor.stop`, wait for the loop to consume it. Running experiments are untouched.

    With no supervisor alive, `_stop_without_supervisor` records a `running` sweep as stopped itself
    (left `running`, the cron watchdog reads the silence as a dead clock and restarts it) and keeps any other
    status. A supervisor that holds its lock without a live heartbeat yet is starting: it is stopped
    through the file like a live one, and the wait ends once the lock is free (a `stopped` read while the
    lock is held may be the status a starting supervisor has not yet replaced).

    The supervisor can also leave during the wait without reading the file: a breaker halts it, the sweep
    finishes, it takes the crashed path (those exits remove the file themselves, `_drop_unread_stop`), or it is
    killed. The wait then ends on a supervisor that is gone with a status other than `stopped`, and `_settle_stop`
    finishes the stop as if no supervisor had been there: a `running` sweep is recorded stopped, any other status
    is kept, and no stop file is left behind. A file left there would make the cron watchdog read the sweep as
    stopping for good, silent about a halted or crashed sweep. The 15-second timeout (rc 1) leaves the file in
    place for a supervisor that is still alive: its loop reads it at the next turn, or removes it on its way out.
    """
    sweep_dir = os.path.abspath(sweep_dir)
    alive, beat = supervisor_alive(sweep_dir)
    if not alive:
        rc = _stop_without_supervisor(sweep_dir, beat)
        if rc is not None:
            return rc
    pid = beat["pid"] if alive else "unknown"  # a stale beat names a dead supervisor, not the starting one
    stop_path = os.path.join(sweep_dir, "supervisor.stop")
    with open(stop_path, "a"):
        pass
    lock_path = os.path.join(sweep_dir, "supervisor.lock")
    deadline = time.time() + STOP_WAIT_SECS
    while time.time() < deadline:
        status = read_state(sweep_dir).get("sweep_status")
        alive, latest = supervisor_alive(sweep_dir)
        if alive:
            pid = latest["pid"]
        # `stopped` with the lock still held is a stale status under a supervisor that is starting (it
        # has not written `running` yet) or still on its way out: the stop is done once the lock is free.
        if status == "stopped" and not lock_busy(lock_path):
            print(f"stopped pid={pid} (sweep_status={status}; running experiments are untouched)")
            return 0
        if not (alive or lock_busy(lock_path)):
            settled = _settle_stop(sweep_dir)  # None: a restart took the lock meanwhile; wait on that one
            if settled is not None:
                return _gone_during_stop(sweep_dir, pid, *settled)
        time.sleep(0.3)
    print(
        f"still running pid={pid} after {int(STOP_WAIT_SECS)}s; the stop file is in place and will be honored",
        file=sys.stderr,
    )
    return 1


def _settle_stop(sweep_dir: str):
    """Finish a stop that no supervisor will read, under `supervisor.lock` (which a supervisor holds for its whole
    life, so one the cron watchdog starts meanwhile cannot run on top of the write): a `running` sweep is recorded
    `stopped`, as the loop records it on seeing the stop file (state.json rewritten with every stored field kept);
    done, halted, crashed and stopped are the sweep's own verdicts and are kept; the stop file is removed either
    way. Returns (the status found, whether it was recorded stopped), or None when a supervisor holds the lock
    (it is starting) and nothing was touched."""
    try:
        with common.lock(os.path.join(sweep_dir, "supervisor.lock"), 0):
            state = read_state(sweep_dir)  # read under the lock: no supervisor can write it now
            status = state.get("sweep_status")
            if status == "running":
                state["sweep_status"] = "stopped"
                common.atomic_write_json(os.path.join(sweep_dir, "state.json"), state)
            with contextlib.suppress(OSError):
                os.remove(os.path.join(sweep_dir, "supervisor.stop"))
            return status, status == "running"
    except common.LockBusy:
        return None


def _record_stop_event(sweep_dir: str, why: str) -> None:
    common.event(sweep_dir, "supervisor", f"{why}: sweep_status running -> stopped (running experiments are untouched)")


def _gone_during_stop(sweep_dir: str, pid, status, recorded: bool) -> int:
    """`stop`'s wait ended on a supervisor that is gone, after `_settle_stop` finished the stop: say what it found."""
    if recorded:
        _record_stop_event(sweep_dir, f"supervisor pid={pid} exited during `rx.py stop` without reading the stop file")
        print(
            f"supervisor pid={pid} exited without reading the stop file: recorded sweep_status=stopped (was running), "
            "so the cron watchdog will not restart it; running experiments are untouched"
        )
    elif status == "stopped":  # it read the file and exited between two looks of the wait
        print(f"stopped pid={pid} (sweep_status={status}; running experiments are untouched)")
    else:
        print(
            f"supervisor pid={pid} exited with sweep_status={status} before it read the stop file: the status is kept "
            "and no stop file is left behind; running experiments are untouched"
        )
    return 0


def _stop_without_supervisor(sweep_dir: str, beat) -> int | None:
    """`stop` when no supervisor is alive. Returns the exit code, or None when a supervisor holds
    `supervisor.lock` without a live heartbeat (it is starting): the caller stops that one through the file.

    `_settle_stop` does the work: `sweep_status` running (as `rx.py status` and the cron watchdog read it, a
    missing state.json included) -> recorded `stopped`, one `supervisor` event; any other status kept. A stop
    file an earlier stop left behind is removed in both cases: no supervisor will read it.
    """
    gone = "none" if not beat else f"pid {beat.get('pid')} is gone"
    markers = ("state.json", "manifest.json", "pointer.json")
    if not any(os.path.isfile(os.path.join(sweep_dir, name)) for name in markers):  # a mistyped --sweep-dir
        print(f"no supervisor running (heartbeat: {gone})")
        return 0
    settled = _settle_stop(sweep_dir)
    if settled is None:
        return None
    status, recorded = settled
    if not recorded:
        print(f"no supervisor running (heartbeat: {gone}); sweep_status={status} unchanged")
        return 0
    _record_stop_event(sweep_dir, f"stop with no live supervisor (heartbeat: {gone})")
    print(
        f"no live supervisor (heartbeat: {gone}): recorded sweep_status=stopped (was running), "
        "so the cron watchdog will not restart it; running experiments are untouched"
    )
    return 0


def resume(sweep_dir: str, acknowledge_halt: bool = False, interval: float | None = None) -> int:
    """stopped|crashed|done (or no state) -> start; halted -> refused unless the halt is acknowledged by a
    user session: `start` then sets `running`, once nothing refuses it, and starts. Headless refusals: a halt is never acknowledged headless
    (here), and a stopped, crashed or done sweep is never restarted headless (in `start`, which every resume
    ends in: v1's stopped rule, widened to every status but `running`; both backends — restarting a dead
    clock on a RUNNING sweep stays allowed)."""
    sweep_dir = os.path.abspath(sweep_dir)
    state = read_state(sweep_dir)
    was_halted = state.get("sweep_status") == "halted"
    if was_halted:
        if not acknowledge_halt:
            print(
                "refused: the sweep is halted — fix the parked cause, then `rx.py resume --acknowledge-halt`", file=sys.stderr
            )
            return 1
        if headless():
            print(f"refused: {HEADLESS_HALT_REFUSAL}", file=sys.stderr)
            return 1
    return start(sweep_dir, interval, restarted_from="halted" if was_halted else None)


def status_facts(sweep_dir: str, refresh: bool = False) -> dict:
    """Everything `rx.py status` prints, as one dict (the --json shape)."""
    sweep_dir = os.path.abspath(sweep_dir)
    backend = backends.for_dir(sweep_dir)
    sw = backend.load(sweep_dir)
    state = read_state(sweep_dir)
    alive, beat = supervisor_alive(sweep_dir)
    items = outbox.open_items(sw)
    beat_age = registry.beat_age(sweep_dir)
    is_courier = getattr(backend, "is_courier", None)
    foreign = registry.foreign(sweep_dir, registry.LOCAL_HOST)
    held = nextstep.in_flight(sw, items)
    facts = {
        "name": sw.name,
        "dir": sw.dir,
        "backend": backend.name,
        "state": state,
        "heartbeat": beat,
        "heartbeat_age_s": beat_age,
        "alive": alive,
        "last_tick_line": state.get("last_tick_line"),
        "open_items": [
            {
                "id": i.get("id"),
                "category": i.get("category"),
                "kind": i.get("kind"),
                "severity": i.get("severity"),
                "hands": i.get("hands"),
                "age_s": None
                if common._epoch(i.get("created_at")) is None
                else round(time.time() - common._epoch(i.get("created_at"))),
            }
            for i in items
        ],
        "last_checkin": registry.last_checkin(sweep_dir),
        "refreshed": None,
        # what to do with all of the above (`nextstep`): the wording follows who asks
        "next": nextstep.next_step(
            sw,
            backend,
            state,
            alive,
            beat,
            beat_age,
            items,
            headless=headless(),
            has_state=os.path.isfile(os.path.join(sweep_dir, "state.json")),
            courier=bool(callable(is_courier) and is_courier(sw)),
            foreign_host=(str(sw.owner.get("host") or "another host") if foreign else None),
            held=(held or {}).get("ids", ()),
        ),
        "in_flight": held,
        "supervisor_holds": nextstep.supervisor_holds(items),
        "waiting_fixes": nextstep.waiting_fixes(sw, items),
    }
    pointer = getattr(sw, "pointer", None)
    if isinstance(pointer, dict):  # a mirror: where the sweep really is
        facts["cluster"] = pointer.get("cluster")
        facts["remote"] = f"{pointer.get('ssh_host')}:{pointer.get('remote_log_dir')}"
    if refresh:
        snapshot = getattr(backend, "snapshot", None)
        if backend.name != "local" and callable(snapshot):
            # a mirror's refresh is a READ-ONLY remote look (v1's `status --refresh`): a poll would run a
            # submitting tick and race the supervisor's clock over the remote manifest
            facts["refreshed"] = snapshot(sw)
        else:
            with sw.lock("tick.lock", STATUS_REFRESH_LOCK_SECS):
                obs = backend.poll(sw)  # observe only: no launch, no outbox
                verdict, line = backend.digest(sw)
            facts["refreshed"] = {
                "line": backends.tick_line(verdict, line, obs.flags),
                "flags": backend.flag_lines(obs.flags),
            }
    return facts


def status(sweep_dir: str, as_json: bool = False, refresh: bool = False) -> int:
    try:
        facts = status_facts(sweep_dir, refresh)
    except ManifestUnreadable as exc:
        print(f"status: {exc.detail}", file=sys.stderr)
        print(f"next: {nextstep.unreadable(os.path.abspath(sweep_dir), headless())}", file=sys.stderr)
        return 4
    except common.LockBusy:
        print(
            f"status: tick.lock held for more than {STATUS_REFRESH_LOCK_SECS}s — a pass is running, try again", file=sys.stderr
        )
        return 5
    if as_json:
        print(json.dumps(facts, indent=1))
        return 0
    state = facts["state"]
    beat = facts["heartbeat"] or {}
    print(f"sweep: {facts['name']} backend={facts['backend']} dir={facts['dir']}")
    if facts.get("remote"):
        print(f"remote: {facts['remote']} cluster={facts.get('cluster')}")
    print(
        f"sweep_status={state.get('sweep_status')} ticks={state.get('ticks')} "
        f"last_tick_at={_age_text(state.get('last_tick_at'))} last_spawn_at={_age_text(state.get('last_spawn_at'))}"
    )
    print(
        f"heartbeat: age={common.age_text(facts['heartbeat_age_s'])} pid={beat.get('pid')} pass={beat.get('pass')} "
        f"alive={'yes' if facts['alive'] else 'no'}"
    )
    print(f"last_tick_line: {facts['last_tick_line']}")
    print(f"open items: {len(facts['open_items'])}")
    for item in facts["open_items"]:
        print(
            f"  {item['id']}  {item['category']}  kind={item['kind']}  {item['severity']}  hands={item['hands']}  age={common.age_text(item['age_s'])}"
        )
    last = facts["last_checkin"]
    if last:
        print(
            f"last check-in: outcome={last['outcome']} items={','.join(last['triggers'])} age={common.age_text(last['age_s'])}"
        )
    else:
        print("last check-in: none")
    if facts["refreshed"]:
        print(f"refreshed: {facts['refreshed']['line']}")
        for line in facts["refreshed"]["flags"]:
            print(f"  {line}")
    for line in nextstep.lines(facts, headless()):
        print(line)
    return 0


def _age_text(epoch) -> str:
    stamp = common._epoch(epoch)
    return "never" if stamp is None else f"{int(time.time() - stamp)}s ago"
