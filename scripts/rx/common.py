#!/usr/bin/env python3
"""Runner-generic core of the v2 runner stack: constants, plumbing, the Sweep handle.

WHY this file exists: both backends, the supervisor, the registry, the outbox, the survey and the
check-in wrapper all need the same handful of primitives — atomic writes, the events.jsonl line, the
spend window, the environment scrub, a lock. v1 spread them over its check-in module and its state
module, so several thresholds had two homes and one of the copies was always the stale one. One
home here; nothing imports a sibling back.

Everything ported from v1 keeps its NAME and its BODY. That is not nostalgia: DEFAULT_CHECKIN_LIMITS'
keys are read straight out of `checkin` blocks written into live manifest.json / pointer.json files
months ago, and a live sweep must be adoptable by v2 without migrating its state.

Stdlib only, and no import of any rx sibling but `rx.paths` and `rx.site_defaults`, which import
nothing: everything imports this file, so it may import nothing back. Timestamps are epoch seconds everywhere (events.jsonl `ts`, heartbeat `ts`, outbox stamps).
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
import errno
import fcntl
import json
import os
import shutil
import time

from rx import paths, site_defaults

DAY_SECS = 86400

# Headless check-in: one bounded `claude -p` run on error parks, halts and done — a daemon's only
# way to reach a human-equivalent responder. The default is `site_defaults.CHECKIN_ENABLED`; each runner
# exposes a per-sweep `--enable`/`--disable`. claude_bin None = resolve at spawn
# time (resolve_bin). KEYS ARE FROZEN: live sweeps carry them in their own `checkin` block — and a
# key dropped from here (v1's `max_budget_usd`) still merges in from such a block, unread.
DEFAULT_CHECKIN_LIMITS: dict = {
    "enabled": site_defaults.CHECKIN_ENABLED,
    "on_done": True,
    "model": "opus",
    "max_turns": 40,
    "timeout_secs": 1800,
    "term_grace_secs": 30,
    "min_gap_secs": 600,
    "max_per_day": 12,
    "claude_bin": None,
}

# A process started from a Claude Code Bash call inherits that session's markers, including a
# messaging socket that dies with the session. A `claude -p` launched with those behaves as a
# nested tool call of a session that no longer exists, so a check-in always gets them stripped.
CHECKIN_DROP_PREFIXES = ("CLAUDE_CODE_", "ANTHROPIC_")
CHECKIN_DROP_EXACT = ("CLAUDECODE", "CLAUDE_PID", "CLAUDE_EFFORT")

# Outcome prefixes of a check-in that SPENT a model run: max_per_day counts them, and min_gap
# paces from them. `lost` is one of them because a killed run had already spawned claude — and
# because a wrapper that dies every time would otherwise re-spawn itself without a bound.
SPENT_OUTCOMES = ("ok", "error", "timeout", "lost")

# ALERT STYLE — the contract for every alert any part of the stack records, and its single
# statement: an alert body is one events.jsonl line a person reads when catching up on the sweep —
# plain words, what it means for the sweep, one action. No paths, shell commands or exit codes; the
# agent finds that detail in attention//events.jsonl.
CTA = 'Open Claude Code and say: "check experiments"'
CAP_NOTICE = "Check-ins are capped for today; parked items wait for you."

# The bodies themselves, so the wording exists once and every clock composes it the same way.
# {field} slots are filled by the caller (alert_body); the CTA is appended, never restated.
# The first group is what a supervisor says about ITS OWN sweep; the second is what the survey
# says about a sweep whose supervisor is gone — same contract, other vantage point.
ALERT_BODIES = {
    "manifest_unreadable": (
        "Stopped: the sweep's bookkeeping file (manifest) is unreadable, so nothing is advancing. "
        "Running experiments are untouched."
    ),
    "clock_crash": (
        "Stopped: the sweep's clock crashed (supervisor exit {rc}), so nothing is advancing. Running experiments are untouched."
    ),
    "flags": "Attention: some experiments need review ({kinds}); the rest keep running.",
    # A `cancelled` count that rose while the supervisor was LIVE: Cancel Mode stops the supervisor
    # before it cancels, so this is a partial or external cancellation. Its item is a WARNING, which the
    # `flags` line (error items only) never carries, so the supervisor says this once on creation.
    "cancelled": (
        "Attention: {delta} experiments were cancelled outside Cancel Mode ({count} cancelled in all); the rest keep running."
    ),
    "done": "Finished: {tally}.",
    "daily_cap": CAP_NOTICE,
    # A run was handed the same item three times and never closed it: no fourth run is spawned, so
    # this line is the whole of the hand-off to the human. See outbox.due.
    "hands_exhausted": (
        "Needs you: parked item {item} went to three check-in runs and none of them closed it, so no "
        "further run will be spawned for it. The rest of the sweep keeps running."
    ),
    # A spawn found no claude to run (checkin.spawn): the parked items stay open and are handed
    # again, bounded by `hands`; this line is how the human learns the responder is missing.
    "no_binary": (
        "Unanswered: a check-in could not start because the claude program was not found on this machine, "
        "so the parked items are waiting for you. Running experiments are untouched."
    ),
    # --- the survey's conditions ---
    "local_dead": (
        "Stalled: the clock process that advances this sweep is dead (last sign of life: {detail}) with "
        "experiments still unfinished — nothing is advancing. Running experiments are untouched."
    ),
    # The surveyor's vantage on an unreadable manifest: it cannot tell whether the clock is still
    # turning, only that the sweep cannot get anywhere. `manifest_unreadable` above is the clock's
    # own words for the same file, said as it stops.
    "manifest_corrupt": "Broken: the sweep's bookkeeping file (manifest) is unreadable, so the sweep cannot advance.",
    "slurm_halted": (
        "Still halted: the sweep hit a safety stop and is waiting for review. Jobs already in the queue "
        "keep running; nothing new is submitted."
    ),
    # The same halt on the local backend: there is no queue there, so the second sentence differs.
    "local_halted": (
        "Still halted: the sweep hit a safety stop and is waiting for review. Experiments already "
        "running keep running; nothing new is launched."
    ),
    # The supervisor gave up after three consecutive failed passes and wrote `crashed`. Unlike a
    # halt, nobody chose this — but the survey still never restarts it: three failures in a row is a
    # broken sweep, and a restart loop would only re-break it every fifteen minutes.
    "supervisor_crashed": (
        "Stopped: the process that advances this sweep gave up after three failed attempts in a row, "
        "so nothing new is starting. Running experiments are untouched."
    ),
    "slurm_dead": (
        "Unwatched: the supervisor process that babysits this sweep is dead (last sign of life: {detail}). "
        "Cluster jobs keep running, but crashes go unhandled and nothing new is submitted."
    ),
    # --- the supervisor's halts (v1's SLURM clock `halt` / the tick_error halt, composed verbatim;
    # `Supervisor.halt` records the body whose key is `<breaker>_halt`) ---
    "first_wave_halt": (
        "Halted: most of the first wave of jobs crashed — the config is likely broken (first_wave_halt). "
        "Jobs already in the queue keep running; nothing new is submitted until you review."
    ),
    "crash_storm_halt": (
        "Halted: many jobs crashed within a short window (crash_storm_halt). "
        "Jobs already in the queue keep running; nothing new is submitted until you review."
    ),
    "attention_overflow_halt": (
        "Halted: too many unresolved failures piled up (attention_overflow_halt). "
        "Jobs already in the queue keep running; nothing new is submitted until you review."
    ),
    "tick_error_halt": (
        "Halted: the cluster-side check script is failing (tick_error), so the sweep cannot be watched "
        "or advanced. Jobs already in the queue keep running."
    ),
}


def alert_body(key: str, **fields: str) -> str:
    """One alert line: the named body with its slots filled, plus the CTA. Raises on an unknown key."""
    return f"{ALERT_BODIES[key].format(**fields)} {CTA}"


# ---------------------------------------------------------------- thresholds (one home)

LOCAL_STALE_SECS = 300  # a local supervisor beats every <=5 s; 5 min of silence is a dead clock
DEFAULT_POLL_SECS = 300  # slurm supervisor poll interval when pointer.json does not set one
REALERT_SECS = 12 * 3600  # a condition that persists re-alerts at most this often
MAX_ALERTS_PER_RUN = 6  # ceiling per alerter pass: a machine-wide breakage may not flood a sweep
CHECKIN_TAIL_BYTES = 65536  # only the last checkins.jsonl record is wanted; never read the whole log
# `cancelled` is no current local status, but the older local runner wrote it: a manifest of only
# completed/cancelled rows is a finished sweep, not a live one.
TERMINAL_LOCAL = {"completed", "failed", "escalated", "cancelled"}
SLURM_ACTIVE = ("running", "halted")  # sweep_status values that still have work to do
HOLD_MAX_SECS = 3 * 3600  # a memory-gated hold that never clears stops being pacing and becomes news


def stale_secs(backend, poll_secs=None) -> float:
    """How much supervisor silence is a dead clock: 5 min local, 3 polls on SLURM.

    The SLURM supervisor sleeps its whole poll interval between beats in v1's design, so one missed
    beat is normal and three is not; the local supervisor beats every 5 s whatever the interval.
    One rule for the survey (`survey.stale_after`) and for `rx.py status` (`nextstep.stale_after`).
    """
    if backend != "slurm":
        return float(LOCAL_STALE_SECS)
    try:
        poll = float(poll_secs or DEFAULT_POLL_SECS)
    except (TypeError, ValueError):
        poll = float(DEFAULT_POLL_SECS)
    return 3.0 * poll


# ---------------------------------------------------------------- v2 bounds

# Per-machine ceiling on model spawns in a rolling day, beside the per-sweep `max_per_day`: room for
# three sweeps at their own daily cap. Both caps DELAY (items stay open), neither drops.
MAX_PER_DAY_MACHINE = 24

# How many model runs one item may be handed before the stack stops re-diagnosing it and tells the
# human instead (outbox.due rewrites it R4 at this count).
HANDS_MAX = 3

# The only size bound on the outbox: more open error items than this is itself the news.
OVERFLOW_MAX = 20

# Categories whose item may not wait for min_gap: the sweep is over, or nothing is advancing.
FORCED_CATEGORIES = {"done", "tick_error", "clock_crash", "manifest_corrupt", "supervisor_dead"}

# Categories the supervisor auto-resolves when their condition stops being derived (they describe a
# moment, not a state: the next pass re-parks them if they are still true). `code_drift` is the SLURM
# tick's DRIFT line: the first pass whose tick prints none has the checkout back on git_hash. `quota` is
# the tick's QUOTA line for a withheld batch: the first pass whose tick ASKED quota.sh and printed no line
# for that batch has it submitted (or no longer pending); a pass that got no answer re-derives the item
# instead of closing it (`slurm._unanswered_quota`), so a wedged quota probe cannot close and re-page it.
TRANSIENT_CATEGORIES = {"transport", "submit_cap", "contradictory", "stalled", "launch_hold", "code_drift", "quota"}

# A warning item with an R4 residue: handed to a run to DESCRIBE, never closed by one — the human
# decides, so `cmd_resolve` refuses a headless resolve and a user session closes it after reading sacct.
DESCRIBE_ONLY_CATEGORIES = {"cancelled"}

# The clock's own items that name why a sweep stands still: a failing tick's halt, a pass that raised, an
# unreadable manifest — and every `<breaker>_halt` (`cause_item`). Such an item stays open until a user
# session has fixed the cause and restarted the sweep; a check-in that closed one would take the cause out
# of `rx.py status` while the sweep still stands, so `cmd_resolve` refuses a headless resolve.
CAUSE_CATEGORIES = {"tick_error", "supervisor_error", "manifest_corrupt"}

# Grace added to `timeout_secs` before a handed run with no record counts as gone (outbox.handed).
# A run is terminated at timeout_secs and given term_grace_secs to die; the extra minute covers the
# record write and a slow filesystem. A sweep that overrides term_grace_secs does not move this: it
# is a floor on "how long may a run still be in flight", not a bound on the run.
HANDED_GRACE_SECS = DEFAULT_CHECKIN_LIMITS["term_grace_secs"] + 60


def is_forced(category) -> bool:
    """True when this category's item forces a spawn: FORCED_CATEGORIES plus every `*_halt`.

    A halt is spelled `<what>_halt` by the backend that raised it (`first_wave_halt`,
    `attention_overflow_halt`, ...), so the suffix is the rule rather than a list to keep in sync.
    """
    category = str(category or "")
    return category in FORCED_CATEGORIES or category.endswith("_halt")


def cause_item(category) -> bool:
    """True for an item a headless check-in describes and never closes: CAUSE_CATEGORIES plus every `*_halt`."""
    category = str(category or "")
    return category in CAUSE_CATEGORIES or category.endswith("_halt")


# ---------------------------------------------------------------- generic helpers


def default_state_dir() -> str:
    """The stack's state directory. RX_STATE_DIR is AUTHORITATIVE (the selftest seam): when it is
    set nothing here ever reads the real state dir (`paths.STATE_DIR`, ~/.claude/state by default).
    CLAUDE_HOOKS_STATE_DIR stays honored because the two hooks have passed it since v1."""
    return os.environ.get("RX_STATE_DIR") or os.environ.get("CLAUDE_HOOKS_STATE_DIR") or paths.STATE_DIR


def ensure_private_dir(path: str) -> None:
    """Create the state directory with mode 0o700 when it does not exist yet; an existing one is left as it is
    (its owner may have chosen its mode)."""
    if os.path.isdir(path):
        return
    os.makedirs(path, mode=0o700, exist_ok=True)
    try:
        os.chmod(path, 0o700)  # makedirs' mode is masked by the umask
    except OSError:
        pass


def merge(base: dict, override: dict | None) -> dict:
    """`base` with `override`'s keys merged in, recursively. A non-dict override is IGNORED.

    A manifest that spells `checkin: "yes"` is garbled, not absent — and the verdict on a garbled
    block belongs to registry.checkin_block_enabled (which reads it as off, the side that never
    spawns). Raising here instead would leave the caller a permanent no-op with one failure a pass.
    """
    out = dict(base)
    if not isinstance(override, dict):
        return out
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = value
    return out


def atomic_write_text(path: str, text: str) -> None:
    """Write `text` to `path` through a temp file in the same directory and a rename, so a reader never
    sees a torn file. The temp name is unique per writer (pid plus a random suffix), so two writers that
    share no lock cannot truncate each other's temp file; it ends in `.tmp`, which no directory scan in
    the stack reads (they match `.json` or `.md` names)."""
    tmp = f"{path}.{os.getpid()}.{os.urandom(3).hex()}.tmp"
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_json(path: str, obj: object) -> None:
    atomic_write_text(path, json.dumps(obj, indent=1))


def read_json(path: str, default: object = None) -> object:
    """The one JSON read: the union of v1's two copies (its check-in module's and its state module's).

    OSError and ValueError both degrade to `default` — this is on the hook path, where a missing
    file, a torn write and an unreadable NFS directory must all read as "no fact", never a crash.
    """
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def scrub_claude_env(environ: dict | None = None) -> dict:
    """Environment for a headless check-in: the caller's, minus the Claude session markers.

    Everything else is kept (HOME, USER, LANG/LC_*, TERM, SSH_*, XDG_*, RX_* selftest seams);
    ~/.local/bin is prepended to PATH because that is where the `claude` binary lives and a
    daemon's PATH may predate the install.
    """
    source = os.environ if environ is None else environ
    env = {
        key: value
        for key, value in source.items()
        if key not in CHECKIN_DROP_EXACT and not key.startswith(CHECKIN_DROP_PREFIXES)
    }
    local_bin = os.path.expanduser("~/.local/bin")
    path = env.get("PATH", "")
    if local_bin not in path.split(os.pathsep):
        env["PATH"] = f"{local_bin}{os.pathsep}{path}" if path else local_bin
    return env


def executable(path: str | None) -> bool:
    return bool(path) and os.path.isfile(path) and os.access(path, os.X_OK)


def resolve_bin(limits: dict, seam_env_name: str) -> str | None:
    """<seam_env_name> (selftest seam) -> limits.claude_bin -> PATH -> ~/.local/bin/claude.

    The seam is AUTHORITATIVE: set-but-missing resolves to None instead of falling through, so
    a stub-driven test can never reach the real claude.
    """
    seam = os.environ.get(seam_env_name)
    if seam:
        return seam if executable(seam) else None
    for candidate in (limits.get("claude_bin"), shutil.which("claude"), os.path.expanduser("~/.local/bin/claude")):
        if executable(candidate):
            return candidate
    return None


def age_text(age) -> str:
    """Human/agent-facing age: 'none' when there is no beat, else whole seconds."""
    return "none" if age is None else f"{int(age)}s"


def _epoch(value):
    """Epoch from a stored timestamp: a bare number, or an ISO-8601 string (v1 wrote those).

    Every v2 stamp is a number; this stays because adopted v1 sweeps carry ISO strings in their
    attention items and check-in records, and those must keep reading correctly.
    """
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str) and value.strip():
        try:
            return datetime.datetime.fromisoformat(value.strip()).timestamp()
        except ValueError:
            return None
    return None


# ---------------------------------------------------------------- sweep-dir plumbing

# The report skeleton's own slot syntax: a line still carrying one is narrative nobody has written.
SLOT_MARK = "<!-- SLOT:"


def report_state(path: str) -> str:
    """ "absent" | "slots" | "written" for a sweep's `report.md` — the one reader of that file, shared
    by the supervisor's `done` kind/guard and the outbox's refusal of a model resolve.

    "absent" covers a missing file and anything unreadable (a directory of that name included).
    """
    try:
        with open(path) as f:
            text = f.read()
    except OSError:
        return "absent"
    return "slots" if SLOT_MARK in text else "written"


def event(sweep_dir: str, kind: str, detail: str = "") -> str:
    """One events.jsonl line in the supervisor's event shape. Best effort, never raises.

    `kind="alert"` is the durable record of something a person needs to know (see ALERT STYLE
    above). O_APPEND line writes, so this interleaves safely with the daemon that owns the file.
    Returns "" when the line landed, else the error text.
    """
    line = json.dumps({"ts": round(time.time(), 2), "kind": kind, "exp": None, "detail": str(detail)[:500]})
    try:
        with open(os.path.join(sweep_dir, "events.jsonl"), "a") as f:
            f.write(line + "\n")
    except OSError as exc:
        return str(exc)
    return ""


def read_records(sweep_dir: str) -> list[dict]:
    """Every checkins.jsonl record, oldest first; unparseable lines skipped, not fatal."""
    records: list[dict] = []
    try:
        with open(os.path.join(sweep_dir, "checkins.jsonl")) as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        return []
    return records


def daily_count(sweep_dir: str, now: float) -> int:
    """Check-ins that actually spent something in the last 24 h — the max_per_day budget.

    SPENT_OUTCOMES all count: each one ran a model, a killed run included. Skips do not.
    """
    return sum(
        1
        for rec in read_records(sweep_dir)
        if str(rec.get("outcome", "")).split(":")[0] in SPENT_OUTCOMES and now - float(rec.get("finished_at") or 0) <= DAY_SECS
    )


def proc_start_ticks(pid: int):
    """Field 22 of `/proc/<pid>/stat` (the pid's start time in clock ticks), or None.

    Pids are reused; the start time is what tells the process that wrote a file from whatever
    holds its pid now. None means the question cannot be answered here — no /proc, or gone. A zombie
    (state `Z`, exited but not yet reaped) is gone: it keeps its start time but runs nothing.
    """
    try:
        with open(f"/proc/{pid}/stat") as f:
            fields = f.read().rsplit(")", 1)[1].split()
        return None if fields[0] == "Z" else int(fields[19])
    except (OSError, IndexError, ValueError):
        return None


# ---------------------------------------------------------------- locks


class LockBusy(Exception):
    """Raised by `lock` when the holder outlived the caller's deadline."""


@contextlib.contextmanager
def lock(path: str, deadline_secs: float, poll: float = 0.2):
    """Hold `path` under fcntl LOCK_EX for the block, or raise LockBusy at the deadline.

    Polling a non-blocking flock rather than blocking on LOCK_EX is what gives every caller a
    bound: a supervisor pass may wait ten minutes for the tick lock, an agent-side `rx.py edit`
    two, and a hook not at all. `deadline_secs=0` means one attempt.

    fcntl locks belong to the open file description, so two `lock()` calls in ONE process contend
    exactly as two processes do — which is what makes this testable without a subprocess. The lock
    is released and the descriptor closed on every exit path, and children never inherit it
    (Python opens with O_CLOEXEC).
    """
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    deadline = time.time() + float(deadline_secs)
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN):
                    raise
                if time.time() >= deadline:
                    raise LockBusy(path) from exc
                time.sleep(poll)
        try:
            yield fd
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


# ---------------------------------------------------------------- heartbeat


def write_heartbeat(sweep_dir: str, pid: int, start_ticks, pass_n: int) -> dict:
    """`<sweep_dir>/heartbeat` — the ONE liveness artifact, both backends.

    `start_ticks` is what tells this supervisor from whatever holds its pid after a reuse; `pass`
    is how a reader tells a wedged loop from a slow one. It replaces v1's bare-epoch
    `tick_daemon.heartbeat` and `supervisor.pid` — one file, one writer, one shape.
    """
    beat = {"ts": round(time.time(), 2), "pid": int(pid), "start_ticks": start_ticks, "pass": int(pass_n)}
    atomic_write_json(os.path.join(sweep_dir, "heartbeat"), beat)
    return beat


def read_heartbeat(sweep_dir: str) -> dict | None:
    """The heartbeat dict, or None when there is none (or it is unreadable / the wrong shape)."""
    beat = read_json(os.path.join(sweep_dir, "heartbeat"))
    return beat if isinstance(beat, dict) else None


# ---------------------------------------------------------------- the sweep handle


@dataclasses.dataclass
class Sweep:
    """One sweep, as every rx module sees it: a directory, a backend name, and its bounds.

    The backends (local and SLURM) build it from the manifest / pointer they already read; everything else
    takes one and only touches the sweep through it, so there is exactly one place that knows how a
    sweep dir is addressed. `owner` is whatever `sweep_owner`'s claim recorded (owner_session_id,
    owner_session_name, owner_host, ...) and may be empty: an unclaimed sweep is still a sweep.
    """

    dir: str
    backend: str
    name: str
    limits: dict = dataclasses.field(default_factory=dict)
    owner: dict = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        self.dir = os.path.abspath(self.dir)
        # Merging here rather than in each backend is what makes `limits["timeout_secs"]` safe to
        # index anywhere downstream: no caller can hand the outbox a half-filled bounds dict.
        self.limits = merge(DEFAULT_CHECKIN_LIMITS, self.limits)

    def path(self, *parts: str) -> str:
        return os.path.join(self.dir, *parts)

    def lock(self, name: str, deadline_secs: float):
        # `lock` resolves to the module function: class attributes are not in scope inside methods.
        return lock(self.path(name), deadline_secs)

    def event(self, kind: str, detail: str = "") -> str:
        return event(self.dir, kind, detail)

    def records(self) -> list[dict]:
        return read_records(self.dir)
