#!/usr/bin/env python3
"""The registry and the read-only facts every reader outside the supervisor asks for.

ONE registry, `<state_dir>/sweeps.json`:

    {"<abs sweep dir>": {"backend": "local|slurm", "name": ..., "host": ..., "registered_at": ...}}

written only by `register`/`remove` under `sweeps.json.lock`, and only at supervisor start — never
at claim or plan time: a sweep enters the registry only when its supervisor starts, so the survey only
ever restarts a sweep that has had a supervisor.

WHY the host field: machines that share `$HOME` over NFS see each other's registry rows, so a row written on one machine is
visible on the other. Every reader here filters on `host == sweep_owner.LOCAL_MACHINE_ID` and on the
sweep's own recorded `owner_host`. v1's survey had no such gate and could spawn a paid check-in for
a sweep running on the other machine — the hole this closes.

READ-ONLY BY CONSTRUCTION apart from `register`/`remove`. The two hooks (Stop, PostCompact) call
`active_sweeps` on the session's critical path: nothing here blocks on a lock a busy supervisor
holds, nothing raises on a torn state file, and nothing writes into a sweep dir.
"""

from __future__ import annotations

import errno
import fcntl
import json
import os
import sys
import time

from rx import common, outbox

# sweep_owner is kept verbatim in v2 and stays the sole writer of the `owner_*` claim. It lives in
# scripts/, one directory above this package — located relative to this file so no home path is
# baked in. The import is defensive because this module is on the hook path: a hook that dies on a
# missing sibling is worse than one that reports an unknown owner and stays hands-off.
_SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
try:
    import sweep_owner
except Exception:  # noqa: BLE001 — any import failure degrades to "owner unknown", never a crash
    sweep_owner = None

LOCAL_HOST = sweep_owner.LOCAL_MACHINE_ID if sweep_owner else ""

REGISTRY_NAME = "sweeps.json"
REGISTRY_LOCK_SECS = 10  # a registry write is three file operations; a wait this long means trouble


# ---------------------------------------------------------------- the registry file


def registry_path(state_dir: str | None = None) -> str:
    """RX_REGISTRY (the selftest seam, a FILE path) wins over `<state_dir>/sweeps.json`."""
    return os.environ.get("RX_REGISTRY") or os.path.join(state_dir or common.default_state_dir(), REGISTRY_NAME)


def _read_registry(state_dir: str | None = None) -> dict:
    data = common.read_json(registry_path(state_dir))
    return data if isinstance(data, dict) else {}


def register(sweep_dir: str, backend: str, name: str, state_dir: str | None = None) -> dict:
    """Upsert one row. Called by `rx.py start` (and `register`), never by a claim or a plan.

    `registered_at` is the time of the registration that is STANDING — a restart refreshes it, so a
    reader can tell when this supervisor generation took the sweep over.
    """
    path = registry_path(state_dir)
    common.ensure_private_dir(os.path.dirname(path) or ".")
    entry = {
        "backend": backend,
        "name": name,
        "host": LOCAL_HOST,
        "registered_at": round(time.time(), 2),
    }
    with common.lock(f"{path}.lock", REGISTRY_LOCK_SECS):
        data = _read_registry(state_dir)
        data[os.path.abspath(sweep_dir)] = entry
        common.atomic_write_json(path, data)
    return entry


def remove(sweep_dir: str, state_dir: str | None = None) -> bool:
    """Drop one row (terminal sweep, pruned by the survey). True when a row was actually there."""
    path = registry_path(state_dir)
    with common.lock(f"{path}.lock", REGISTRY_LOCK_SECS):
        data = _read_registry(state_dir)
        gone = data.pop(os.path.abspath(sweep_dir), None) is not None
        if gone:
            common.atomic_write_json(path, data)
    return gone


def _owner_host(sweep_dir: str) -> str | None:
    """The `owner_host` the claim recorded for this sweep, or None when there is no claim."""
    if sweep_owner is None:
        return None
    return sweep_owner.read_owner(sweep_dir).get("host")


def foreign(sweep_dir: str, host) -> bool:
    """True when this machine may not act on the sweep: another host registered it, or its claim
    names another host. `$HOME` is NFS-shared, so this is asked of every row before anything else."""
    if host != LOCAL_HOST:
        return True
    owner_host = _owner_host(sweep_dir)
    return bool(owner_host) and owner_host != LOCAL_HOST


def rows(include_foreign: bool = False, state_dir: str | None = None) -> list[dict]:
    """The registry rows for THIS host: {dir, backend, name, host, registered_at, foreign}.

    Registry facts only — no per-sweep I/O beyond the host gate. `include_foreign=True` returns the
    other machine's rows too, flagged, which only the survey's "leave it alone" reporting wants.
    """
    out = []
    for sweep_dir, entry in sorted(_read_registry(state_dir).items()):
        if not isinstance(entry, dict):
            continue
        row = {
            "dir": os.path.abspath(sweep_dir),
            "backend": entry.get("backend"),
            "name": entry.get("name") or os.path.basename(str(sweep_dir).rstrip(os.sep)),
            "host": entry.get("host"),
            "registered_at": entry.get("registered_at"),
        }
        row["foreign"] = foreign(row["dir"], row["host"])
        if row["foreign"] and not include_foreign:
            continue
        out.append(row)
    return out


def survey_state_path(state_dir: str | None = None) -> str:
    """The survey's dedup state, one per MACHINE: machines may share `$HOME` but not their sweeps."""
    return os.path.join(state_dir or common.default_state_dir(), f"survey.{LOCAL_HOST or 'unknown'}.json")


def machine_daily_count(now: float, state_dir: str | None = None) -> int:
    """Model runs this MACHINE spent in the last 24 h — the ceiling beside each sweep's max_per_day.

    Registry rows of this host only: a sweep the other machine runs spends against ITS ceiling.
    """
    return sum(common.daily_count(row["dir"], now) for row in rows(state_dir=state_dir))


# ---------------------------------------------------------------- liveness and locks


def _doc(path: str) -> dict:
    """A JSON file read as a dict: anything else on disk (a list, a number, junk) reads as empty."""
    doc = common.read_json(path)
    return doc if isinstance(doc, dict) else {}


def _lock_held(path: str):
    """True (someone holds it) / False (free or absent) / None (it exists but cannot be probed).

    A non-blocking probe released at once: this runs on the hook path and may never wait. The file
    is opened read-only and never created — asking a question may not leave an artifact behind.
    """
    try:
        fd = os.open(path, os.O_RDONLY)
    except FileNotFoundError:
        return False
    except OSError:
        return None
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            return True if exc.errno in (errno.EACCES, errno.EAGAIN) else None
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    finally:
        os.close(fd)


def _json_beat_age(path: str):
    """Age of a JSON heartbeat ({"ts": epoch, ...}), else its mtime, else None."""
    beat = common.read_json(path)
    ts = beat.get("ts") if isinstance(beat, dict) else None
    if isinstance(ts, (int, float)) and not isinstance(ts, bool):
        return time.time() - float(ts)
    try:
        return time.time() - os.path.getmtime(path)
    except OSError:
        return None


def beat_age(sweep_dir: str):
    """Seconds since the sweep's supervisor last beat, or None when it never did.

    ONE heartbeat file serves both backends (`common.write_heartbeat`), so both answer this the
    same way.
    """
    return _json_beat_age(os.path.join(sweep_dir, "heartbeat"))


def checkin_block_enabled(block) -> bool:
    """The on/off rule for a `checkin` block, shared by both runners and by the survey.

    The sweep's explicit `enabled` wins. A MISSING block reads as the enabled default
    (`DEFAULT_CHECKIN_LIMITS["enabled"]`, i.e. `site_defaults.CHECKIN_ENABLED`, ON in this stack):
    both registrars write the block, so a sweep without one predates the runner's defaults, which
    merge it to that default. A block WITHOUT the key merges to the default the same way. A garbled
    non-dict value is neither absent nor an opt-out — read it as off, the side that never spawns.
    """
    default = bool(common.DEFAULT_CHECKIN_LIMITS["enabled"])
    if block is None:
        return default
    return bool(block.get("enabled", default)) if isinstance(block, dict) else False


def deliberate_stop(sweep_dir: str) -> bool:
    """True when a supervisor's silence is the USER's doing rather than a death.

    There is no marker file: a stop writes `sweep_status: "stopped"` into state.json and a stop
    REQUEST is `supervisor.stop`, so both backends answer this the same way.
    """
    status = _doc(os.path.join(sweep_dir, "state.json")).get("sweep_status")
    if status == "stopped":
        return True
    return os.path.exists(os.path.join(sweep_dir, "supervisor.stop"))


def checkin_running(sweep_dir: str):
    """A headless check-in mid-run on this sweep: True, else None.

    `checkin.lock` IS the marker, and a lock holder cannot be named without walking /proc, which a
    hook may not do. Every reader treats this field as a truth value.
    """
    return True if _lock_held(os.path.join(sweep_dir, "checkin.lock")) else None


# ---------------------------------------------------------------- per-sweep row facts


def _last_note_path(sweep_dir: str):
    """Path of the newest check-in note (`<sweep_dir>/checkins/<stamp>.md`), or None."""
    try:
        notes = [e.path for e in os.scandir(os.path.join(sweep_dir, "checkins")) if e.name.endswith(".md")]
        return os.path.abspath(max(notes, key=os.path.getmtime)) if notes else None
    except (OSError, ValueError):
        return None


def last_checkin(sweep_dir: str):
    """The last `checkins.jsonl` record, or None when no check-in has run (or the tail is junk).

    Returns {"triggers": [str], "outcome": str, "age_s": float|None, "note": str, "note_path": …}.
    v1 records carried `triggers`; v2 records carry the `items` a run was handed — the same fact
    under a new name, so this reads either and the hooks' rendering is untouched. Tolerant by
    construction: a missing file, a partial write or a garbled last line all read as "no check-in".
    """
    path = os.path.join(sweep_dir, "checkins.jsonl")
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            f.seek(max(0, size - common.CHECKIN_TAIL_BYTES))  # a seek into mid-line only spoils lines[0]
            lines = [ln for ln in f.read().decode("utf-8", "replace").splitlines() if ln.strip()]
    except OSError:
        return None
    if not lines:
        return None
    try:
        record = json.loads(lines[-1])
    except ValueError:
        return None  # torn final line: the writer is mid-append, or the log is corrupt
    if not isinstance(record, dict):
        return None
    triggers = record.get("triggers")
    if triggers is None:
        triggers = record.get("items")
    if isinstance(triggers, str):
        triggers = [triggers]
    elif not isinstance(triggers, list):
        triggers = []
    age = common._epoch(record.get("finished_at"))
    if age is None:
        try:
            age = os.path.getmtime(path)
        except OSError:
            age = None
    return {
        "triggers": [str(t) for t in triggers],
        "outcome": str(record.get("outcome") or "unknown"),
        "age_s": None if age is None else time.time() - age,
        "note": str(record.get("note") or "").strip(),
        "note_path": _last_note_path(sweep_dir),
    }


def _owner_fields(doc) -> dict:
    """The recorded claim for a sweep, out of its ALREADY-READ pointer.json / manifest.json.

    Liveness runs the cheap half of sweep_owner's ladder only (scan=False): active_sweeps() reads
    every registered sweep, and the /proc environ walk is per-sweep. `sweep_ownership` runs the full
    ladder for the one sweep a hook is actually deciding about. All-None without sweep_owner.
    """
    keys = ("owner_session_id", "owner_pid", "owner_proc_start", "owner_host", "owner_alive")
    if sweep_owner is None:
        return dict.fromkeys(keys)
    owner = sweep_owner.owner_from(doc)
    return {
        "owner_session_id": owner["session_id"],
        "owner_pid": owner["pid"],
        "owner_proc_start": owner["proc_start"],
        "owner_host": owner["host"],
        "owner_alive": sweep_owner.owner_alive(owner, scan=False),
    }


def _open_item_summaries(sweep_dir: str, backend: str, name: str) -> list[dict]:
    """The outbox, as much of it as a hook line needs: what is open and which kind it is."""
    sweep = common.Sweep(dir=sweep_dir, backend=backend, name=name)
    return [
        {"id": item.get("id"), "category": item.get("category"), "kind": item.get("kind"), "severity": item.get("severity")}
        for item in outbox.open_items(sweep)
    ]


def _local_row(sweep_dir: str, name: str) -> dict:
    """One local sweep's row, in v1's `_local_sweeps` shape."""
    manifest_path = os.path.abspath(os.path.join(sweep_dir, "manifest.json"))
    manifest = _doc(manifest_path)
    entries = manifest.get("experiments")
    readable = isinstance(entries, list)
    non_terminal = (
        sum(1 for e in entries if (e or {}).get("status", "pending") not in common.TERMINAL_LOCAL) if readable else 1
    )
    enabled = checkin_block_enabled(manifest.get("checkin"))
    daemon_age = beat_age(sweep_dir)
    return {
        "kind": "local",
        "name": name,
        "logdir": sweep_dir,
        "manifest": manifest_path,
        # An unreadable manifest is NOT "no work left": it is a sweep that cannot advance and needs
        # a human, so it counts as non-terminal and says so in `status` (v1 dropped the row).
        "non_terminal": non_terminal,
        "status": ("running" if non_terminal else "done") if readable else "corrupt",
        "daemon_age_s": daemon_age,
        "stopped": deliberate_stop(sweep_dir),
        "poll_secs": None,
        "checkin_running": checkin_running(sweep_dir),
        "checkin_enabled": enabled,
        "last_checkin": last_checkin(sweep_dir) if enabled else None,
        **_owner_fields(manifest),
        "open_items": _open_item_summaries(sweep_dir, "local", name),
    }


def _slurm_row(sweep_dir: str, name: str) -> dict:
    """One SLURM mirror's row, in v1's `_slurm_sweeps` shape."""
    status = _doc(os.path.join(sweep_dir, "state.json")).get("sweep_status")
    # The whole pointer, once: the limits below and the owner fields both come out of it, and
    # re-reading the file per fact would double the I/O of every hook run.
    pointer = _doc(os.path.join(sweep_dir, "pointer.json"))
    limits = pointer.get("limits") or {}
    poll = limits.get("poll_secs")
    try:
        poll = float(poll) if poll else common.DEFAULT_POLL_SECS
    except (TypeError, ValueError):
        poll = common.DEFAULT_POLL_SECS
    enabled = checkin_block_enabled(limits.get("checkin"))
    daemon_age = beat_age(sweep_dir)
    return {
        "kind": "slurm",
        "name": name,
        "logdir": sweep_dir,
        "manifest": None,
        # Per-run state is authoritative on the cluster, not in this mirror. Locally, "still has
        # work" is exactly sweep_status running|halted.
        "non_terminal": 1 if status in common.SLURM_ACTIVE else 0,
        "status": status,
        "daemon_age_s": daemon_age,
        "stopped": deliberate_stop(sweep_dir),
        "poll_secs": poll,
        "checkin_running": checkin_running(sweep_dir),
        "checkin_enabled": enabled,
        "last_checkin": last_checkin(sweep_dir) if enabled else None,
        **_owner_fields(pointer),
        "open_items": _open_item_summaries(sweep_dir, "slurm", name),
    }


def active_sweeps(state_dir=None, me=None) -> list:
    """Every sweep THIS machine watches, with its liveness. Never raises on bad state files.

    Row keys are v1's `active_sweeps()` set exactly (pinned by a golden in rx/tests/golden) — kind,
    name, logdir, manifest,
    non_terminal, status, daemon_age_s, stopped, poll_secs, checkin_running, checkin_enabled,
    last_checkin, owner_session_id, owner_pid, owner_proc_start, owner_host, owner_alive — plus
    `open_items` (the outbox summary: id, category, kind, severity). Read every field with .get();
    which SESSION may act on a sweep is `sweep_ownership`, not these raw fields.

    `me` is optional: given a session id, each row also carries the `_verdict` annotation
    (own|foreign|claim) so a hook does not have to loop again — underscore-prefixed keys are
    annotations, never row facts.
    """
    sweeps: list[dict] = []
    for row in rows(state_dir=state_dir):
        sweep_dir = row["dir"]
        if not os.path.isdir(sweep_dir):
            continue  # the dir is gone; pruning the registry is the survey's job, not a reader's
        try:
            build = _slurm_row if row["backend"] == "slurm" else _local_row
            sweeps.append(build(sweep_dir, row["name"]))
        except Exception:  # noqa: BLE001, S112 — one broken sweep must not hide the others
            continue
    if me:
        for sweep in sweeps:
            sweep["_verdict"] = sweep_ownership(sweep, me)[0]
    return sweeps


# ---------------------------------------------------------------- ownership (verbatim v1)


def under_cwd(sweep, cwd) -> bool:
    """True when the sweep's logdir is `cwd` itself or lives below it (symlinks resolved)."""
    if not cwd:
        return False
    try:
        logdir = os.path.realpath(sweep.get("logdir") or "")
        base = os.path.realpath(cwd)
    except (OSError, AttributeError):
        return False
    if not logdir or not base:
        return False
    return logdir == base or logdir.startswith(base.rstrip(os.sep) + os.sep)


def sweep_ownership(sweep, me=None):
    """(verdict, info) for one sweep as seen by session `me` (a session id, or None).

    verdict is sweep_owner's own | foreign | claim. cwd containment is the caller's SCOPE filter —
    which sweeps this session might care about; this is the AUTHORITY filter — which of them it may
    act on. info carries {owner, name, alive, reason} — `name` is the recorded owner session name,
    None when the claim carries none.

    Runs the FULL liveness ladder, /proc environ corroboration included: it is asked only about the
    handful of cwd-matched non-terminal sweeps a hook is deciding on, not about every registered
    one. With sweep_owner unavailable it degrades to `foreign`: a caller that cannot settle
    ownership must stay hands-off rather than adopt a stranger's sweep.
    """
    logdir = os.path.abspath(sweep.get("logdir") or "")
    if sweep_owner is None:
        return "foreign", {
            "owner": None,
            "name": None,
            "alive": None,
            "reason": "ownership module unavailable",
        }
    owner = sweep_owner.with_liveness(sweep_owner.read_owner(logdir))
    verdict, reason = sweep_owner.explain(owner, {"session_id": me})
    return verdict, {
        "owner": owner["session_id"],
        "name": owner["name"],
        "alive": owner["alive"],
        "reason": reason,
    }
