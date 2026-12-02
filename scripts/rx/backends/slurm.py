#!/usr/bin/env python3
"""The SLURM backend: v1's laptop-side SLURM clock, its CLI plumbing and the probe's remote acts,
folded into one module behind the backend surface (rx.backends).

WHY the shape: the cluster login node must never host a resident process (admins
kill long-lived controllers; CPU-time and memory limits on login nodes). So the clock lives on the user's own
machine and every cluster touch is a seconds-long ssh-spawned burst:

    ssh <host> 'cd <project> && flock -w 30 -E 75 <log_dir>/tick.lock \\
        python3 <log_dir>/runner/scripts/slurm_tick.py --manifest <log_dir>/manifest.json'

slurm_tick.py (cluster-side; `test_frozen_protocol` pins its stdout grammar and the helper's) does ALL
manifest work: submit pending, inspect via squeue+sacct, finalize
terminal, flag anomalies. This module only supplies the observation — it runs the one-line TICK
contract, parses it into `outbox.Flag`s with DERIVED keys (`crashed-<id>-a<N>`, `contradictory-<id>`,
`quota-b<batch>`, `submit_cap`, `tick_notes`, `code_drift`), auto-requeues the two verbatim-resubmit crash
classes (node_fail 1st occurrence, preempted <= 3 — via manifest_helper.py, budget-enforced cluster-side;
refused in a preemptible sweep, where SLURM requeues),
and hands everything needing judgment to the supervisor's pass, which parks it. `apply` lands the
script rung's three remote acts (stage -> push -> reset, adopt, escalate) over ONE burst each.

Transport rule (v1's, kept): ssh exit 255 / timeout is TRANSIENT — never finalize, never flag a
crash from it; the supervisor counts the streak and parks a warning at the sweep's bound. flock
contention (exit 75 via -E 75) means another session is mid-tick — equally soft, and NOT a transport
failure (`Observation(verdict="busy")`: not a tick, the streak untouched). A bare exit 1 means the
remote shell failed BEFORE python ran (the project moved) — a loud halt through `verdict="error"`.

The REMOTE manifest is written only by slurm_tick.py and manifest_helper.py (both serialize on
<log_dir>/tick.lock); nothing here edits it directly. The mirror dir holds the supervisor's overlay
plus the slurm-specific files: `pointer.json` (the sweep's address — written by `register`
and by `set_checkin_enabled`, read by everyone), `remote_manifest.json` / `fix_log.json` / `logs/` /
`fetched/` (`fetch`), `stage/` (sbatch files to push).

Per-sweep facts kept between passes — the note streak, the two-tick contradictory memory, the
crash-storm times, the first-wave sample — live in `state.json["backend"]`: the supervisor binds that
dict onto the handle (`bind_state`) and flushes it with the rest of its state, so a restart resumes
them and a `status`/`checkin` reader never writes them. v1's `seen_flags` is gone: the outbox item IS
the memory of a crash already acted on (a parked key is never requeued or fetched twice).
"""

from __future__ import annotations

import base64
import dataclasses
import json
import os
import posixpath
import re
import shlex
import subprocess
import sys
import tempfile
import time

from rx import common, outbox, paths, registry, slurm_report, triage
from rx.backends import ManifestUnreadable, Observation, local

name = "slurm"
# The backend as a whole is supervisable; a courier-mode SWEEP (its cluster YAML says so) is refused
# per sweep by `refusal(sw)`, which `rx.py start` consults.
supervisable = True

CLAUDE_DIR = paths.ROOT
SCRIPTS_DIR = paths.SLURM_EXPERIMENTS_SCRIPTS
CLUSTERS_DIR = paths.CLUSTERS_DIR
RX_PY = paths.RX_PY

# Cluster-side bundle: everything slurm_tick.py + the selftest gate need, nothing more. This list is
# what `push` rsyncs to <log_dir>/runner/scripts/; test_frozen_protocol pins the protocol they speak.
BUNDLE_FILES = [
    "lib.sh",
    "slurm_tick.py",
    "submit.sh",
    "inspect.sh",
    "quota.sh",
    "dry_run.sh",
    "cancel.sh",
    "manifest_helper.py",
    "selftest.sh",
]

# v1 slurm_supervisor.DEFAULT_LIMITS, less the v1-only keys v2 never reads: the per-sweep knobs a
# pointer's `limits` merges over. A legacy pointer may still carry the dropped ones; merge ignores them.
DEFAULT_LIMITS: dict = {
    "poll_secs": common.DEFAULT_POLL_SECS,  # >= the 5-min floor: sacct lags ~30s, queue clocks are coarse
    "tick_timeout_secs": 240,  # local ceiling; > slurm_tick.py's internal 180s script timeout
    "excerpt_timeout_secs": 30,
    "transport_streak_park": 6,  # consecutive transport failures before parking a warning
    "note_streak_park": 3,  # consecutive passes with any NOTE= line (a wedged probe, an unreadable quota, an unparsable --time) before parking a warning
    "first_wave_frac": 0.5,
    "first_wave_n_cap": 8,
    "crash_storm": {"count": 5, "window_secs": 600},
    # Which crash classes the daemon may requeue. The per-class budgets are NOT a pointer knob: they
    # are enforced cluster-side by manifest_helper.VERBATIM_BUDGETS.
    "auto_requeue": ("preempted", "node_fail"),
    "excerpt_chars": 800,
    # Headless check-in bounds; the defaults live in common. Opt out per sweep with
    # `rx.py register --no-checkin` / `rx.py checkin --disable`.
    "checkin": common.DEFAULT_CHECKIN_LIMITS,
}

# The TICK contract, verbatim (slurm_tick.py's stdout grammar; the golden pins both sides).
TICK_RE = re.compile(r"^TICK (ok|attention|done|error)\b(.*)$")
COUNT_RE = re.compile(r"(\w+)=(\d+)")
CRASHED_RE = re.compile(
    r'^CRASHED=(\S+) attempt=(\d+) reason=(\S+) log=(.*?)(?: submit_error="(.*)")?(?: excerpt_b64=(\S+))?$'
)
CONTRA_RE = re.compile(r'^CONTRADICTORY=(\S+) jobid=(\S*) check="(.*)"$')
QUOTA_RE = re.compile(r'^QUOTA=(\S+) over=(\S+) note="(.*)"$')
# live= is empty when the live-job count itself failed; err= may be empty. Both stay \S* so the
# blank form (`... cap=8 live= err=""`) still matches.
SUBMITCAP_RE = re.compile(r'^SUBMITCAP=(\S+) reason=(\S+) cap=(\S*) live=(\S*) err="(.*)"$')
NOTE_RE = re.compile(r"^NOTE=(\S+)$")
# What a run of NOTE lines means, one sentence per kind, for the `tick_notes` excerpt. The `*_timeout`
# notes (and any note not listed) are a wedged probe on the login node.
NOTE_TIMEOUT_MEANING = "The login node's squeue/sacct/sbatch may be unhealthy."
QUOTA_UNREAD_MEANING = (
    "The quota could not be read, so the affected groups are held until quota.sh answers again; to submit without "
    "an answer, fail the held entries and relaunch them with override-quota."
)
NOTE_MEANINGS = {
    "quota_error": QUOTA_UNREAD_MEANING,
    "quota_unknown": QUOTA_UNREAD_MEANING,
    "time_unparsable": "A group's time limit could not be parsed, so the group is held.",
}
# Preemptible sweeps only: the project checkout's HEAD moved off the manifest's git_hash (or is
# unreadable), and the tick withheld pass 2. Parks `code_drift`, a TRANSIENT category: the tick prints
# the line on every pass the drift holds, so the first pass without it closes the item.
DRIFT_RE = re.compile(r"^DRIFT=(\S+) want=(\S+)$")

SSH_BURST_SECS = 60  # one bounded remote burst (the probe's ceiling for a helper call / a squeue read)
STATUS_ORDER = ["pending", "queued", "running", "crashed", "completed", "failed", "escalated", "cancelled"]
TERMINAL_SLURM = {"completed", "failed", "escalated", "cancelled"}
# The closed list `apply` lands: triage.ACTIONS_SLURM minus `slurm_surface`, which is residue (no act).
ACTIONS = tuple(action for action in triage.ACTIONS_SLURM if action != "slurm_surface")
# What manifest_helper.py answers when a verb landed — VERB-SPECIFIC, because the helper prints
# `RESULT=refused` / `RESULT=error` with exit 0 too: a RESULT line means the helper ran, not that
# the fix landed. Only the verb's own token does.
HELPER_LANDED = {"reset": "reset", "adopt": "adopted", "escalate": "ok", "fail": "ok", "requeue-verbatim": "requeued"}
NOT_FETCHED = (
    "(excerpt not fetched: one remote read per pass — an earlier crash took it; fetched on the next pass, "
    "which a halted sweep only runs after a user session's resume)"
)
# `fetch_excerpt`'s three non-answers, by prefix: nothing was read, so the text is not a log tail.
FETCH_MISS_PREFIXES = ("(log empty", "(log fetch failed", "(no log path")
# A crashed item's `excerpt_source` says what its `excerpt` was read from. "err" is the excerpt of record;
# "out" is the tick's embedded .out tail (or a .out read) standing in for it; "placeholder" is NOT_FETCHED
# waiting for a later pass's read slot; "submit_error" never had a log at all.
# The stderr shapes that refine the tick's coarse `failed`: the tick reads only the
# `.out`, so a cgroup kill and a plain traceback both reach the mirror as `failed`. The cgroup shapes
# are slurmstepd's `oom-kill event(s)` / `Out Of Memory` and sacct's `OUT_OF_MEMORY` — the two
# capitalized forms stay CASE-SENSITIVE so `CUDA out of memory` (a VRAM OOM, crash.md's `oom` row)
# can never be read as a host OOM.
HOST_OOM_RE = re.compile(r"(?i:oom[-_ ]?kill)|Out Of Memory|OUT_OF_MEMORY")
TRACEBACK_MARK = "Traceback (most recent call last)"
# The refined reason for a traceback no Tier-1 row claims. Deliberately NOT a TRIAGE_SLURM row: no
# row matching it is what sends `triage.plan_item` down its "no Tier-1 row matched" branch, which
# escalates the entry and parks it R1 (root-cause first) instead of the generic `failed` guard (R2).
TRACEBACK_REASON = "traceback"
# crash.md's *Dead GPU node* row, and its patterns taken from the table itself (one source). JAX prints
# `Falling back to cpu` when its backend starts, near the TOP of the `.err`, so a walltime-length run's
# tail never holds it: every remote log read greps the whole file for these in the same command
# (`scan_command`), and a hit rides ahead of the tail under EARLIER_MARK so the excerpt bound cannot cut it.
DEAD_GPU_REASON = "dead_gpu"
DEAD_GPU_PATTERNS = next(row["patterns"] for row in triage.TRIAGE_SLURM if row["reason"] == DEAD_GPU_REASON)
SCAN_SEP = "==rx-tail=="  # the line between the grep hit and the tail in one read's stdout
SCAN_GREP_SECS = 10  # the whole-file grep's own bound: a huge `.err` loses its hit, never its read
EARLIER_MARK = "[earlier in this file]"
SCAN_HIT_CHARS = 300  # a hit line is kept to this many characters around its pattern
# v1's `flags` alert wording for the slurm categories (the supervisor's `_alert_new_items`).
FLAG_KIND_WORDS = {
    "crashed": "crashed",
    "contradictory": "contradictory",
    "quota": "quota",
    "submit_cap": "submit cap",
    "tick_notes": "tick notes",
    "code_drift": "code drift",
}
# v1 state.json kept the backend's facts at the top level; `bind_state` carries them into `backend`
# once, so an adopted mirror's first-wave sample and note streak survive the cutover.
V1_STATE_KEYS = (
    "ticks",
    "note_streak",
    "contradictory_pending",
    "crash_times",
    "first_wave",
    "completed_seen",
    "last_tick_line",
)


class RemoteRefused(Exception):
    """A verb that cannot proceed (no real ssh, a failed rsync, an unknown cluster): the CLI prints it and exits 1.

    `transport=True` marks the ones whose cause is the LINK, not the verb: ssh/rsync rc 255, or a local
    timeout killing rsync. A caller turning this into a verdict must read those as "nothing landed and
    nothing is known" (`apply`'s three-state None), never as "the fix did not land" — the second answer
    marks an item R2 and stops the supervisor from re-planning it once the link is back.
    """

    def __init__(self, *args, transport: bool = False):
        super().__init__(*args)
        self.transport = transport


@dataclasses.dataclass
class SlurmSweep(common.Sweep):
    """A SLURM sweep is a `Sweep` plus its address (the pointer), the tick/breaker knobs, and the
    backend's own between-pass facts (`state`, bound by the supervisor to state.json["backend"])."""

    pointer: dict = dataclasses.field(default_factory=dict)
    knobs: dict = dataclasses.field(default_factory=dict)
    state: dict = dataclasses.field(default_factory=dict)

    @property
    def poll_secs(self) -> float:
        """The supervisor's default interval for this sweep (the CLI's --interval overrides it)."""
        try:
            return float(self.knobs.get("poll_secs") or common.DEFAULT_POLL_SECS)
        except (TypeError, ValueError):
            return float(common.DEFAULT_POLL_SECS)

    @property
    def transport_park_at(self) -> int:
        try:
            return int(self.knobs.get("transport_streak_park") or DEFAULT_LIMITS["transport_streak_park"])
        except (TypeError, ValueError):
            return int(DEFAULT_LIMITS["transport_streak_park"])

    @property
    def remote_log_dir(self) -> str:
        return str(self.pointer.get("remote_log_dir") or "").rstrip("/")

    @property
    def remote_project(self) -> str:
        return str(self.pointer.get("remote_project_root") or "").rstrip("/")

    @property
    def remote_manifest(self) -> str:
        return f"{self.remote_log_dir}/manifest.json"

    @property
    def remote_lock(self) -> str:
        return f"{self.remote_log_dir}/tick.lock"

    @property
    def remote_runner(self) -> str:
        return f"{self.remote_log_dir}/runner/scripts"


# ---------------------------------------------------------------- pointer.json


def read_pointer(sweep_dir: str) -> dict:
    """pointer.json as a dict, or ManifestUnreadable (`pointer_unreadable <Type>`) — v1's `no pointer.json`
    refusal and its `KeyError` on a garbled file, as the one exception every reader already handles."""
    path = os.path.join(sweep_dir, "pointer.json")
    try:
        with open(path) as f:
            import json  # noqa: PLC0415 — the one raw json read; `common.read_json` swallows the type name

            pointer = json.load(f)
    except Exception as exc:  # noqa: BLE001 — as v1's read_json: any failure is "unreadable", by type name
        raise ManifestUnreadable(f"pointer_unreadable {type(exc).__name__}") from exc
    if not isinstance(pointer, dict):
        raise ManifestUnreadable("pointer_unreadable TypeError")
    return pointer


def write_pointer(sweep_dir: str, pointer: dict) -> None:
    """v1's writer, verbatim: tmp + os.replace, indent=1 — a LIVE reader sees old-or-new, never torn."""
    common.atomic_write_json(os.path.join(sweep_dir, "pointer.json"), pointer)


def set_checkin_enabled(sw, enabled: bool) -> None:
    """`rx.py checkin --enable/--disable` on a mirror: `pointer["limits"]["checkin"]["enabled"]`, the rest of
    the file kept. A garbled block is replaced rather than merged into (a non-dict cannot carry a key)."""
    pointer = read_pointer(sw.dir)
    limits = pointer.get("limits")
    if not isinstance(limits, dict):
        limits = {}
        pointer["limits"] = limits
    block = limits.get("checkin")
    if not isinstance(block, dict):
        block = {}
        limits["checkin"] = block
    block["enabled"] = bool(enabled)
    write_pointer(sw.dir, pointer)


def _limits(pointer: dict, knobs: dict) -> dict:
    """The pointer's `limits.checkin` block as the outbox's limits: `enabled` decided by the one shared
    rule (a garbled block reads as OFF), `excerpt_chars` the sweep's own bound."""
    limits_block = pointer.get("limits") if isinstance(pointer.get("limits"), dict) else {}
    block = limits_block.get("checkin")
    limits = dict(block) if isinstance(block, dict) else {}
    limits["enabled"] = registry.checkin_block_enabled(block)
    limits.setdefault("excerpt_chars", knobs.get("excerpt_chars", DEFAULT_LIMITS["excerpt_chars"]))
    return limits


def load(sweep_dir: str) -> SlurmSweep:
    """The Sweep handle for a mirror dir. Raises ManifestUnreadable when pointer.json cannot be read.

    Loadable without remote paths or a transport (a `status`, `attention` or `checkin` reader needs
    none of them); `refusal(sw)` is what `rx.py start` asks before it spawns a clock, and `poll` answers
    `error` if it is ever asked to tick such a pointer.
    """
    sweep_dir = os.path.abspath(sweep_dir)
    pointer = read_pointer(sweep_dir)
    knobs = common.merge(DEFAULT_LIMITS, pointer.get("limits"))
    owner = registry.sweep_owner.owner_from(pointer) if registry.sweep_owner else {}
    return SlurmSweep(
        dir=sweep_dir,
        backend=name,
        name=str(pointer.get("sweep_name") or os.path.basename(sweep_dir.rstrip(os.sep))),
        limits=_limits(pointer, knobs),
        owner=owner,
        pointer=pointer,
        knobs=knobs,
    )


def project_root(sw) -> str:
    """The check-in run's cwd: the pointer's `local_project_root` when it is a directory, else the mirror
    (the project moved, or was never named — the mirror still lets the run read status and notes)."""
    pointer = getattr(sw, "pointer", None)
    if not isinstance(pointer, dict):
        pointer = common.read_json(sw.path("pointer.json"))
        pointer = pointer if isinstance(pointer, dict) else {}
    root = pointer.get("local_project_root")
    return root if isinstance(root, str) and os.path.isdir(root) else sw.dir


# ---------------------------------------------------------------- the backend's facts


def _facts(sw) -> dict:
    """The between-pass facts with their defaults filled (v1's `init_state`, minus what the supervisor and
    the outbox now own: `seen_flags`, `transport_streak`, `sweep_status`, `counts`)."""
    st = sw.state
    st.setdefault("ticks", 0)
    st.setdefault("note_streak", 0)
    st.setdefault("contradictory_pending", {})  # exp_id -> tick index first seen (park on 2nd consecutive)
    st.setdefault("crash_times", [])
    st.setdefault("first_wave", {"n": None, "results": [], "done": False})
    st.setdefault("completed_seen", 0)
    # The last `cancelled` count this supervisor observed. NEVER baselined to the current count on
    # resume: a cancel that landed while the supervisor was dead is a rise against the persisted
    # value, so it still pages on the first pass back.
    st.setdefault("cancelled_seen", 0)
    st.setdefault("last_tick_line", "")
    st.setdefault("last_verdict", "")
    st.setdefault("counts", {})
    return st


def bind_state(sw, state: dict) -> None:
    """Bind the handle's `state` to the supervisor's `state.json["backend"]` dict, so the facts `poll` and
    `breakers` keep are flushed with the rest and survive a restart. A v1 mirror kept them at the file's
    top level: carried over ONCE when `backend` is empty, so an adopted sweep's finished first-wave
    sample (`done: True`) is not re-run over the entries it has left."""
    facts = state.get("backend")
    if not isinstance(facts, dict):
        facts = {}
    if not facts:
        for key in V1_STATE_KEYS:
            if key in state:
                facts[key] = state[key]
    state["backend"] = facts
    sw.state = facts
    _facts(sw)


# ---------------------------------------------------------------- cluster YAML, courier mode


def yaml_scalar(path: str, key: str) -> str:
    """Top-level `key: value` (or one nested `parent.child` level) from a cluster YAML
    without pyyaml (laptop may lack it).

    Top-level scalars are what register/transport-check need (name, ssh_host, ssh_port,
    login_nodes_regex, account_default); one dotted level is what the start/resume Courier
    guard needs (access.operating_mode). Deeper nesting stays cluster-side via
    lib.sh::cluster_yaml_get (pyyaml).
    """
    if "." in key:
        return _yaml_nested_scalar(path, key)
    try:
        with open(path) as f:
            for line in f:
                match = re.match(rf"^{re.escape(key)}:\s*(.+?)\s*(?:#.*)?$", line)
                if match:
                    val = match.group(1).strip().strip("'\"")
                    # YAML null → "" (matches lib.sh::cluster_yaml_get), so callers' `... or default`
                    # works and `int(ssh_port or 22)` never sees the literal string "null".
                    return "" if val in ("null", "Null", "NULL", "~") else val
    except OSError:
        pass
    return ""


def _yaml_nested_scalar(path: str, key: str) -> str:
    """One nested level (`parent.child`) for yaml_scalar's Courier guard — see its docstring."""
    parent, _, child = key.partition(".")
    try:
        with open(path) as f:
            in_block = False
            for line in f:
                if not in_block:
                    if re.match(rf"^{re.escape(parent)}:\s*(?:#.*)?$", line):
                        in_block = True
                    continue
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue  # blank / comment lines don't end the block
                if not line[0].isspace():
                    break  # dedent to a new top-level key → parent block ended
                match = re.match(rf"^\s+{re.escape(child)}:\s*(.+?)\s*(?:#.*)?$", line)
                if match:
                    val = match.group(1).strip().strip("'\"")
                    return "" if val in ("null", "Null", "NULL", "~") else val
    except OSError:
        pass
    return ""


def courier_mode(pointer: dict) -> str:
    """Non-empty iff the sweep's cluster forbids a resident supervisor (intermittent access).

    Reads the cluster YAML's access.operating_mode / access.mode via yaml_scalar (laptop-safe,
    no pyyaml). Returns the mode to refuse on ('courier' / 'intermittent'), else ''. A YAML with no
    `access` block → '' → the supervisor path is unchanged.
    """
    cluster = pointer.get("cluster")
    if not cluster:
        return ""
    yaml_path = os.path.join(CLUSTERS_DIR, f"{cluster}.yaml")
    if yaml_scalar(yaml_path, "access.operating_mode") == "courier":
        return "courier"
    if yaml_scalar(yaml_path, "access.mode") == "intermittent":
        return "intermittent"
    return ""


def preemption_refusal(manifest: dict, cluster: str) -> str | None:
    """Why a manifest may not go up as preemptible on `cluster`, or None.

    The skill's rule: `"preemptible": true` only where the cluster YAML has a `preemption:` block with
    `requeue: true` — elsewhere SLURM does not bring a preempted job back, and the cell is lost.
    `preemptible` is read the way slurm_tick.py reads it (`bool(m.get("preemptible"))`); a missing or
    unreadable YAML refuses too, since then nothing confirms the requeue. Other keys in the block are ignored.
    """
    if not manifest.get("preemptible"):
        return None
    name = f"{cluster or '<no cluster>'}.yaml"
    path = os.path.join(CLUSTERS_DIR, name)
    tail = "Drop preemptible (and the sbatch --requeue) or pick a cluster whose YAML declares it."
    try:
        with open(path):
            pass
    except OSError:
        return f"preemptible manifest but {name} is missing or unreadable ({path}) — nothing confirms preemption.requeue: true. {tail}"
    if yaml_scalar(path, "preemption.requeue").lower() != "true":
        return f"preemptible manifest but {name} has no preemption.requeue: true — a preempted cell would be lost. {tail}"
    return None


def is_courier(sw) -> bool:
    """Is this sweep's cluster intermittent-access (Courier Mode)? THE courier predicate.

    The same access-mode test `refusal` makes, published as a function so a caller never has to key
    on the refusal's prose: a reworded sentence would silently flip a courier sweep back onto the
    resident-clock path.
    """
    return bool(courier_mode(getattr(sw, "pointer", None) or {}))


def refusal(sw, verb: str = "start") -> str | None:
    """Why `rx.py start`/`resume` may not spawn a clock for this sweep, or None: a courier-mode cluster
    (v1's `_refuse_if_courier`, verbatim), or a pointer with no transport / remote paths to tick."""
    pointer = sw.pointer
    mode = courier_mode(pointer)
    if mode:
        field = "operating_mode" if mode == "courier" else "mode"
        return (
            f"cluster '{pointer.get('cluster')}' is intermittent-access (access.{field}={mode}): a resident "
            "supervisor would die at cert expiry. Use Courier Mode (resources/alternate-modes.md) instead of "
            f"`{verb}` — relay the tick one-liner per cert window; SLURM runs the array between windows."
        )
    missing = _missing_address(pointer)
    if missing:
        return f"pointer.json names no {'/'.join(missing)} — nothing can tick (`rx.py register` writes them)"
    return None


TEST_SEAMS_VAR = "RX_TEST_SEAMS"
TEST_SEAMS_QUIET_VAR = "RX_TEST_SEAMS_QUIET"  # the test suites set it: with it the seam notice below is not printed
_seam_notice_given = False


def _ssh_base_override(pointer: dict) -> bool:
    """Does `pointer["ssh_base"]` count as an address: set, and the test seam switched on (`RX_TEST_SEAMS=1`)."""
    return bool(pointer.get("ssh_base")) and os.environ.get(TEST_SEAMS_VAR) == "1"


def _missing_address(pointer: dict) -> list[str]:
    missing = [key for key in ("remote_project_root", "remote_log_dir") if not str(pointer.get(key) or "").strip()]
    if not (pointer.get("ssh_host") or _ssh_base_override(pointer)):
        missing.append("ssh_host")
    return missing


# ---------------------------------------------------------------- remote plumbing (v1, verbatim)


def check_ssh_host(host) -> str:
    """The host as a string, or RemoteRefused: empty, containing whitespace, or starting with `-` (ssh and rsync
    would read it as an option, e.g. `-oProxyCommand=...`)."""
    host = str(host or "")
    if not host or host.startswith("-") or any(c.isspace() for c in host):
        raise RemoteRefused(f"refusing ssh_host {host!r}: a host may not be empty, contain whitespace or start with '-'")
    return host


def ssh_base(pointer: dict) -> list[str]:
    """The ssh argv prefix; a remote command string is appended as ONE argument.

    pointer['ssh_base'] (a list) overrides everything — the selftest seam: a stub
    script receives the remote command as $1 and emits canned output/exit codes. It is honored only with
    `RX_TEST_SEAMS=1` in the environment: a pointer.json is data a check-in could write, and an override would
    replace the whole ssh command of every `rx.py` call on the sweep.
    """
    override = pointer.get("ssh_base")
    if override:
        if os.environ.get(TEST_SEAMS_VAR) != "1":
            raise RemoteRefused(
                f"pointer.json has an ssh_base override: ssh_base is a test seam and is honored only when {TEST_SEAMS_VAR}=1 "
                "is set in the environment"
            )
        global _seam_notice_given
        if not _seam_notice_given and os.environ.get(TEST_SEAMS_QUIET_VAR) != "1":
            _seam_notice_given = True  # once per process
            print(
                f"rx: pointer.json's ssh_base override is honored because {TEST_SEAMS_VAR}=1 is set in the environment "
                "(a test seam; unset it if this is not a test)",
                file=sys.stderr,
            )
        return list(override)
    base = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=15",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=2",
        # Drops the login-node auth banner, ~6 lines of every bounded read; ERROR still surfaces
        # timeouts and host-key failures. Machine channel only — the user's interactive ssh keeps
        # its banner, and maintenance state is read from SLURM.
        "-o",
        "LogLevel=ERROR",
    ]
    # Disable any inherited ssh-agent: a forwarded/stale SSH_AUTH_SOCK hangs ssh during
    # identity enumeration. Transport uses the alias's on-disk IdentityFile, so the agent
    # is never needed. Opt back in for agent-only auth: pointer["ssh_use_agent"]=true.
    if not pointer.get("ssh_use_agent"):
        base += ["-o", "IdentityAgent=none"]
    # No forwarding or local commands from the user's ssh config on the machine channel: the agent is never
    # forwarded, port/X11 forwards (config `LocalForward` etc.) are cleared, and `LocalCommand` stays off.
    # None of the three touches ControlMaster multiplexing, the agent opt-out above or rsync's `-e`.
    base += ["-o", "ForwardAgent=no", "-o", "ClearAllForwardings=yes", "-o", "PermitLocalCommand=no"]
    port = pointer.get("ssh_port")
    if port and int(port) != 22:
        base += ["-p", str(port)]
    return base + ["--", check_ssh_host(pointer["ssh_host"])]  # `--`: a host is never read as an ssh option


def run_remote(pointer: dict, command: str, timeout: float) -> tuple[int, str, str]:
    """One short-lived remote burst. Returns (rc, stdout, stderr); rc 255 = transport — a pointer with no
    address at all (no ssh_host, no ssh_base) is the same answer: nothing was reached, nothing is known."""
    if not (pointer.get("ssh_base") or pointer.get("ssh_host")):
        return 255, "", "no ssh_host in pointer.json — nothing to connect to"
    try:
        proc = subprocess.run(ssh_base(pointer) + [command], capture_output=True, text=True, timeout=timeout)
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        return 255, "", "local timeout (ssh killed)"
    except OSError as exc:
        return 255, "", f"ssh spawn failed: {exc}"


def remote_burst(pointer: dict, command: str) -> tuple[int, str, str]:
    """One bounded ssh burst (Invariant 1) — the seam `triage.remote_burst` resolves. rc 255 = transport,
    which is NEVER a failure verdict."""
    return run_remote(pointer, command, SSH_BURST_SECS)


def rsync_rsh(pointer: dict) -> str:
    base = ssh_base(pointer)
    # drop the trailing host and its `--` (rsync appends the host itself); an `ssh_base` override has neither
    return " ".join(shlex.quote(part) for part in (base[:-2] if base[-2:-1] == ["--"] else base[:-1]))


def rsync(pointer: dict, argv: list[str]) -> None:
    # rc 255 is ssh's own "could not connect" surfacing through rsync's -e, and a local timeout means
    # the link never answered: both are transport, so a caller can tell them from a real rsync refusal.
    cmd = ["rsync", "-az", "-e", rsync_rsh(pointer)] + argv
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    except subprocess.TimeoutExpired:
        raise RemoteRefused(f"rsync timed out after 600s: {' '.join(argv)}", transport=True) from None
    if proc.returncode != 0:
        raise RemoteRefused(
            f"rsync failed rc={proc.returncode}: {' '.join(argv)}\n{proc.stderr.strip()}",
            transport=proc.returncode == 255,
        )


def tick_command(sw, extra_args: list[str] | None = None) -> str:
    """The remote one-pass command. extra_args are slurm_tick.py flags appended after
    --manifest (`--no-submit` / `--cancel-pending`); the daemon's own ticks pass none."""
    # -E 75 gives lock contention its own exit code: a bare flock timeout exits 1, which is
    # also what the shell returns when `cd` fails (project moved/renamed) — and THAT must be
    # loud, not soft-looped forever (see poll).
    q = shlex.quote
    extra = "".join(f" {q(arg)}" for arg in (extra_args or []))
    return (
        f"cd {q(sw.remote_project)} && flock -w 30 -E 75 {q(sw.remote_lock)} "
        f"python3 {q(sw.remote_runner + '/slurm_tick.py')} --manifest {q(sw.remote_manifest)}{extra}"
    )


def scan_command(path: str, tail: str) -> str:
    """One remote read: the first dead-GPU line anywhere in `path`, SCAN_SEP, then `tail <tail> <path>`.

    The grep runs under `timeout SCAN_GREP_SECS`: without it a multi-GB `.err` outlasts the ssh timeout, and
    a failed fetch is not final, so that one read would take the pass's only slot on every pass. grep's own
    exit (1 = no match, 2 = no file, 124 = timed out) is discarded by the `;`, so the command's status is the
    tail's — a missing file still reads as empty, never as a failed fetch.
    """
    q = shlex.quote(path)
    patterns = " ".join(f"-e {shlex.quote(p)}" for p in DEAD_GPU_PATTERNS)
    grep = f"timeout {SCAN_GREP_SECS} grep -m1 -aF {patterns} -- {q} 2>/dev/null"
    return f"{grep}; printf '%s\\n' {shlex.quote(SCAN_SEP)}; tail {tail} -- {q}"


def split_scan(out: str) -> tuple[str, str]:
    """(the dead-GPU hit line or "", the tail) of a `scan_command` answer. An answer with no SCAN_SEP
    line is all tail; a line ahead of SCAN_SEP that holds no pattern (a login shell's own output) is not a hit."""
    before, sep, tail = out.partition(SCAN_SEP + "\n")
    if not sep:
        return "", out
    return next((line.strip() for line in before.split("\n") if any(p in line for p in DEAD_GPU_PATTERNS)), ""), tail


def with_hit(hit: str, tail: str, limit: int | None = None) -> str:
    """The tail (its last `limit` characters; all of it when None), with the hit on its own EARLIER_MARK line
    ahead of it unless the kept tail already holds it. Under a limit the whole result fits in it, so the
    outbox's own cut to the same bound (`outbox.park`) can never drop the hit."""
    kept = tail if limit is None else tail[max(0, len(tail) - limit) :]
    if not hit or hit in kept:
        return kept
    width = SCAN_HIT_CHARS if limit is None else max(40, min(SCAN_HIT_CHARS, limit // 2))
    if len(hit) > width:  # a window around the pattern, which may sit late on a long line
        at = min((hit.find(p) for p in DEAD_GPU_PATTERNS if p in hit), default=0)
        start = max(0, min(at - width // 2, len(hit) - width))
        hit = hit[start : start + width]
    head = f"{EARLIER_MARK} {hit}\n"
    return head + (tail if limit is None else tail[max(0, len(tail) - max(0, limit - len(head))) :])


def fetch_excerpt(sw, log_path: str) -> str:
    if not log_path:
        return "(no log path on the flag line)"
    rc, out, err = run_remote(
        sw.pointer, scan_command(log_path, "-c 4096") + " 2>/dev/null || true", sw.knobs["excerpt_timeout_secs"]
    )
    if rc != 0:
        return f"(log fetch failed rc={rc}: {err.strip()[:120]})"
    hit, tail = split_scan(out)
    return with_hit(hit, tail if tail.strip() else "", sw.knobs["excerpt_chars"]) or "(log empty or unreadable)"


def helper_command(sw, verb: str, *args: str) -> str:
    """`cd <project> && python3 <runner>/manifest_helper.py <verb> --manifest <M> <args…>` — the one way a
    remote manifest is edited outside the tick (Invariant 4). The helper takes tick.lock itself."""
    q = shlex.quote
    tail = "".join(f" {q(arg)}" for arg in args)
    return (
        f"cd {q(sw.remote_project)} && python3 {q(sw.remote_runner + '/manifest_helper.py')} "
        f"{verb} --manifest {q(sw.remote_manifest)}{tail}"
    )


def helper_run(sw, verb: str, *args: str, timeout: float | None = None) -> tuple[int, str, str, dict]:
    """One helper verb over one burst: (rc, stdout, stderr, the KEY=VALUE lines as a dict)."""
    rc, out, err = run_remote(sw.pointer, helper_command(sw, verb, *args), timeout or sw.knobs["tick_timeout_secs"])
    result = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
    return rc, out, err, result


def requeue_verbatim(sw, exp_id: str, reason: str) -> tuple[str, str]:
    """Budget-enforced resubmit-as-is via manifest_helper.py (locks tick.lock internally).

    Returns (outcome, detail) with outcome 'requeued' | 'refused' | 'soft'. 'soft' =
    transport failure or remote lock timeout (helper exit 5): transient, retry next
    tick, never park.
    """
    rc, out, err, result = helper_run(sw, "requeue-verbatim", "--id", exp_id, "--reason", reason)
    if rc in (255, 5):
        return "soft", f"rc={rc}: {err.strip()[:200]}"
    if result.get("RESULT") == "requeued":
        return "requeued", out.strip()
    return "refused", result.get("REASON") or out.strip() or err.strip() or f"rc={rc}"


# ---------------------------------------------------------------- the interface


def poll(sw: SlurmSweep) -> Observation:
    """v1's `do_tick`, as an observation: ONE remote tick over ssh, its stdout parsed into flags.

    Never launches (the remote tick submits); never parks (the supervisor does); the one remote write
    it makes is the auto-requeue the tick asked for. Verdicts: `transport` (rc 255 / timeout — nothing
    is known), `busy` (rc 75 — another session mid-tick, equally soft, NOT a transport failure),
    `error` (rc 1/2/4/126/127 — the remote shell failed before python ran, a usage bug, an unreadable
    manifest, or python3/flock missing: nothing can advance, so the supervisor halts loud rather than
    spin silently), `ok` (a TICK line came back). Any other pass without a TICK line is `transport` too.
    """
    st = _facts(sw)
    missing = _missing_address(sw.pointer)
    if missing:
        return Observation(verdict="error", detail=f"pointer.json names no {'/'.join(missing)} — nothing can tick")
    rc, out, err = run_remote(sw.pointer, tick_command(sw), sw.knobs["tick_timeout_secs"])
    if rc == 255:
        return Observation(verdict="transport", detail=err.strip()[:300])
    if rc == 75:
        sw.event("tick_lock_busy", "flock -w 30 timed out (-E 75) — another session mid-tick; retrying next interval")
        return Observation(verdict="busy", detail="flock -w 30 timed out (-E 75) — another session mid-tick")
    if rc in (1, 2, 4, 126, 127):
        # remote shell failed before python ran (1: e.g. `cd` into a moved/renamed project),
        # usage bug (2), manifest unreadable / missing cluster / SLURM tooling absent (4), or
        # python3/flock not executable or not found (126/127): ticking cannot advance anything —
        # stop loud rather than spin silently.
        return Observation(verdict="error", detail=f"slurm_tick.py exit {rc}:\n{out}\n{err}".strip())
    if not any(TICK_RE.match(line) for line in out.splitlines()):
        # The tick died before its summary (137/143: the login node killed it) or exited some other way
        # without one: nothing is known about this pass. Read like a transport failure, so no item is
        # resolved, no streak is reset, no tick is counted, and a run of them parks a warning.
        return Observation(verdict="transport", detail=f"slurm_tick.py exit {rc} with no TICK line: {err.strip()}"[:300])
    st["ticks"] = int(st.get("ticks") or 0) + 1
    return Observation(verdict="ok", flags=_parse_tick(sw, st, out))


def _parse_tick(sw, st: dict, out: str) -> list:
    """The flag lines of one tick -> outbox.Flags, plus the between-pass bookkeeping (v1's do_tick body)."""
    knobs = sw.knobs
    existing = {item["id"]: item for item in outbox.open_items(sw)}
    fetched: list = []  # at most ONE remote excerpt read per pass; the first crash that needs it wins
    flags, notes, contradictory_now = [], [], set()
    drift_seen = False  # whether the tick withheld pass 2
    for line in out.splitlines():
        tick_match = TICK_RE.match(line)
        if tick_match:
            st["last_verdict"] = tick_match.group(1)
            st["counts"] = {k: int(v) for k, v in COUNT_RE.findall(tick_match.group(2))}
            st["last_tick_line"] = line.strip()
            continue
        note_match = NOTE_RE.match(line)
        if note_match:
            notes.append(note_match.group(1))
            continue
        crashed = CRASHED_RE.match(line)
        if crashed:
            flag = _crashed_flag(sw, st, existing, fetched, *crashed.groups())
            if flag is not None:
                flags.append(flag)
            continue
        contra = CONTRA_RE.match(line)
        if contra:
            flag = _contradictory_flag(st, contradictory_now, *contra.groups())
            if flag is not None:
                flags.append(flag)
            continue
        submitcap = SUBMITCAP_RE.match(line)
        if submitcap:
            flags.append(_submitcap_flag(*submitcap.groups()))
            continue
        drift = DRIFT_RE.match(line)
        if drift:
            drift_seen = True
            head, want = drift.groups()
            flags.append(
                outbox.Flag(
                    "code_drift",
                    key="code_drift",
                    reason="code_drift",
                    excerpt=f"HEAD={head} want={want}: the tick withholds every submission until the checkout is back on git_hash",
                    severity="error",
                    extra={"head": head, "want": want},
                )
            )
            continue
        quota = QUOTA_RE.match(line)
        if quota:
            batch, over, note = quota.groups()
            # The tick itself withholds the submission until quota_override; just surface it. The item is
            # TRANSIENT: the first pass that asked quota.sh and printed no line for the batch closes it.
            # Its excerpt is QUIET: the estimate and the remaining budget move on every pass while the
            # sweep's other jobs run and are billed, and that is the same withheld batch, not news. As
            # news it would re-triage the item and hand it to a new check-in every min_gap_secs.
            flags.append(
                outbox.Flag(
                    "quota",
                    key=f"quota-b{batch}",
                    excerpt=f"over={over}: {note}",
                    severity="error",
                    extra={"batch": batch},
                    quiet=("excerpt",),
                )
            )
    unanswered = {"quota_timeout", "quota_error", "quota_unknown"}.intersection(notes)
    flags.extend(_unanswered_quota(existing, flags, not drift_seen and not unanswered))
    # a contradiction absent from this pass resolved itself (sacct caught up)
    st["contradictory_pending"] = {
        exp_id: tick for exp_id, tick in st["contradictory_pending"].items() if exp_id in contradictory_now
    }
    counts = st.get("counts") or {}
    if st["first_wave"]["n"] is None and counts:
        total = sum(counts.values())
        st["first_wave"]["n"] = max(1, min(knobs["first_wave_n_cap"], total))
    completed_now = counts.get("completed", 0)
    for _ in range(max(0, completed_now - st.get("completed_seen", 0))):
        _first_wave_sample(st, False)
    st["completed_seen"] = max(completed_now, st.get("completed_seen", 0))
    # A rise in `cancelled` that a LIVE supervisor observes is by definition NOT Cancel Mode (that
    # stops the supervisor before it cancels): an admin scancel, a preemption landing as CANCELLED, or
    # an operator. A warning item, so nothing is auto-resolved or acted on — a human acknowledges it.
    # `reason`/`excerpt` are CONTENT_FIELDS, so a FURTHER rise moves `changed_at` and is news again,
    # while the same count on later passes only bumps `count`/`last_seen` and leaves the item alone.
    cancelled_now = counts.get("cancelled", 0)
    seen = st.get("cancelled_seen", 0)
    if cancelled_now > seen:
        flags.append(
            outbox.Flag(
                "cancelled",
                key="cancelled",
                reason=f"cancelled={cancelled_now}",
                excerpt=(
                    f"+{cancelled_now - seen} since the last pass ({cancelled_now} cancelled in all) while the "
                    f"supervisor was running — a partial or external cancellation, not Cancel Mode. "
                    f"Tick: {st['last_tick_line']}"
                ),
                severity="warning",
                extra={"cancelled_count": cancelled_now, "delta": cancelled_now - seen},
            )
        )
    st["cancelled_seen"] = cancelled_now
    if notes:
        st["note_streak"] += 1
        sw.event("tick_note", ",".join(notes))
        if st["note_streak"] >= knobs["note_streak_park"]:
            # The streak rides in `extra` (it moves every pass and extras never count as news); the
            # excerpt names the notes, which is the condition itself.
            flags.append(
                outbox.Flag(
                    "tick_notes",
                    key="tick_notes",
                    reason=",".join(notes),
                    excerpt=f"consecutive passes with {','.join(notes)}. "
                    + " ".join(dict.fromkeys(NOTE_MEANINGS.get(note, NOTE_TIMEOUT_MEANING) for note in notes)),
                    severity="warning",
                    extra={"streak": st["note_streak"]},
                )
            )
    else:
        st["note_streak"] = 0
    return flags


def _first_wave_sample(st: dict, failed: bool) -> None:
    wave = st["first_wave"]
    if not wave["done"]:
        wave["results"].append(bool(failed))


def _crashed_flag(sw, st, existing, fetched, exp_id, attempt, reason, log, submit_error, excerpt_b64):
    """v1's handle_crashed: act once per (id, attempt). The parked item is the memory: a key already in the
    outbox is re-derived with its stored excerpt (the same condition, not news) and neither requeued nor
    fetched again — except to UPGRADE an excerpt that is not the stderr tail yet (`_upgrade_excerpt`). A new
    key is auto-requeued when its class allows, else parked with the excerpt `_crash_excerpt` decides:
    submit_error, else the `.err` tail under the pass's one read, else the tick's embedded `.out` tail."""
    key = f"crashed-{exp_id}-a{attempt}"
    item = existing.get(key)
    if item is not None:
        excerpt, extra = _upgrade_excerpt(sw, fetched, key, item, log)
        # A reason this mirror already refined stays refined: the tick keeps saying `failed` every pass,
        # and re-parking that would move `changed_at` and re-triage the same crash forever.
        if item.get("refined_from") == reason:
            reason = str(item.get("reason") or reason)
        else:
            reason = _refine_reason(reason, excerpt, extra)
        return outbox.Flag(
            "crashed",
            key=key,
            experiment_id=exp_id,
            reason=reason,
            attempt=int(attempt),
            log=log,
            excerpt=excerpt,
            severity="error",
            extra=extra,
        )
    extra = {}
    if reason in sw.knobs["auto_requeue"]:
        outcome, detail = requeue_verbatim(sw, exp_id, reason)
        sw.event(f"auto_requeue_{outcome}", f"{reason}: {detail}")
        if outcome == "soft":
            return None  # transient (transport / remote lock); NOT parked -> retried next tick
        if outcome == "requeued":
            # the mechanical act the tick asked for, recorded like every other fix by tick
            local.log_fix(
                sw.dir,
                {"id": exp_id, "attempts": [{}] * int(attempt)},
                reason,
                "verbatim resubmit (supervisor auto-requeue)",
                by="tick",
            )
            return None  # flows back through pending -> submit on the next tick; no parking
        extra["requeue"] = f"refused: {detail}"  # budget exhausted / 2nd node_fail needs --exclude -> park for the agent
    # crash_times feeds the crash-storm breaker: judgment-needed crashes only —
    # auto-requeued infra events (preemption waves) are not a poisoned config.
    st["crash_times"].append(time.time())
    out_tail = _decode_out_tail(sw, excerpt_b64)
    if out_tail:
        extra["out_tail"] = out_tail  # free, and kept beside the excerpt of record whatever that is
    if submit_error:
        excerpt = submit_error
        extra["excerpt_source"] = "submit_error"
    else:
        excerpt = _crash_excerpt(sw, fetched, key, exp_id, log, out_tail, extra)
    reason = _refine_reason(reason, excerpt, extra)
    _first_wave_sample(st, True)
    return outbox.Flag(
        "crashed",
        key=key,
        experiment_id=exp_id,
        reason=reason,
        attempt=int(attempt),
        log=log,
        excerpt=excerpt,
        severity="error",
        extra=extra,
    )


def _decode_out_tail(sw, excerpt_b64: str | None) -> str:
    """The tick's embedded `.out` tail, decoded and bounded — "" when the line carried none or it is garbled."""
    if not excerpt_b64:
        return ""
    try:
        return base64.b64decode(excerpt_b64).decode("utf-8", "replace")[-sw.knobs["excerpt_chars"] :]
    except (ValueError, UnicodeDecodeError):
        return ""


def _err_path(sw, exp_id: str, log: str) -> str:
    """The crashed entry's `.err`, or "" when it has none of its own.

    The mirror's fetched `remote_manifest.json` carries the path slurm_tick.py's `resolve_io` resolved
    from the submitted sbatch; without that copy the same naming rule is applied to the flag's `log`
    (`resolve_io`: `--error` defaults to `--output`, and the bundle's templates pair `<stem>.out` with
    `<stem>.err`). An `err` equal to `log` is a MERGED stream — sbatch had no `--error` — so there is no
    second file to read and the `.out` tail is the excerpt of record.
    """
    entry = triage.manifest_entry(sw, exp_id) if exp_id else {}
    err = str(entry.get("err") or "").strip()
    if err:
        return "" if err == log else err
    return log[:-4] + ".err" if log.endswith(".out") else ""


def _err_tail(sw, err_path: str) -> tuple[str, bool]:
    """One remote read of the `.err`: (its tail, whether the answer is final).

    Final means never read this `.err` again — the file is absent or empty, which is what an unwritten
    stderr looks like. A read that failed on the LINK (rc != 0) is not final: the next pass may retry.
    """
    tail = fetch_excerpt(sw, err_path)
    if tail.strip() and not tail.startswith(FETCH_MISS_PREFIXES):
        return tail, True
    return "", not tail.startswith("(log fetch failed")


def _crash_excerpt(sw, fetched: list, key: str, exp_id: str, log: str, out_tail: str, extra: dict) -> str:
    """The excerpt of record for a new crash: the STDERR tail, with the stdout tail as the fallback.

    A Python traceback and slurmstepd's `oom-kill` line land on the `.err`, and the tick
    only ever reads the `.out` — so the mirror spends its ONE remote read per pass on the `.err`
    and keeps the tick's embedded `.out` tail beside it. No read slot this pass: the `.out` tail stands in
    and the item takes its turn on a later pass, exactly as a NOT_FETCHED placeholder does.
    """
    err = _err_path(sw, exp_id, log)
    if err:
        extra["err"] = err
        if not fetched:
            fetched.append(key)
            tail, final = _err_tail(sw, err)
            if tail:
                extra["excerpt_source"] = "err"
                return tail
            extra["err_checked"] = final  # absent/empty .err: the .out tail is the excerpt, for good
        elif out_tail:
            extra["excerpt_source"] = "out"  # its turn comes on a later pass (_upgrade_excerpt)
            return out_tail
        else:
            extra["excerpt_source"] = "placeholder"
            return NOT_FETCHED
    else:
        extra["err_checked"] = True  # merged into --output, or no .out name to derive one from
    if out_tail:
        extra["excerpt_source"] = "out"
        return out_tail
    excerpt = _fetch_once(sw, fetched, key, log)
    extra["excerpt_source"] = "placeholder" if excerpt == NOT_FETCHED else "out"
    return excerpt


def _upgrade_excerpt(sw, fetched: list, key: str, item: dict, log: str) -> tuple[str, dict]:
    """A parked crash whose excerpt is not the stderr tail yet takes its turn under a later pass's read
    budget: the `.err` while it has never been read, else the `.out` a placeholder still stands for.

    Returns (excerpt, extra) — an empty extra when nothing moved, so the re-derived flag is the same
    content as the stored item and `park` sees no news.
    """
    excerpt = str(item.get("excerpt") or "")
    if fetched or item.get("excerpt_source") == "err":
        return excerpt, {}
    err = str(item.get("err") or "")
    if err and not item.get("err_checked"):
        fetched.append(key)
        tail, final = _err_tail(sw, err)
        if tail:
            return tail, {"excerpt_source": "err"}
        out_tail = str(item.get("out_tail") or "")
        if out_tail and excerpt != out_tail:
            return out_tail, {"excerpt_source": "out", "err_checked": final}
        return excerpt, {"err_checked": final}
    if excerpt == NOT_FETCHED:
        fetched.append(key)  # its turn: the content moves once, from placeholder to log tail
        return fetch_excerpt(sw, log), {"excerpt_source": "out"}
    return excerpt, {}


def _refine_reason(reason: str, excerpt: str, extra: dict) -> str:
    """The tick's coarse `failed` or `timeout`, refined from the stderr tail the mirror now holds.

    The tick classifies from the `.out` alone, so a cgroup OOM and a plain Python traceback both arrive as
    `failed` and both land on crash.md's generic `failed` row. With the `.err` in hand: a Tier-1 pattern in
    the tail names its own row (`dead_gpu` first: its row sits ahead of every other patterned row, so it
    wins over the OOM patterns and the traceback around it), `oom-kill`/`Out Of Memory` is `host_oom` (the
    --mem x1.5 row), and a traceback no row claims becomes `traceback`, which the planner escalates and hands
    up as R1. A `timeout` or `oom` refines to `dead_gpu` ONLY: a JAX run that fell back to cpu walks into
    the walltime, a merged stream's OOM line can sit beside `CUDA_ERROR_UNKNOWN`, and anything else in such
    a tail (a traceback from the SIGTERM, say) keeps the tick's row. The item KEY never moves — it is derived
    from (id, attempt) — and `extra.refined_from` records the tick's word.
    """
    if reason not in ("failed", "timeout", "oom") or not excerpt:
        return reason
    row = triage.classify("slurm", "", excerpt)  # patterns only: what the tail itself says
    if reason != "failed":
        if row is None or row["reason"] != DEAD_GPU_REASON:
            return reason
        refined = row["reason"]
    elif row is not None and row["reason"] != reason:
        refined = row["reason"]
    elif HOST_OOM_RE.search(excerpt):
        refined = "host_oom"
    elif TRACEBACK_MARK in excerpt:
        refined = TRACEBACK_REASON
    else:
        return reason
    extra["refined_from"] = reason
    return refined


def _fetch_once(sw, fetched: list, key: str, log: str) -> str:
    """<= 1 remote excerpt read per pass: the first item wins; the others carry a placeholder the
    next pass replaces (see _crashed_flag) — a mass-failure tick costs one burst, not 1+K."""
    if fetched:
        return NOT_FETCHED
    fetched.append(key)
    return fetch_excerpt(sw, log)


def _contradictory_flag(st, current: set, exp_id: str, jobid: str, check: str):
    """The `contradictory` item: sacct lag self-resolves in one tick; persisting 2 consecutive ticks -> the agent."""
    current.add(exp_id)
    pending = st["contradictory_pending"]
    flag = None
    if exp_id in pending and pending[exp_id] == st["ticks"] - 1:
        flag = outbox.Flag(
            "contradictory",
            key=f"contradictory-{exp_id}",
            experiment_id=exp_id,
            excerpt=check,
            severity="error",
            extra={"jobid": jobid},
        )
    pending[exp_id] = st["ticks"]
    return flag


def _submitcap_flag(batch: str, reason: str, cap: str, live: str, err: str):
    """One SUBMITCAP flag line: the tick withheld a submission under the per-user submit cap. ONE key,
    re-flagged every pass while it lasts and auto-resolved (transient) on the first pass without it.
    The entries stay `pending` cluster-side: nothing to reset, and a later tick submits them."""
    detail = f"reason={reason} batch={batch} cap={cap or '-'} live={live or 'unknown'}"
    if err:
        detail += f'\nerr="{err}"'
    return outbox.Flag(
        "submit_cap",
        key="submit_cap",
        reason=reason,
        excerpt=detail,
        severity="error",
        extra={"cap": cap, "live": live, "batch": batch},
    )


def _unanswered_quota(existing: dict, flags: list, answered: bool) -> list:
    """The open `quota-b<batch>` items re-derived on a pass whose tick did not answer the quota question.

    `quota` is TRANSIENT (common): an item no pass re-derives closes itself. The tick asks quota.sh about every
    pending group on every pass, so a pass whose tick asked and printed no QUOTA line for a batch has that batch
    submitted or no longer pending, and the item closes. Two kinds of pass carry no answer while the batch is
    still withheld, and `answered` is False for them: the tick printed NOTE=quota_timeout, quota_error or
    quota_unknown (the quota was not read; the note names no batch, so every open quota item is carried), or it
    printed a DRIFT line (pass 2 never ran). Each open quota item is then re-derived from its stored content:
    `park` sees the same content, so nothing is re-triaged and nothing pages, and a budget that flickers across
    a timeout cannot close and reopen the item. A pass with no tick at all (transport, a busy remote lock, an
    error tick, output with no TICK line) never reaches here: the supervisor touches no item then.
    """
    if answered:
        return []
    flagged = {flag.key for flag in flags}
    return [
        outbox.Flag(
            "quota",
            key=key,
            experiment_id=item.get("experiment_id"),
            reason=item.get("reason"),
            attempt=item.get("attempt"),
            log=item.get("log"),
            excerpt=str(item.get("excerpt") or ""),
            severity=str(item.get("severity") or "error"),
            extra={"batch": item.get("batch")},
        )
        for key, item in sorted(existing.items())
        if item.get("category") == "quota" and key not in flagged
    ]


def launch(sw) -> list:
    """No-op: the remote tick submits."""
    return []


def digest(sw) -> tuple[str, str]:
    """(verdict, line) from the last observed tick: the remote TICK line VERBATIM, so `rx.py status` shows
    exactly what the cluster said; `done` iff the tick said so."""
    st = _facts(sw)
    line = st.get("last_tick_line") or "TICK ok " + " ".join(f"{k}=0" for k in STATUS_ORDER)
    return ("done" if st.get("last_verdict") == "done" else "ok"), line


def terminal(sw, experiment_id) -> bool:
    """Is that entry finished per the mirror's fetched `remote_manifest.json`? Absent copy -> False: a
    crashed item on a SLURM sweep is closed only by something that knows (a fetch, a run, a person)."""
    entry = triage.manifest_entry(sw, experiment_id)
    return bool(entry) and entry.get("status") in TERMINAL_SLURM


def breakers(sw, outbox_module) -> str | None:
    """v1's check_breakers: the NAME of the breaker that tripped (`first_wave`, `crash_storm`,
    `attention_overflow`), the human detail written as a `breaker` event, or None."""
    knobs, st = sw.knobs, _facts(sw)
    wave = st["first_wave"]
    if wave["n"] and not wave["done"] and len(wave["results"]) >= wave["n"]:
        failures = sum(wave["results"][: wave["n"]])
        wave["done"] = True
        if failures / wave["n"] >= knobs["first_wave_frac"]:
            sw.event("breaker", f"first_wave_halt: {failures}/{wave['n']} of the first wave crashed")
            return "first_wave"
    storm = knobs["crash_storm"]
    st["crash_times"] = [t for t in st["crash_times"] if time.time() - t <= storm["window_secs"]]
    if len(st["crash_times"]) >= storm["count"]:
        st["crash_times"] = []
        sw.event("breaker", f"crash_storm_halt: >={storm['count']} crashes in {storm['window_secs']}s")
        return "crash_storm"
    if outbox_module.overflow(sw):
        sw.event("breaker", f"attention_overflow_halt: more than {common.OVERFLOW_MAX} open error items")
        return "attention_overflow"
    return None


def start_argv(sw) -> list:
    """What the cron rung's $0 restart runs — the same argv as local's; `start` routes by directory."""
    return [sys.executable, RX_PY, "start", "--sweep-dir", sw.dir]


def report_sources(sw) -> tuple[dict, list | None]:
    """(manifest, fix log) for the `done` report: both fetched fresh into the mirror (`fetch`), or on a courier
    sweep the copies the user's Courier step 5 down-sync left there. The fix log is None only on a courier mirror
    without that copy (the report says "not fetched", never "None."). Raises RemoteRefused with the fetch's own
    error — the report is then not built: mirror state is no stand-in for a failed fetch."""
    if not is_courier(sw):
        fetch(sw, "manifest")
        fetch(sw, "fixlog")
    path = sw.path("remote_manifest.json")
    if is_courier(sw) and not os.path.isfile(path):
        raise RemoteRefused(f"courier sweep: no {path} — the user's Courier step 5 down-sync (alternate-modes.md) writes it")
    manifest = common.read_json(path)
    if not isinstance(manifest, dict):
        raise RemoteRefused(f"{path} is not a JSON object — fetch it again")
    fix_path = sw.path("fix_log.json")
    fix_log = triage.read_fix_log(sw.dir) if os.path.isfile(fix_path) else None
    return manifest, fix_log


def gpu_node_types(yaml_path: str) -> list[dict]:
    """The rows of the cluster YAML's `gpu_types_per_node` block, one dict per line that names a GPU count:
    `{"name", "gpus", "model", "vram_gb", "nodes"}`, a field the line does not carry (or carries as null) being
    None. Each row is read from its own line, the inline form every cluster file uses
    (`gpu: {gpus: 4, model: A100, vram_gb: 40, nodes: 200}`); no pyyaml, like `yaml_scalar`."""
    rows: list[dict] = []
    try:
        with open(yaml_path) as f:
            inside = False
            for line in f:
                if not inside:
                    inside = bool(re.match(r"^gpu_types_per_node:\s*(?:#.*)?$", line))
                    continue
                if line.strip() and not line[0].isspace() and not line.lstrip().startswith("#"):
                    break
                match = re.search(r"\bgpus:\s*(\d+)", line)
                if not match:
                    continue
                name = re.match(r"^\s+([^\s:#{]+)\s*:", line)
                model = re.search(r"\bmodel:\s*([^,}#]+)", line)
                vram = re.search(r"\bvram_gb:\s*(\d+(?:\.\d+)?)", line)
                nodes = re.search(r"\bnodes:\s*(\d+)", line)
                model_name = model.group(1).strip().strip("'\"") if model else ""
                rows.append(
                    {
                        "name": name.group(1) if name else None,
                        "gpus": int(match.group(1)),
                        "model": model_name if model_name not in ("", "null", "~") else None,
                        "vram_gb": float(vram.group(1)) if vram else None,
                        "nodes": int(nodes.group(1)) if nodes else None,
                    }
                )
    except OSError:
        return []
    return rows


def _gpus_per_node(yaml_path: str) -> int | None:
    """The `gpus` of the cluster YAML's `gpu_types_per_node` block when every node type there agrees, else None —
    a whole-node job's GPU count needs the type, and a YAML with several counts does not say which one ran."""
    found = {row["gpus"] for row in gpu_node_types(yaml_path)}
    return found.pop() if len(found) == 1 else None


def report_facts(sw, manifest: dict) -> slurm_report.Facts:
    """Everything `slurm_report.render` needs besides the manifest and the fix log: the pointer's address, the
    cluster YAML's quota/whole-node facts, the staged sbatch files, the pushed manifest, the diagnosis files."""
    cluster = str(manifest.get("cluster") or sw.pointer.get("cluster") or "")
    yaml_path = os.path.join(CLUSTERS_DIR, f"{cluster}.yaml")
    have_yaml = bool(cluster) and os.path.isfile(yaml_path)
    sbatch = {}
    stage = sw.path("stage", "sbatch")
    if os.path.isdir(stage):
        for name in sorted(os.listdir(stage)):
            path = os.path.join(stage, name)
            if os.path.isfile(path):
                try:
                    with open(path, errors="replace") as f:
                        sbatch[name] = f.read()
                except OSError:
                    continue
    pushed = common.read_json(sw.path("stage", "manifest.pushed.json"))
    prefix, suffix = "diagnosis_", ".md"
    diagnoses = frozenset(
        name[len(prefix) : -len(suffix)] for name in os.listdir(sw.dir) if name.startswith(prefix) and name.endswith(suffix)
    )
    return slurm_report.Facts(
        sweep_name=sw.name,
        mirror=sw.dir,
        remote_log_dir=sw.remote_log_dir,
        ssh_host=str(sw.pointer.get("ssh_host") or ""),
        quota_applicable=bool(yaml_scalar(yaml_path, "quota_command")) if have_yaml else None,
        node_exclusive=have_yaml and yaml_scalar(yaml_path, "node_exclusive").lower() == "true",
        gpus_per_node=_gpus_per_node(yaml_path) if have_yaml else None,
        sbatch=sbatch,
        pushed_manifest=pushed if isinstance(pushed, dict) else None,
        diagnoses=diagnoses,
        rendered_at=time.strftime("%FT%T%z"),
    )


def closing_quota(sw, manifest: dict) -> slurm_report.Closing:
    """The report's one closing quota.sh read (`--estimate-node-hours 0`), over one burst. A user session's act
    only: the CLI refuses it for a headless check-in. Raises RemoteRefused on a failed burst or an answer that is
    not quota.sh output."""
    q = shlex.quote
    cluster = str(manifest.get("cluster") or sw.pointer.get("cluster") or "")
    account = str(manifest.get("account") or "")
    command = f"cd {q(sw.remote_project)} && bash {q(sw.remote_runner + '/quota.sh')} --cluster {q(cluster)}"
    if account:
        command += f" --account {q(account)}"
    rc, out, err = run_remote(sw.pointer, command + " --estimate-node-hours 0", SSH_BURST_SECS)
    if rc != 0:
        raise RemoteRefused(f"closing quota.sh read failed rc={rc}: {err.strip()[:300]}", transport=rc == 255)
    try:
        return slurm_report.parse_quota(out, read_at=slurm_report.now())
    except ValueError as exc:
        raise RemoteRefused(f"closing quota.sh read: {exc}: {out.strip()[:300]}") from None


def report_skeleton(sw):
    """The `done` report with every number already in (`slurm_report.render`), written to `<mirror>/report.md`
    ONLY when that file is absent — two writers on one report is how a report loses a section. The model rung
    fills its SLOT lines and nothing else. The supervisor makes no quota read, so a quota-bound cluster's budget
    lines read "not read (headless check-in)" until a user session's `rx.py report --closing-quota --save`.

    None, with nothing written, when the report exists, when either fetch fails (a transport error is no
    report; the `done` item then asks for one, P24), or while an entry is still pending/queued/running/crashed.
    Also None when reading or rendering raises: this runs inside the supervisor's finishing pass, and a manifest
    the renderer cannot handle must cost the report, not the pass (a raise there is a strike, and three end the
    sweep as crashed). `rx.py report`, which the `done` item then names, shows that error to a session.
    Returns the path written."""
    path = sw.path("report.md")
    if os.path.exists(path):
        return None
    try:
        manifest, fix_log = report_sources(sw)
        waiting = slurm_report.unfinished(manifest)
        if waiting:
            sw.event("report", f"skeleton not written: {len(waiting)} entries not finished (first: {waiting[0]})")
            return None
        text = slurm_report.render(manifest, fix_log, report_facts(sw, manifest), slurm_report.HEADLESS_REASON)
    except RemoteRefused as exc:
        sw.event("report", f"skeleton not written: {exc}")
        return None
    except Exception as exc:  # noqa: BLE001 — see docstring: the report is optional on this pass
        sw.event("report", f"skeleton not written: {type(exc).__name__}: {exc}")
        return None
    try:
        with open(path + ".tmp", "w") as f:
            f.write(text)
        os.replace(path + ".tmp", path)
    except OSError as exc:
        print(f"{time.strftime('%FT%T')} SKELETON fail {path} :: {exc}", flush=True)
        return None
    return path


def snapshot(sw) -> dict:
    """`rx.py status --refresh` on a mirror: v1's read-only remote manifest snapshot (`cat`, never a
    tick — a tick submits and races the supervisor's clock). The `refreshed` shape `status` prints."""
    rc, out, err = run_remote(sw.pointer, f"cat {shlex.quote(sw.remote_manifest)}", 60)
    counts: dict = {}
    if rc == 0:
        try:
            import json  # noqa: PLC0415

            manifest = json.loads(out)
            for entry in manifest.get("experiments", []):
                counts[entry.get("status", "?")] = counts.get(entry.get("status", "?"), 0) + 1
        except (ValueError, AttributeError):
            counts = {"error": "manifest unparseable"}
    else:
        counts = {"error": f"fetch rc={rc}: {err.strip()[:120]}"}
    return {"line": f"remote manifest (live read-only): {counts}", "flags": [], "remote_manifest_counts": counts}


def flag_lines(flags) -> list:
    """The TICK contract's flag lines, rendered back from the Flag objects `poll` built."""
    out = []
    for f in flags:
        if f.category == "crashed":
            out.append(f"CRASHED={f.experiment_id} attempt={f.attempt} reason={f.reason} log={f.log or ''}")
        elif f.category == "contradictory":
            out.append(f'CONTRADICTORY={f.experiment_id} jobid={f.extra.get("jobid", "")} check="{f.excerpt}"')
        elif f.category == "quota":
            over, _sep, note = f.excerpt.partition(": ")
            out.append(f'QUOTA={f.extra.get("batch")} {over} note="{note}"')
        elif f.category == "submit_cap":
            first = f.excerpt.splitlines()[0] if f.excerpt else ""
            err = f.excerpt.split('err="', 1)[1].rstrip('"') if 'err="' in f.excerpt else ""
            batch = f.extra.get("batch")
            # Built in two steps: a quote reused inside an f-string is Python 3.12+ syntax.
            first = first.replace(f" batch={batch}", "")
            out.append(f'SUBMITCAP={batch} {first} err="{err}"')
        elif f.category == "tick_notes":
            out.append(f"NOTE={f.reason}")
        elif f.category == "code_drift":
            out.append(f"DRIFT={f.extra.get('head')} want={f.extra.get('want')}")
    return out


# ---------------------------------------------------------------- apply (the script rung's remote acts)


def apply(sw, plan, by: str = "tick", locked: bool = False):
    """Land one SLURM plan over ONE burst: the probe's `apply_slurm`, as the backend `apply`.

    Returns (ok, detail) with a THIRD state (the docstring of rx.backends): `(None, "transport: …")`
    when the burst did not connect (rc 255) or the remote tick.lock was busy (helper exit 5) — nothing
    landed and nothing is known, so the supervisor leaves the item unmarked and the next pass re-plans
    it. `(False, why)` is a refusal or a helper verdict other than the verb's own success token (a
    RESULT line means the helper ran, not that the fix landed). Invariant 4's audit trail exactly —
    never an edit to a submitted sbatch, never a hand-written remote manifest; the helper appends the
    remote fix_log.json itself. `by` and `locked` are the interface's: a SLURM act edits nothing local
    under tick.lock, and the fix text already names the writer.
    """
    action = getattr(plan, "action", None)
    if action == "slurm_surface":
        return False, "slurm_surface is residue, not an act — the parked item waits for a user session"
    if action not in ACTIONS:
        return False, f"unknown action {action!r} — the closed list is: {' '.join(ACTIONS)}"
    params = dict(getattr(plan, "params", None) or {})
    exp_id = str(params.get("experiment_id") or "")
    if not sw.remote_log_dir or not sw.remote_project:
        return False, "pointer.json has no remote paths"
    if action == "slurm_escalate":
        verb, args = "escalate", ("--id", exp_id, "--note", str(params.get("fix") or ""))
    elif action == "slurm_reconcile" and params.get("adopt_jobid"):
        verb, args = "adopt", ("--id", exp_id, "--jobid", str(params["adopt_jobid"]))
    else:
        sbatch = str(params.get("remote_sbatch") or "")
        if not sbatch:
            # `reset` REQUIRES --sbatch. Sending the verb without it is not a fix that failed on the
            # cluster, it is a command argparse exits 2 on — so say the plan is unlandable here
            # rather than spending a burst to be told so.
            return False, "reset needs a --sbatch path and the plan carries none"
        if action != "slurm_reconcile":
            # A re-pend submits the SAME script, already on the cluster, so there is nothing newly
            # staged to push — and a push that failed would sink a fix that needed no transport.
            # The staging actions (mem bump, node exclude) DID author a new attempt: push it first.
            try:
                push(sw)
            except RemoteRefused as exc:
                detail = f"push failed: {str(exc).strip()[-200:]}"
                # A push that failed BECAUSE the link was down says nothing about the fix: same
                # three-state answer as an rc-255 helper run below, so the item stays unmarked and
                # the next pass re-plans it. Only a real refusal is a "did not land" verdict.
                if getattr(exc, "transport", False):
                    return None, f"transport: {detail}"
                return False, detail
        verb = "reset"
        args = (
            "--id",
            exp_id,
            "--sbatch",
            sbatch,
            "--error-type",
            str(params.get("error_type") or "failed"),
            "--fix",
            str(params.get("fix") or f"{action} via the supervisor"),
        )
    rc, out, err, result = helper_run(sw, verb, *args)
    text = (out + err).strip()[-300:]
    if rc == 255:
        return None, f"transport: rc 255 — transient, never a failure verdict: {text}"
    if rc == 5:
        return None, f"transport: remote tick.lock busy past the helper's wait (exit 5): {text}"
    landed = rc == 0 and result.get("RESULT") == HELPER_LANDED[verb]
    return landed, " ".join(out.split()) or text


def stage_new_attempt(mirror: str, item: dict, rewrite) -> tuple[str | None, str | None, str]:
    """Author `stage/sbatch/<id>__attempt<N+1>.sh` from the attempt that failed. (local, remote, why).

    `rewrite(text)` returns the corrected sbatch body, or None when the directive it needs is not in
    the file — the script rung never invents an sbatch, it only edits directives in the one that ran.
    """
    exp_id, attempt = str(item.get("experiment_id") or ""), item.get("attempt")
    try:
        number = int(attempt)
    except (TypeError, ValueError):
        return None, None, "the parked item carries no attempt number"
    stage = os.path.join(mirror, "stage", "sbatch")
    source = os.path.join(stage, f"{exp_id}__attempt{number}.sh")
    if not os.path.isfile(source):
        # The usual case for a FIRST failure: the sweep launched as a job ARRAY, so there is one
        # array script for many tasks and no per-task file to edit. Authoring one from the template
        # is a Tier-1 procedure, not a directive edit, and the script rung never writes an sbatch it
        # did not first read — so this row is the model rung's, and the guard says so rather than
        # blaming the staging. The landing command is the `rx.py edit` form a headless check-in may run;
        # manifest_helper.py is only its cluster-side implementation.
        return (
            None,
            None,
            (
                f"no per-task sbatch staged for attempt {number} — the model rung authors it from the "
                f"template (Tier-1 procedure), then lands it with `{paths.RX_CMD} edit reset "
                f"--sweep-dir <mirror> --id {exp_id} --sbatch <path> --error-type {item.get('reason') or '<reason>'} "
                f'--fix "<what changed>"`'
            ),
        )
    try:
        with open(source) as f:
            body = f.read()
    except OSError as exc:
        return None, None, f"unreadable staged sbatch: {exc}"
    fixed = rewrite(body)
    if fixed is None:
        return None, None, "the directive this fix needs is not in the submitted sbatch"
    target = os.path.join(stage, f"{exp_id}__attempt{number + 1}.sh")
    try:
        with open(target, "w") as f:
            f.write(fixed)
    except OSError as exc:
        return None, None, f"could not stage the new attempt: {exc}"
    return target, f"{str(item.get('remote_log_dir') or '').rstrip('/')}/sbatch/{os.path.basename(target)}", ""


def sbatch_account(path: str) -> str:
    """The account an sbatch file submits with — `--account=X`, `--account X` or `-A X` on a
    `#SBATCH` line — or "" when it names none (or the file cannot be read).

    Header only, as sbatch reads it: directives stop at the first line that is neither blank nor a
    comment, so an `#SBATCH --account=...` further down the body is dead text here too.
    """
    try:
        with open(path, errors="replace") as f:
            for raw in f:
                line = raw.strip()
                if not line:
                    continue
                if not line.startswith("#"):
                    break  # first command line: sbatch reads no directive past it
                if not line.startswith("#SBATCH"):
                    continue
                match = re.search(r"(?:^|\s)(?:--account|-A)[=\s]+(\S+)", line)
                if match:
                    return match.group(1)
    except OSError:
        return ""
    return ""


# ------------------------------------------------------------- the CLI-only verbs (v1's CLI, ported)


def _check_remote_head(pointer: dict, staged: dict) -> None:
    """push --with-manifest: the project checkout on the cluster must be at the staged manifest's git_hash,
    else the tick's drift check withholds every submission. One ssh burst reads R's HEAD; refuses on a
    mismatch. Skipped, with a note on stderr, when the manifest has no git_hash or the pointer no
    remote_project_root."""
    want = str(staged.get("git_hash") or "").strip().lower()
    root = str(pointer.get("remote_project_root") or "").strip()
    if not want or not root:
        print(
            f"push: NOTE: remote HEAD check skipped ({'no git_hash in the staged manifest' if not want else 'no remote_project_root in pointer.json'})",
            file=sys.stderr,
        )
        return
    rc, out, err = run_remote(pointer, f"git -C {shlex.quote(root)} rev-parse HEAD", 60)
    if rc == 255:
        raise RemoteRefused(f"transport failure reading the remote HEAD: {err.strip()}", transport=True)
    head = out.strip().splitlines()[-1].strip().lower() if rc == 0 and out.strip() else ""
    if not head:
        raise RemoteRefused(f"could not read the remote HEAD in {root} rc={rc}: {err.strip()}")
    if not head.startswith(want):
        raise RemoteRefused(
            f"remote checkout {root} is at {head} but the staged manifest's git_hash is {want} — the tick would "
            "withhold every submission. Re-run setup.md Step 1.6."
        )


def push(sw, with_manifest: bool = False, sbatch_only: bool = False) -> list[str]:
    """push, v1's verb: rsync the runner bundle + staged sbatch files up; --with-manifest pushes the staged
    manifest ONCE (then renames it manifest.pushed.json so a later push can never clobber the live remote
    manifest), and refuses a `"preemptible": true` one unless the cluster YAML declares
    `preemption.requeue: true` (`preemption_refusal`). Returns the lines to print; raises RemoteRefused
    with the reason otherwise.

    `sbatch_only` is a headless check-in's push: the manifest is never pushed, and of `stage/` only `stage/sbatch/`
    goes up, onto files that do not exist remotely yet (`--ignore-existing`: an earlier attempt's sbatch stays what
    the cluster has). `stage/runner/**` would replace the code the cluster runs every pass."""
    pointer = sw.pointer
    if sbatch_only and with_manifest:
        raise RemoteRefused("a headless check-in may not push the manifest (--with-manifest)")
    if pointer.get("ssh_base"):
        raise RemoteRefused("push needs real ssh (pointer has an ssh_base override — selftest mode)")
    stage = os.path.join(sw.dir, "stage")
    staged_manifest = os.path.join(stage, "manifest.json")
    if os.path.isfile(staged_manifest):
        # `time` is machine-read — slurm_tick.hms_to_hours sizes the quota estimate from it (for an
        # sbatch with no parseable `--time` of its own), so a
        # multi-batch sweep that describes its split there kills the tick mid-launch. Grammar only,
        # kept a subset of hms_to_hours (slurm_tick.py:263 — keep in sync); the arithmetic stays
        # owned there.
        staged = common.read_json(staged_manifest)
        if not isinstance(staged, dict):
            raise RemoteRefused(f"{staged_manifest} is not valid JSON — fix it before pushing")
        t = str((staged.get("sbatch_template_summary") or {}).get("time") or "").strip()
        if t and not re.fullmatch(r"(\d+-)?\d+(:\d+){0,2}", t):
            raise RemoteRefused(
                f"sbatch_template_summary.time={t!r} is not a SLURM --time "
                "(M | MM:SS | HH:MM:SS, each optionally D- prefixed). slurm_tick sizes the quota "
                "estimate from it when an sbatch has no --time of its own; when batches differ, use the longest (it overestimates by design)."
            )
        # The tick reads the manifest's `cluster` to pick the quota YAML; push ships the pointer's.
        # Nothing else cross-checks them, so a copied manifest gates quota against the wrong cluster.
        mc, pc = str(staged.get("cluster") or ""), str(pointer.get("cluster") or "")
        if mc and pc and mc != pc:
            raise RemoteRefused(
                f"staged manifest cluster={mc!r} but pointer cluster={pc!r} — the tick would gate "
                f"quota against {mc}.yaml while push ships {pc}.yaml. Fix one before pushing."
            )
        # Same shape one field over: the tick gates quota against the manifest's `account`
        # (slurm_tick.py:104 -> quota.sh --account) while each job bills to the account its own
        # sbatch names. Nothing else compares the two, so a manifest carried over from another
        # project spends a grant the quota check never looked at.
        ma = str(staged.get("account") or "")
        for entry in (staged.get("experiments") or []) if ma else []:
            if not isinstance(entry, dict):
                continue
            remote_script = str(entry.get("submission_script_path") or "")
            if not remote_script:
                continue
            # push rsyncs stage/ onto <log_dir>/, so the manifest's <log_dir>/sbatch/<name> is
            # stage/sbatch/<name> here (stage_new_attempt's mapping, read backward).
            local = os.path.join(stage, "sbatch", os.path.basename(remote_script))
            if not os.path.isfile(local):
                local = remote_script if os.path.isfile(remote_script) else ""
            if not local:
                continue  # nothing staged locally to read — push's own rsync reports a missing file
            sa = sbatch_account(local)
            if sa and sa != ma:
                raise RemoteRefused(
                    f"staged manifest account={ma!r} but {os.path.basename(local)} submits with "
                    f"--account={sa!r} — the tick would gate quota against {ma} while the jobs bill "
                    f"to {sa}. Fix one before pushing."
                )
        # A preemptible manifest needs a cluster that requeues preempted jobs; checked against the YAML
        # push ships (the pointer's; the two already agree when both are named), before any rsync.
        why = preemption_refusal(staged, pc or mc) if with_manifest else None
        if why:
            raise RemoteRefused(why)
        if with_manifest:
            _check_remote_head(pointer, staged)
    log_dir, host = sw.remote_log_dir, pointer["ssh_host"]
    q = shlex.quote
    rc, _, err = run_remote(
        pointer,
        f"mkdir -p {q(log_dir + '/runner/scripts')} {q(log_dir + '/runner/resources/clusters')} {q(log_dir + '/sbatch')}",
        60,
    )
    if rc != 0:
        raise RemoteRefused(f"remote mkdir failed rc={rc}: {err.strip()}", transport=rc == 255)
    bundle = [os.path.join(SCRIPTS_DIR, file_name) for file_name in BUNDLE_FILES]
    rsync(pointer, bundle + [f"{host}:{log_dir}/runner/scripts/"])
    yaml_path = os.path.join(CLUSTERS_DIR, f"{pointer['cluster']}.yaml")
    rsync(pointer, [yaml_path, f"{host}:{log_dir}/runner/resources/clusters/"])
    pushed = ["runner"]
    lines = []
    if sbatch_only:
        stage_sbatch = os.path.join(stage, "sbatch")
        if os.path.isdir(stage_sbatch) and os.listdir(stage_sbatch):
            rsync(pointer, ["--ignore-existing", f"{stage_sbatch}/", f"{host}:{log_dir}/sbatch/"])
            pushed.append("stage/sbatch")
    elif os.path.isdir(stage) and any(os.scandir(stage)):
        rsync(pointer, ["--exclude", "manifest.json", f"{stage}/", f"{host}:{log_dir}/"])
        pushed.append("stage")
    if with_manifest:
        if not os.path.isfile(staged_manifest):
            raise RemoteRefused("--with-manifest: no stage/manifest.json (already pushed? it gets renamed .pushed.json)")
        rsync(pointer, [staged_manifest, f"{host}:{log_dir}/manifest.json"])
        os.replace(staged_manifest, os.path.join(stage, "manifest.pushed.json"))
        pushed.append("manifest")
    elif os.path.isfile(staged_manifest):
        lines.append("NOTE=stage/manifest.json NOT pushed (pass --with-manifest exactly once, at approval)")
    lines.append(f"PUSHED={','.join(pushed)}")
    lines.append(f"REMOTE={host}:{log_dir}")
    return lines


def tick(sw, extra_args: list[str] | None = None) -> tuple[int, str, str]:
    """ONE remote slurm_tick.py pass (the `rx.py tick` verb on a mirror); the CLI prints the contract verbatim."""
    return run_remote(sw.pointer, tick_command(sw, extra_args), sw.knobs["tick_timeout_secs"])


def tick_landed(rc: int, out: str) -> bool:
    """Did one hand-run tick pass complete? slurm_tick.py's exit 0 (ok/done) or 10 (attention: crashed entries,
    which a cancelled sweep usually has) with its TICK ok|attention|done line; `TICK error`, 255, 75 or no line: no."""
    lines = [line for line in out.splitlines() if TICK_RE.match(line)]
    return rc in (0, 10) and bool(lines) and not lines[-1].startswith("TICK error")


def cancel(sw) -> tuple[list[str], int]:
    """`stop --cancel`'s cluster half: scancel the active jobids (cancel.sh, with --manifest so it can
    finalize the elements that were still PENDING — those never get a sacct row), then ONE finalizing
    tick with --cancel-pending. The AGENT must have collected explicit user confirmation BEFORE this
    call (cancel.sh convention: scripts never prompt). Returns (the lines to print, the finalizing tick's rc)."""
    import json  # noqa: PLC0415

    rc, out, err = run_remote(sw.pointer, f"cat {shlex.quote(sw.remote_manifest)}", 60)
    if rc != 0:
        raise RemoteRefused(f"could not read remote manifest rc={rc}: {err.strip()}")
    try:
        manifest = json.loads(out)
    except ValueError as exc:
        raise ManifestUnreadable(f"remote_manifest_unreadable {type(exc).__name__}") from exc
    if not isinstance(manifest, dict):
        raise ManifestUnreadable("remote_manifest_unreadable TypeError")
    jobids = []
    for entry in manifest.get("experiments", []):
        if entry.get("status") in ("queued", "running"):
            if entry.get("slurm_array_jobid") and entry.get("slurm_array_taskid") is not None:
                jobids.append(f"{entry['slurm_array_jobid']}_{entry['slurm_array_taskid']}")
            elif entry.get("slurm_jobid"):
                jobids.append(str(entry["slurm_jobid"]))
    q = shlex.quote
    lines = []
    if jobids:
        flags = " ".join(f"--jobid {q(j)}" for j in jobids)
        rc, out, err = run_remote(
            sw.pointer,
            f"cd {q(sw.remote_project)} && bash {q(sw.remote_runner + '/cancel.sh')} "
            f"--manifest {q(sw.remote_manifest)} {flags}",
            120,
        )
        lines.extend(out.rstrip("\n").splitlines())
        if rc == 255:
            raise RemoteRefused(f"transport failure during cancel: {err.strip()}")
    else:
        lines.append("CANCELLED= (no active jobids in the manifest)")
    # --cancel-pending: the scancel just freed slots, so a plain finalizing tick would submit the
    # next wave of never-submitted `pending` entries instead of closing the sweep out. Runs even
    # with nothing active: between waves a capped sweep is all `pending`, and a cancel must close
    # those too — otherwise a later `resume` submits the sweep the user just cancelled.
    tick_rc, out, _err = tick(sw, ["--cancel-pending"])
    lines.append(
        "# finalizing tick (cancel.sh closed the PENDING elements; sacct's CANCELLED closes the running"
        " ones; never-submitted pending entries cancelled too):"
    )
    lines.extend(out.rstrip("\n").splitlines())
    return lines, tick_rc


# ---------------------------------------------------------------- what a headless check-in may read and reset

# `#SBATCH` lines a check-in's reset may change: one option per line, and only these. Everything else in the
# file (the command, --account, --partition, --qos, --gres, other directives) must equal the previous attempt's.
RESETTABLE_SBATCH_RX = re.compile(r"^#SBATCH\s+--(?:time|mem|mem-per-cpu|mem-per-gpu|exclude)(?:=\S*|\s+\S+)?$")
SBATCH_CMP_MARK = "==rx-sbatch-cmp=="
SBATCH_LEAVE = " Leave this item for a user session and say so in your note."
RSYNC_SAFE_PATH_RX = re.compile(r"^[A-Za-z0-9_./=+,@%:-]+$")


def _norm_remote_path(path: str) -> str | None:
    """`path` normalized, or None for a relative path or one with a `..` component."""
    if not path.startswith("/") or ".." in path.split("/"):
        return None
    return posixpath.normpath(path)


def remote_path_refusal(sw, path: str, headless: bool, for_rsync: bool = False) -> str | None:
    """Why a remote read of `path` is refused, or None. Everyone: no path starting with `-` (an option to
    `tail`/`rsync`), and for the rsync fetch no whitespace or shell metacharacters (the remote shell expands
    them). A headless check-in: only inside the sweep's remote_log_dir or remote_project_root."""
    if path.startswith("-"):
        return f"remote path {path!r} starts with '-': give an absolute path"
    if for_rsync and not RSYNC_SAFE_PATH_RX.match(path):
        return f"remote path {path!r} has whitespace or shell metacharacters: fetch cannot carry it safely"
    if headless:
        norm = _norm_remote_path(path)
        roots = [r for r in (sw.remote_log_dir, str(sw.pointer.get("remote_project_root") or "").rstrip("/")) if r]
        if norm is None or not any(norm == r or norm.startswith(r + "/") for r in roots):
            return (
                f"a headless check-in reads only absolute paths inside the sweep's remote_log_dir or "
                f"remote_project_root (no '..'): {path!r} is outside both."
            )
    return None


def _sbatch_cmp_lines(text: str) -> list[str]:
    return [ln.rstrip() for ln in text.splitlines() if not RESETTABLE_SBATCH_RX.match(ln.strip())]


def sbatch_reset_refusal(sw, exp_id: str, new_path: str) -> str | None:
    """A headless `edit reset --sbatch`: why the new sbatch file is refused, or None. It must lie under the
    sweep's own `<remote_log_dir>/sbatch/` and equal the entry's previous attempt's sbatch (the remote
    manifest's `submission_script_path`) line by line, once the `#SBATCH` lines setting --time, --mem,
    --mem-per-cpu, --mem-per-gpu and --exclude are dropped from both. Both files are read in one remote burst;
    anything unreadable is a refusal."""
    norm = _norm_remote_path(new_path)
    sbatch_dir = sw.remote_log_dir + "/sbatch/"
    if norm is None or not norm.startswith(sbatch_dir):
        return f"a headless check-in may only reset onto an sbatch file under {sbatch_dir} (got {new_path!r})." + SBATCH_LEAVE
    rc, out, err = run_remote(sw.pointer, f"cat {shlex.quote(sw.remote_manifest)}", 60)
    prev = ""
    if rc == 0:
        try:
            for entry in json.loads(out).get("experiments") or []:
                if isinstance(entry, dict) and str(entry.get("id")) == str(exp_id):
                    prev = str(entry.get("submission_script_path") or "")
        except (ValueError, AttributeError):
            prev = ""
    if not prev:
        return f"could not read entry {exp_id}'s previous sbatch path from the remote manifest (rc={rc})." + SBATCH_LEAVE
    q = shlex.quote
    rc, out, err = run_remote(sw.pointer, f"cat {q(prev)} && printf '\\n%s\\n' {q(SBATCH_CMP_MARK)} && cat {q(norm)}", 60)
    old_text, sep, new_text = out.partition("\n" + SBATCH_CMP_MARK + "\n")
    if rc != 0 or not sep:
        return f"could not read the previous sbatch {prev} and {norm} (rc={rc})." + SBATCH_LEAVE
    if _sbatch_cmp_lines(old_text) != _sbatch_cmp_lines(new_text):
        return (
            f"{norm} differs from the previous attempt's {prev} in more than the #SBATCH --time, --mem, "
            "--mem-per-cpu, --mem-per-gpu and --exclude lines (the command, --account, --partition, --qos, --gres "
            "and other directives are fixed)." + SBATCH_LEAVE
        )
    return None


def remote(sw, what: str, path: str | None = None, n: int = 80) -> tuple[int, str, str]:
    """Two of the read-only remote reads a headless check-in may run (Invariant 14): one log tail,
    or the `squeue` read `adopt` needs for a submit_timeout reconciliation. The third, `throttle`,
    is its own function below: it prints computed lines, not the remote output.

    A verb rather than a hand-assembled `ssh ...` line so the transport flags stay owned by
    ssh_base() — batch mode, timeouts, port, the agent opt-out — and so the whitelist is a thing
    the tooling can name.
    """
    if what == "tail":
        if not path:
            raise RemoteRefused("remote tail needs --path <remote absolute path>")
        if path.endswith(".err"):
            # The dead-GPU lines sit near the top of a `.err` (fetch_excerpt): the same one command
            # greps the whole file, and a hit is printed ahead of the plain tail.
            rc, out, err = run_remote(sw.pointer, scan_command(path, f"-n {int(n)}"), 60)
            hit, tail = split_scan(out)
            return rc, with_hit(hit, tail), err
        command = f"tail -n {int(n)} -- {shlex.quote(path)}"
    else:
        # Exactly the invocation crash.md pins for the adopt flow. $USER expands REMOTE-side, so
        # the string stays single-quoted here and never picks up the laptop's user.
        command = 'squeue -u $USER -h -o "%i %j %T"'
    return run_remote(sw.pointer, command, 60)


# ---------------------------------------------------------------- remote throttle: the sweep's concurrency numbers
#
# The approved cap is the `%MAX` of the sweep's array sbatch file, and SLURM applies it per ARRAY: a repair's
# second array and its single-task retry jobs each add to it. `throttle` reads the remote manifest, squeue and
# the sweep's `#SBATCH` lines in ONE burst and prints the numbers a session would otherwise work out by hand:
# the `%MAX` for a corrected sbatch authored now, and the `ArrayTaskThrottle` for each array that still has
# pending elements. It changes nothing: it runs no scontrol, and it writes nothing into the mirror.

# squeue `%T` states and the sweep's slots. A waiting state holds none; an ended state is a job squeue still
# lists for MinJobAge after it finished. Every other state holds one: the job has an allocation (RUNNING,
# COMPLETING still holds its node and GPUs, CONFIGURING already has them while nodes boot, a SUSPENDED job
# keeps its GRES, and STOPPED, SIGNALING, RESIZING, STAGE_OUT), and an unknown state counted as holding a
# slot can only lower the printed numbers.
WAITING_STATES = frozenset({"PENDING", "REQUEUED", "REQUEUE_HOLD", "REQUEUE_FED", "RESV_DEL_HOLD", "SPECIAL_EXIT"})
ENDED_STATES = frozenset(
    {
        "BOOT_FAIL",
        "CANCELLED",
        "COMPLETED",
        "DEADLINE",
        "FAILED",
        "NODE_FAIL",
        "OUT_OF_MEMORY",
        "PREEMPTED",
        "REVOKED",
        "TIMEOUT",
    }
)
SQUEUE_MARK, SQUEUE_RC_MARK, SBATCH_MARK = "==rx-squeue==", "==rx-squeue-rc==", "==rx-sbatch=="
# One squeue `%i`: a job `J`, an array element `A_T`, or an array's still-pending elements in squeue's compact
# form `A_[3-7,9%4]` (the `%N` is the array's current ArrayTaskThrottle); a heterogeneous job's `+N` is dropped.
SQUEUE_ID_RX = re.compile(r"^(\d+)(?:_(?:(\d+)|\[([^\]]*)\]))?(?:\+\d+)?$")


def throttle_command(sw) -> str:
    """The one remote read: the manifest, then squeue (its exit code on a marker line), then the `#SBATCH` lines
    of every file under `<log_dir>/sbatch/` and of every `submission_script_path` the manifest names, each
    behind a marker line with its path. An unreadable manifest ends the burst with rc 3 and nothing else."""
    q = shlex.quote
    return (
        f"M={q(sw.remote_manifest)}; D={q(sw.remote_log_dir + '/sbatch')}; "
        'cat "$M" || exit 3; '
        f"printf '\\n%s\\n' {q(SQUEUE_MARK)}; "
        'squeue -u "$USER" -h -o "%i %j %T"; '
        f"printf '%s %s\\n' {q(SQUEUE_RC_MARK)} \"$?\"; "
        '{ for f in "$D"/*; do [ -f "$f" ] && printf \'%s\\n\' "$f"; done; '
        'grep -o \'"submission_script_path": *"[^"]*"\' "$M" | cut -d\'"\' -f4; } | sort -u | '
        f"while IFS= read -r f; do printf '%s %s\\n' {q(SBATCH_MARK)} \"$f\"; "
        "grep -E -e '^[[:space:]]*#SBATCH' \"$f\" 2>/dev/null; done; exit 0"
    )


def split_throttle_burst(out: str) -> tuple[str, int | None, list[str], dict[str, list[str]]]:
    """(manifest text, squeue rc, squeue rows, {sbatch path: its #SBATCH lines}) from `throttle_command`'s output.
    No squeue section at all raises RemoteRefused: the burst did not run the way it was written."""
    head, sep, rest = out.partition(f"\n{SQUEUE_MARK}\n")
    if not sep:
        raise RemoteRefused("the remote read printed no squeue section — nothing to count")
    rows: list[str] = []
    files: dict[str, list[str]] = {}
    squeue_rc: int | None = None
    current: str | None = None
    for line in rest.splitlines():
        if squeue_rc is None:
            if line.startswith(SQUEUE_RC_MARK + " "):
                value = line[len(SQUEUE_RC_MARK) + 1 :].strip()
                squeue_rc = int(value) if value.isdigit() else -1
            elif line.strip():
                rows.append(line)
            continue
        if line.startswith(SBATCH_MARK + " "):
            current = line[len(SBATCH_MARK) + 1 :]
            files[current] = []
        elif current is not None and line.strip():
            files[current].append(line)
    return head, squeue_rc, rows, files


def array_spec(lines: list[str]) -> str | None:
    """The `--array`/`-a` value of the first `#SBATCH` line that sets one: slurm_tick.py's `_directive`."""
    for line in lines:
        for name in ("--array", "-a"):
            match = re.search(rf"(?:^|\s){re.escape(name)}[=\s]+(\S+)", line)
            if match:
                return match.group(1)
    return None


def spec_throttle(spec: str) -> int | None:
    """The `%N` of an array spec, or None when it has none. `%0` is SLURM's "unlimited", so it is None too."""
    _ids, sep, limit = spec.partition("%")
    return int(limit) if sep and limit.isdigit() and int(limit) > 0 else None


def spec_count(spec: str) -> int | None:
    """How many task ids an array spec names (`3-7,9:2`-style, a `%N` ignored), or None when it cannot be read."""
    ids = spec.partition("%")[0]
    total = 0
    for part in ids.split(","):
        span, _sep, step = part.partition(":")
        lo, dash, hi = span.partition("-")
        if not lo.isdigit() or (dash and not hi.isdigit()) or (step and not step.isdigit()) or step == "0":
            return None
        first, last = int(lo), int(hi) if dash else int(lo)
        if last < first:
            return None
        total += (last - first) // (int(step) if step else 1) + 1
    return total


def sweep_jobids(manifest: dict) -> tuple[set[str], set[str]]:
    """(array job ids, single job ids) of this sweep: each entry's and each of its attempts' — an older
    attempt's job can still be in squeue, and it holds a slot like any other."""
    arrays: set[str] = set()
    singles: set[str] = set()
    for entry in manifest.get("experiments") or []:
        if not isinstance(entry, dict):
            continue
        for record in [entry, *[a for a in entry.get("attempts") or [] if isinstance(a, dict)]]:
            array_id, job_id = record.get("slurm_array_jobid"), record.get("slurm_jobid")
            if array_id:
                arrays.add(str(array_id))
            elif job_id:
                singles.add(str(job_id))
    return arrays, singles - arrays


def count_squeue(rows: list[str], arrays: set[str], singles: set[str]) -> tuple[dict[str, dict], dict]:
    """Per array of this sweep that squeue lists: `running` (slot-holding elements), `pending` (None when a
    compact range could not be read) and `throttle` (`known`: whether a compact pending row showed it, `limit`:
    its `%N`, None for unthrottled). Plus the single jobs' `running` and `pending`. Other jobs are not counted."""
    per_array: dict[str, dict] = {}
    single = {"running": 0, "pending": 0}
    for row in rows:
        parts = row.split()
        match = SQUEUE_ID_RX.match(parts[0]) if parts else None
        if match is None:
            continue
        base, task, compact = match.groups()
        state = parts[-1].upper() if len(parts) > 1 else ""
        if state in ENDED_STATES:
            continue
        holds = state not in WAITING_STATES
        if task is None and compact is None:
            if base in singles:
                single["running" if holds else "pending"] += 1
            continue
        if base not in arrays:
            continue
        counts = per_array.setdefault(base, {"running": 0, "pending": 0, "known": False, "limit": None})
        n = 1 if compact is None else spec_count(compact)
        if holds:
            counts["running"] += n if n is not None else 1
        elif n is None or counts["pending"] is None:
            counts["pending"] = None
        else:
            counts["pending"] += n
        if compact is not None:
            counts["known"], counts["limit"] = True, spec_throttle(compact)
    return per_array, single


def throttle_shares(left: int, arrays: list[tuple[str, int, int | None]]) -> dict[str, int]:
    """Split `left` slots over the arrays that still have pending elements, `(id, running, need)` oldest first;
    `need` is running + pending, None when unknown. Every array keeps at least 1 (a throttle of 0 means
    unlimited). The rest goes one slot at a time to the array with the smallest share (the oldest on a tie):
    first up to what each is already running, so that no array's running elements leave another array room
    to start past the cap; then up to what each could use. What no array can use goes to the oldest, so the
    shares sum to `left` whenever `left` covers the floors."""
    share = {array_id: 1 for array_id, _running, _need in arrays}
    spare = left - len(arrays)
    for bound in (lambda running, _need: running, lambda running, need: need):
        while spare > 0:
            room = [
                (share[array_id], int(array_id))
                for array_id, running, need in arrays
                if bound(running, need) is None or share[array_id] < bound(running, need)
            ]
            if not room:
                break
            share[str(min(room)[1])] += 1
            spare -= 1
    if spare > 0 and arrays:
        share[arrays[0][0]] += spare
    return share


def throttle_lines(manifest: dict, rows: list[str], files: dict[str, list[str]], cap: int | None = None) -> list[str]:
    """The lines `rx.py remote throttle` prints, from data only (the burst already read). `cap` overrides
    the cap read from the sbatch files.

    The cap is the largest `%MAX` among the sweep's `--array` sbatch files: a corrected file's `%MAX` is the
    cap lowered (crash.md *Bulk re-point*), so the largest is the original's. No file with a `%MAX` → no cap.
    REPOINT_MAX = cap − every slot-holding job of this sweep, floor 1. The throttles: the arrays that still have
    pending elements share cap − the slot-holding jobs outside them (`throttle_shares`); their lines are
    printed when the arrays as they stand could run past the cap, or when one of them is held below a share it
    could use (raising it as stragglers drain), and only for the arrays whose throttle changes."""
    arrays, singles = sweep_jobids(manifest)
    per_array, single = count_squeue(rows, arrays, singles)
    order = sorted(per_array, key=int)
    running = sum(per_array[a]["running"] for a in order) + single["running"]
    known_pending = sum(per_array[a]["pending"] or 0 for a in order) + single["pending"]
    unknown = any(per_array[a]["pending"] is None for a in order)

    def tally(key: str) -> str:
        parts = [f"array {a}: {'?' if per_array[a][key] is None else per_array[a][key]}" for a in order]
        return ", ".join([*parts, f"single jobs: {single[key]}"])

    notes: list[str] = []
    source = "--cap"
    if cap is None:
        capped: list[tuple[int, str]] = []
        uncapped: list[str] = []
        for path in sorted(files):
            spec = array_spec(files[path])
            limit = spec_throttle(spec) if spec is not None else None
            if limit is not None:
                capped.append((limit, path))
            elif spec is not None:
                uncapped.append(path)
        if capped:
            cap, source = min(capped, key=lambda item: (-item[0], item[1]))  # the largest; on a tie the first path
            notes.extend(
                f"NOTE=array file {path} has no %MAX: an array submitted from it runs unthrottled" for path in uncapped
            )
        else:
            source = "none (no --array sbatch file of this sweep carries a %MAX)"
    lines = [
        f"CAP={cap if cap is not None else 'none'} RUNNING={running} ({tally('running')})",
        f"PENDING={'>=' if unknown else ''}{known_pending} ({tally('pending')})",
        f"CAP_FROM={source}",
    ]
    if cap is None:
        lines.append("REPOINT_MAX=none")
        lines.append("THROTTLE=none (no approved cap: write no %MAX into a corrected sbatch and set no ArrayTaskThrottle)")
        return lines + notes
    lines.append(f"REPOINT_MAX={max(1, cap - running)}")
    if cap - running < 1:
        notes.append(f"NOTE=REPOINT_MAX is the floor of 1: {running} jobs of this sweep already hold slots, cap {cap}")
    waiting = [a for a in order if per_array[a]["pending"] is None or per_array[a]["pending"] > 0]
    elsewhere = running - sum(per_array[a]["running"] for a in waiting)
    if not waiting:
        lines.append("THROTTLE=unchanged")
        if running > cap:
            notes.append(f"NOTE=RUNNING exceeds the cap by {running - cap}, but no array has pending elements to throttle")
        return lines + notes
    left = cap - elsewhere
    need = {a: None if per_array[a]["pending"] is None else per_array[a]["running"] + per_array[a]["pending"] for a in waiting}
    share = throttle_shares(left, [(a, per_array[a]["running"], need[a]) for a in waiting])
    # A throttle squeue did not show (no compact pending row, or one without `%N`) can let the array start any
    # number of elements: it reads as unbounded.
    now = {a: per_array[a]["limit"] if per_array[a]["known"] else None for a in waiting}
    unbounded = any(now[a] is None for a in waiting)
    could_run = None if unbounded else elsewhere + sum(max(per_array[a]["running"], now[a]) for a in waiting)
    held_low = any(now[a] is not None and now[a] < share[a] and (need[a] is None or now[a] < need[a]) for a in waiting)
    changes = [a for a in waiting if now[a] != share[a]]
    if (could_run is None or could_run > cap or held_low) and changes:
        lines.extend(f"scontrol update jobid={a} ArrayTaskThrottle={share[a]}" for a in changes)
    else:
        lines.append("THROTTLE=unchanged")
    if left < len(waiting):
        notes.append(
            f"NOTE=the cap leaves {max(left, 0)} slot(s) for {len(waiting)} arrays with pending elements; each keeps "
            "the floor of 1, so the sweep can run past the cap until jobs finish"
        )
    if running > cap:
        notes.append(f"NOTE=RUNNING exceeds the cap by {running - cap}: the throttles stop new starts, nothing is cancelled")
    return lines + notes


def throttle(sw, cap: int | None = None) -> tuple[int, list[str], str]:
    """`rx.py remote throttle`: ONE burst (`throttle_command`), then `throttle_lines`. Returns (rc, lines, stderr):
    rc 0 with the lines, or rc 255 (transport) with none. Raises RemoteRefused for a courier sweep and for a
    read that failed on the cluster, ManifestUnreadable for a remote manifest that is not JSON."""
    import json  # noqa: PLC0415 — TEXT from the burst, not a path

    if is_courier(sw):
        raise RemoteRefused(
            f"cluster '{sw.pointer.get('cluster')}' is intermittent-access (Courier Mode): rx.py has no standing "
            "transport to read squeue through. Count from the squeue the user relays."
        )
    rc, out, err = run_remote(sw.pointer, throttle_command(sw), 60)
    if rc == 255:
        return rc, [], err
    if rc == 3:
        raise RemoteRefused(f"could not read the remote manifest {sw.remote_manifest}: {err.strip()}")
    if rc != 0:
        raise RemoteRefused(f"the remote read failed rc={rc}: {err.strip()}")
    head, squeue_rc, rows, files = split_throttle_burst(out)
    if squeue_rc != 0:
        raise RemoteRefused(f"squeue failed on the login node (rc={squeue_rc}): nothing to count")
    try:
        manifest = json.loads(head)
    except ValueError as exc:
        raise ManifestUnreadable(f"remote_manifest_unreadable {type(exc).__name__}") from exc
    if not isinstance(manifest, dict):
        raise ManifestUnreadable("remote_manifest_unreadable TypeError")
    return 0, throttle_lines(manifest, rows, files, cap), err


# ---------------------------------------------------------------- the cancel close-out (`rx.py stop --close-out`)

# Cancel Mode's two close-out edits (alternate-modes.md, Whole sweep step 6): the status an entry must still
# have, the manifest_helper.py verb, and the --fix text that lands on the entry and in fix_log.json.
CLOSEOUT_EDITS = {"queued": ("escalate", "cancelled by user"), "crashed": ("fail", "sweep cancelled")}

# One `%i` of `squeue -h -o "%i %j %T"`: a plain job, an array task, or an array's pending tasks folded into
# one `<array>_[<spec>]` line (squeue shows pending elements that way unless asked for -r); a het job's `+N`.
SQUEUE_ID_RE = re.compile(r"^(\d+)(?:_(\d+|\[[^\]]*\]))?(?:\+\d+)?$")


def guarded_status_edit(sw, verb: str, exp_id: str, note: str, expect: str) -> tuple[int, str, str, dict]:
    """`manifest_helper.py escalate|fail --id E --note N --expect-status S` over ONE burst: the edit lands only
    while E's status is still `expect`, which the helper checks under tick.lock; a status that moved answers
    `RESULT=refused REASON=status is X, not <expect>`. A helper copy pushed before `--expect-status` existed
    exits 2 on the flag and edits nothing (the CLI names `rx.py push`, which brings the current helper).
    Returns (rc, stdout, stderr, the KEY=VALUE lines)."""
    return helper_run(sw, verb, "--id", exp_id, "--note", note, "--expect-status", expect)


def _task_set(spec: str) -> set[int] | None:
    """`[1-3,5,9-12:2%4]` -> its task ids; None when it does not parse, read as every task of the array."""
    body = spec.strip("[]").split("%", 1)[0]
    tasks: set[int] = set()
    try:
        for part in body.split(","):
            span, _, step = part.partition(":")
            low, _, high = span.partition("-")
            tasks.update(range(int(low), int(high or low) + 1, int(step or 1)))
    except ValueError:
        return None
    return tasks


def _handles(entry: dict) -> set[str]:
    """The jobids an entry is tracked by: slurm_tick.py's `jobid_of` (the newest attempt's ids) and the
    entry-level ids `cancel` scancels. They agree on any manifest the tick wrote; both count, so a
    disagreement reads as listed rather than gone."""
    out = set()
    attempts = entry.get("attempts") or []
    newest = attempts[-1] if attempts and isinstance(attempts[-1], dict) else {}
    for src in (newest, entry):
        if src.get("slurm_array_jobid") and src.get("slurm_array_taskid") is not None:
            out.add(f"{src['slurm_array_jobid']}_{src['slurm_array_taskid']}")
        elif src.get("slurm_jobid"):
            out.add(str(src["slurm_jobid"]))
    return out


def _sweep_jobids(entries: list) -> set[str]:
    """Every job id this sweep ever submitted (array ids and plain ids, every attempt): a squeue line whose
    base id is not among them is another sweep's or the user's own, and is not read."""
    ids = set()
    for entry in entries:
        for src in [entry, *[a for a in entry.get("attempts") or [] if isinstance(a, dict)]]:
            for key in ("slurm_array_jobid", "slurm_jobid"):
                if src.get(key):
                    ids.add(str(src[key]).split("_", 1)[0])
    return ids


@dataclasses.dataclass
class CloseOutPlan:
    """One consistent picture of a cancelled sweep: the manifest after the close-out's tick, then squeue."""

    listed: list[str]  # the squeue lines of this sweep's jobs
    stray: list[str]  # listed job ids that re-running `stop --cancel` would not reach
    pending: list[str]  # entries still `pending`: the cancel's --cancel-pending tick did not close them
    held: list[str]  # entries whose job is still listed: never edited
    edits: list[tuple[str, str, str, str, str]]  # (id, verb, expected status, note, jobids) for queued/crashed ones
    awaiting: list[str]  # `running` entries whose job is gone: the tick closes them from sacct, no edit


def closeout_plan(manifest: dict, squeue_out: str) -> CloseOutPlan:
    """Decide every entry of `manifest` against `squeue_out` (`remote(sw, "squeue")`'s stdout). An entry whose
    job is listed is held whatever its status; a `pending` one is counted; `queued` and `crashed` ones whose job
    is gone get CLOSEOUT_EDITS; a `running` one whose job is gone waits for the tick; terminal ones are done."""
    entries = [e for e in manifest.get("experiments") or [] if isinstance(e, dict)]
    ours = _sweep_jobids(entries)
    arrays: dict[str, set[int] | None] = {}
    plain: set[str] = set()
    listed: list[tuple[str, str]] = []  # (the %i token, the line)
    for line in squeue_out.splitlines():
        token = line.split(None, 1)[0] if line.strip() else ""
        match = SQUEUE_ID_RE.match(token)
        if not match or match.group(1) not in ours:
            continue
        listed.append((token, line.strip()))
        base, task = match.group(1), match.group(2)
        if task is None:
            plain.add(base)
        elif arrays.get(base, set()) is not None:
            tasks = {int(task)} if task.isdigit() else _task_set(task)
            arrays[base] = None if tasks is None else arrays.get(base, set()) | tasks

    def is_listed(handle: str) -> bool:
        base, _, task = handle.partition("_")
        if not task:
            return base in plain or base in arrays
        return base in arrays and (arrays[base] is None or (task.isdigit() and int(task) in arrays[base]))

    reach = set()  # what `cancel` scancels: the entry-level ids of queued/running entries
    plan = CloseOutPlan([line for _t, line in listed], [], [], [], [], [])
    for entry in entries:
        eid, status, handles = str(entry.get("id")), entry.get("status"), _handles(entry)
        if status in ("queued", "running"):
            reach |= handles
        if status == "pending":
            plan.pending.append(eid)
        if any(is_listed(h) for h in handles):
            plan.held.append(eid)
        elif status in CLOSEOUT_EDITS:
            verb, note = CLOSEOUT_EDITS[status]
            plan.edits.append((eid, verb, status, note, ",".join(sorted(handles)) or "-"))
        elif status == "running":
            plan.awaiting.append(eid)
    for token, _line in listed:
        base, _, task = token.partition("_")
        if task.isdigit() or not task:
            reached = token in reach
        else:  # a folded range: reached when the cancel scancels any task of that array
            reached = any(h.partition("_")[0] == base for h in reach)
        if not reached:
            plan.stray.append(token)
    return plan


def _merge_fixlog(remote_text: str, target: str) -> list:
    """The cluster's fix log UNIONED with the mirror's own lines, not replacing them.

    The mirror carries lines the cluster's copy never sees: the supervisor's auto-requeues
    (`by: "tick"`, written by `local.log_fix` against the mirror) and anything `rx.py edit` recorded
    locally. A plain overwrite dropped them, and with them the provenance of every fix this laptop made.

    Order: the cluster's history first (it is the authoritative one), then each mirror-only line in the
    order the mirror had it. Dedup is on the WHOLE entry — the same fix recorded on both sides is one
    line, while two genuinely different fixes with equal fields stay two.
    """
    import json  # noqa: PLC0415 — TEXT, not a path: `common.read_json` reads files, and a garbled
    # cluster copy must degrade to "no remote lines" rather than wipe the mirror's own.

    try:
        remote = json.loads(remote_text or "[]")
    except ValueError:
        remote = []
    remote = [e for e in remote if isinstance(e, dict)] if isinstance(remote, list) else []
    mirror_entries = triage.read_fix_log(os.path.dirname(target))
    merged, seen = [], set()
    for entry in list(remote) + list(mirror_entries):
        token = json.dumps(entry, sort_keys=True, default=str)
        if token in seen:
            continue
        seen.add(token)
        merged.append(entry)
    return merged


def fetch(sw, what: str, path: str | None = None) -> str:
    """fetch, v1's verb: pull manifest / fix_log / *.out logs / an arbitrary path down. Returns the FETCHED= line."""
    pointer = sw.pointer
    host, log_dir, mirror = pointer.get("ssh_host"), sw.remote_log_dir, sw.dir
    if what == "manifest":
        rc, out, err = run_remote(pointer, f"cat {shlex.quote(sw.remote_manifest)}", 60)
        if rc != 0:
            raise RemoteRefused(f"fetch manifest failed rc={rc}: {err.strip()}", transport=rc == 255)
        target = os.path.join(mirror, "remote_manifest.json")
        with open(target + ".tmp", "w") as f:  # temp then rename: a reader never sees half a manifest
            f.write(out)
        os.replace(target + ".tmp", target)
        return f"FETCHED={target}"
    if what == "fixlog":
        # A fix log the cluster has not written yet is an empty answer (rc 0, merged as no remote lines).
        # Anything else that fails — a dead link (ssh 255) above all — fails the verb the way `manifest`
        # does, with nothing written: the mirror's lines alone would read as "the cluster made no fixes".
        remote_fixlog = shlex.quote(log_dir + "/fix_log.json")
        rc, out, err = run_remote(pointer, f"[ ! -e {remote_fixlog} ] || cat {remote_fixlog}", 60)
        if rc != 0:
            raise RemoteRefused(f"fetch fixlog failed rc={rc}: {err.strip()}")
        target = os.path.join(mirror, "fix_log.json")
        common.atomic_write_json(target, _merge_fixlog(out, target))
        return f"FETCHED={target}"
    if what == "logs":
        target = os.path.join(mirror, "logs")
        os.makedirs(target, exist_ok=True)
        # One source with filters, not two globs: a sweep that writes no .err would make the unmatched glob
        # fail rsync (exit 23). `--exclude=*` also keeps subdirectories out, as the globs did.
        rsync(
            pointer,
            ["--include=*.out", "--include=*.err", "--exclude=*", f"{host}:{log_dir}/", f"{target}/"],
        )
        return f"FETCHED={target}/"
    if not path:
        raise RemoteRefused("fetch path needs --path <remote absolute path>")
    target = os.path.join(mirror, "fetched")
    os.makedirs(target, exist_ok=True)
    rsync(pointer, [f"{host}:{path}", f"{target}/"])
    return f"FETCHED={target}/"


def transport_check(pointer: dict, cluster: str | None = None) -> tuple[int, list[str]]:
    """transport-check, v1's verb, verbatim: non-interactive ssh + exit-code propagation + rsync + remote
    tooling. Returns (rc, lines): 0 ok, 1 failed/degraded."""
    lines = []
    failed = False

    def run(command: str, timeout: float = 30) -> tuple[int, str, str]:
        try:
            proc = subprocess.run(ssh_base(pointer) + [command], capture_output=True, text=True, timeout=timeout)
            return proc.returncode, proc.stdout, proc.stderr
        except subprocess.TimeoutExpired:
            return 255, "", "local timeout"
        except OSError as exc:
            return 255, "", f"ssh spawn failed: {exc}"

    rc, out, err = run("echo rx-transport-ok")
    ssh_ok = rc == 0 and "rx-transport-ok" in out
    lines.append(f"SSH_OK={int(ssh_ok)}" + ("" if ssh_ok else f"  # rc={rc} {err.strip()[:200]}"))
    if not ssh_ok:
        lines.append("VERDICT=failed")
        return 1, lines

    rc, _, _ = run("exit 10")
    lines.append(f"EXITCODE_PROPAGATION_OK={int(rc == 10)}")
    failed |= rc != 10

    rc, out, _ = run("hostname -f")
    remote_host = out.strip()
    lines.append(f"REMOTE_HOSTNAME={remote_host}")
    if cluster:
        regex = yaml_scalar(os.path.join(CLUSTERS_DIR, f"{cluster}.yaml"), "login_nodes_regex")
        if regex:
            match = bool(re.search(regex.strip("'\""), remote_host))
            lines.append(f"LOGIN_REGEX_MATCH={int(match)}  # {regex}")
            failed |= not match

    rc, out, _ = run("command -v sbatch squeue sacct scancel flock python3 rsync")
    found = {os.path.basename(line.strip()) for line in out.splitlines() if line.strip()}
    for tool in ("sbatch", "squeue", "sacct", "scancel", "flock", "python3", "rsync"):
        ok = tool in found
        lines.append(f"{tool.upper()}_OK={int(ok)}")
        failed |= not ok

    # The login node's system python3 runs slurm_tick.py / manifest_helper.py, both written to 3.6
    # (Meluxina and Deucalion ship 3.6.8).
    probe = 'import sys; print("%d.%d.%d" % sys.version_info[:3]); sys.exit(sys.version_info < (3, 6))'
    rc, out, _ = run(f"python3 -c {shlex.quote(probe)}")
    lines.append(f"PYTHON3_VERSION_OK={int(rc == 0)}  # {out.strip() or '?'}; the runner scripts need >= 3.6")
    failed |= rc != 0

    rc, _, _ = run(f"python3 -c {shlex.quote('import yaml')}")
    lines.append(f"PYYAML_OK={int(rc == 0)}  # cluster_yaml_get needs it on the login node")
    failed |= rc != 0

    if pointer.get("ssh_base"):
        lines.append("RSYNC_ROUNDTRIP_OK=skipped  # ssh_base override")
    else:
        token = f"transport-check-{os.getpid()}-{int(time.time())}"
        remote_tmp = "~/.rx_transport_check.tmp"
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "up.txt")
            with open(src, "w") as f:
                f.write(token)
            back = os.path.join(tmp, "down.txt")
            try:
                rsync(pointer, [src, f"{pointer['ssh_host']}:{remote_tmp}"])
                rsync(pointer, [f"{pointer['ssh_host']}:{remote_tmp}", back])
                with open(back) as f:
                    ok = f.read() == token
            except (RemoteRefused, OSError) as exc:
                ok = False
                lines.append(f"# {exc}")
            run(f"rm -f {remote_tmp}")
            lines.append(f"RSYNC_ROUNDTRIP_OK={int(ok)}")
            failed |= not ok

    rc, out, _ = run("date +%s")
    if rc == 0 and out.strip().isdigit():
        lines.append(f"CLOCK_SKEW_SECS={abs(int(out.strip()) - int(time.time()))}")

    lines.append(f"VERDICT={'degraded' if failed else 'ok'}")
    return (1 if failed else 0), lines


def register(
    sweep_dir: str,
    sweep_name: str,
    cluster: str,
    remote_project_root: str,
    remote_log_dir: str,
    ssh_host: str | None = None,
    ssh_port: int | None = None,
    local_project_root: str | None = None,
    poll_secs: int | None = None,
    owner_session: str | None = None,
    no_checkin: bool = False,
) -> dict:
    """register, v1's verb: create the local mirror dir + pointer.json, recording the registering session as
    the sweep's owner (`owner_session` 'none' = unowned) and whether check-ins are on. The v2 registry
    row is written by `rx.py start`, not here (registration is at supervisor start only — a sweep that
    is never started, a courier sweep say, is never surveyed). Returns the pointer written."""
    yaml_path = os.path.join(CLUSTERS_DIR, f"{cluster}.yaml")
    if not os.path.isfile(yaml_path):
        raise RemoteRefused(f"unknown cluster '{cluster}' — no {yaml_path}")
    ssh_host = ssh_host or yaml_scalar(yaml_path, "ssh_host")
    ssh_port = ssh_port or int(yaml_scalar(yaml_path, "ssh_port") or 22)
    if not ssh_host:
        raise RemoteRefused("--ssh-host required (cluster YAML has no ssh_host default)")
    check_ssh_host(ssh_host)
    sweep_dir = os.path.abspath(sweep_dir)
    for sub_path in ("attention/resolved", "stage/sbatch"):
        os.makedirs(os.path.join(sweep_dir, sub_path), exist_ok=True)
    pointer = {
        "schema_version": 1,
        "sweep_name": sweep_name,
        "cluster": cluster,
        "ssh_host": ssh_host,
        "ssh_port": ssh_port,
        "remote_project_root": remote_project_root.rstrip("/"),
        "remote_log_dir": remote_log_dir.rstrip("/"),
        "local_project_root": os.path.abspath(local_project_root) if local_project_root else None,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    # Ownership, recorded at register: the session running this owns the sweep, and a sweep has
    # exactly one owner (sweep_owner.py). Always written, nulls included, so a pointer says out
    # loud that it was registered unowned instead of leaving the reader to guess.
    so = registry.sweep_owner
    if so is not None:
        pointer.update(so.claim_fields(so.current_session(owner_session)))
    limits: dict = {}
    if poll_secs:
        limits["poll_secs"] = poll_secs
    # Always written, so every pointer.json says out loud whether this sweep has a responder
    # (the merge default, ON in this stack; the rest of the block stays on DEFAULT_LIMITS).
    limits["checkin"] = {"enabled": bool(common.DEFAULT_CHECKIN_LIMITS["enabled"]) and not no_checkin}
    pointer["limits"] = limits
    write_pointer(sweep_dir, pointer)
    # A mirror inside a git work tree (the default <L>/experiments/slurm-sweeps/<name>/) that git does not
    # ignore would read as local dirt (LOCAL_DIRTY=1) at every later code-sync: keep it out through info/exclude.
    from rx import codesync  # noqa: PLC0415 — codesync imports this module lazily too

    excluded = codesync.exclude_mirror(sweep_dir)
    if excluded:
        print(f"EXCLUDED={excluded}", file=sys.stderr)
    return pointer
