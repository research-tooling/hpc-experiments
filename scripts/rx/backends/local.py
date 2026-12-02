#!/usr/bin/env python3
"""The local backend: v1's ONE deterministic advance pass, folded in verbatim and split once.

v1's local tick was a straight-line script: lock, load, pass 1 (check
running entries via check.sh, finalize the dead ones, re-surface crashed ones, flag anomalies),
pass 2 (launch pending entries onto free GPU slots under the launch-hold latch), one atomic
manifest write, one summary line. Every function here keeps that script's name and body — the
CRASH table, the BENIGN scrub, `open_attempt`, `log_fix`, `autokill_stalled`, `free_gpu`, the
storm latch — because that pass is the most-drilled path in the stack and the bash selftest still
asserts its exact stdout grammar, exit codes and manifest fields, one pass at a time, through the test
driver `scripts/rx/tests/local_pass.py`. Outside the tests only the supervisor runs a pass.

The ONE structural change is the split into an observing half and an acting half, so that a Tier-1 fix applied
between the two halves relaunches in the SAME pass:

    poll(sw)    -> Observation   pass 1 + the hold computation + the manifest write.  NO launches.
    launch(sw)  -> list[Flag]    pass 2 (the launch loop, honoring the hold) + the manifest write.
    digest(sw)  -> (verdict, line)   the summary, from the manifest as it is now.

Flags leave here as `outbox.Flag` objects with DERIVED keys (`crashed-<id>-a<N>`): the same
condition observed twice must land on the same outbox file, and an excerpt is a pure function of
the condition, never of the clock — see `_derive`. `flag_lines` renders v1's five line formats
byte-identically from those same objects.

stdout grammar (the supervisor keeps the summary line as `state.json.last_tick_line`; `rx.py status
--refresh` prints the summary and flag lines of its one poll; the test driver prints both):
    TICK ok|attention|done pending=N running=N crashed=N completed=N failed=N escalated=N
    CRASHED=<id> attempt=<n> reason=<oom|cuda|filenotfound|tyro|exit|killed|launch_failed|log_unreadable|stall> log=<path>
    STALLED=<id> idle=<s> util=<%> step=<n> log=<path>
    LAUNCH_STORM <n> consecutive instant launch failures — halting launches this pass
    LAUNCH_HOLD reason=<launch_storm|first_wave> ...
    CONTRADICTORY=<id> log=<path> check="PROC=.. GPU=.. LOG_IDLE_S=.."
exit (v1's tick codes, kept by the test driver): 0 ok/done · 10 attention · 2 usage · 4 manifest unreadable
(NOT overwritten) · 5 lock timeout.

The brittle primitives stay in launch.sh / check.sh (kept verbatim in run-experiments/scripts),
driven as subprocesses and trusted. A pass is a read-modify-write of the manifest under
`<dir>/tick.lock`; the supervisor holds that lock around poll+launch, `rx.py status --refresh` around
its one poll, and `edit_manifest` is the primitive every agent-side manifest edit (`rx.py edit`) goes
through. `rx.py edit wait-memory` writes no manifest: `request_memory_wait` marks the crash item instead.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from datetime import datetime

from rx import common, outbox, paths, registry, triage
from rx.backends import ManifestUnreadable, Observation

name = "local"
supervisable = True

# launch.sh / check.sh are kept verbatim where v1 left them; `rx.paths` locates them from the
# package's own location, so no home path is baked in.
CLAUDE_DIR = paths.ROOT
RUNNER_SCRIPTS = paths.RUN_EXPERIMENTS_SCRIPTS
CHECK, LAUNCH = os.path.join(RUNNER_SCRIPTS, "check.sh"), os.path.join(RUNNER_SCRIPTS, "launch.sh")
RX_PY = paths.RX_PY

# The closed list of manifest edits `apply` lands: what the planner may emit
# (triage.ACTIONS_LOCAL) plus the three verbs only a person or a check-in run asks for through
# `rx.py edit` — `fail`, `set_command`, `clear_hold`. Anything else is refused, never applied (P12b).
ACTIONS = (*triage.ACTIONS_LOCAL, "fail", "set_command", "clear_hold")
# The word `apply` reports when an edit's target state is already in the manifest (nothing written).
TARGET_WORDS = {
    "escalate": "escalated",
    "fail": "failed",
    "set_command": "on that command",
    "clear_hold": "without a launch_hold",
}

STORM_LIMIT = 3
# How long the tests' pass driver (tests/local_pass.py) waits for tick.lock; the supervisor has its own
# deadline (`supervisor.tick_lock`). A pass can legitimately take minutes (launch waits).
TICK_LOCK_SECS = 600
EDIT_LOCK_SECS = 120  # an agent-side edit waits for a pass, never for ten minutes
MARKER_GRACE_SECS = 1.0  # the flake fix: how long a dead run's RX_EXIT_CODE line may trail check.sh's verdict
EXCERPT_LINES = 20
EXCERPT_BYTES = 65536  # a crashed run's log can be gigabytes; its last lines are what an excerpt is
# How far back a dead run's log is searched for its RX_EXIT_CODE line. Not the last 20 lines: a child
# that outlived the trainer (one that exec'd away from the match token) can still print after the wrapper
# wrote the line. Bounded by bytes because the log can be gigabytes.
TAIL_BYTES = 1 << 20
WRAPPER_HEAD_BYTES = 4096  # launch.sh's RX_WRAPPER line opens the log; only nohup's own notice can precede it
SUMMARY_ORDER = ["pending", "running", "crashed", "completed", "failed", "escalated"]
KNOWN_STATUSES = {*SUMMARY_ORDER, *common.TERMINAL_LOCAL}

# v1's `flags` alert named the flag kinds lower-cased with `_` -> ` ` (its daemon's `tr`); the
# supervisor composes the same words from an item's category.
FLAG_KIND_WORDS = {"crashed": "crashed", "stalled": "stalled", "launch_hold": "launch hold", "contradictory": "contradictory"}


@dataclasses.dataclass
class LocalSweep(common.Sweep):
    """A local sweep is a `Sweep` plus the manifest it reads. Every `rx.py` verb reads `<dir>/manifest.json`,
    but the tests' pass driver (`tests/local_pass.py --manifest M`, and the bash selftest behind it) addresses
    a manifest by PATH, several to a directory, so the file is carried here rather than assumed.
    `tick.lock` and `fix_log.json` live beside it, as in v1."""

    manifest: str = ""


def iso_now():
    return datetime.now().astimezone().replace(microsecond=0).isoformat()


def iso(epoch):
    return datetime.fromtimestamp(int(epoch)).astimezone().replace(microsecond=0).isoformat()


# crash signatures: first match -> coarse reason hint. When the log carries an RX_EXIT_CODE line
# (launch.sh's wrapper), the exit code alone decides clean-vs-crashed and this table only labels
# the reason. A log that opens with the wrapper's RX_WRAPPER line but has no RX_EXIT_CODE line lost
# its wrapper together with the run: crashed, reason `killed`. Only a legacy log (written before the
# wrapper wrote its first line) still has the table decide clean/crash (no marker -> clean; the
# proven negative test the sub-agent used across 125 runs).
CRASH = [
    (re.compile(p, re.I), r)
    for p, r in [
        # JAX/XLA OOM says "RESOURCE_EXHAUSTED" (underscore) + "Out of memory while trying to allocate" —
        # neither matches the space-separated "Resource exhausted"; without them a JAX OOM falls through
        # to the generic "exit" pattern below (mis-hinted as a code crash, not the clean Tier-1 OOM path).
        (r"CUDA out of memory|OutOfMemoryError|Resource exhausted|RESOURCE_EXHAUSTED|Out of memory", "oom"),
        (r"CUDA error|CUDNN_STATUS|device-side assert", "cuda"),
        (r"FileNotFoundError|No such file or directory", "filenotfound"),
        # tyro's rich error box says "Unrecognized options" (argparse said "unrecognized arguments")
        # and exits via sys.exit(2) with NO traceback/Error token — so without these the generic "exit"
        # pattern below also misses it and a typo'd run gets silently finalized as "completed".
        (r"unrecognized argument|unrecognized option|invalid choice|the following arguments are required", "tyro"),
        # `(?<![A-Za-z])` starts the Error-word at the word's first letter: the same words match, but a
        # long run of letters is tried once, not once per letter (40k letters took 19 s without it).
        (r"Traceback \(most recent call last\)|(?<![A-Za-z])[A-Za-z]*Error\b|Exception|Segmentation fault|Killed", "exit"),
    ]
]

# Benign driver/runtime warnings that contain a crash-like token ("Error") but exit
# gracefully (JAX falls back). On a short log the warning stays in tail(20) and would
# false-positive an otherwise-clean completion (e.g. "Could not load symbol cuFuncGetName.
# Error: ... undefined symbol" from a libcuda/runtime version skew). Extend as new ones surface.
BENIGN = re.compile(r"Could not load symbol \w+\. Error:", re.I)

EXIT_CODE_RE = re.compile(r"RX_EXIT_CODE=(\d+)")
WRAPPER_RE = re.compile(r"^RX_WRAPPER=\d+", re.M)  # launch.sh's first line: this run owes an RX_EXIT_CODE line
# bash's own report that the wrapper's child died from SIGKILL (`rx_wrap: line 1: 1007837 Killed  "$@"`).
# It says only what an exit code above 128 already says, so it is no crash word. Left in, a worker
# launched without `uv run` in between and ended by SIGKILL (the kernel's OOM killer, another user's
# kill) was labeled `exit` instead of `killed` and missed the memory-gated relaunch. Under `uv run`
# bash prints nothing and the label was right (checked with a probe of both launch paths).
WRAPPER_KILLED_RE = re.compile(r"^rx_wrap: line \d+: +\d+ Killed.*$", re.M)


def sh(cmd, cwd=None):  # run a bundled script, parse its KEY=VALUE stdout
    # timeout so a wedged child (e.g. a hung nvidia-smi inside check.sh) can't stall the whole pass;
    # a timed-out probe returns no usable verdict -> the caller flags it CONTRADICTORY for the agent to reconcile.
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60, cwd=cwd).stdout
    except subprocess.TimeoutExpired:
        return {"VERDICT": "timeout"}
    return dict(l.split("=", 1) for l in out.splitlines() if "=" in l)


def tail(path, n: int | None = EXCERPT_LINES, max_bytes: int = TAIL_BYTES) -> list[str] | None:
    """The last `n` lines of a log (`n=None`: every line of the window), read from its last `max_bytes`
    only — a log can be gigabytes. The window's first line may start mid-line; a cut at a line's start
    can only drop a marker, never forge one.

    None (not []) on a missing/unreadable log: lets the dead-branch tell "readable log, no crash
    marker -> clean exit" apart from "log gone -> can't prove a clean exit" (which must NOT complete).
    """
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - max_bytes))
            lines = f.read().decode("utf-8", "replace").splitlines()
    except (OSError, TypeError):
        return None
    return lines if n is None else lines[-n:]


def wrapped(path) -> bool:
    """Does this log open with launch.sh's `RX_WRAPPER=` line? Then its wrapper writes RX_EXIT_CODE when
    the command exits, and a dead run without that line means the wrapper died with it. A log without the
    first line was written before launch.sh wrote it (a legacy log) — or by something other than launch.sh."""
    try:
        with open(path, "rb") as f:
            head = f.read(WRAPPER_HEAD_BYTES)
    except (OSError, TypeError):
        return False
    return bool(WRAPPER_RE.search(head.decode("utf-8", "replace")))


def exit_line(lines: list[str]) -> tuple[int | None, str]:
    """(rc, text) from a dead run's log window: the LAST `RX_EXIT_CODE=` code and the lines its crash reason
    is read from, or (None, "") when the window holds none.

    The text is the last EXCERPT_LINES lines when the exit line lies among them (what the pass always read);
    when a child printed more than that after the wrapper's line, it is the EXCERPT_LINES lines ending at the
    exit line — the trainer's last words, not the straggler's.
    """
    for i in range(len(lines) - 1, -1, -1):
        codes = EXIT_CODE_RE.findall(lines[i])
        if codes:
            if i >= len(lines) - EXCERPT_LINES:
                return int(codes[-1]), "\n".join(lines[-EXCERPT_LINES:])
            return int(codes[-1]), "\n".join(lines[max(0, i - EXCERPT_LINES + 1) : i + 1])
    return None, ""


EXIT_CODE_BYTES_RE = re.compile(rb"RX_EXIT_CODE=(\d+)")


def exit_line_far(path) -> tuple[int | None, str]:
    """`exit_line`'s answer for an RX_EXIT_CODE line that lies BEFORE the last TAIL_BYTES of the log: the
    whole file is searched backward, a window at a time, and the text is the EXCERPT_LINES lines ending
    at the last such line.

    Read once per run, and only for a dead wrapped run whose window holds no exit line, before that run
    is called `killed`: a child that printed more than the window after the wrapper's line must not turn
    a finished run into a relaunch. (None, "") when the file holds no such line or cannot be read.
    """
    overlap = 64  # an exit line is shorter than this, so one that straddles a window boundary is still whole
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            end = f.tell()
            while end > 0:
                start = max(0, end - TAIL_BYTES)
                f.seek(start)
                found = None
                for found in EXIT_CODE_BYTES_RE.finditer(f.read(end - start + overlap)):
                    pass  # keep the last match of this window
                if found is not None:
                    line_end = start + found.end()
                    f.seek(max(0, line_end - EXCERPT_BYTES))
                    before = f.read(line_end - max(0, line_end - EXCERPT_BYTES)).decode("utf-8", "replace")
                    return int(found.group(1)), "\n".join(before.splitlines()[-EXCERPT_LINES:])
                end = start
    except (OSError, TypeError):
        pass
    return None, ""


def crash_reason(text):
    # scrub known-benign lines first so their crash-like tokens don't trip the signatures below
    text = "\n".join(l for l in text.splitlines() if not BENIGN.search(l))
    return next((r for rx, r in CRASH if rx.search(text)), None)


def open_attempt(e):
    return next(
        (at for at in reversed(e.get("attempts", [])) if at.get("status") == "running" and not at.get("ended")),
        None,
    )


def log_fix(sweep_dir, e, error_type, fix, by="tick", tier=1):
    """Append an auto-fix record to fix_log.json next to the manifest — the same file the
    agent's triage writes, so the report sees one unified fix history. `by` names the writer
    (`tick` for the pass's own fixes, `user`/`checkin` for `rx.py edit`); `tier` 2 is an escalation.

    A file that exists but cannot be read as a list is moved aside (`fix_log.json.unreadable.<epoch>`)
    rather than overwritten, so a torn or hand-broken history is kept for a human to recover."""
    path = os.path.join(sweep_dir, "fix_log.json")
    try:
        with open(path) as f:
            entries = json.load(f)
    except FileNotFoundError:
        entries = []
    except Exception:  # noqa: BLE001 — anything else is a history that exists and could not be read
        entries = None
    if not isinstance(entries, list):
        os.replace(path, f"{path}.unreadable.{int(time.time())}")
        entries = []
    entries.append(
        {
            "experiment_id": e["id"],
            "tier": tier,
            "error_type": error_type,
            "fix": fix,
            "attempt": len(e.get("attempts", [])),
            "timestamp": iso_now(),
            "by": by,
        }
    )
    common.atomic_write_text(path, json.dumps(entries, indent=2))


def log_excerpt(path, n=EXCERPT_LINES):
    """The BENIGN-scrubbed last `n` lines of a log, for a crashed item's excerpt; "" when unreadable.

    Reads the last EXCERPT_BYTES only: a crashed entry is re-flagged every pass and its log can be
    huge, and the excerpt is a function of the log's CONTENT, which stops changing once the run is
    dead — so the same item gets the same excerpt on every pass (the outbox's `changed_at` rule).
    """
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - EXCERPT_BYTES))
            text = f.read().decode("utf-8", "replace")
    except (OSError, TypeError):
        return ""
    return "\n".join([l for l in text.splitlines() if not BENIGN.search(l)][-n:])


def read_manifest(path):
    """The manifest as a dict, or ManifestUnreadable in v1's words (never a write, never a traceback)."""
    try:
        with open(path) as f:
            m = json.load(f)
    except Exception as exc:  # noqa: BLE001 — v1 caught everything here and printed the type name
        raise ManifestUnreadable(f"manifest_unreadable {type(exc).__name__}") from exc
    if not isinstance(m, dict):
        raise ManifestUnreadable("manifest_unreadable TypeError")
    return m


def _write_manifest(path, m):
    # v1's atomic write, indent=2 (the manifest is read by people and edited by agents; format stays)
    m["last_iteration_at"] = iso_now()
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(m, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _limits(block) -> dict:
    """The sweep's `checkin` block as the outbox's limits. `enabled` is decided by the one shared rule
    (registry.checkin_block_enabled): a garbled block reads as OFF, which the plain merge would miss."""
    limits = dict(block) if isinstance(block, dict) else {}
    limits["enabled"] = registry.checkin_block_enabled(block)
    return limits


class Pass:
    """v1's module globals for ONE read-modify-write of the manifest: the loaded manifest, the derived
    settings, the per-GPU load table and the flag list. Built at the top of `poll` and of `launch`
    (each re-reads the manifest: an edit may have landed between the two halves of a pass)."""

    def __init__(self, sw: LocalSweep) -> None:
        self.sw = sw
        self.m = read_manifest(sw.manifest)
        self.exps = self.m.get("experiments", [])
        # gpus is required: a silent default to [0] could land runs on a busy/wrong GPU (Critical Rule 11).
        # Fail loud (before any write) rather than guess. Derive from per-experiment gpu only as a resume fallback.
        self.gpus = self.m.get("gpus") or sorted({e["gpu"] for e in self.exps if e.get("gpu") is not None})
        if not self.gpus:
            raise ManifestUnreadable("no_gpus_in_manifest")
        self.max_per_gpu = int(self.m.get("max_per_gpu") or 1)
        self.env_str = ";".join(f"{k}={v}" for k, v in (self.m.get("env") or {}).items())
        # STALLED threshold; default rides out a first XLA compile — tune in the manifest. By default a stall
        # is a flag, not an auto-kill; `stall_autokill: true` opts a sweep into the mechanized hang rule
        # (autokill_stalled below) for unattended daemon phases, where no agent is awake to act on the flag.
        self.stall_idle_s = int(self.m.get("stall_idle_s") or 1800)
        self.stall_autokill = bool(self.m.get("stall_autokill"))
        # launch cwd: `uv` entry points + relative command/log paths resolve from here, not the caller's cwd. Absent -> inherit.
        self.project_root = self.m.get("project_root")
        self.flags = []  # (kind, experiment, info) — v1's tuples; `_derive` turns them into outbox.Flag objects
        # per-gpu running load, for free-slot scheduling (kills the postmortem's manual GPU-remap dance)
        self.load = {}
        for e in self.exps:
            if e.get("status") == "running":
                self.load[e["gpu"]] = self.load.get(e["gpu"], 0) + 1

    def write(self) -> None:
        _write_manifest(self.sw.manifest, self.m)


def autokill_stalled(p: Pass, e, d):
    """Opt-in (manifest `stall_autokill: true`): the mechanized version of crash.md's hang rule —
    kill a CONFIRMED hang (util~0 AND step frozen across >=2 consecutive passes), close the
    attempt as `stall`, relaunch once (-> pending; the launch half of this same pass re-launches); a
    second confirmed hang parks the entry `crashed` for the agent. Kills only the workers
    check.sh token-matched THIS pass — never the stored pid (Critical Rule 12). Without a GPU
    util signal a hang is never "confirmed", so this path conservatively degrades to the flag."""
    workers = [w.strip() for w in (d.get("WORKERS") or "").split(",") if w.strip().isdigit()]
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for w in workers:
            try:
                os.kill(int(w), sig)
            except (ProcessLookupError, PermissionError):
                pass
        if sig == signal.SIGTERM:
            time.sleep(2)
    end = iso_now()
    at = open_attempt(e)
    prior_stalls = sum(1 for a in e.get("attempts", []) if a is not at and a.get("error_type") == "stall")
    if at:
        at.update(ended=end, status="crashed", error_type="stall")
    e["stall_passes"] = 0
    p.load[e["gpu"]] = max(0, p.load.get(e["gpu"], 0) - 1)
    if prior_stalls == 0:
        e.update(status="pending", error_type="stall")
        log_fix(p.sw.dir, e, "stall", "auto-killed confirmed hang (util~0, step frozen 2+ passes); relaunching once")
    else:
        e.update(status="crashed", finished=end, error_type="stall")
        p.flags.append(("CRASHED", e, "stall"))
        log_fix(p.sw.dir, e, "stall", "hung again after auto-relaunch — parked crashed for triage")


def free_gpu(p: Pass):
    return next((g for g in sorted(p.gpus, key=lambda g: p.load.get(g, 0)) if p.load.get(g, 0) < p.max_per_gpu), None)


# ---------------------------------------------------------------- the interface


def load(sweep_dir, manifest=None) -> LocalSweep:
    """The Sweep handle for a local sweep dir (or for one manifest by path). Raises ManifestUnreadable
    on unreadable JSON and on a manifest naming no GPU — v1 treats both as exit 4, never a write.

    The claim is read out of the manifest just loaded (`sweep_owner.owner_from`) rather than through
    `read_owner(dir)`, which only knows `<dir>/manifest.json` — a manifest addressed by another name
    would read as unclaimed.
    """
    manifest = os.path.abspath(manifest) if manifest else os.path.join(os.path.abspath(sweep_dir), "manifest.json")
    sweep_dir = os.path.dirname(manifest)
    m = read_manifest(manifest)
    exps = m.get("experiments", []) if isinstance(m.get("experiments"), list) else []
    if not (m.get("gpus") or sorted({e["gpu"] for e in exps if isinstance(e, dict) and e.get("gpu") is not None})):
        raise ManifestUnreadable("no_gpus_in_manifest")
    owner = registry.sweep_owner.owner_from(m) if registry.sweep_owner else {}
    return LocalSweep(
        dir=sweep_dir,
        backend=name,
        name=m.get("experiment_name") or os.path.basename(sweep_dir.rstrip(os.sep)),
        limits=_limits(m.get("checkin")),
        owner=owner,
        manifest=manifest,
    )


def poll(sw: LocalSweep) -> Observation:
    """Pass 1 of v1's tick + the hold computation + the atomic manifest write. NEVER launches.

    Flake fix (ruling): on a `dead` verdict whose log tail has no RX_EXIT_CODE line, the tail is
    re-read once after MARKER_GRACE_SECS before deciding — launch.sh's wrapper appends the marker
    right after the command exits, and check.sh's verdict can land in between.
    """
    p = Pass(sw)
    # ---- pass 1: check running, re-surface un-triaged crashed ----
    for e in p.exps:
        st = e.get("status")
        if st == "crashed":  # re-surface (e.g. after a resumed loop) so the LLM still triages it
            att = e.get("attempts", [])
            p.flags.append(("CRASHED", e, (att[-1].get("error_type") if att else None) or "exit"))
            continue
        if st not in KNOWN_STATUSES:
            # Not a status this runner sets: nothing launches or finalizes it, and `digest` keeps the
            # sweep unfinished over it, so a check-in has to reconcile it.
            p.flags.append(("CONTRADICTORY", e, f"status={st} is not one the runner knows"))
            continue
        if st != "running":
            continue
        d = sh(
            [
                "bash",
                CHECK,
                "--match",
                e["match_token"],
                "--log",
                e["log"],
                "--pid",
                str(e.get("pid") or ""),
                "--gpu",
                str(e.get("gpu", "")),
            ]
        )
        verdict = d.get("VERDICT")
        if verdict == "alive":
            step = d.get("LAST_STEP", "")
            prev_step = e.get("last_seen_step")
            if step.isdigit():
                e["last_seen_step"] = int(step)  # progress only
            # Alive but log frozen past stall_idle_s -> flag (entry stays `running`, re-flags each pass);
            # the agent tells a hang (util~0) from a slow compile/eval (util>0) from the fields handed over.
            # With `stall_autokill: true`, a CONFIRMED hang (util~0 AND step frozen >=2 consecutive passes)
            # is handled mechanically instead — in the unattended daemon phase nobody is awake to act on the
            # flag, and a hung run would otherwise block its GPU slot until the next check-in.
            idle = int(d.get("LOG_IDLE_S", "0") or 0)
            if idle > p.stall_idle_s:
                util = d.get("GPU_UTIL", "")
                step_frozen = not step.isdigit() or (prev_step is not None and int(step) == int(prev_step))
                e["stall_passes"] = (e.get("stall_passes") or 0) + 1 if step_frozen else 0
                confirmed_hang = util.isdigit() and int(util) <= 5 and step_frozen and e["stall_passes"] >= 2
                if p.stall_autokill and confirmed_hang:
                    autokill_stalled(p, e, d)
                else:
                    p.flags.append(("STALLED", e, (idle, util, step)))
            else:
                e["stall_passes"] = 0
        elif verdict == "dead":
            p.load[e["gpu"]] = max(0, p.load.get(e["gpu"], 0) - 1)
            lines = tail(e["log"], None)
            if lines is None or not EXIT_CODE_RE.search("\n".join(lines)):
                time.sleep(MARKER_GRACE_SECS)  # the flake fix: give the wrapper's marker its moment, once
                lines = tail(e["log"], None)
            mt = int(d.get("LOG_MTIME", "0") or 0)
            at = open_attempt(e)
            started = (at or {}).get("started") or e.get("started")
            rt = round((mt - datetime.fromisoformat(started).timestamp()) / 60, 2) if started and mt else None
            end = iso(mt) if mt else iso_now()
            # Finalization order: RX_EXIT_CODE (ground truth, appended by launch.sh's wrapper), looked for
            # in the last TAIL_BYTES of the log, when present. Absent from that window of a log that opens
            # with the wrapper's RX_WRAPPER line -> the whole file is searched once (`exit_line_far`);
            # absent there too -> the wrapper died with the run (a reboot, a SIGKILL of the process
            # group): crashed, `killed`. Absent from a legacy log (written before the wrapper
            # wrote its first line) -> the proven negative test (readable log, no crash marker -> clean).
            # lines is None -> log gone/unreadable: we CANNOT prove a clean exit, so never finalize as
            # completed (a clean run always leaves a log).
            rc = None
            if lines is None:
                reason = "log_unreadable"
            else:
                rc, text = exit_line(lines)
                is_wrapped = rc is None and wrapped(e["log"])
                if is_wrapped:
                    rc, text = exit_line_far(e["log"])  # before `killed`: is the line further back than the window?
                if rc == 0:
                    reason = None  # clean exit by ground truth — crash-like tokens in the log are noise
                elif rc is not None:
                    # killed = non-zero >128 with no crash marker: an external signal (co-tenant kill,
                    # oom-killer), not a code bug — surfaced for triage instead of silently "completed".
                    reason = crash_reason(WRAPPER_KILLED_RE.sub("", text)) or ("killed" if rc > 128 else "exit")
                elif is_wrapped:
                    reason = "killed"  # the wrapper owed an RX_EXIT_CODE line and died before writing it
                else:
                    reason = crash_reason("\n".join(lines[-EXCERPT_LINES:]))
            if reason is None:  # clean completion
                e.update(status="completed", finished=end, runtime_min=rt)
                if at:
                    at.update(ended=end, status="completed", exit_code=rc if rc is not None else 0)
            else:
                e.update(status="crashed", finished=end, runtime_min=rt, error_type=reason)
                if at:
                    at.update(ended=end, status="crashed", error_type=reason, exit_code=rc)
                p.flags.append(("CRASHED", e, reason))
        else:  # contradictory / unsupported / timeout / no verdict -> let the main agent reconcile
            p.flags.append(
                ("CONTRADICTORY", e, f"PROC={d.get('PROC', '')} GPU={d.get('GPU', '')} LOG_IDLE_S={d.get('LOG_IDLE_S', '')}")
            )
    # The hold is flagged here (pass 1's product: the sweep's own state); the launch half honors it.
    hold = _hold(p)
    if hold and any(e.get("status") == "pending" for e in p.exps):
        p.flags.append(("LAUNCH_HOLD", None, hold))
    p.write()
    return Observation(verdict="ok", flags=_derive(p.flags))


def _hold(p: Pass):
    # Launch hold — keeps an UNATTENDED clock from burning the queue between check-ins:
    #   - persistent latch: a LAUNCH_STORM sets m["launch_hold"]; only the agent removes the key after
    #     fixing the systemic cause (the daemon would otherwise retry 3 fresh entries every pass, all night).
    #   - first-wave (recomputed each pass, self-clearing): >=3 crashed before ANY completion means the
    #     sweep is systemically broken — stop launching until triage resets/fails the crashed entries.
    # Pass 1 (check/finalize/flag) always runs; a hold only stops NEW launches.
    hold = p.m.get("launch_hold")
    if not hold:
        n_crashed = sum(1 for e in p.exps if e.get("status") == "crashed")
        n_completed = sum(1 for e in p.exps if e.get("status") == "completed")
        if n_crashed >= 3 and n_completed == 0:
            hold = {"reason": "first_wave", "detail": f"{n_crashed} crashed before any completion"}
    return hold


def launch(sw: LocalSweep) -> list:
    """Pass 2 of v1's tick: launch pending entries into free slots (manifest order) under the hold, with
    the storm latch, then the atomic manifest write. Returns the flags this half produced."""
    p = Pass(sw)
    hold = _hold(p)
    # A launch_failed takes no slot, so free_gpu() stays non-null and a systematic instant-fail would
    # drain the whole pending list in one pass. Halt after STORM_LIMIT consecutive failures instead.
    storm = 0
    for e in p.exps:
        if hold:
            break
        if e.get("status") != "pending":
            continue
        g = free_gpu(p)
        if g is None:
            break
        if not e.get("command"):
            p.flags.append(("CONTRADICTORY", e, "no command in manifest"))
            continue
        cmd = ["bash", LAUNCH, "--gpu", str(g), "--log", e["log"], "--match", e["match_token"]]
        if p.env_str:
            cmd += ["--env", p.env_str]
        cmd += ["--"] + shlex.split(e["command"])
        d = sh(cmd, cwd=p.project_root)
        now = iso_now()
        if d.get("VERDICT") == "launched":
            pid = int(d["WORKER_PID"]) if d.get("WORKER_PID", "").isdigit() else None
            e.update(status="running", gpu=g, pid=pid, started=now)
            e.setdefault("attempts", []).append({"pid": pid, "gpu": g, "started": now, "ended": None, "status": "running"})
            p.load[g] = p.load.get(g, 0) + 1
            storm = 0
        elif d.get("VERDICT") == "launch_failed":
            reason = crash_reason("\n".join(tail(e["log"]) or [])) or "launch_failed"
            e.update(status="crashed", gpu=g, error_type=reason)
            e.setdefault("attempts", []).append(
                {"pid": None, "gpu": g, "started": now, "ended": now, "status": "crashed", "error_type": reason}
            )
            p.flags.append(("CRASHED", e, reason))
            storm += 1
            if storm >= STORM_LIMIT:
                # Latch (not just this pass): cleared only by the agent deleting m["launch_hold"]
                # after fixing the shared cause (resources/crash.md). Survives daemon passes.
                p.m["launch_hold"] = {
                    "reason": "launch_storm",
                    "at": iso_now(),
                    "detail": f"{storm} consecutive instant launch failures",
                }
                p.flags.append(("LAUNCH_STORM", e, storm))
                break
        else:
            p.flags.append(("CONTRADICTORY", e, f"launch verdict={d.get('VERDICT')}"))
    p.write()
    return _derive(p.flags)


def digest(sw: LocalSweep):
    """v1's summary from the manifest as it is now: ("done"|"ok", "TICK done|ok pending=… … escalated=…").

    `attention` is the caller's call (`backends.tick_line`): any flag in the pass turns the head into
    `TICK attention` and the exit code into 10 — v1's exact rule.
    """
    m = read_manifest(sw.manifest)
    counts = {k: 0 for k in SUMMARY_ORDER}
    for e in m.get("experiments", []):
        counts[e.get("status", "pending")] = counts.get(e.get("status", "pending"), 0) + 1
    line = " ".join(f"{k}={counts[k]}" for k in SUMMARY_ORDER)
    # Done only when every entry is in the terminal set, the rule `registry._local_row` counts by: a
    # status the runner does not know is unfinished work (flagged by `poll`), never a finished run.
    verdict = "done" if all(k in common.TERMINAL_LOCAL for k, n in counts.items() if n) else "ok"
    return verdict, f"TICK {verdict} {line}"


def project_root(sw: LocalSweep):
    """The manifest's `project_root` (the launch cwd), or None: the detached supervisor pins its own cwd
    there too, exactly as v1's daemon did, so relative log paths resolve the same in both halves."""
    return read_manifest(sw.manifest).get("project_root") or None


def terminal(sw: LocalSweep, experiment_id) -> bool:
    """Is that manifest entry finished (completed/failed/escalated)? The predicate `outbox.auto_resolve`
    takes: a `crashed` item closes only when its entry really left the crashed state for a terminal one."""
    for e in read_manifest(sw.manifest).get("experiments", []):
        if e.get("id") == experiment_id:
            return e.get("status") in common.TERMINAL_LOCAL
    return False


def edit_deadline() -> int:
    """The lock wait for one agent-side edit: `RX_APPLY_TIMEOUT` (the selftest seam) else EDIT_LOCK_SECS.
    A timeout is not a verdict — it is the point at which `rx.py edit` re-reads the manifest (P17)."""
    try:
        return int(os.environ.get("RX_APPLY_TIMEOUT") or EDIT_LOCK_SECS)
    except ValueError:
        return EDIT_LOCK_SECS


class EditRefused(Exception):
    """A mutator's refusal: nothing is written and `apply` reports (False, the reason)."""


class EditLanded(Exception):
    """The target state is already in the manifest: nothing is written, `apply` reports (True, "already …")."""


def edit_manifest(sw: LocalSweep, mutator, deadline_secs=None, locked: bool = False):
    """THE primitive every agent-side manifest edit goes through (`apply` and `rx.py edit`):
    read -> `mutator(manifest)` -> atomic write, under `tick.lock`, bounded. Returns what the mutator
    returned; an exception from the mutator skips the write. Replaces v1's flock heredocs (flock
    is denied to agents; this lock is in-process).

    `locked=True` is for a caller that ALREADY holds `tick.lock` — the supervisor's pass. `common.lock`
    is per open-file-description, so a nested take from the same process contends exactly as another
    process would and would wait out the whole deadline against itself (a strike); the pass says so
    instead and no second lock is taken.
    """
    if locked:
        return _edit(sw, mutator)
    with sw.lock("tick.lock", edit_deadline() if deadline_secs is None else deadline_secs):
        return _edit(sw, mutator)


def _edit(sw: LocalSweep, mutator):
    m = read_manifest(sw.manifest)
    result = mutator(m)
    _write_manifest(sw.manifest, m)
    return result


def plan_landed(m: dict, plan) -> bool:
    """v1's `plan_landed`: is this plan's target state already in the manifest?

    Asked by `rx.py edit` after a lock timeout — the edit may have landed under a lock that outlived
    the wait, and reporting failure then would raise residue for a fix that is in — and by `apply`
    before it writes, so an edit that is already in writes nothing (no second fix_log line).
    """
    action, params = getattr(plan, "action", None), dict(getattr(plan, "params", None) or {})
    if action == "clear_hold":
        return "launch_hold" not in m
    exp_id = str(params.get("experiment_id") or "")
    entry = next((e for e in m.get("experiments") or [] if isinstance(e, dict) and str(e.get("id")) == exp_id), None)
    if entry is None:
        return False
    if action == "escalate":
        return entry.get("status") == "escalated"
    if action == "fail":
        return entry.get("status") == "failed"
    if action == "set_command":
        return str(entry.get("command") or "") == str(params.get("command") or "")
    if entry.get("status") != "pending":
        return False
    if action == "tyro_bool" or params.get("command"):
        return str(entry.get("command") or "") == str(params.get("command") or "")
    if action == "drop_gpu":
        return str(params.get("gpu")) not in [str(g) for g in m.get("gpus") or []]
    return True


def apply(sw: LocalSweep, plan, by: str = "tick", locked: bool = False):
    """One plan — the supervisor's, or `rx.py edit`'s — onto the manifest: v1's `apply_locked_plan` on top
    of `edit_manifest`. One read -> mutate -> atomic write under `tick.lock`, with one `fix_log.json` line
    carrying the caller's `by` (tier 2 for escalate/fail) written under the same lock. Returns (ok, detail)
    and never raises for a refusal: an action outside ACTIONS, a missing entry, an entry another responder
    moved out of `crashed` (the supervisor's own plans only — `by == "tick"`), a reset of a live worker
    (it would relaunch on top of it), or a drop that would empty the GPU pool. An edit whose target state
    is already in the manifest is ok with NOTHING written (`already …`): a repeated edit is not a second
    fix_log line. The one exception is an `rx.py edit` escalate or fail (`by` not `tick`) that carries a
    `fix`: the manifest is left as it is, and the text becomes one fix_log line — it is how the root cause
    a check-in found reaches the report for an entry the pass had already escalated.

    `locked=True` is the supervisor's (its pass holds `tick.lock`; see edit_manifest). From outside a pass
    the lock is taken for `edit_deadline()` seconds and `common.LockBusy` PROPAGATES: only the CLI can
    re-read and report `landed` when the state is in (P17); `apply` cannot know that from inside the wait.
    """
    action = getattr(plan, "action", None)
    if action not in ACTIONS:
        return False, f"unknown action {action!r} — the closed list is: {' '.join(ACTIONS)}"
    params = dict(getattr(plan, "params", None) or {})
    exp_id = str(params.get("experiment_id") or "")

    def mutate(m):
        if plan_landed(m, plan):
            landed = f"already {TARGET_WORDS.get(action, 'pending')}"
            if action in ("escalate", "fail") and by != "tick" and params.get("fix"):
                entry = next(e for e in m["experiments"] if isinstance(e, dict) and str(e.get("id")) == exp_id)
                log_fix(sw.dir, entry, params.get("error_type") or entry.get("error_type"), params["fix"], by=by, tier=2)
                landed += "; the --fix text is a new fix_log.json line"
            raise EditLanded(landed)  # nothing in the manifest is written
        if action == "clear_hold":
            m.pop("launch_hold", None)
            return "launch_hold cleared"
        entry = next((e for e in m.get("experiments") or [] if isinstance(e, dict) and str(e.get("id")) == exp_id), None)
        if entry is None:
            raise EditRefused(f"no such entry {exp_id!r}")
        status = entry.get("status")
        if by == "tick" and status not in ("crashed", "running"):
            raise EditRefused(f"entry is {status}, not crashed — another responder took it")
        error_type = params.get("error_type") or entry.get("error_type")
        # The supervisor launches `command` verbatim, so a check-in (`by == "checkin"`, the headless marker's
        # identity) may only respell its flags — the tyro_bool class — never write a command of its own.
        new_command = params.get("command")
        if (
            by == "checkin"
            and (action == "set_command" or new_command)
            and not triage.flags_only_change(str(entry.get("command") or ""), str(new_command or ""))
        ):
            raise EditRefused(
                "a headless check-in may change an entry's command only in its flags (tokens starting with `-` and "
                "their values); the program and script are a user session's — say in your note what the command should be"
            )
        if action == "escalate":
            entry["status"] = "escalated"
        elif action == "fail":
            entry["status"] = "failed"
        elif action == "set_command":
            if not params.get("command"):
                raise EditRefused("set_command needs a command")
            entry["command"] = str(params["command"])
        else:  # reset, drop_gpu, tyro_bool: back to `pending`; the next launch half relaunches it
            if status == "running":
                raise EditRefused("entry is running — a reset would relaunch on top of the live worker; stop it first")
            if action == "drop_gpu":
                gpus = [g for g in m.get("gpus") or [] if str(g) != str(params.get("gpu"))]
                if not gpus:  # never empty the pool: a sweep with no GPU can never launch again
                    raise EditRefused(f"dropping GPU {params.get('gpu')} would empty the pool — nothing changed")
                m["gpus"] = gpus
            if action == "tyro_bool" or params.get("command"):
                entry["command"] = str(params.get("command") or "")
            entry["status"] = "pending"
            entry.pop("error_type", None)
        # provenance: under the same lock, written before the manifest (v1's order)
        log_fix(
            sw.dir,
            entry,
            error_type,
            params.get("fix") or f"{action} via rx.py edit",
            by=by,
            tier=2 if action in ("escalate", "fail") else 1,
        )
        detail = f"{exp_id} status={entry.get('status')}"
        if action == "drop_gpu":
            detail += f" gpus={m.get('gpus')}"
        if action in ("tyro_bool", "set_command") or params.get("command"):
            detail += f" command={entry.get('command')!r}"
        return detail

    try:
        detail = edit_manifest(sw, mutate, locked=locked)
    except EditLanded as exc:
        return True, str(exc)
    except EditRefused as exc:
        return False, str(exc)
    return True, detail


def memory_wait_landed(item: dict | None, free) -> bool:
    """Does this item already carry this very memory wait (the same `free`), still held for it?"""
    wait = triage.requested_wait(item) if item else None
    return wait is not None and wait.get("free") == free


def request_memory_wait(sw: LocalSweep, exp_id: str, free, fix: str, by: str):
    """`rx.py edit wait-memory`: hand a crashed entry's wait for GPU memory to the supervisor. Returns (ok, detail).

    Refused, with nothing written, unless the entry is `crashed` and the item the pass parks for its current
    attempt (`crashed-<id>-a<N>`, `_derive`'s key) is open. Otherwise one fix_log line records the request
    (error_type `wait_memory`, so no retry rule reads it as a fix of the crash's class) and the item becomes a
    hold of the pass's: `wait_memory` = {free, by, fix, at}, no kind (no check-in is handed it), a hold that
    has already run out (the next pass re-plans it) dated from now. `triage.plan` then gates a reset on the
    card each pass. The manifest is not written. Everything happens under `tick.lock`, so a pass cannot
    re-plan the item halfway through; `common.LockBusy` propagates to the CLI, as in `apply`.
    """
    with sw.lock("tick.lock", edit_deadline()):
        m = read_manifest(sw.manifest)
        entry = next((e for e in m.get("experiments") or [] if isinstance(e, dict) and str(e.get("id")) == exp_id), None)
        if entry is None:
            return False, f"no such entry {exp_id!r}"
        if entry.get("status") != "crashed":
            return False, f"entry is {entry.get('status')}, not crashed — there is no crash to wait out"
        key = f"crashed-{exp_id}-a{len(entry.get('attempts', []))}"
        items = outbox.open_items(sw)
        item = next((i for i in items if i.get("id") == key), None)
        if item is None:
            others = sorted(
                str(i["id"]) for i in items if i.get("category") == "crashed" and str(i.get("experiment_id")) == exp_id
            )
            found = f"open: {', '.join(others)}" if others else "the supervisor parks it on its next pass"
            return False, f"entry is crashed, but its item {key} is not open ({found})"
        if memory_wait_landed(item, free):
            return True, f"already waiting for memory on {key} (requested by {item['wait_memory'].get('by')})"
        now = time.time()
        gpu = entry.get("gpu")
        threshold = max(triage.MEM_GATE_FREE_FRACTION, free or 0.0)
        log_fix(
            sw.dir,
            entry,
            "wait_memory",
            f"{fix} — memory wait handed to the supervisor (reset to pending once GPU {gpu} has {threshold:.0%} free)",
            by=by,
        )
        prior = item.get("triage") if isinstance(item.get("triage"), dict) else {}
        outbox.mark(
            sw,
            item,
            wait_memory={"free": free, "by": by, "fix": fix, "at": now},
            kind=None,
            guard=None,
            hold_until=now,
            triage={
                "row": prior.get("row"),
                "verdict": "hold",
                "since": now,
                "why": f"memory wait requested by {by}",
                "acted": list(prior.get("acted") or []),
            },
        )
    return True, (
        f"{key} held: the supervisor resets {exp_id} to pending once GPU {gpu} has at least {threshold:.0%} free "
        f"(checked every pass; still short after {common.HOLD_MAX_SECS // 3600} h, it becomes an R2 item)"
    )


def breakers(sw: LocalSweep, outbox_module) -> str | None:
    """Local has no circuit breakers: the launch-hold latch is a flag, not a halt."""
    return None


def refusal(sw: LocalSweep) -> str | None:
    """Why `rx.py start` may not spawn a clock for this sweep, or None. A manifest from before the
    supervisor has unfinished entries without `match_token` or `command`: the first pass that polls or
    launches one would raise, and after three such passes the sweep would stand `crashed`."""
    exps = read_manifest(sw.manifest).get("experiments")
    short = [
        str(e.get("id"))
        for e in (exps if isinstance(exps, list) else [])
        if isinstance(e, dict)
        and e.get("status") not in common.TERMINAL_LOCAL
        and not (e.get("match_token") and e.get("command"))
    ]
    if not short:
        return None
    return (
        f"{len(short)} unfinished entries have no `match_token` or no `command` (first: {short[0]}): this manifest "
        "is from before the supervisor and cannot be continued. Put its unfinished runs into a new sweep."
    )


def start_argv(sw: LocalSweep) -> list:
    """What the survey's $0 restart runs."""
    return [sys.executable, RX_PY, "start", "--sweep-dir", sw.dir]


def git_hash(project_root: str) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", project_root, "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=20
        )
        return (out.stdout or "").strip() if out.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def report_skeleton(sw: LocalSweep):
    """v1 `write_skeleton`: the done report's mechanical half for a LOCAL sweep — rows, the fix log, provenance.

    Written ONLY when `report.md` is absent — two writers on one report is how a report loses a section.
    The narrative belongs to the model rung, which fills the named SLOT lines and nothing else
    (`resources/report.md` owns the shape; this is that shape with the numbers already in). Every number
    below comes from the sweep's own manifest, the file of record for a local sweep; a SLURM sweep's report
    is rendered from the fetched cluster copy instead (`slurm.report_skeleton`, `rx/slurm_report.py`).
    Returns the path written, else None.
    """
    path = sw.path("report.md")
    if os.path.exists(path):
        return None
    rows, done, failed = [], 0, 0
    source = common.read_json(sw.manifest, {})
    source = source if isinstance(source, dict) else {}
    for entry in source.get("experiments") or []:
        if not isinstance(entry, dict):
            continue
        status = str(entry.get("status", "pending"))
        done += status == "completed"
        failed += status in ("failed", "escalated")
        rows.append(
            f"| {entry.get('id')} | {(entry.get('command') or '')[:60]} | {status} | "
            f"{entry.get('runtime_min', '')} | {entry.get('gpu', '')} | {entry.get('last_seen_step', '')} |"
        )
    fix_entries = triage.read_fix_log(sw.dir)
    fixes = "\n".join(
        f"- {f.get('experiment_id')}: {f.get('error_type')} -> {f.get('fix')} (tier {f.get('tier')}, by {f.get('by', 'agent')})"
        for f in fix_entries
    )
    body = f"""# Experiment Report — {sw.name}

<!-- SLOT: headline — what this sweep set out to test (the manifest's design.question, else its name and swept axes), how it ended, and which runs ended escalated or failed and what each still needs -->

## Results
| # | Config | Status | Runtime | GPU | Last step |
|---|--------|--------|---------|-----|-----------|
{chr(10).join(rows) or "| — | — | — | — | — | — |"}

(Metric *values* are intentionally not in the manifest — read them from the run logs under `{sw.dir}`.)

## Log References
<!-- SLOT: log references — completed runs by path; escalated/failed runs with the 20-line tail -->

## Fixes Applied
(from `fix_log.json`)
{fixes or "- none"}

## Escalations
<!-- SLOT: escalations — one paragraph per escalated/failed entry: symptom, diagnosis, what is left to try -->

## Timing
<!-- SLOT: timing — average runtime of the successful runs, total wall time, GPUs used -->

---
Provenance: {done} completed, {failed} failed/escalated, {len(fix_entries)} recorded fixes.
Git {git_hash(source.get("project_root") or sw.dir) or "(unknown)"} · skeleton written by rx.py at {time.strftime("%FT%T")}.
"""
    try:
        common.atomic_write_text(path, body)
    except OSError as exc:
        print(f"{time.strftime('%FT%T')} SKELETON fail {path} :: {exc}", flush=True)
        return None
    return path


# ---------------------------------------------------------------- flags


def _derive(tuples) -> list:
    """v1's (kind, experiment, info) tuples -> outbox.Flag objects with DERIVED, stable keys.

    Keys and excerpts are functions of the CONDITION only (ruling): a crashed item is keyed by the
    attempt it belongs to and carries the log's last lines; a stalled item's idle/util/step ride in
    `extra` (they move every pass, and extras never count as news); a contradictory item's excerpt
    drops the `LOG_IDLE_S=` token for the same reason while `extra["check"]` keeps the full check
    string for the line; both hold shapes (the storm pass and the latched pass after it) share one
    key and one excerpt, the latch's `detail`.
    """
    flags = []
    for kind, e, info in tuples:
        if kind == "CRASHED":
            attempt = len(e.get("attempts", []))
            flags.append(
                outbox.Flag(
                    "crashed",
                    key=f"crashed-{e['id']}-a{attempt}",
                    experiment_id=e["id"],
                    reason=info,
                    attempt=attempt,
                    log=e.get("log", ""),
                    excerpt=log_excerpt(e.get("log")),
                    severity="error",
                )
            )
        elif kind == "STALLED":
            idle, util, step = info
            attempt = len(e.get("attempts", []))
            flags.append(
                outbox.Flag(
                    "stalled",
                    key=f"stalled-{e['id']}-a{attempt}",
                    experiment_id=e["id"],
                    attempt=attempt,
                    log=e.get("log", ""),
                    excerpt="",
                    severity="warning",
                    extra={"idle": idle, "util": util, "step": step},
                )
            )
        elif kind == "LAUNCH_STORM":
            flags.append(
                outbox.Flag(
                    "launch_hold",
                    key="launch_hold-launch_storm",
                    reason="launch_storm",
                    excerpt=f"{info} consecutive instant launch failures",
                    severity="error",
                    extra={"storm": info},
                )
            )
        elif kind == "LAUNCH_HOLD":
            flags.append(
                outbox.Flag(
                    "launch_hold",
                    key=f"launch_hold-{info.get('reason')}",
                    reason=info.get("reason"),
                    excerpt=info.get("detail", ""),
                    severity="error",
                )
            )
        else:  # CONTRADICTORY
            flags.append(
                outbox.Flag(
                    "contradictory",
                    key=f"contradictory-{e['id']}",
                    experiment_id=e["id"],
                    log=e.get("log", ""),
                    excerpt=re.sub(r"\s*LOG_IDLE_S=\S*", "", info),
                    severity="warning",
                    extra={"check": info},
                )
            )
    return flags


def flag_lines(flags) -> list:
    """v1's five flag-line formats, byte-identical, from the Flag objects `_derive` built."""
    out = []
    for f in flags:
        if f.category == "crashed":
            out.append(f"CRASHED={f.experiment_id} attempt={f.attempt} reason={f.reason} log={f.log}")
        elif f.category == "stalled":
            x = f.extra
            out.append(f"STALLED={f.experiment_id} idle={x.get('idle')} util={x.get('util')} step={x.get('step')} log={f.log}")
        elif f.category == "launch_hold" and "storm" in f.extra:
            out.append(f"LAUNCH_STORM {f.extra['storm']} consecutive instant launch failures — halting launches this pass")
        elif f.category == "launch_hold":
            out.append(f"LAUNCH_HOLD reason={f.reason} {f.excerpt}".rstrip())
        else:
            out.append(f'CONTRADICTORY={f.experiment_id} log={f.log} check="{f.extra.get("check", f.excerpt)}"')
    return out
