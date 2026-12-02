#!/usr/bin/env python3
"""sweep_owner.py — which session owns a sweep, and the only writer of that claim.

A sweep belongs to exactly ONE session; a session may own many sweeps; never two owners.
Two owners means two responders: both triage the same crash over each other, and each check-in
note has two addresses. Ownership is therefore a DURABLE fact recorded in the sweep's own pointer
(slurm) or manifest (local) — not something a hook infers from the session's cwd, which every
session in a shared repo satisfies at once.

Data contract (flat top-level keys; ABSENT is not "unowned", it is UNKNOWN):
    owner_session_id     the owning session's CLAUDE_CODE_SESSION_ID
    owner_session_name   that session's harness NAME          (may be absent — see below)
    owner_pid            that session's `claude` pid          (may be absent)
    owner_proc_start     /proc/<pid>/stat field 22 for it     (may be absent)
    owner_host           /etc/machine-id of the pid's host    (may be absent)
    owner_recorded_at    epoch of the claim  (older than this host's boot => the owner is gone)
    owner_prev_session_id / owner_takeover_at   written on `--takeover` only

`owner_session_name` is DELIVERY METADATA, never identity: `owner_session_id` alone decides who
owns a sweep, and nothing in the claim/takeover/liveness ladder reads the name. It exists because
`ListAgents` lists live sessions by NAME plus a short ref that is NOT derived from the session id,
so a message addressed by id can never be matched against its output. The name is best-effort (the
sessions registry is incomplete) and mutable (a session can be renamed, and names do not survive a
restart), so every reader must treat a missing or stale name as "not addressable" and fall back.

Who is RUNNING right now is a DIFFERENT fact: the clock (the sweep's supervisor) and a live
`checkin.running` pid are transient processes, never a claim. The recorded owner outlives all of
them — it is the address a check-in's note is delivered to.

Liveness is THREE-VALUED (True / False / None) and its default is None, because:
  * ~/.claude/sessions/*.json is incomplete — a live `claude --resume` can have no entry, so
    "no session file" never proves death (that inference once declared a live owner dead);
  * $HOME is NFS-shared across hosts while sweep dirs are host-local, so a pid from another
    machine-id must never be probed against this machine's /proc.
Two readings yield False, both of them positive proof rather than absence of evidence: registry
entries for the session, all on this host, none of whose pid+procStart still match, and a claim this
machine recorded before it last booted
(no process outlives a reboot — `claimed_before_boot`).

Stdlib only, no import of any skill module: the hooks and the whole runner stack depend on this
file, so it may not depend back on any of them.

CLI (the documented backfill tool — each owning session runs its own claim, never a check-in):
    python3 sweep_owner.py --sweep-dir DIR --show       # owner, liveness, verdict for this session
    python3 sweep_owner.py --sweep-dir DIR --claim      # record this session as owner
    python3 sweep_owner.py --sweep-dir DIR --takeover   # claim a sweep another session owns
    ... --claim --session-name NAME                     # supply the name the registry does not carry
"""

from __future__ import annotations

import fcntl
import json
import os
import sys
import time

# rx.paths owns where the harness's session registry lives; the rx package sits beside this file.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from rx import paths  # noqa: E402

SESSION_SCAN_CAP = 500  # bound the sessions-registry walk; the real dir holds a handful of files
PROC_SCAN_CAP = 4096  # bound the /proc environ corroboration walk
LOCK_WAIT_SECS = 10  # give up on tick.lock rather than stall a claiming session behind a long pass


def _machine_id() -> str:
    """This host's /etc/machine-id, or "" when it cannot be read (then no pid probe is trusted)."""
    try:
        with open("/etc/machine-id") as f:
            return f.read().strip()
    except OSError:
        return ""


LOCAL_MACHINE_ID = _machine_id()


def sessions_dir() -> str:
    """The harness's session registry. CLAUDE_HOOKS_SESSIONS_DIR is the test seam."""
    return os.environ.get("CLAUDE_HOOKS_SESSIONS_DIR") or paths.SESSIONS_DIR


def headless() -> bool:
    """Is this run a headless check-in? Its wrappers export exactly one of these markers.

    A check-in can never own anything: its environment is scrubbed of the session markers
    (`rx.common.CHECKIN_DROP_*`), and it exists to answer events for a sweep someone else owns.
    """
    return bool(os.environ.get("RX_LOCAL_CHECKIN") or os.environ.get("RX_SLURM_CHECKIN"))


def read_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def proc_start(pid) -> int | None:
    """/proc/<pid>/stat field 22 (starttime in clock ticks), or None when the process is gone.

    comm (field 2) may contain spaces and parentheses, so the fields are counted from after the
    LAST ')': field 3 is then index 0, and field 22 is index 19. This is the same number the
    harness records as `procStart` in ~/.claude/sessions/*.json (verified on both machines).
    """
    try:
        with open(f"/proc/{int(pid)}/stat") as f:
            stat = f.read()
        return int(stat.rsplit(")", 1)[1].split()[19])
    except (OSError, IndexError, TypeError, ValueError):
        return None


def proc_argv(pid) -> list | None:
    """/proc/<pid>/cmdline as an argv list, or None when the process is gone/unreadable."""
    try:
        with open(f"/proc/{int(pid)}/cmdline", "rb") as f:
            raw = f.read()
    except (OSError, TypeError, ValueError):
        return None
    return [part.decode("utf-8", "replace") for part in raw.split(b"\0") if part]


def _pid(value) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _same_start(actual, recorded) -> bool:
    """procStart equality across the two spellings on disk: int (ours) and str (the harness's)."""
    if actual is None or recorded is None:
        return False
    return str(actual) == str(recorded)


def _blank_session() -> dict:
    return {"session_id": None, "pid": None, "proc_start": None, "host": None, "name": None}


def session_name(session_id: str):
    """The harness NAME of `session_id` (~/.claude/sessions/*.json `name`), or None.

    Best-effort by contract, both ways round: the registry is incomplete, so None never means
    "unnamed", and a name that IS found can go stale the moment the session is renamed or restarted.
    Callers use it to address a message and must have a fallback for None.
    """
    entries = session_entries(session_id)
    name = entries[0].get("name") if entries else None
    return name.strip() if isinstance(name, str) and name.strip() else None


def current_session(override=None, *, name=None) -> dict:
    """{session_id, pid, proc_start, host, name} for the session running this process.

    All-None when there is nothing to claim with: a headless check-in (marker exported by its
    wrapper), a scrubbed environment, or an explicit override of "none" (register unowned).
    `override` names a session id directly — the pid is then only recorded when the override
    names THIS process's session, since a pid means nothing beside a foreign session id. The
    name is looked up FROM the session id, so it is right for an override too; `name` supplies
    it for a caller that knows it when the registry does not carry one.
    """
    if override is not None:
        session_id = str(override).strip()
        if not session_id or session_id.lower() == "none":
            return _blank_session()
    else:
        if headless():
            return _blank_session()
        session_id = os.environ.get("CLAUDE_CODE_SESSION_ID") or ""
        if not session_id:
            return _blank_session()
    pid = None
    if session_id == (os.environ.get("CLAUDE_CODE_SESSION_ID") or ""):
        try:
            pid = _pid(int(os.environ.get("CLAUDE_PID") or 0))
        except ValueError:
            pid = None
    return {
        "session_id": session_id,
        "pid": pid,
        "proc_start": proc_start(pid) if pid else None,
        "host": LOCAL_MACHINE_ID or None,
        "name": (str(name).strip() or None) if name else session_name(session_id),
    }


# ---------------------------------------------------------------- reading the claim


def owner_from(doc) -> dict:
    """The owner record out of an ALREADY-READ pointer.json / manifest.json. Pure, no I/O.

    Absent fields read as None — an old sweep predating the contract is UNKNOWN-owner, not unowned.
    """
    doc = doc if isinstance(doc, dict) else {}
    return {
        "session_id": doc.get("owner_session_id") or None,
        "name": doc.get("owner_session_name") or None,
        "pid": _pid(doc.get("owner_pid")),
        "proc_start": doc.get("owner_proc_start"),
        "host": doc.get("owner_host") or None,
        "recorded_at": doc.get("owner_recorded_at"),
    }


def owner_file(sweep_dir: str):
    """(path, mode) of the file carrying the claim: pointer.json (slurm) or manifest.json (local)."""
    sweep_dir = os.path.abspath(sweep_dir)
    pointer = os.path.join(sweep_dir, "pointer.json")
    if os.path.isfile(pointer):
        return pointer, "slurm"
    manifest = os.path.join(sweep_dir, "manifest.json")
    if os.path.isfile(manifest):
        return manifest, "local"
    return None, None


def read_owner(sweep_dir: str) -> dict:
    """The owner record for a sweep dir of either kind. All-None when there is no readable file."""
    path, _mode = owner_file(sweep_dir)
    return owner_from(read_json(path) if path else None)


# ---------------------------------------------------------------- liveness


def session_entries(session_id: str) -> list:
    """Every ~/.claude/sessions/*.json entry for `session_id`, newest file (mtime) first. The registry is
    INCOMPLETE, and it can hold more than one file for one id: a process that crashed leaves its
    `<pid>.json` behind, and the session resumed under the same id writes a second one."""
    if not session_id:
        return []
    try:
        names = sorted(os.listdir(sessions_dir()))
    except OSError:
        return []
    found = []
    for name in names[:SESSION_SCAN_CAP]:
        if not name.endswith(".json"):
            continue
        path = os.path.join(sessions_dir(), name)
        entry = read_json(path)
        if isinstance(entry, dict) and entry.get("sessionId") == session_id:
            try:
                found.append((os.path.getmtime(path), entry))
            except OSError:
                continue
    found.sort(key=lambda pair: pair[0], reverse=True)
    return [entry for _mtime, entry in found]


def _entry_alive(entry):
    """One registry entry's verdict: None for an entry that does not name this host in `pidDomain` (the
    home directory is shared between hosts, so its pid may be another machine's) or has no pid+procStart,
    else whether that pid still runs with the recorded start time."""
    domain = entry.get("pidDomain")
    if not LOCAL_MACHINE_ID or not (isinstance(domain, str) and LOCAL_MACHINE_ID in domain):
        return None
    entry_pid = _pid(entry.get("pid"))
    if entry_pid and entry.get("procStart") is not None:
        return _same_start(proc_start(entry_pid), entry.get("procStart"))
    return None


def _environ_has_session(pid, session_id: str) -> bool:
    try:
        with open(f"/proc/{int(pid)}/environ", "rb") as f:
            raw = f.read()
    except (OSError, TypeError, ValueError):
        return False
    return f"CLAUDE_CODE_SESSION_ID={session_id}".encode() in raw.split(b"\0")


def _environ_scan(session_id: str) -> bool:
    """POSITIVE-ONLY corroboration: some own-uid process still carries this session's id.

    A live `claude` parent has NO CLAUDE_* in its own environ — only the tool children it spawns
    do — so absence proves nothing and this only ever returns True.
    """
    try:
        pids = [int(name) for name in os.listdir("/proc") if name.isdigit()]
    except OSError:
        return False
    uid = os.getuid()
    for pid in pids[:PROC_SCAN_CAP]:
        try:
            if os.stat(f"/proc/{pid}").st_uid != uid:
                continue
        except OSError:
            continue
        if _environ_has_session(pid, session_id):
            return True
    return False


def boot_time():
    """This machine's last boot as an epoch second (`btime` in /proc/stat), or None when unreadable.

    None on anything without that line (a container, another kernel) and on a zero/absurd value, so
    the pre-boot rung simply does not fire there — the safe direction, since that rung is the only
    one that can turn an unknowable owner into a provably dead one.
    """
    try:
        with open("/proc/stat") as f:
            for line in f:
                if line.startswith("btime "):
                    value = int(line.split()[1])
                    return value if value > 0 else None
    except (OSError, IndexError, ValueError):
        return None
    return None


def claimed_before_boot(owner) -> bool:
    """Was this claim recorded ON THIS MACHINE before this machine last booted?

    A claim addresses a PROCESS, and no process survives a reboot — so a claim older than `btime` is
    a dead owner however unconfirmable it looks. That is the case the sessions registry cannot settle
    after a laptop reboot: the entry vanished with the machine, so nothing proves death, and a
    resident session sits waiting for notes from an owner that cannot exist.

    Every arm is deliberately conservative:
      * `host` must be THIS machine's id. $HOME may be shared with other machines, so a claim carrying
        no host at all could have been recorded on any of them and stays unknowable.
      * `recorded_at` must be a positive epoch int: 0/absent means the field was never recorded (an
        old sweep, or a fixture), not that the claim predates everything.
      * a claim recorded in the FUTURE is a clock that moved, not a fact about boot order.
      * no readable btime -> the rung does not fire.
    """
    owner = owner or {}
    host = owner.get("host")
    if not host or not LOCAL_MACHINE_ID or host != LOCAL_MACHINE_ID:
        return False
    recorded = owner.get("recorded_at")
    if isinstance(recorded, bool) or not isinstance(recorded, (int, float)):
        return False
    btime = boot_time()
    if btime is None or recorded <= 0 or recorded > time.time():
        return False
    return recorded < btime


def owner_alive(owner, *, scan: bool = True):
    """True (live) / False (provably gone) / None (unknowable) for a recorded owner.

    The ladder, first hit wins:
      1. no recorded session id            -> None   (nothing to test)
      2. owner_host is another machine-id  -> None   ($HOME is NFS-shared; never probe a foreign pid)
      3. claimed on THIS host before this host's last boot -> False   (`claimed_before_boot`)
      4. pid + procStart still match and argv[0] is `claude`               -> True
      5. sessions-registry entries for the id (there can be several): any whose pid+procStart match
         -> True; else any whose pidDomain does not name this host (or without pid+procStart) -> None; else all gone or
         mismatched -> False
      6. own-uid /proc environ still carries the session id -> True (positive-only corroboration)
      7. otherwise                         -> None   (unconfirmable, which is NOT dead)
    Rungs 3 and 5 are the only two that return False, and they answer different questions: 5 says
    the registry still describes a process that is gone, 3 says no process from that era is left.
    `scan=False` (or SWEEP_OWNER_NO_SCAN=1) skips step 6 — active_sweeps() reads every sweep and
    must not walk /proc per sweep.
    """
    owner = owner or {}
    session_id = owner.get("session_id")
    if not session_id:
        return None
    host = owner.get("host")
    if host and host != LOCAL_MACHINE_ID:
        return None
    if claimed_before_boot(owner):
        return False
    pid = _pid(owner.get("pid"))
    if pid and owner.get("proc_start") is not None and _same_start(proc_start(pid), owner["proc_start"]):
        argv = proc_argv(pid)
        if argv and os.path.basename(argv[0]) == "claude":
            return True
    verdicts = [_entry_alive(entry) for entry in session_entries(session_id)]
    if verdicts:
        # One live entry settles it; a stale file left by a crashed process beside it proves nothing.
        if True in verdicts:
            return True
        return None if None in verdicts else False
    if scan and not os.environ.get("SWEEP_OWNER_NO_SCAN") and _environ_scan(session_id):
        return True
    return None


def with_liveness(owner, *, scan: bool = True) -> dict:
    """A copy of `owner` carrying its `alive` verdict — what `explain()` expects to be given."""
    owner = dict(owner or {})
    owner["alive"] = owner_alive(owner, scan=scan)
    return owner


# ---------------------------------------------------------------- the verdict


def explain(owner, me):
    """(verdict, reason) for one sweep. PURE — `owner['alive']` is given.

    verdict is one of:
      own      this session is the recorded owner: triage, push, arm freely.
      foreign  someone else's sweep, or the claim cannot be settled: report events, never triage.
      claim    nobody owns it: arming records the claim.

    An UNCONFIRMABLE owner reads `foreign`, never `claim`. That asymmetry is the whole fix: the
    sessions registry is incomplete, so treating "cannot prove alive" as "dead" hands a live
    session's sweep to a second responder.
    """
    owner = owner or {}
    me = me or {}
    if not owner.get("session_id"):
        return "claim", "no owner recorded"
    if not me.get("session_id"):
        return "foreign", "this run has no session id of its own"
    if owner["session_id"] == me["session_id"]:
        return "own", "the recorded owner is this session"
    alive = owner.get("alive")
    if alive is True:
        return "foreign", "the owner session is live"
    if alive is False:
        return "claim", "the owner session is gone and nothing is watching"
    return "foreign", "the owner session could not be confirmed alive or dead"


# ---------------------------------------------------------------- the claim (the ONLY writer)


def _write_json(path: str, obj, indent: int) -> None:
    # A temp name unique per writer (pid plus a random suffix): pointer.json has writers that share no
    # lock, and a shared temp name lets one truncate the other's file mid-write. `.tmp` is skipped by
    # every directory scan in the stack.
    tmp = f"{path}.{os.getpid()}.{os.urandom(3).hex()}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=indent)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


UNNAMED_WARNING = (
    "warning: no session name recorded for this claim, so a check-in has no address to send its "
    "notes to and every note is only written to the sweep's checkins/ dir. Name the session (start it with "
    "--name, or /rename), then re-run `sweep_owner.py --sweep-dir DIR --claim` on each sweep it owns."
)


def claim_fields(session: dict, takeover_from=None) -> dict:
    """The owner_* keys for a claim by `session`, ready to merge into a pointer/manifest.

    `owner_session_name` is written on EVERY claim, null included: a claim is merged over whatever
    the file already held, so writing it unconditionally is what stops a takeover from leaving the
    previous owner's name behind as this owner's delivery address.

    A null name is recorded and WARNED about, never refused: the claim itself is what stops a second
    responder, and it is the delivery — not the ownership — that a nameless session loses. This is
    the one place both runners' claims pass through (`claim()` for the CLI, `rx.py register`
    directly), so the warning is written once.
    """
    fields = {
        "owner_session_id": session.get("session_id"),
        "owner_session_name": session.get("name") or None,
        "owner_pid": session.get("pid"),
        "owner_proc_start": session.get("proc_start"),
        "owner_host": session.get("host"),
        "owner_recorded_at": int(time.time()),
    }
    if takeover_from:
        fields["owner_prev_session_id"] = takeover_from
        fields["owner_takeover_at"] = fields["owner_recorded_at"]
    if not fields["owner_session_name"]:
        print(UNNAMED_WARNING, file=sys.stderr)
    return fields


def _keep_known_pid(doc: dict, fields: dict) -> None:
    """A re-claim by the recorded owner that knows no pid of its own (a hook process without CLAUDE_PID, or
    with another session's id in its environment) keeps the stored pid and procStart: nulling them would
    drop the pid rung of `owner_alive` for a session that has not changed."""
    if fields["owner_pid"] is None and doc.get("owner_session_id") == fields["owner_session_id"]:
        fields["owner_pid"] = doc.get("owner_pid")
        fields["owner_proc_start"] = doc.get("owner_proc_start")


def claim(sweep_dir: str, session: dict, *, takeover_from=None, lock_wait=LOCK_WAIT_SECS):
    """Record `session` as the owner of `sweep_dir`. THE ONLY WRITER of the owner_* fields.

    Returns (fields, reason): fields is the dict written, or None with a reason when refused.

    `lock_wait` bounds the wait for the local `tick.lock` (the slurm path takes no lock). The default
    is the CLI's: a session recording its own claim can afford ten seconds. A caller on a latency
    path — the Stop hook's name refresh — passes a smaller number and treats a busy lock as "not
    this time", since the next Stop is a free retry.

    slurm: read-modify-write of pointer.json through a tmp file + os.replace, the discipline every
    other writer of that file uses (`rx.backends.slurm.atomic_write_json`).
    local: the same five keys at the TOP LEVEL of manifest.json, under an exclusive flock on
    <logdir>/tick.lock — this is the first taker of that lock outside the local advance pass, and it
    holds it for the milliseconds of one read-modify-write. `rx.backends.local.edit_manifest`
    documents the same rule: a manifest pass is a read-modify-write, so writers must not overlap.
    Nothing under experiments[]
    is read or touched.
    """
    session = session or {}
    if headless():
        return None, "a headless check-in never claims a sweep"
    if not session.get("session_id"):
        return None, "no session id to claim with"
    path, mode = owner_file(sweep_dir)
    if not path:
        return None, f"no pointer.json or manifest.json in {os.path.abspath(sweep_dir)}"
    fields = claim_fields(session, takeover_from)
    if mode == "slurm":
        doc = read_json(path)
        if not isinstance(doc, dict):
            return None, f"{path} is unreadable — refusing to overwrite it"
        _keep_known_pid(doc, fields)
        doc.update(fields)
        _write_json(path, doc, indent=1)
        return fields, "pointer.json"
    lock_path = os.path.join(os.path.dirname(path), "tick.lock")
    with open(lock_path, "w") as lock:
        # Bounded, never blocking: a tick pass holds this lock for as long as its launch waits take,
        # and the caller here is a session recording its own claim from the CLI. An unrecorded claim
        # is recoverable; a session wedged behind someone else's pass is not.
        deadline = time.time() + float(lock_wait)
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.time() >= deadline:
                    return None, f"tick.lock held by a pass for {int(lock_wait)}s — claim not recorded"
                time.sleep(0.1)
        doc = read_json(path)
        if not isinstance(doc, dict):
            return None, f"{path} is unreadable — refusing to overwrite it"
        _keep_known_pid(doc, fields)
        doc.update(fields)
        _write_json(path, doc, indent=2)
    return fields, "manifest.json"


# ---------------------------------------------------------------- CLI


def main(argv) -> int:
    sweep_dir, action, name = None, "show", None
    args = list(argv)
    while args:
        arg = args.pop(0)
        if arg == "--sweep-dir" and args:
            sweep_dir = args.pop(0)
        elif arg == "--session-name" and args:
            name = args.pop(0)
        elif arg in ("--claim", "--takeover", "--show"):
            action = arg[2:]
        elif arg in ("-h", "--help"):
            print("usage: sweep_owner.py --sweep-dir DIR [--show | --claim | --takeover] [--session-name NAME]")
            return 0
        else:
            print(f"sweep_owner.py: unknown arg: {arg}", file=sys.stderr)
            return 2
    if not sweep_dir:
        print("sweep_owner.py: --sweep-dir is required", file=sys.stderr)
        return 2
    owner = with_liveness(read_owner(sweep_dir))
    me = current_session(name=name)
    state, reason = explain(owner, me)
    if action == "show":
        alive = {True: "yes", False: "no", None: "unknown"}[owner["alive"]]
        print(
            f"owner={owner['session_id'] or 'none'} name={owner['name'] or 'none'} alive={alive} "
            f"host={owner['host'] or 'unknown'} me={me['session_id'] or 'none'} verdict={state} ({reason})"
        )
        return 0
    if action == "claim" and state == "foreign":
        print(f"refused — {reason}. Re-run with --takeover only if the user says this sweep is now yours.")
        return 3
    written, detail = claim(sweep_dir, me, takeover_from=owner["session_id"] if action == "takeover" else None)
    if written is None:
        print(f"refused — {detail}")
        return 3
    print(
        f"owner recorded in {detail}: {written['owner_session_id']}"
        + (f" (was {owner['session_id']})" if action == "takeover" and owner["session_id"] else "")
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
