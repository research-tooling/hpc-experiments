"""Fixtures shared by the local-backend and supervisor suites (not a test module: no `test_` prefix).

Every case runs in a fresh temp dir with the seams set (`RX_STATE_DIR`, `RX_REGISTRY`, the two lib.sh
tunables the bash selftest tightens) and never touches the real ~/.claude/state or a real sweep.
Worker processes a case launches carry a unique token; the cleanup TERMs whatever still matches it.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from rx import supervisor  # noqa: E402
from rx.backends import local  # noqa: E402

TOKEN_PREFIX = "rxv2test"
IDLE_S = 3  # RX_IDLE_THRESHOLD_S for every case: a dead run's log must be this idle before check.sh says dead


def loop_cmd(token: str, seconds: int = 120) -> str:
    """A worker that logs once a second (a for-loop, not a trailing sleep: bash exec-optimizes a trailing
    simple command, which drops the match token from argv)."""
    return f"bash -c 'for i in $(seq 1 {seconds}); do echo step $i; sleep 1; done' {token}"


def crash_cmd(token: str) -> str:
    return f"bash -c 'echo Traceback; echo RuntimeError: boom; exit 1' {token}"


def exit0_cmd(token: str) -> str:
    """The v1 flake's shape: crash-like noise in the log, a natural exit 0 after a short life."""
    return f"bash -c 'echo step 1; echo RuntimeError: handled and ignored; sleep 2; exit 0' {token}"


def entry(eid: str, log: str, token: str, command: str, status: str = "pending", **fields) -> dict:
    e = {
        "id": eid,
        "swept_values": {},
        "batch": 1,
        "gpu": 0,
        "log": log,
        "match_token": token,
        "command": command,
        "status": status,
        "attempts": [],
    }
    e.update(fields)
    return e


def manifest(entries: list, **top) -> dict:
    m = {
        "schema_version": 1,
        "experiment_name": "rxv2test",
        "gpus": [0],
        "max_per_gpu": 1,
        "env": {},
        "checkin": {"enabled": False},
        "experiments": entries,
    }
    m.update(top)
    return m


def write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def read_json(path: str):
    with open(path) as f:
        return json.load(f)


def read_bytes(path: str) -> bytes:
    """A file's exact bytes, with the handle closed — what a "never written" assertion compares.

    `open(p, "rb").read()` leaks the handle until GC, which is a ResourceWarning under
    `python3 -W error::ResourceWarning` and, in a case that spawns workers, a descriptor a child
    inherits.
    """
    with open(path, "rb") as f:
        return f.read()


def wait_until(predicate, timeout: float, step: float = 0.2) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return bool(predicate())


def workers_alive(token: str) -> bool:
    out = subprocess.run(["pgrep", "-f", token], capture_output=True, text=True).stdout
    return bool(out.strip())


def child_exit(proc: subprocess.Popen, timeout: float):
    """The child's exit code once it exits within `timeout`, else None (it is still running)."""
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        return None


def beat(sweep_dir: str, age_s: float, pid: int = 1, ticks: int = 1, pass_n: int = 1) -> str:
    """The ONE v2 heartbeat, aged `age_s` seconds. Both backends read this file and no other."""
    path = os.path.join(sweep_dir, "heartbeat")
    os.makedirs(sweep_dir, exist_ok=True)
    write_json(path, {"ts": time.time() - age_s, "pid": pid, "start_ticks": ticks, "pass": pass_n})
    return path


def mirror(sweep_dir: str, name: str, status: str = "running", poll_secs: int = 300, checkin=None) -> str:
    """A SLURM mirror dir in the shape v1's `register` verb wrote it: pointer.json + state.json.

    `checkin=None` leaves the block OUT — no block at all, which reads as check-ins ON.
    """
    limits = {"poll_secs": poll_secs}
    if checkin is not None:
        limits["checkin"] = checkin
    write_json(os.path.join(sweep_dir, "pointer.json"), {"sweep_name": name, "limits": limits})
    write_json(os.path.join(sweep_dir, "state.json"), {"sweep_status": status})
    return sweep_dir


# ---------------------------------------------------------------- the SLURM transport seam

STUB_CLAUDE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stub_claude.py")
# Invented cluster YAMLs (mesa, caldera, tundra, ...): every SlurmCase reads these instead of the real cluster
# files, so the suites run the same in a tree that has none.
FIXTURE_CLUSTERS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "clusters")

# v1's STUB_SSH, ported: the selftest transport. It receives the remote command as its LAST
# argument (the backend appends it after `pointer["ssh_base"]`), records it in ssh_calls, then
# dispatches on content. The transport-check probes answer like a login node would.
STUB_SSH = """#!/usr/bin/env bash
CTL="$(dirname "$0")"
cmd="${@: -1}"
printf '%s\\n' "$cmd" >> "$CTL/ssh_calls"
case "$cmd" in
  *slurm_tick.py*)  cat "$CTL/tick_out.txt"; exit "$(cat "$CTL/tick_rc")" ;;
  *"==rx-squeue=="*) [ -e "$CTL/squeue_down" ] && exit 255
                        PATH="$CTL/bin:$PATH" bash -c "$cmd"; exit $? ;;  # `remote throttle`: run for real, squeue faked
  *manifest_helper.py*requeue-verbatim*) printf '%s\\n' "$cmd" >> "$CTL/helper_calls"
                        if [ -e "$CTL/requeue_out.txt" ]; then cat "$CTL/requeue_out.txt"; exit "$(cat "$CTL/requeue_rc" 2>/dev/null || echo 0)"; fi
                        cat "$CTL/helper_out.txt"; exit "$(cat "$CTL/helper_rc" 2>/dev/null || echo 0)" ;;
  *manifest_helper.py*) printf '%s\\n' "$cmd" >> "$CTL/helper_calls"
                        for f in "$CTL"/helper_by_id/*; do [ -e "$f" ] || continue
                          case "$cmd" in *"--id $(basename "$f") "*) cat "$f"; exit 0 ;; esac; done
                        cat "$CTL/helper_out.txt"; exit "$(cat "$CTL/helper_rc" 2>/dev/null || echo 0)" ;;
  *quota.sh*)       cat "$CTL/quota_out.txt" 2>/dev/null ;;
  *"cat "*manifest.json*) cat "$CTL/manifest_out.json" ;;
  *"cat "*fix_log.json*) cat "$CTL/fixlog_out.json" 2>/dev/null || true ;;
  *"grep -m1"*"tail -c"*.err*) cat "$CTL/err_hit.txt" 2>/dev/null; printf '%s\\n' '==rx-tail=='
                        cat "$CTL/err_out.txt" 2>/dev/null || printf 'fake err tail: Killed\\n' ;;
  *"tail -c"*.err*) cat "$CTL/err_out.txt" 2>/dev/null || printf 'fake err tail: Killed\\n' ;;
  *"tail -c"*)      printf 'fake log tail: RuntimeError boom\\n' ;;
  *"tail -n"*)      printf 'remote-tail-line\\n' ;;
  "command -v "*)   printf '/usr/bin/sbatch\\n/usr/bin/squeue\\n/usr/bin/sacct\\n/usr/bin/scancel\\n/usr/bin/flock\\n/usr/bin/python3\\n/usr/bin/rsync\\n' ;;
  *squeue*)         [ -e "$CTL/squeue_down" ] && exit 255
                    if [ -e "$CTL/squeue_out.txt" ]; then cat "$CTL/squeue_out.txt"; exit 0; fi
                    printf '900001_0 exp_001 RUNNING\\n' ;;
  *cancel.sh*)      printf 'CANCELLED=900123_0\\nFAILED=\\nVERDICT=ok\\n' ;;
  "echo rx-transport-ok") echo rx-transport-ok ;;
  "exit 10")        exit 10 ;;
  "hostname -f")    echo stub-login-1.example.org ;;
  *"import yaml"*)  exit 0 ;;
  *"sys.version_info"*) echo 3.6.8 ;;
  "date +%s")       date +%s ;;
  *) exit 0 ;;
esac
"""

# A transport that never connects: every burst is rc 255.
STUB_SSH_DOWN = """#!/usr/bin/env bash
printf '%s\\n' "${@: -1}" >> "$(dirname "$0")/ssh_calls"
echo "ssh: connect to host stub port 22: No route to host" >&2
exit 255
"""

# The knobs v1's selftest ran the supervisor with: one-second polls, no breaker by accident.
FAST_KNOBS = {
    "poll_secs": 1,
    "soon_secs": 1,
    "tick_timeout_secs": 10,
    "excerpt_timeout_secs": 5,
    "crash_storm": {"count": 99, "window_secs": 600},
    "max_open_attention": 50,
    "first_wave_frac": 1.1,
}
COUNTS_TMPL = "pending={p} queued={q} running={r} crashed={c} completed={d} failed={f} escalated={e} cancelled={x}"


def counts(p=0, q=0, r=0, c=0, d=0, f=0, e=0, x=0) -> str:
    return COUNTS_TMPL.format(p=p, q=q, r=r, c=c, d=d, f=f, e=e, x=x)


def tick_line(verdict: str = "ok", **kw) -> str:
    return f"TICK {verdict} {counts(**kw)}"


def write_atomic(path: str, content: str) -> None:
    with open(path + ".tmp", "w") as f:
        f.write(content)
    os.replace(path + ".tmp", path)


def stub_ssh(ctl: str, down: bool = False) -> str:
    """Write the stub transport into `ctl` (mode 755) and seed an empty ok tick; returns its path."""
    os.makedirs(ctl, exist_ok=True)
    path = os.path.join(ctl, "stub_ssh_down.sh" if down else "stub_ssh.sh")
    with open(path, "w") as f:
        f.write(STUB_SSH_DOWN if down else STUB_SSH)
    os.chmod(path, 0o755)
    if not down:
        for name, body in (("tick_out.txt", ""), ("tick_rc", "0"), ("helper_out.txt", "RESULT=ok\n")):
            if not os.path.exists(os.path.join(ctl, name)):
                write_atomic(os.path.join(ctl, name), body)
    return path


def set_tick(ctl: str, out: str, rc: int = 0) -> None:
    """What the next remote tick prints and exits with."""
    write_atomic(os.path.join(ctl, "tick_out.txt"), out)
    write_atomic(os.path.join(ctl, "tick_rc"), str(rc))


def set_err_tail(ctl: str, text: str) -> None:
    """What `tail -c` of a `.err` path answers over the stub (empty text = an unwritten stderr file)."""
    write_atomic(os.path.join(ctl, "err_out.txt"), text)


def set_err_hit(ctl: str, line: str) -> None:
    """What the dead-GPU grep ahead of a `.err` tail answers over the stub (one line, or "" for no match)."""
    write_atomic(os.path.join(ctl, "err_hit.txt"), line)


def set_helper(ctl: str, out: str, rc: int = 0) -> None:
    """What manifest_helper.py answers over the stub (every verb; `set_requeue` overrides requeue-verbatim)."""
    write_atomic(os.path.join(ctl, "helper_out.txt"), out)
    write_atomic(os.path.join(ctl, "helper_rc"), str(rc))


def set_requeue(ctl: str, out: str, rc: int = 0) -> None:
    """What `manifest_helper.py requeue-verbatim` answers, apart from the other verbs (the auto-requeue and
    the act that follows a refused one run in the same pass)."""
    write_atomic(os.path.join(ctl, "requeue_out.txt"), out)
    write_atomic(os.path.join(ctl, "requeue_rc"), str(rc))


def lines_of(path: str) -> list:
    try:
        with open(path) as f:
            return [line for line in f.read().splitlines() if line.strip()]
    except OSError:
        return []


def slurm_mirror(sweep_dir: str, name: str, ctl: str, knobs=None, checkin=None, state=None, **pointer) -> str:
    """A v2 mirror in the shape `rx.py register` writes it, wired to the stub transport (`ssh_base`), with
    v1's fast selftest knobs merged under `limits`. `checkin=None` writes check-ins OFF (the
    fixtures whose subject is not check-ins keep them off); `state` seeds state.json."""
    from rx import common  # noqa: PLC0415 — the same indent=1 writer register uses

    limits = {**FAST_KNOBS, **(knobs or {})}
    limits["checkin"] = checkin if checkin is not None else {"enabled": False}
    doc = {
        "schema_version": 1,
        "sweep_name": name,
        "cluster": "caldera",
        "ssh_host": "stub",
        "ssh_port": 22,
        "remote_project_root": "/fake/project",
        "remote_log_dir": "/fake/project/logs/run",
        "local_project_root": None,
        "created_at": "2026-09-03T10:00:00+0200",
        "owner_session_id": None,
        "owner_session_name": None,
        "owner_pid": None,
        "owner_proc_start": None,
        "owner_host": None,
        "owner_recorded_at": 0,
        "limits": limits,
        "ssh_base": ["bash", os.path.join(ctl, "stub_ssh.sh")],
    }
    doc.update(pointer)
    for sub in ("attention/resolved", "stage/sbatch"):
        os.makedirs(os.path.join(sweep_dir, sub), exist_ok=True)
    common.atomic_write_json(os.path.join(sweep_dir, "pointer.json"), doc)
    if state is not None:
        common.atomic_write_json(os.path.join(sweep_dir, "state.json"), state)
    return sweep_dir


class SweepCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="rx-w2-")
        self.addCleanup(self.tmp.cleanup)
        self.state = os.path.join(self.tmp.name, "state")
        self.sessions = os.path.join(self.tmp.name, "sessions")
        os.makedirs(self.state)
        os.makedirs(self.sessions)
        env = mock.patch.dict(
            os.environ,
            {
                "RX_STATE_DIR": self.state,
                "RX_REGISTRY": os.path.join(self.state, "sweeps.json"),
                "RX_LAUNCH_WAIT_MAX": "5",
                "RX_IDLE_THRESHOLD_S": str(IDLE_S),
                "CLAUDE_HOOKS_SESSIONS_DIR": self.sessions,
                "SWEEP_OWNER_NO_SCAN": "1",
                "RX_TEST_SEAMS": "1",
                "RX_TEST_SEAMS_QUIET": "1",
            },
        )
        env.start()
        self.addCleanup(env.stop)
        for marker in ("RX_LOCAL_CHECKIN", "RX_SLURM_CHECKIN", "RX_FAKE_GPU_UTIL"):
            os.environ.pop(marker, None)
        self.tokens: list[str] = []
        self.addCleanup(self.kill_workers)
        self._handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGHUP)}
        self.addCleanup(self.restore_signals)

    # -- process hygiene -----------------------------------------------------

    def token(self) -> str:
        t = f"{TOKEN_PREFIX}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self.tokens.append(t)
        return t

    def kill_workers(self) -> None:
        for t in self.tokens:
            subprocess.run(["pkill", "-f", t], capture_output=True)  # TERM, never KILL

    def restore_signals(self) -> None:
        for sig, handler in self._handlers.items():
            signal.signal(sig, handler)

    def stop_supervisor(self, sweep_dir: str, proc: subprocess.Popen) -> None:
        """The cleanup for a supervisor a case started: the stop file, then SIGTERM if it is still there."""
        if proc.poll() is not None:
            return
        with open(os.path.join(sweep_dir, "supervisor.stop"), "a"):
            pass
        if child_exit(proc, 8.0) is None:
            proc.terminate()  # SIGTERM
            child_exit(proc, 8.0)

    # -- sweeps ----------------------------------------------------------------

    def sweep(self, entries: list, name: str = "sw", **top) -> str:
        sweep_dir = os.path.join(self.tmp.name, name)
        write_json(os.path.join(sweep_dir, "manifest.json"), manifest(entries, **top))
        return sweep_dir

    def load(self, sweep_dir: str):
        return local.load(sweep_dir)

    def manifest_of(self, sweep_dir: str) -> dict:
        return read_json(os.path.join(sweep_dir, "manifest.json"))

    def entries(self, sweep_dir: str) -> dict:
        return {e["id"]: e for e in self.manifest_of(sweep_dir)["experiments"]}

    def resolved(self, sweep_dir: str) -> dict:
        directory = os.path.join(sweep_dir, "attention", "resolved")
        names = sorted(os.listdir(directory)) if os.path.isdir(directory) else []
        return {name: read_json(os.path.join(directory, name)) for name in names}

    def items(self, sweep_dir: str) -> dict:
        directory = os.path.join(sweep_dir, "attention")
        if not os.path.isdir(directory):
            return {}
        out = {}
        for name in os.listdir(directory):
            if name.endswith(".json"):
                item = read_json(os.path.join(directory, name))
                out[item["id"]] = item
        return out

    def events(self, sweep_dir: str, kind: str | None = None) -> list:
        path = os.path.join(sweep_dir, "events.jsonl")
        if not os.path.isfile(path):
            return []
        with open(path) as f:
            events = [json.loads(line) for line in f if line.strip()]
        return [ev for ev in events if kind is None or ev.get("kind") == kind]

    def state_of(self, sweep_dir: str) -> dict:
        return supervisor.read_state(sweep_dir)

    def start_supervisor(self, sweep_dir: str, interval: float = 1) -> tuple[int, subprocess.Popen | None, str]:
        """`supervisor.start` in-process, so the child is this process's and waitable: (rc, Popen, output)."""
        out = io.StringIO()
        supervisor.LAST_CHILD = None
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            rc = supervisor.start(sweep_dir, interval)
        proc = supervisor.LAST_CHILD
        if proc is not None:
            self.addCleanup(self.stop_supervisor, sweep_dir, proc)
        return rc, proc, out.getvalue()


class SlurmCase(SweepCase):
    """A SweepCase with the stub transport in `self.ctl`, the stub claude as RX_CLAUDE_BIN, and the mirror
    builders. Every remote burst a case makes lands in `ssh_calls`; nothing reaches a real host."""

    def setUp(self):
        super().setUp()
        self.ctl = os.path.join(self.tmp.name, "stub")
        self.stub = stub_ssh(self.ctl)
        env = mock.patch.dict(os.environ, {"RX_CLAUDE_BIN": STUB_CLAUDE, "RX_STUB_DIR": self.ctl})
        env.start()
        self.addCleanup(env.stop)
        from rx.backends import slurm  # noqa: PLC0415

        clusters = mock.patch.object(slurm, "CLUSTERS_DIR", FIXTURE_CLUSTERS)
        clusters.start()
        self.addCleanup(clusters.stop)
        from rx import (
            checkin,  # noqa: PLC0415 — the child a final spawn detaches is reaped per case
        )

        checkin.LAST_CHILD = None
        self.addCleanup(self.reap_checkin)

    def reap_checkin(self) -> None:
        from rx import checkin  # noqa: PLC0415

        proc = checkin.LAST_CHILD
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()  # SIGTERM, never KILL
        child_exit(proc, 10)

    def mirror(self, name: str = "m1", knobs=None, checkin_block=None, state=None, **pointer) -> str:
        return slurm_mirror(os.path.join(self.tmp.name, name), name, self.ctl, knobs, checkin_block, state, **pointer)

    def tick(self, out: str, rc: int = 0) -> None:
        set_tick(self.ctl, out, rc)

    def helper(self, out: str, rc: int = 0) -> None:
        set_helper(self.ctl, out, rc)

    def err_tail(self, text: str) -> None:
        set_err_tail(self.ctl, text)

    def err_hit(self, line: str) -> None:
        set_err_hit(self.ctl, line)

    def ssh_calls(self) -> list:
        return lines_of(os.path.join(self.ctl, "ssh_calls"))

    def helper_calls(self) -> list:
        return lines_of(os.path.join(self.ctl, "helper_calls"))

    def claude_calls(self) -> list:
        return lines_of(os.path.join(self.ctl, "claude_calls"))

    def sup(self, sweep_dir: str, interval=60):
        return supervisor.Supervisor(sweep_dir, interval=interval)

    def pass_once(self, sup) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            sup.pass_once()

    def open_keys(self, sweep_dir: str) -> set:
        return set(self.items(sweep_dir))

    def fixes(self, sweep_dir: str) -> list:
        path = os.path.join(sweep_dir, "fix_log.json")
        return read_json(path) if os.path.isfile(path) else []

    def alerts(self, sweep_dir: str) -> list:
        return [ev["detail"] for ev in self.events(sweep_dir, "alert")]
