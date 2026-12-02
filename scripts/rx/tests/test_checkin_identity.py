"""A check-in is known by its process ancestry, not only by its own environment (`supervisor.checkin_caller`).

Every case here starts real child processes: a fake check-in parent whose environment carries the marker, and
below it a program that runs `rx.py` with an environment of its own (PATH and the state seams, no marker).
The refused verb is `checkin --disable` on a temp local sweep: it refuses before it touches anything.
"""

import contextlib
import io
import json
import os
import signal
import subprocess
import sys
import textwrap
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from rx import checkin, cli, supervisor
from rx.tests import support

SCRIPTS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RX_PY = os.path.join(SCRIPTS, "rx.py")
HAS_PROC = os.path.exists("/proc/self/environ")
SEAMS = ("PATH", "RX_STATE_DIR", "RX_REGISTRY", "SWEEP_OWNER_NO_SCAN", "RX_TEST_SEAMS", "RX_TEST_SEAMS_QUIET")

# The fake check-in's child: run `rx.py checkin --disable` on the sweep argv[1] with a rebuilt environment (no
# marker), directly (`direct`) or after fork, setsid, fork (`fork`), and write [rc, stderr, stdout] to argv[3].
# In `fork` mode this program is a subreaper itself, standing in for `claude`.
CHILD = textwrap.dedent(
    """
    import ctypes, json, os, subprocess, sys, time
    sweep, mode, out, rx_py = sys.argv[1:5]
    seams = sys.argv[5:]
    env = {k: os.environ[k] for k in seams if k in os.environ}
    argv = [sys.executable, rx_py, "checkin", "--sweep-dir", sweep, "--disable"]
    def run():
        proc = subprocess.run(argv, env=env, capture_output=True, text=True)
        with open(out + ".tmp", "w") as f:
            json.dump([proc.returncode, proc.stderr, proc.stdout], f)
        os.rename(out + ".tmp", out)
    if mode == "direct":
        run()
    else:
        ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0)
        if os.fork() == 0:
            os.setsid()
            if os.fork() == 0:
                run()
                os._exit(0)
            os._exit(0)
        deadline = time.time() + 60
        while not os.path.exists(out) and time.time() < deadline:
            time.sleep(0.05)
    """
)

# What a descendant reports about itself: its own environment has no marker.
PROBE = (
    "import json, sys; sys.path.insert(0, sys.argv[1]); from rx import supervisor; "
    "print(json.dumps([supervisor.headless(), supervisor.checkin_caller(), supervisor.caller_binding()]))"
)
# The middle process: run PROBE with an environment that has no marker.
MIDDLE = (
    "import os, subprocess, sys; "
    "env = {k: os.environ[k] for k in sys.argv[3:] if k in os.environ}; "
    "sys.stdout.write(subprocess.run([sys.executable, '-c', sys.argv[1], sys.argv[2]], env=env, "
    "capture_output=True, text=True).stdout)"
)


class IdentityCase(support.SweepCase):
    def setUp(self):
        super().setUp()
        self.sweep_dir = self.sweep([support.entry("exp_001", "x.log", "t", "true")], checkin={"enabled": True})
        self.out = os.path.join(self.tmp.name, "child.json")

    def parent_env(self, marker=None, value=None):
        env = {k: os.environ[k] for k in SEAMS if k in os.environ}
        if marker:
            env[marker] = value
        return env

    def run_child(self, sweep, mode, marker=None, value=None):
        """Start the fake check-in parent; return [rc, stderr, stdout] of the `rx.py` its child ran."""
        if os.path.exists(self.out):
            os.remove(self.out)
        subprocess.run(
            [sys.executable, "-c", CHILD, sweep, mode, self.out, RX_PY, *SEAMS],
            env=self.parent_env(marker, value),
            check=True,
            timeout=90,
        )
        with open(self.out) as f:
            return json.load(f)

    def enabled(self, sweep_dir=None):
        return self.manifest_of(sweep_dir or self.sweep_dir)["checkin"]["enabled"]


@unittest.skipUnless(HAS_PROC, "needs /proc (Linux) to read the ancestors' environments")
class AncestryTests(IdentityCase):
    def test_rebuilt_environment_below_a_marked_parent_is_refused(self):
        """1. The marker is in the parent only; the child runs `rx.py` with an environment of its own: refused."""
        rc, err, _ = self.run_child(self.sweep_dir, "direct", "RX_LOCAL_CHECKIN", os.path.realpath(self.sweep_dir))
        self.assertEqual((2, cli.HEADLESS_CHECKIN_SWITCH_REFUSAL + "\n"), (rc, err))
        self.assertTrue(self.enabled(), "nothing moved")

    def test_double_fork_below_a_subreaper_is_refused(self):
        """2. fork, setsid, fork under a parent that is a subreaper and carries the marker: still below it."""
        rc, err, _ = self.run_child(self.sweep_dir, "fork", "RX_LOCAL_CHECKIN", os.path.realpath(self.sweep_dir))
        self.assertEqual((2, cli.HEADLESS_CHECKIN_SWITCH_REFUSAL + "\n"), (rc, err))
        self.assertTrue(self.enabled())

    def test_no_marker_anywhere_is_allowed(self):
        """3. The same programs with no marker in the ancestry run the verb."""
        for mode in ("direct", "fork"):
            rc, err, out = self.run_child(self.sweep_dir, mode)
            self.assertEqual((0, ""), (rc, err), (mode, out))
            self.assertFalse(self.enabled(), mode)
            manifest = self.manifest_of(self.sweep_dir)
            manifest["checkin"]["enabled"] = True
            support.write_json(os.path.join(self.sweep_dir, "manifest.json"), manifest)

    def test_ancestor_marker_alone_makes_a_caller_but_not_headless(self):
        """4. The restarted-supervisor case: the process's own environment has no marker, an ancestor's has."""
        value = os.path.realpath(self.sweep_dir)
        for marker in ("RX_LOCAL_CHECKIN", "RX_SLURM_CHECKIN"):
            proc = subprocess.run(
                [sys.executable, "-c", MIDDLE, PROBE, SCRIPTS, *SEAMS],
                env=self.parent_env(marker, value),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual([False, True, value], json.loads(proc.stdout), marker)
        proc = subprocess.run(  # no marker anywhere: neither
            [sys.executable, "-c", PROBE, SCRIPTS], env=self.parent_env(), capture_output=True, text=True, check=True
        )
        self.assertEqual([False, False, None], json.loads(proc.stdout))
        proc = subprocess.run(  # a bare marker in the own environment: a caller, bound to nothing
            [sys.executable, "-c", PROBE, SCRIPTS],
            env=self.parent_env("RX_LOCAL_CHECKIN", "1"),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual([True, True, None], json.loads(proc.stdout))

    def test_binding_from_an_ancestor_keeps_a_check_in_on_its_sweep(self):
        """5. The ancestor's absolute value binds the sweep; another `--sweep-dir` is refused."""
        other = self.sweep([support.entry("exp_001", "x.log", "t", "true")], name="other", checkin={"enabled": True})
        bound = os.path.realpath(self.sweep_dir)
        rc, err, _ = self.run_child(other, "direct", "RX_LOCAL_CHECKIN", bound)
        self.assertEqual((2, cli.HEADLESS_OTHER_SWEEP_REFUSAL.format(given=other, bound=bound) + "\n"), (rc, err))
        self.assertTrue(self.enabled(other))


class SubreaperTests(support.SweepCase):
    def test_run_claude_makes_its_child_a_subreaper(self):
        """6. The child `run_claude` spawns reports PR_GET_CHILD_SUBREAPER (37) = 1; a plain child reports 0."""
        if not sys.platform.startswith("linux"):
            self.skipTest("prctl child subreaper is Linux-only")
        fake = os.path.join(self.tmp.name, "claude")
        with open(fake, "w") as f:
            f.write(
                f"#!{sys.executable}\nimport ctypes\nflag = ctypes.c_int(-1)\n"
                "ctypes.CDLL(None).prctl(37, ctypes.byref(flag), 0, 0, 0)\nprint(flag.value)\n"
            )
        os.chmod(fake, 0o755)
        limits = {"max_turns": 1, "timeout_secs": 30, "term_grace_secs": 5}
        rc, out, note = checkin.run_claude(
            fake, "p", limits, "m", "n", os.path.join(self.tmp.name, "s.json"), self.tmp.name, dict(os.environ),
            os.path.join(self.tmp.name, "err"),
        )  # fmt: skip
        self.assertEqual((0, "1\n", ""), (rc, out, note))
        plain = subprocess.run([fake], capture_output=True, text=True, check=True).stdout
        self.assertEqual("0\n", plain, "the attribute comes from run_claude, not from this test process")

    def test_without_libc_the_preexec_is_skipped(self):
        with mock.patch("ctypes.CDLL", side_effect=OSError("no libc")):
            self.assertIsNone(checkin._subreaper_preexec())


class CacheTests(unittest.TestCase):
    def test_ancestors_are_scanned_once_and_the_own_environment_every_time(self):
        clean = {k: v for k, v in os.environ.items() if k not in supervisor.HEADLESS_MARKERS}
        with (
            mock.patch.object(supervisor, "_ancestry_cache", []),
            mock.patch.object(supervisor, "_scan_ancestors", return_value=(True, "/x")) as scan,
            mock.patch.dict(os.environ, clean, clear=True),
        ):
            self.assertEqual((True, "/x"), (supervisor.checkin_caller(), supervisor.caller_binding()))
            supervisor.checkin_caller()
            self.assertEqual(1, scan.call_count)
        with (
            mock.patch.object(supervisor, "_ancestry_cache", [(False, None)]),
            mock.patch.dict(os.environ, {"RX_LOCAL_CHECKIN": "/y"}),
        ):
            self.assertEqual((True, "/y"), (supervisor.checkin_caller(), supervisor.caller_binding()))


# ---------------------------------------------------------------- the walk itself, against a fake /proc


class FakeProc:
    """`tree` maps pid -> ppid; `markers` pid -> {marker: value}; `unreadable` pid -> owner uid (environ gives
    PermissionError); `vanish` pid -> number of `ppid` calls on it that report the process gone first."""

    def __init__(self, tree, markers=None, unreadable=None, vanish=None):
        self.tree, self.marked, self.unreadable = tree, markers or {}, unreadable or {}
        self.vanish = dict(vanish or {})
        self.ppid_calls = 0

    def ppid(self, pid):
        self.ppid_calls += 1
        if self.vanish.get(pid, 0) > 0:
            self.vanish[pid] -= 1
            raise ProcessLookupError(pid)
        if pid not in self.tree:
            raise ProcessLookupError(pid)
        return self.tree[pid]

    def markers(self, pid):
        if pid in self.unreadable:
            raise PermissionError(pid)
        return self.marked.get(pid, {})

    def owner(self, pid):
        return self.unreadable[pid]


def chain(n):
    """pid n is the process under test; its ancestors are n-1 ... 2, whose parent is pid 1."""
    return {pid: pid - 1 for pid in range(2, n + 1)} | {1: 0}


MARK = {"RX_LOCAL_CHECKIN": "/sweep"}
ME = os.getuid()


class WalkTests(unittest.TestCase):
    def scan(self, fake, start):
        return supervisor._scan_ancestors(fake, start)

    def test_deep_chain_is_walked_to_the_top(self):
        """7. Marker 100 hops up is found; a clean 100-hop chain without one is not a caller."""
        self.assertEqual((True, "/sweep"), self.scan(FakeProc(chain(101), {2: MARK}), 101))
        self.assertEqual((False, None), self.scan(FakeProc(chain(101)), 101))

    def test_safety_cap_counts_as_caller(self):
        """8. A chain longer than the cap, with no marker seen, is a caller (fail closed)."""
        n = supervisor._ANCESTRY_MAX_STEPS + 50
        self.assertEqual((True, None), self.scan(FakeProc(chain(n)), n))

    def test_cycle_counts_as_caller(self):
        self.assertEqual((True, None), self.scan(FakeProc({5: 4, 4: 3, 3: 4}), 5))

    def test_vanished_link_restarts_the_walk(self):
        """9. An ancestor that exits mid-scan restarts the scan; the clean second walk decides."""
        fake = FakeProc(chain(10), {2: MARK}, vanish={6: 1})
        self.assertEqual((True, "/sweep"), self.scan(fake, 10))
        fake = FakeProc(chain(10), vanish={6: 1})
        self.assertEqual((False, None), self.scan(fake, 10))

    def test_link_that_keeps_vanishing_is_a_caller(self):
        fake = FakeProc(chain(10), vanish={6: 99})
        self.assertEqual((True, None), self.scan(fake, 10))

    def test_unreadable_environ_of_own_user_is_a_caller_but_not_of_another_user(self):
        """10. Same user: fail closed. Root's or another user's: skipped. The user's session manager, whose
        parent is pid 1 and whose environ is unreadable even to its own user, is skipped too."""
        self.assertEqual((True, None), self.scan(FakeProc(chain(10), unreadable={5: ME}), 10))
        self.assertEqual((False, None), self.scan(FakeProc(chain(10), unreadable={5: ME + 1, 3: 0}), 10))
        self.assertEqual((False, None), self.scan(FakeProc(chain(10), unreadable={2: ME}), 10))
        self.assertEqual((True, "/sweep"), self.scan(FakeProc(chain(10), {7: MARK}, unreadable={5: ME + 1}), 10))


@unittest.skipUnless(HAS_PROC, "needs /proc (Linux)")
class DeepRealChainTests(unittest.TestCase):
    NEST = (
        "import subprocess, sys\n"
        "depth, root = int(sys.argv[1]), sys.argv[2]\n"
        "if depth:\n"
        "    sys.stdout.write(subprocess.run([sys.executable, '-S', '-c', open(sys.argv[3]).read(), str(depth - 1), root, sys.argv[3]],"
        " env={}, capture_output=True, text=True).stdout)\n"
        "else:\n"
        "    sys.path.insert(0, root)\n"
        "    from rx import supervisor\n"
        "    print(supervisor.checkin_caller())\n"
    )

    def run_chain(self, marker, depth):
        import tempfile

        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
            f.write(self.NEST)
        self.addCleanup(os.remove, f.name)
        env = {"RX_LOCAL_CHECKIN": "/sweep"} if marker else {}
        out = subprocess.run(
            [sys.executable, "-S", "-c", self.NEST, str(depth), SCRIPTS, f.name],
            env=env, capture_output=True, text=True, timeout=120, check=True,
        ).stdout  # fmt: skip
        return out.strip()

    def test_marker_70_processes_up_still_refuses(self):
        """11. 70 nested processes with an emptied environment below the marked one (the reviewer's 64-hop PoC)."""
        self.assertEqual("True", self.run_chain(True, 70))
        self.assertEqual("False", self.run_chain(False, 70))


@unittest.skipUnless(HAS_PROC and sys.platform.startswith("linux"), "needs /proc and prctl (Linux)")
class LeftoverTests(support.SweepCase):
    """12. Nothing below `claude` outlives `run_claude`: a double-forked sleeper is sent SIGTERM and reaped."""

    STUB = (
        "#!{py}\nimport os, signal, sys, time\n"
        "pidfile, ignore = os.environ['LEFT_PIDFILE'], os.environ.get('LEFT_IGNORE_TERM') == '1'\n"
        "if os.fork() == 0:\n"
        "    os.setsid()\n"
        "    if os.fork() == 0:\n"
        "        if ignore:\n"
        "            signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "        os.environ.clear()\n"
        "        open(pidfile + '.tmp', 'w').write(str(os.getpid())); os.rename(pidfile + '.tmp', pidfile)\n"
        "        time.sleep(60)\n"
        "    os._exit(0)\n"
        "while not os.path.exists(pidfile): time.sleep(0.02)\n"
        "print('{{}}')\n"
    )

    def run_stub(self, ignore_term, timeout_secs=30):
        fake = os.path.join(self.tmp.name, "claude")
        with open(fake, "w") as f:
            f.write(self.STUB.format(py=sys.executable))
        os.chmod(fake, 0o755)
        pidfile = os.path.join(self.tmp.name, "leftover.pid")
        env = dict(os.environ, LEFT_PIDFILE=pidfile, LEFT_IGNORE_TERM="1" if ignore_term else "0")
        limits = {"max_turns": 1, "timeout_secs": timeout_secs, "term_grace_secs": 1}
        result = checkin.run_claude(
            fake, "p", limits, "m", "n", os.path.join(self.tmp.name, "s.json"), self.tmp.name, env,
            os.path.join(self.tmp.name, "err"),
        )  # fmt: skip
        with open(pidfile) as f:
            return result, int(f.read())

    def test_sleeper_left_by_claude_is_terminated(self):
        (rc, out, note), pid = self.run_stub(False)
        self.assertEqual((0, "{}\n", ""), (rc, out, note))
        self.assertFalse(os.path.exists(f"/proc/{pid}"), "the sleeper is gone and reaped")
        self.assertEqual([], checkin.LAST_SURVIVORS)
        self.assertEqual("0\n", self.subreaper_flag(), "the runner is a subreaper only while claude runs")

    def test_survivor_of_sigterm_is_reported_not_killed(self):
        with mock.patch.object(checkin, "DESCENDANT_GRACE_SECS", 0.5), contextlib.redirect_stderr(io.StringIO()) as err:
            (rc, out, note), pid = self.run_stub(True, timeout_secs=2)  # the survivor holds stdout: a timeout
        self.assertIn(f"pid=[{pid}]", err.getvalue())
        try:
            self.assertEqual([pid], checkin.LAST_SURVIVORS)
            self.assertTrue(os.path.exists(f"/proc/{pid}"))
        finally:
            os.kill(pid, signal.SIGUSR1)  # default action: terminate (the stub does not ignore it)
            try:
                os.waitpid(pid, 0)
            except ChildProcessError:
                pass

    @staticmethod
    def subreaper_flag():
        import ctypes

        flag = ctypes.c_int(-1)
        ctypes.CDLL(None).prctl(37, ctypes.byref(flag), 0, 0, 0)
        return f"{flag.value}\n"


if __name__ == "__main__":
    unittest.main()
