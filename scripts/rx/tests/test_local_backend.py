"""rx.backends.local: v1's advance pass, split into poll / launch / digest, with stable flag keys.

The bash selftest keeps the full v1 grammar drilled one pass at a time through the test driver
`tests/local_pass.py` (poll, launch, digest under tick.lock; `rx.py tick` refuses a local sweep, which only
its supervisor advances); these cases pin the split (poll never launches), the flag -> item derivation (keys
and excerpts are functions of the condition), the flake fix (a dead run's RX_EXIT_CODE line read once more
after a moment), the two hold shapes, the exit-0 case twenty times over, and the `rx.py tick` refusal. Every
worker is a bash loop carrying a unique token.
"""

import contextlib
import io
import os
import shutil
import subprocess
import sys
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from rx import backends, cli, common, outbox, registry, supervisor, triage  # noqa: E402
from rx.backends import ManifestUnreadable, local  # noqa: E402
from rx.tests import local_pass, support  # noqa: E402

RX_ENTRY = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "rx.py")
LOCAL_PASS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "local_pass.py")


def gpu_blind_path(tmp_dir: str) -> str:
    """A PATH carrying every tool check.sh needs and NO `nvidia-smi`: the GPU probe then abstains
    (lib.sh's `preflight` sets HAVE_NVSMI=0) and the verdict falls back to log idle on a GPU box
    exactly as it does on a GPU-less one. `preflight` decides by `command -v nvidia-smi`, so PATH is
    the only seam that reaches the probe without editing the bundled check.sh/lib.sh — the stub a
    contradictory verdict needs, in place of skipping the case wherever a GPU is present.
    """
    d = os.path.join(tmp_dir, "gpu-blind-bin")
    os.makedirs(d, exist_ok=True)
    for tool in ("bash", "ps", "awk", "date", "stat", "grep", "tail", "dirname", "timeout"):
        real = shutil.which(tool)
        if real is None:  # `timeout` is optional to check.sh; the rest are its core primitives
            if tool == "timeout":
                continue
            raise unittest.SkipTest(f"check.sh needs {tool}, which is not on PATH")
        link = os.path.join(d, tool)
        if not os.path.lexists(link):
            os.symlink(real, link)
    return d


def one_pass(manifest_path: str) -> tuple[int, str]:
    """One local pass through the test driver, in-process: (exit code, stdout)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = local_pass.main(["--manifest", manifest_path])
    return rc, out.getvalue()


class PollTests(support.SweepCase):
    def test_poll_never_launches(self):
        token = self.token()
        d = self.sweep([support.entry("exp_001", os.path.join(self.tmp.name, "a.log"), token, support.loop_cmd(token))])
        sw = self.load(d)
        calls = []
        real_sh = local.sh

        def recording_sh(cmd, cwd=None):
            calls.append(cmd)
            return real_sh(cmd, cwd)

        with mock.patch.object(local, "sh", recording_sh):
            obs = local.poll(sw)
        self.assertEqual("ok", obs.verdict)
        self.assertEqual([], obs.flags)
        self.assertEqual([], calls, "poll must not run check.sh on a pending entry, let alone launch.sh")
        e = self.entries(d)["exp_001"]
        self.assertEqual(("pending", []), (e["status"], e["attempts"]))
        self.assertIn("last_iteration_at", self.manifest_of(d))
        self.assertFalse(support.workers_alive(token))

    def test_launch_then_digest_matches_v1_grammar(self):
        token = self.token()
        log = os.path.join(self.tmp.name, "crash.log")
        d = self.sweep([support.entry("exp_001", log, token, support.crash_cmd(token))])
        sw = self.load(d)
        obs = local.poll(sw)
        self.assertEqual([], obs.flags)
        launch_flags = local.launch(sw)
        verdict, line = local.digest(sw)
        self.assertEqual("ok", verdict)
        self.assertEqual("TICK ok pending=0 running=0 crashed=1 completed=0 failed=0 escalated=0", line)
        flags = obs.flags + launch_flags
        self.assertEqual(
            "TICK attention pending=0 running=0 crashed=1 completed=0 failed=0 escalated=0",
            backends.tick_line(verdict, line, flags),
        )
        self.assertEqual([f"CRASHED=exp_001 attempt=1 reason=exit log={log}"], local.flag_lines(flags))
        flag = launch_flags[0]
        self.assertEqual(
            ("crashed", "crashed-exp_001-a1", "exp_001", "exit", 1, "error"),
            (flag.category, flag.key, flag.experiment_id, flag.reason, flag.attempt, flag.severity),
        )
        self.assertIn("RuntimeError: boom", flag.excerpt)
        e = self.entries(d)["exp_001"]
        self.assertEqual(("crashed", "exit", 1), (e["status"], e["error_type"], len(e["attempts"])))

    def test_one_pass_prints_v1_lines_and_exit_10(self):
        token = self.token()
        log = os.path.join(self.tmp.name, "crash.log")
        d = self.sweep([support.entry("exp_001", log, token, support.crash_cmd(token))])
        rc, out = one_pass(os.path.join(d, "manifest.json"))
        self.assertEqual(10, rc)
        self.assertEqual(
            [
                "TICK attention pending=0 running=0 crashed=1 completed=0 failed=0 escalated=0",
                f"CRASHED=exp_001 attempt=1 reason=exit log={log}",
            ],
            out.splitlines(),
        )
        self.assertEqual({}, self.items(d), "one pass parks nothing")
        self.assertFalse(os.path.exists(os.path.join(self.state, "sweeps.json")), "one pass registers nothing")

    def test_flag_keys_are_stable_across_polls(self):
        log = os.path.join(self.tmp.name, "oom.log")
        with open(log, "w") as f:
            f.write(
                "step 1\nCould not load symbol cuFuncGetName. Error: undefined symbol\nCUDA out of memory\nRX_EXIT_CODE=1\n"
            )
        d = self.sweep(
            [
                support.entry(
                    "exp_001",
                    log,
                    self.token(),
                    "true",
                    status="crashed",
                    error_type="oom",
                    attempts=[
                        {
                            "pid": None,
                            "gpu": 0,
                            "started": "2026-09-02T10:00:00+02:00",
                            "ended": "2026-09-02T10:01:00+02:00",
                            "status": "crashed",
                            "error_type": "oom",
                        }
                    ],
                )
            ]
        )
        sw = self.load(d)
        first = local.poll(sw).flags
        second = local.poll(sw).flags
        self.assertEqual(1, len(first))
        self.assertEqual(
            (first[0].key, first[0].excerpt, first[0].reason, first[0].attempt),
            (second[0].key, second[0].excerpt, second[0].reason, second[0].attempt),
        )
        self.assertEqual("crashed-exp_001-a1", first[0].key)
        self.assertEqual(
            "step 1\nCUDA out of memory\nRX_EXIT_CODE=1", first[0].excerpt, "BENIGN-scrubbed tail, no clock in it"
        )
        item, created = outbox.park(sw, first[0], now=1000.0)
        again, created2 = outbox.park(sw, second[0], now=2000.0)
        self.assertEqual((True, False), (created, created2))
        self.assertEqual((1000.0, 2000.0, 2), (again["changed_at"], again["last_seen"], again["count"]))

    def test_contradictory_excerpt_drops_the_volatile_idle(self):
        token = self.token()
        log = os.path.join(self.tmp.name, "fresh.log")
        with open(log, "w") as f:
            f.write("step 1\n")  # fresh log, nobody carries the token: check.sh says contradictory
        d = self.sweep([support.entry("exp_001", log, token, "true", status="running", pid=None)])
        sw = self.load(d)
        # The condition under test is the CONTRADICTORY excerpt, and only a GPU-blind check.sh reaches
        # it from a fresh log: with nvidia-smi present, PROC=gone + GPU=released is `dead` instead. So
        # hide nvidia-smi from the real check.sh rather than skip the case on a GPU box.
        with mock.patch.dict(os.environ, {"PATH": gpu_blind_path(self.tmp.name)}):
            first = local.poll(sw).flags
            second = local.poll(sw).flags
        self.assertEqual(["contradictory"], [f.category for f in first])
        self.assertEqual((first[0].key, first[0].excerpt), (second[0].key, second[0].excerpt))
        self.assertEqual("contradictory-exp_001", first[0].key)
        self.assertNotIn("LOG_IDLE_S", first[0].excerpt)
        self.assertIn("PROC=gone", first[0].excerpt)
        self.assertRegex(
            local.flag_lines(first)[0], rf'^CONTRADICTORY=exp_001 log={log} check="PROC=gone GPU=\S* LOG_IDLE_S=\d+"$'
        )
        self.assertEqual("running", self.entries(d)["exp_001"]["status"], "a contradictory entry is never finalized")

    def test_dead_marker_reread_once(self):
        token = self.token()
        log = os.path.join(self.tmp.name, "late.log")
        with open(log, "w") as f:
            # a wrapped run: without the re-read its missing exit line would finalize it `killed`
            f.write("RX_WRAPPER=1\nstep 1\nRuntimeError: handled and ignored\n")
        old = time.time() - 30
        os.utime(log, (old, old))  # idle past the floor, so check.sh says dead (the process is gone)
        d = self.sweep(
            [
                support.entry(
                    "exp_001",
                    log,
                    token,
                    "true",
                    status="running",
                    started="2026-09-02T10:00:00+02:00",
                    attempts=[
                        {"pid": None, "gpu": 0, "started": "2026-09-02T10:00:00+02:00", "ended": None, "status": "running"}
                    ],
                )
            ]
        )
        sw = self.load(d)
        real_tail = local.tail
        reads = []

        def late_marker_tail(path, n=20):
            lines = real_tail(path, n)
            reads.append(list(lines or []))
            if len(reads) == 1:  # the wrapper's marker lands right after check.sh's verdict
                with open(path, "a") as f:
                    f.write("RX_EXIT_CODE=0\n")
            return lines

        with mock.patch.object(local, "tail", late_marker_tail):
            obs = local.poll(sw)
        self.assertEqual([], obs.flags)
        self.assertEqual(2, len(reads), "the tail is read once more after the grace")
        self.assertNotIn("RX_EXIT_CODE=0", reads[0])
        self.assertIn("RX_EXIT_CODE=0", reads[1])
        e = self.entries(d)["exp_001"]
        self.assertEqual(
            ("completed", "completed", 0), (e["status"], e["attempts"][0]["status"], e["attempts"][0]["exit_code"])
        )

    def test_dead_without_marker_still_uses_the_negative_test(self):
        """A LEGACY log — written before launch.sh opened every log with RX_WRAPPER=1 — that ends without an
        exit line and without a crash marker still finalizes `completed` (the negative test)."""
        token = self.token()
        log = os.path.join(self.tmp.name, "legacy.log")
        with open(log, "w") as f:
            f.write("step 1\nstep 2\n")  # no RX_WRAPPER first line: legacy
        old = time.time() - 30
        os.utime(log, (old, old))
        d = self.sweep([support.entry("exp_001", log, token, "true", status="running")])
        sw = self.load(d)
        self.assertFalse(local.wrapped(log))
        t0 = time.time()
        obs = local.poll(sw)
        self.assertGreaterEqual(time.time() - t0, local.MARKER_GRACE_SECS)
        self.assertEqual([], obs.flags)
        self.assertEqual("completed", self.entries(d)["exp_001"]["status"])

    def dead_running(self, name: str, text: str) -> tuple[str, str]:
        """A `running` entry with one open attempt whose process is gone (nothing carries its token) and whose
        log holds `text`, idle past the floor so check.sh says dead. Returns (sweep dir, log path)."""
        token = self.token()
        log = os.path.join(self.tmp.name, f"{name}.log")
        with open(log, "w") as f:
            f.write(text)
        old = time.time() - 30
        os.utime(log, (old, old))
        started = "2026-09-02T10:00:00+02:00"
        attempt = {"pid": None, "gpu": 0, "started": started, "ended": None, "status": "running"}
        entry = support.entry("exp_001", log, token, "true", status="running", started=started, attempts=[attempt])
        return self.sweep([entry], name=name), log

    def test_wrapped_run_dead_without_exit_line_is_killed(self):
        """The wrapper opened the log and never closed it: it died with the run (a reboot, a SIGKILL of the
        process group). That is `crashed` / `killed`, never the negative test's `completed` — even with no
        crash marker in the log and after the grace re-read."""
        d, log = self.dead_running("wrapped_killed", "RX_WRAPPER=1\nstep 1\nstep 2\n")
        sw = self.load(d)
        self.assertTrue(local.wrapped(log))
        t0 = time.time()
        obs = local.poll(sw)
        self.assertGreaterEqual(time.time() - t0, local.MARKER_GRACE_SECS, "the grace re-read still happens first")
        self.assertEqual([f"CRASHED=exp_001 attempt=1 reason=killed log={log}"], local.flag_lines(obs.flags))
        e = self.entries(d)["exp_001"]
        self.assertEqual(("crashed", "killed"), (e["status"], e["error_type"]))
        self.assertEqual(
            ("crashed", "killed", None),
            (e["attempts"][0]["status"], e["attempts"][0]["error_type"], e["attempts"][0]["exit_code"]),
        )
        self.assertIn(
            "killed", [row["reason"] for row in triage.TRIAGE_LOCAL], "the triage table has a row for the reason emitted"
        )

    def test_exit_line_found_above_a_straggler_childs_output(self):
        """A child that outlived the trainer printed more than 20 lines after the wrapper's RX_EXIT_CODE line.
        The line is still found (the search window is TAIL_BYTES, not 20 lines): exit 0 completes, and a
        non-zero exit takes its reason from the lines that led up to it."""
        noise = "".join(f"child: flushing shard {i}\n" for i in range(40))
        d, _log = self.dead_running("late_child_ok", f"RX_WRAPPER=1\nstep 1\nRX_EXIT_CODE=0\n{noise}")
        obs = local.poll(self.load(d))
        e = self.entries(d)["exp_001"]
        self.assertEqual([], obs.flags)
        self.assertEqual(("completed", 0), (e["status"], e["attempts"][0]["exit_code"]))
        # `oom` can only come from the trainer's last words: read from the straggler's lines instead, a
        # non-zero exit with no crash word falls back to `exit`
        crash = "step 1\nRuntimeError: CUDA out of memory\nRX_EXIT_CODE=1\n"
        d, log = self.dead_running("late_child_crash", f"RX_WRAPPER=1\n{crash}{noise}")
        obs = local.poll(self.load(d))
        e = self.entries(d)["exp_001"]
        self.assertEqual([f"CRASHED=exp_001 attempt=1 reason=oom log={log}"], local.flag_lines(obs.flags))
        self.assertEqual(("crashed", "oom", 1), (e["status"], e["error_type"], e["attempts"][0]["exit_code"]))

    def test_run_launched_before_the_start_line_finishes_as_before(self):
        """A run launched by the old launch.sh (no RX_WRAPPER line) and still running when the new code lands
        writes RX_EXIT_CODE as before: exit 0 completes, a signal exit is `killed` — never a blanket `killed`."""
        d, _log = self.dead_running("old_wrapper_ok", "step 1\nstep 2\nRX_EXIT_CODE=0\n")
        t0 = time.time()
        obs = local.poll(self.load(d))
        self.assertLess(time.time() - t0, local.MARKER_GRACE_SECS, "the exit line is there: no grace re-read")
        e = self.entries(d)["exp_001"]
        self.assertEqual([], obs.flags)
        self.assertEqual(("completed", 0), (e["status"], e["attempts"][0]["exit_code"]))
        d, log = self.dead_running("old_wrapper_term", "step 1\nRX_EXIT_CODE=143\n")
        obs = local.poll(self.load(d))
        self.assertEqual([f"CRASHED=exp_001 attempt=1 reason=killed log={log}"], local.flag_lines(obs.flags))
        self.assertEqual(143, self.entries(d)["exp_001"]["attempts"][0]["exit_code"])

    def test_sigkilled_worker_under_a_live_wrapper_is_killed(self):
        """A worker the wrapper runs directly (no `uv run` in between) and that SIGKILL ends: bash reports
        `Killed` in the log before the wrapper's RX_EXIT_CODE=137 (the line below is from a real launch.sh
        run). That report is no crash word: the run is `killed`, which the memory-gated relaunch takes, not
        `exit`. A crash word of the run's own before it still decides the reason."""
        report = 'rx_wrap: line 1: 1007837 Killed                     "$@"\n'
        d, log = self.dead_running("sigkill_direct", f"RX_WRAPPER=1\nstep 1\n{report}RX_EXIT_CODE=137\n")
        obs = local.poll(self.load(d))
        self.assertEqual([f"CRASHED=exp_001 attempt=1 reason=killed log={log}"], local.flag_lines(obs.flags))
        self.assertEqual(137, self.entries(d)["exp_001"]["attempts"][0]["exit_code"])
        oom = "RuntimeError: CUDA out of memory\n"
        d, log = self.dead_running("sigkill_after_oom", f"RX_WRAPPER=1\n{oom}{report}RX_EXIT_CODE=137\n")
        obs = local.poll(self.load(d))
        self.assertEqual([f"CRASHED=exp_001 attempt=1 reason=oom log={log}"], local.flag_lines(obs.flags))

    def test_launch_sh_opens_the_log_and_a_sigkilled_group_is_killed(self):
        """Through the real launch.sh: the log's first line is RX_WRAPPER=1, and SIGKILL of the wrapper and its
        worker together (what a reboot or a process-group kill does) leaves no RX_EXIT_CODE line -> `killed`."""
        token = self.token()
        log = os.path.join(self.tmp.name, "group.log")
        d = self.sweep([support.entry("exp_001", log, token, support.loop_cmd(token))])
        sw = self.load(d)
        local.poll(sw)
        self.assertEqual([], local.launch(sw))
        self.assertEqual("running", self.entries(d)["exp_001"]["status"])
        with open(log) as f:
            self.assertEqual("RX_WRAPPER=1", f.readline().rstrip("\n"))
        subprocess.run(["pkill", "-KILL", "-f", token], capture_output=True)  # wrapper AND worker: both carry the token

        def dead_and_idle() -> bool:
            if support.workers_alive(token):
                subprocess.run(["pkill", "-KILL", "-f", token], capture_output=True)
                return False
            return time.time() - os.path.getmtime(log) > support.IDLE_S + 1

        self.assertTrue(support.wait_until(dead_and_idle, timeout=30, step=0.5))
        obs = local.poll(sw)
        self.assertEqual([f"CRASHED=exp_001 attempt=1 reason=killed log={log}"], local.flag_lines(obs.flags))
        with open(log) as f:
            self.assertNotIn("RX_EXIT_CODE", f.read())
        self.assertEqual(("crashed", "killed"), tuple(self.entries(d)["exp_001"][k] for k in ("status", "error_type")))

    def test_tail_is_bounded_by_bytes(self):
        """`tail` reads the log's last `max_bytes`, never the whole file; None for a missing log."""
        log = os.path.join(self.tmp.name, "big.log")
        with open(log, "w") as f:
            f.write("RX_EXIT_CODE=0\n" + "x" * 99 + "\n" + "".join(f"line {i:04d}\n" for i in range(30)))
        window = local.tail(log, None, max_bytes=100)
        self.assertEqual("line 0029", window[-1])
        self.assertLessEqual(sum(len(line) + 1 for line in window), 100)
        self.assertNotIn("RX_EXIT_CODE=0", "\n".join(window), "an exit line before the window is not read")
        self.assertEqual([f"line {i:04d}" for i in range(10, 30)], local.tail(log))
        self.assertIsNone(local.tail(os.path.join(self.tmp.name, "absent.log")))
        self.assertEqual((None, ""), local.exit_line(window))

    def test_exit_line_before_the_window_is_found_before_a_run_is_called_killed(self):
        """A wrapped run whose RX_EXIT_CODE line lies before the search window (a child printed more than the
        window after it) is finalized from that line: exit 0 completes, a non-zero exit takes its reason from
        the lines that led up to it. Without the whole-file search it would be `killed` and relaunched."""
        real_tail = local.tail
        noise = "".join(f"child: flushing shard {i}\n" for i in range(200))  # ~5 kB, far more than the window
        with (
            mock.patch.object(local, "TAIL_BYTES", 256),
            mock.patch.object(local, "tail", lambda path, n=20: real_tail(path, n, max_bytes=256)),
        ):
            d, log = self.dead_running("far_ok", f"RX_WRAPPER=1\nstep 1\nRX_EXIT_CODE=0\n{noise}")
            self.assertEqual((None, ""), local.exit_line(local.tail(log, None)), "the window holds no exit line")
            obs = local.poll(self.load(d))
            e = self.entries(d)["exp_001"]
            self.assertEqual([], obs.flags)
            self.assertEqual(("completed", 0), (e["status"], e["attempts"][0]["exit_code"]))
            crash = "step 1\nRuntimeError: CUDA out of memory\nRX_EXIT_CODE=1\n"
            d, log = self.dead_running("far_crash", f"RX_WRAPPER=1\n{crash}{noise}")
            obs = local.poll(self.load(d))
            e = self.entries(d)["exp_001"]
            self.assertEqual([f"CRASHED=exp_001 attempt=1 reason=oom log={log}"], local.flag_lines(obs.flags))
            self.assertEqual(("crashed", "oom", 1), (e["status"], e["error_type"], e["attempts"][0]["exit_code"]))
            # a wrapped log with no exit line anywhere is still `killed`
            d, log = self.dead_running("far_none", f"RX_WRAPPER=1\nstep 1\n{noise}")
            obs = local.poll(self.load(d))
            self.assertEqual([f"CRASHED=exp_001 attempt=1 reason=killed log={log}"], local.flag_lines(obs.flags))

    def test_exit_line_far_finds_a_line_on_any_window_boundary(self):
        """The backward search reads the file a window at a time. An exit line that straddles a boundary is
        still read whole, wherever the boundary falls, and the LAST line wins."""
        log = os.path.join(self.tmp.name, "straddle.log")
        with mock.patch.object(local, "TAIL_BYTES", 50):
            for lead in range(120):
                with open(log, "w") as f:
                    f.write("x" * lead + "\nRX_EXIT_CODE=3\nmiddle\nRX_EXIT_CODE=17\n" + "y" * 130 + "\n")
                self.assertEqual(17, local.exit_line_far(log)[0], f"lead={lead}")
            with open(log, "w") as f:
                f.write("step 1\nstep 2\n" * 40)
            self.assertEqual((None, ""), local.exit_line_far(log))
        self.assertEqual((None, ""), local.exit_line_far(os.path.join(self.tmp.name, "absent.log")))

    def test_crash_reason_is_linear_in_a_long_run_of_letters(self):
        """The Error-word pattern is tried once per word, not once per letter: a megabyte of letters (a base64
        blob, a minified dump) must not hold a pass for minutes. The words it finds are the same."""
        t0 = time.time()
        self.assertIsNone(local.crash_reason("x" * 1_000_000))
        self.assertLess(time.time() - t0, 10.0)
        for text in ("ValueError: bad shape", "raise my_CustomError", "jaxlib.XlaRuntimeError: x", "3ValueError"):
            self.assertEqual("exit", local.crash_reason(text), text)
        self.assertIsNone(local.crash_reason("noErrorHere and errors elsewhere"))

    def test_wrapper_lines_land_at_the_end_when_the_trainer_appends_to_its_own_log(self):
        """Through the real launch.sh: a trainer that also appends to its stdout log through a handle of its own
        (a logging FileHandler, `tee -a`) writes more than the search window. launch.sh opens the log for
        append, so the wrapper's RX_EXIT_CODE line still lands at the END of the file and the run completes."""
        token = self.token()
        log = os.path.join(self.tmp.name, "own_handle.log")
        blob = 3 * local.TAIL_BYTES // 2
        command = (
            f'bash -c \'head -c {blob} /dev/zero | tr "\\0" x >> {log}; echo >> {log}; '
            f"for i in 1 2; do sleep 1; done' {token}"
        )
        d = self.sweep([support.entry("exp_001", log, token, command)])
        sw = self.load(d)
        local.poll(sw)
        self.assertEqual([], local.launch(sw))

        def settled() -> bool:
            try:
                with open(log, "rb") as f:
                    done = b"RX_EXIT_CODE=0" in f.read()
                return done and time.time() - os.path.getmtime(log) > support.IDLE_S + 1
            except OSError:
                return False

        self.assertTrue(support.wait_until(settled, timeout=60, step=0.5), "the worker exits 0 and its log goes idle")
        self.assertGreater(os.path.getsize(log), blob)
        with open(log, "rb") as f:
            self.assertEqual(b"RX_EXIT_CODE=0", f.read().splitlines()[-1], "the exit line is the file's last line")
        obs = local.poll(sw)
        e = self.entries(d)["exp_001"]
        self.assertEqual([], obs.flags, local.flag_lines(obs.flags))
        self.assertEqual(("completed", 0), (e["status"], e["attempts"][0]["exit_code"]))

    def test_crashed_entry_reflagged_every_pass(self):
        d = self.sweep(
            [support.entry("exp_001", os.path.join(self.tmp.name, "none.log"), self.token(), "true", status="crashed")]
        )
        sw = self.load(d)
        for _ in range(2):
            obs = local.poll(sw)
            self.assertEqual(
                ["CRASHED=exp_001 attempt=0 reason=exit log=" + os.path.join(self.tmp.name, "none.log")],
                local.flag_lines(obs.flags),
            )
            self.assertEqual("", obs.flags[0].excerpt, "an unreadable log is an empty excerpt")
            self.assertEqual([], local.launch(sw))
            self.assertEqual("crashed", self.entries(d)["exp_001"]["status"])

    def test_stalled_flag_rides_volatile_fields_in_extra(self):
        token = self.token()
        log = os.path.join(self.tmp.name, "stall.log")
        cmd = f"bash -c 'echo step 1; for i in $(seq 1 120); do sleep 1; done' {token}"
        d = self.sweep([support.entry("exp_001", log, token, cmd)], stall_idle_s=2)
        sw = self.load(d)
        local.poll(sw)
        self.assertEqual([], local.launch(sw))
        self.assertEqual("running", self.entries(d)["exp_001"]["status"])
        time.sleep(4)
        obs = local.poll(sw)
        self.assertEqual(["stalled"], [f.category for f in obs.flags])
        flag = obs.flags[0]
        self.assertEqual(("stalled-exp_001-a1", "", "warning"), (flag.key, flag.excerpt, flag.severity))
        self.assertEqual({"idle", "util", "step"}, set(flag.extra))
        self.assertRegex(local.flag_lines(obs.flags)[0], rf"^STALLED=exp_001 idle=\d+ util=\S* step=\S* log={log}$")
        self.assertEqual("running", self.entries(d)["exp_001"]["status"])


class HoldTests(support.SweepCase):
    def test_first_wave_hold(self):
        token = self.token()
        log = os.path.join(self.tmp.name, "fw.log")
        entries = [support.entry(f"exp_00{i}", f"{log}.{i}", f"{token}-x{i}", "true", status="crashed") for i in range(1, 4)]
        entries.append(support.entry("exp_004", log, token, support.loop_cmd(token)))
        d = self.sweep(entries)
        sw = self.load(d)
        obs = local.poll(sw)
        lines = local.flag_lines(obs.flags)
        self.assertIn("LAUNCH_HOLD reason=first_wave 3 crashed before any completion", lines)
        hold = [f for f in obs.flags if f.category == "launch_hold"][0]
        self.assertEqual(
            ("launch_hold-first_wave", "first_wave", "3 crashed before any completion", "error"),
            (hold.key, hold.reason, hold.excerpt, hold.severity),
        )
        self.assertEqual([], local.launch(sw))
        self.assertEqual("pending", self.entries(d)["exp_004"]["status"], "first-wave hold: pending NOT launched")
        # agent triage outcome: crashed -> failed; the hold self-clears
        local.edit_manifest(sw, lambda m: [e.update(status="failed") for e in m["experiments"][:3]])
        obs = local.poll(sw)
        self.assertEqual([], obs.flags)
        self.assertEqual([], local.launch(sw))
        self.assertEqual("running", self.entries(d)["exp_004"]["status"], "first-wave hold self-clears after triage")

    def test_storm_latches_launch_hold(self):
        salt = self.token()
        entries = [
            support.entry(
                f"exp_00{i}", os.path.join(self.tmp.name, f"storm_{i}.log"), f"{salt}-{i}", f"bash -c 'exit 3' {salt}-{i}"
            )
            for i in range(1, 5)
        ]
        d = self.sweep(entries)
        sw = self.load(d)
        self.assertEqual([], local.poll(sw).flags)
        launch_flags = local.launch(sw)
        lines = local.flag_lines(launch_flags)
        self.assertEqual("LAUNCH_STORM 3 consecutive instant launch failures — halting launches this pass", lines[-1])
        self.assertEqual(3, sum(1 for line in lines if line.startswith("CRASHED=")))
        statuses = [e["status"] for e in self.manifest_of(d)["experiments"]]
        self.assertEqual(
            ["crashed", "crashed", "crashed", "pending"], statuses, "halts after 3 failures; the rest is NOT drained"
        )
        self.assertEqual("launch_storm", self.manifest_of(d)["launch_hold"]["reason"])
        storm = launch_flags[-1]
        self.assertEqual(
            ("launch_hold", "launch_hold-launch_storm", "launch_storm", "3 consecutive instant launch failures", {"storm": 3}),
            (storm.category, storm.key, storm.reason, storm.excerpt, storm.extra),
        )
        # the latched re-tick: LAUNCH_HOLD, same key and excerpt as the storm, and no new launch
        obs = local.poll(sw)
        lines = local.flag_lines(obs.flags)
        self.assertIn("LAUNCH_HOLD reason=launch_storm 3 consecutive instant launch failures", lines)
        hold = [f for f in obs.flags if f.category == "launch_hold"][0]
        self.assertEqual((storm.key, storm.excerpt), (hold.key, hold.excerpt))
        self.assertEqual([], local.launch(sw))
        self.assertEqual(
            ["crashed", "crashed", "crashed", "pending"], [e["status"] for e in self.manifest_of(d)["experiments"]]
        )
        self.assertEqual(3, sum(1 for line in lines if line.startswith("CRASHED=")), "crashed entries re-flag every pass")


class LoadTests(support.SweepCase):
    def test_manifest_unreadable_never_written(self):
        corrupt = os.path.join(self.tmp.name, "corrupt.json")
        with open(corrupt, "w") as f:
            f.write("{bad json")
        before = support.read_bytes(corrupt)
        rc, out = one_pass(corrupt)
        self.assertEqual((4, "TICK error manifest_unreadable JSONDecodeError\n"), (rc, out))
        self.assertEqual(before, support.read_bytes(corrupt))
        # the driver as a script, as the bash suite calls it, from a foreign cwd
        argv = [sys.executable, LOCAL_PASS, "--manifest", corrupt]
        proc = subprocess.run(argv, capture_output=True, text=True, cwd=self.tmp.name)
        self.assertEqual((4, "TICK error manifest_unreadable JSONDecodeError\n"), (proc.returncode, proc.stdout))
        self.assertEqual(before, support.read_bytes(corrupt))
        proc = subprocess.run(argv[:2], capture_output=True, text=True, cwd=self.tmp.name)
        self.assertEqual((2, local_pass.USAGE + "\n"), (proc.returncode, proc.stderr))
        # no gpus: exit 4, untouched (v1's fail-loud)
        nogpu = os.path.join(self.tmp.name, "nogpu.json")
        m = support.manifest([support.entry("exp_001", "x.log", "t", "true")])
        del m["gpus"]
        del m["experiments"][0]["gpu"]
        support.write_json(nogpu, m)
        before = support.read_bytes(nogpu)
        rc, out = one_pass(nogpu)
        self.assertEqual((4, "TICK error no_gpus_in_manifest\n"), (rc, out))
        self.assertEqual(before, support.read_bytes(nogpu))
        with self.assertRaises(ManifestUnreadable) as ctx:
            local.load(self.tmp.name, manifest=nogpu)
        self.assertEqual(("no_gpus_in_manifest", "no_gpus_in_manifest"), (ctx.exception.reason, ctx.exception.detail))

    def test_load_builds_the_handle(self):
        d = self.sweep(
            [support.entry("exp_001", "x.log", "t", "true")],
            checkin={"enabled": True, "model": "sonnet"},
            owner_host="host-a",
            owner_session_id="sess-1",
        )
        sw = local.load(d)
        self.assertEqual(
            (d, "local", "rxv2test", os.path.join(d, "manifest.json")), (sw.dir, sw.backend, sw.name, sw.manifest)
        )
        self.assertEqual(("sonnet", True, 1800), (sw.limits["model"], sw.limits["enabled"], sw.limits["timeout_secs"]))
        self.assertEqual(("host-a", "sess-1"), (sw.owner["host"], sw.owner["session_id"]))
        d2 = self.sweep([support.entry("exp_001", "x.log", "t", "true")], name="garbled", checkin="yes")
        self.assertFalse(local.load(d2).limits["enabled"], "a garbled checkin block reads as off")
        self.assertTrue(local.terminal(sw, "nope") is False)

    def test_edit_manifest_under_the_lock(self):
        d = self.sweep([support.entry("exp_001", "x.log", "t", "true")])
        sw = local.load(d)
        self.assertEqual("was pending", local.edit_manifest(sw, lambda m: "was " + m["experiments"][0]["status"]))
        local.edit_manifest(sw, lambda m: m["experiments"][0].update(status="failed"))
        self.assertEqual("failed", self.entries(d)["exp_001"]["status"])
        with common.lock(os.path.join(d, "tick.lock"), 0):
            with self.assertRaises(common.LockBusy):
                local.edit_manifest(sw, lambda m: None, deadline_secs=0.3)
        ok, detail = local.apply(sw, triage.Plan(decision="act", action="nope", params={"experiment_id": "exp_001"}))
        self.assertFalse(ok)
        for action in local.ACTIONS:
            self.assertIn(action, detail)
        # the pass holds tick.lock: `locked=True` edits without taking it a second time
        with common.lock(os.path.join(d, "tick.lock"), 0):
            self.assertEqual("held", local.edit_manifest(sw, lambda m: "held", locked=True))
            self.assertEqual(
                (True, "exp_001 status=escalated"),
                local.apply(
                    sw,
                    triage.Plan(decision="act", action="escalate", params={"experiment_id": "exp_001"}),
                    by="user",
                    locked=True,
                ),
            )
        self.assertEqual("escalated", self.entries(d)["exp_001"]["status"])
        self.assertEqual([sys.executable, local.RX_PY, "start", "--sweep-dir", d], local.start_argv(sw))
        self.assertIsNone(local.breakers(sw, outbox))
        self.assertEqual(os.path.join(d, "report.md"), local.report_skeleton(sw), "absent -> the skeleton is written")
        self.assertIsNone(local.report_skeleton(sw), "present -> never a second writer")

    def test_fix_log_and_report_are_never_left_half_written(self):
        """Both files are written to a temp name and renamed: a write that dies first leaves the old fix
        history whole and no `report.md` (an empty one would stop every later skeleton)."""
        d = self.sweep([support.entry("exp_001", "x.log", "t", "true")])
        sw = local.load(d)
        e = self.entries(d)["exp_001"]
        local.log_fix(d, e, "oom", "halve the batch")
        before = support.read_bytes(os.path.join(d, "fix_log.json"))
        with mock.patch.object(os, "replace", side_effect=OSError("disk gone")):
            with self.assertRaises(OSError):
                local.log_fix(d, e, "oom", "halve it again")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertIsNone(local.report_skeleton(sw))
        self.assertEqual(before, support.read_bytes(os.path.join(d, "fix_log.json")))
        self.assertFalse(os.path.exists(os.path.join(d, "report.md")))

    def test_an_unreadable_fix_log_is_kept_aside_not_emptied(self):
        d = self.sweep([support.entry("exp_001", "x.log", "t", "true")])
        path = os.path.join(d, "fix_log.json")
        with open(path, "w") as f:
            f.write('[{"experiment_id": "exp_001", "fix": "earlier"}, {"experi')  # a torn write
        local.log_fix(d, self.entries(d)["exp_001"], "oom", "halve the batch")
        kept = [name for name in os.listdir(d) if name.startswith("fix_log.json.unreadable.")]
        self.assertEqual(1, len(kept), os.listdir(d))
        with open(os.path.join(d, kept[0])) as f:
            self.assertIn('"fix": "earlier"', f.read())
        self.assertEqual(["halve the batch"], [entry["fix"] for entry in triage.read_fix_log(d)])

    def test_an_unknown_status_is_flagged_and_never_reads_as_done(self):
        """`registry` counts a status it does not know as unfinished work; the pass must agree, or the
        supervisor exits `done` over it. Flagged, so a check-in reconciles it instead of nobody."""
        d = self.sweep(
            [
                support.entry("exp_001", "x.log", "t", "true", status="completed"),
                support.entry("exp_002", "y.log", "u", "true", status="queued"),
            ]
        )
        sw = local.load(d)
        obs = local.poll(sw)
        self.assertEqual(["contradictory-exp_002"], [flag.key for flag in obs.flags])
        self.assertEqual("ok", local.digest(sw)[0])
        self.assertEqual(1, registry._local_row(d, "x")["non_terminal"])
        # and a status in the shared terminal set (`cancelled`) is finished in both readers
        local.edit_manifest(sw, lambda m: m["experiments"][1].update(status="cancelled"))
        self.assertEqual(([], "done"), (local.poll(sw).flags, local.digest(sw)[0]))
        self.assertEqual(0, registry._local_row(d, "x")["non_terminal"])


class TickVerbTests(support.SweepCase):
    """`rx.py tick` advances no local sweep: only the supervisor does. The tests' own pass runs through
    `tests/local_pass.py`, which in turn refuses a folder a supervisor has run in."""

    def call(self, fn, argv) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = fn(argv)
        return rc, out.getvalue(), err.getvalue()

    def test_tick_refuses_a_local_sweep(self):
        """Refused with and without --once, from a user session and under each headless check-in marker,
        through the real entry from inside the folder too; the manifest is never written, nothing is launched."""
        token = self.token()
        d = self.sweep([support.entry("exp_001", os.path.join(self.tmp.name, "a.log"), token, support.loop_cmd(token))])
        manifest = os.path.join(d, "manifest.json")
        before = support.read_bytes(manifest)
        refusal = cli.LOCAL_TICK_REFUSAL.format(sweep_dir=d)
        self.assertIn("a local sweep is advanced only by its supervisor", refusal)
        self.assertIn(f"`rx.py start --sweep-dir {d}`", refusal)
        self.assertIn(f"`rx.py status --refresh --sweep-dir {d}`", refusal)
        for env in [{}] + [{marker: "1"} for marker in supervisor.HEADLESS_MARKERS]:
            for extra in ([], ["--once"]):
                with mock.patch.dict(os.environ, env):
                    self.assertEqual(bool(env), supervisor.headless(), env)
                    result = self.call(cli.main, ["tick", "--sweep-dir", d, *extra])
                self.assertEqual((2, "", refusal + "\n"), result, (env, extra))
        cwd = os.path.realpath(d)  # the cwd default reads os.getcwd(), which resolves symlinks
        proc = subprocess.run([sys.executable, RX_ENTRY, "tick", "--once"], capture_output=True, text=True, cwd=d)
        self.assertEqual(
            (2, "", cli.LOCAL_TICK_REFUSAL.format(sweep_dir=cwd) + "\n"), (proc.returncode, proc.stdout, proc.stderr)
        )
        self.assertEqual(before, support.read_bytes(manifest), "a refused tick never writes the manifest")
        self.assertFalse(os.path.exists(os.path.join(d, "tick.lock")), "nor takes tick.lock")
        self.assertFalse(support.workers_alive(token), "nor launches")
        # no sweep folder at all: the usage line
        proc = subprocess.run([sys.executable, RX_ENTRY, "tick"], capture_output=True, text=True, cwd=self.tmp.name)
        self.assertEqual((2, cli.TICK_USAGE + "\n"), (proc.returncode, proc.stderr))

    def test_tick_has_no_manifest_option(self):
        d = self.sweep([support.entry("exp_001", "x.log", "t", "true")])
        manifest = os.path.join(d, "manifest.json")
        before = support.read_bytes(manifest)
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
            cli.main(["tick", "--once", "--manifest", manifest])
        self.assertEqual(
            (2, True), (ctx.exception.code, "unrecognized arguments: --manifest" in err.getvalue()), err.getvalue()
        )
        argv = [sys.executable, RX_ENTRY, "tick", "--manifest", manifest]
        proc = subprocess.run(argv, capture_output=True, text=True, cwd=self.tmp.name)
        self.assertEqual((2, True), (proc.returncode, "unrecognized arguments: --manifest" in proc.stderr), proc.stderr)
        self.assertEqual(before, support.read_bytes(manifest))

    def test_pass_driver_refuses_a_supervisor_folder(self):
        """A folder holding state.json is a supervisor's: the driver refuses it (rc 3) by either address, writes
        nothing and launches nothing. The same folder without state.json runs its pass (the control)."""
        token = self.token()
        d = self.sweep([support.entry("exp_001", os.path.join(self.tmp.name, "a.log"), token, support.loop_cmd(token))])
        manifest = os.path.join(d, "manifest.json")
        state = os.path.join(d, "state.json")
        support.write_json(state, {"sweep_status": "running"})
        before = support.read_bytes(manifest)
        for argv in (["--manifest", manifest], ["--sweep-dir", d]):
            rc, out, err = self.call(local_pass.main, argv)
            self.assertEqual((3, "", True), (rc, out, f"{d} holds state.json" in err), (argv, err))
        proc = subprocess.run(
            [sys.executable, LOCAL_PASS, "--sweep-dir", d], capture_output=True, text=True, cwd=self.tmp.name
        )
        self.assertEqual((3, "", True), (proc.returncode, proc.stdout, "holds state.json" in proc.stderr), proc.stderr)
        self.assertEqual(before, support.read_bytes(manifest), "a refused pass never writes the manifest")
        self.assertFalse(os.path.exists(os.path.join(d, "tick.lock")), "nor takes tick.lock")
        self.assertFalse(support.workers_alive(token), "nor launches")
        os.remove(state)
        rc, out, _err = self.call(local_pass.main, ["--sweep-dir", d])
        self.assertEqual((0, True), (rc, out.startswith("TICK ok pending=0 running=1 ")), out)


class Exit0Tests(support.SweepCase):
    def test_exit0_case_twenty_times(self):
        """The v1 flake: a run with crash-like noise that exits 0 finalizes `completed`, twenty fresh fixtures over."""
        sweeps = []
        for n in range(20):
            token = self.token()
            log = os.path.join(self.tmp.name, f"exit0_{n}.log")
            d = self.sweep([support.entry("exp_001", log, token, support.exit0_cmd(token))], name=f"exit0_{n}")
            sw = self.load(d)
            local.poll(sw)
            self.assertEqual([], local.launch(sw), f"fixture {n}: launch")
            self.assertEqual("running", self.entries(d)["exp_001"]["status"], f"fixture {n}: running")
            sweeps.append((n, d, sw, log))

        def all_settled():
            for _n, _d, _sw, log in sweeps:
                try:
                    with open(log) as f:
                        settled = "RX_EXIT_CODE=0" in f.read()
                    settled = settled and time.time() - os.path.getmtime(log) > support.IDLE_S + 1
                except OSError:
                    settled = False
                if not settled:
                    return False
            return True

        self.assertTrue(support.wait_until(all_settled, timeout=60, step=0.5), "every worker exits 0 and its log goes idle")
        for n, d, sw, _log in sweeps:
            obs = local.poll(sw)
            e = self.entries(d)["exp_001"]
            self.assertEqual([], obs.flags, f"fixture {n}: {local.flag_lines(obs.flags)}")
            self.assertEqual(("completed", 0), (e["status"], e["attempts"][0]["exit_code"]), f"fixture {n}")
            self.assertEqual(
                ("done", "TICK done pending=0 running=0 crashed=0 completed=1 failed=0 escalated=0"),
                local.digest(sw),
                f"fixture {n}",
            )


if __name__ == "__main__":
    unittest.main()
