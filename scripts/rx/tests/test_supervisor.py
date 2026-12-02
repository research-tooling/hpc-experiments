"""rx.supervisor: the loop, its exit paths, the strike policy, the spawn decision, and the verbs.

Process cases (`start` -> a real detached `_run`) are few and short: a two-entry sweep to done, a stop
file, a SIGTERM, a double start. Everything about the pass policy runs in-process on a `Supervisor`
whose `poll` or `wait` is patched — the decision is what is asserted, never a sleep.
"""

import base64
import contextlib
import io
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from rx import (  # noqa: E402
    cli,
    common,
    outbox,
    paths,
    registry,
    supervisor,
    survey,
    triage,
)
from rx.backends import Observation, local, slurm  # noqa: E402
from rx.tests import support  # noqa: E402

# What `rx.py stop` prints after "no live supervisor (heartbeat: …): " when it records a running sweep stopped.
RECORDED_STOP = (
    "recorded sweep_status=stopped (was running), so the cron watchdog will not restart it; running experiments are untouched"
)
SLURM_STOP_NOTE = "SLURM jobs untouched. `resume` restarts the clock; `stop --cancel` scancels active jobs.\n"


def quiet(fn, *args, **kw):
    """Run `fn` with stdout/stderr captured; returns (result, text)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        result = fn(*args, **kw)
    return result, out.getvalue()


class Recorder:
    """A `spawn` stand-in: records (item keys, final) per call, hands nothing."""

    def __init__(self):
        self.calls = []

    def __call__(self, sw, items, final):
        self.calls.append(([i["id"] for i in items], final))
        return None


class ProcessTests(support.SweepCase):
    def quick_entries(self, n: int) -> list:
        out = []
        for i in range(1, n + 1):
            token = self.token()
            out.append(
                support.entry(f"exp_00{i}", os.path.join(self.tmp.name, f"run{i}.log"), token, support.loop_cmd(token, 3))
            )
        return out

    def test_two_entry_sweep_runs_to_done(self):
        d = self.sweep(self.quick_entries(2))
        rc, proc, text = self.start_supervisor(d, interval=1)
        self.assertEqual(0, rc, text)
        self.assertEqual(f"supervisor_pid={proc.pid} log={os.path.join(d, 'supervisor.log')}\n", text)
        self.assertEqual(0, support.child_exit(proc, 60), "the supervisor exits 0 by itself once the sweep is done")
        entries = self.entries(d)
        self.assertEqual({"completed"}, {e["status"] for e in entries.values()})
        self.assertEqual({e["attempts"][0]["exit_code"] for e in entries.values()}, {0})
        state = self.state_of(d)
        self.assertEqual("done", state["sweep_status"])
        self.assertEqual("TICK done pending=0 running=0 crashed=0 completed=2 failed=0 escalated=0", state["last_tick_line"])
        self.assertEqual(
            {"pending": 0, "running": 0, "crashed": 0, "completed": 2, "failed": 0, "escalated": 0}, state["counts"]
        )
        items = self.items(d)
        self.assertEqual(["done"], list(items))
        self.assertEqual(("R3", "info", "done"), (items["done"]["kind"], items["done"]["severity"], items["done"]["category"]))
        self.assertIn(d, [row["dir"] for row in registry.rows()], "registered at supervisor start")
        beat = common.read_heartbeat(d)
        self.assertEqual(proc.pid, beat["pid"])
        self.assertEqual(state["ticks"], beat["pass"])
        alerts = [ev["detail"] for ev in self.events(d, "alert")]
        self.assertEqual([common.alert_body("done", tally="2 completed")], alerts)
        self.assertEqual([], self.events(d, "checkin_skipped"), "check-ins are off in the fixture")
        self.assertFalse(os.path.exists(os.path.join(d, "supervisor.pid")))
        with open(os.path.join(d, "supervisor.log")) as f:
            log = f.read()
        self.assertIn("supervisor: started pid=", log)
        self.assertIn("supervisor: sweep done — exiting", log)

    def test_stop_file_stops_without_spawn(self):
        token = self.token()
        d = self.sweep(
            [support.entry("exp_001", os.path.join(self.tmp.name, "long.log"), token, support.loop_cmd(token))],
            checkin={"enabled": True},
        )
        rc, proc, text = self.start_supervisor(d, interval=1)
        self.assertEqual(0, rc, text)
        self.assertTrue(support.wait_until(lambda: self.entries(d)["exp_001"]["status"] == "running", 20))
        rc, text = quiet(cli.main, ["stop", "--sweep-dir", d])
        self.assertEqual(0, rc, text)
        self.assertIn(f"stopped pid={proc.pid}", text)
        self.assertEqual(0, support.child_exit(proc, 10))
        self.assertEqual("stopped", self.state_of(d)["sweep_status"])
        self.assertFalse(os.path.exists(os.path.join(d, "supervisor.stop")), "the stop file is consumed")
        self.assertTrue(support.workers_alive(token), "stopping the supervisor leaves the experiment running")
        self.assertEqual([], self.events(d, "checkin_skipped"), "a deliberate stop gets no spawn")
        self.assertTrue(registry.deliberate_stop(d))
        rc, text = quiet(cli.main, ["stop", "--sweep-dir", d])
        self.assertEqual((0, True), (rc, "no supervisor running" in text))

    def test_sigterm_finishes_the_pass_and_exits_zero(self):
        token = self.token()
        d = self.sweep([support.entry("exp_001", os.path.join(self.tmp.name, "long.log"), token, support.loop_cmd(token))])
        rc, proc, text = self.start_supervisor(d, interval=1)
        self.assertEqual(0, rc, text)
        self.assertTrue(support.wait_until(lambda: self.entries(d)["exp_001"]["status"] == "running", 20))
        os.kill(proc.pid, signal.SIGTERM)
        self.assertEqual(0, support.child_exit(proc, 10))
        self.assertEqual("running", self.state_of(d)["sweep_status"], "a TERM is not a stop: sweep_status unchanged")
        self.assertTrue(support.workers_alive(token))
        self.assertTrue(any("SIGTERM received" in ev["detail"] for ev in self.events(d, "supervisor")))

    def test_double_start_refused(self):
        token = self.token()
        d = self.sweep([support.entry("exp_001", os.path.join(self.tmp.name, "long.log"), token, support.loop_cmd(token))])
        rc, proc, text = self.start_supervisor(d, interval=1)
        self.assertEqual(0, rc, text)
        rc, text = quiet(supervisor.start, d, 1)
        self.assertEqual((1, f"refused: already running pid={proc.pid}\n"), (rc, text))
        rc, text = quiet(cli.main, ["resume", "--sweep-dir", d])
        self.assertEqual(1, rc, "resume on a running supervisor is the same refusal")

    def test_pid_reuse_not_alive(self):
        d = self.sweep([support.entry("exp_001", "x.log", "t", "true", status="completed")])
        # a heartbeat naming a LIVE pid (ours) with the wrong start ticks: whoever holds that pid now is not the supervisor
        common.atomic_write_json(
            os.path.join(d, "heartbeat"), {"ts": time.time(), "pid": os.getpid(), "start_ticks": 1, "pass": 3}
        )
        self.assertEqual(False, supervisor.supervisor_alive(d)[0])
        rc, text = quiet(cli.main, ["stop", "--sweep-dir", d])
        # no state.json reads as `running`, so the stop is recorded rather than lost (see StopWithoutSupervisorTests)
        self.assertEqual((0, f"no live supervisor (heartbeat: pid {os.getpid()} is gone): {RECORDED_STOP}\n"), (rc, text))
        rc, proc, text = self.start_supervisor(d, interval=1)  # the lock is free: a start goes ahead
        self.assertEqual(0, rc, text)
        self.assertEqual(0, support.child_exit(proc, 30))
        self.assertEqual("done", self.state_of(d)["sweep_status"])


class StartRefusalTests(support.SweepCase):
    def test_start_refuses_foreign_host(self):
        d = self.sweep([support.entry("exp_001", "x.log", "t", "true")], owner_host="not-this-host", owner_session_id="s1")
        rc, text = quiet(supervisor.start, d, 1)
        self.assertEqual(1, rc)
        self.assertIn("another host (owner_host=not-this-host)", text)

    def test_start_refuses_unreadable_halted_and_bad_project_root(self):
        corrupt = os.path.join(self.tmp.name, "corrupt")
        os.makedirs(corrupt)
        with open(os.path.join(corrupt, "manifest.json"), "w") as f:
            f.write("{bad json")
        rc, text = quiet(supervisor.start, corrupt, 1)
        self.assertEqual((4, "refused: manifest_unreadable JSONDecodeError\n"), (rc, text))
        d = self.sweep([support.entry("exp_001", "x.log", "t", "true")])
        common.atomic_write_json(os.path.join(d, "state.json"), {"sweep_status": "halted"})
        rc, text = quiet(supervisor.start, d, 1)
        self.assertEqual(1, rc)
        self.assertIn("halted", text)
        rc, text = quiet(supervisor.resume, d)
        self.assertEqual((1, True), (rc, "--acknowledge-halt" in text))
        with mock.patch.dict(os.environ, {"RX_LOCAL_CHECKIN": "1"}):
            rc, text = quiet(supervisor.resume, d, acknowledge_halt=True)
        self.assertEqual((1, f"refused: {supervisor.HEADLESS_HALT_REFUSAL}\n"), (rc, text))
        self.assertEqual("halted", self.state_of(d)["sweep_status"])
        d2 = self.sweep(
            [support.entry("exp_001", "x.log", "t", "true")], name="root", project_root=os.path.join(self.tmp.name, "nowhere")
        )
        rc, text = quiet(supervisor.start, d2, 1)
        self.assertEqual((1, True), (rc, "project_root" in text))

    def test_start_refuses_a_manifest_from_before_the_supervisor(self):
        """Unfinished entries without `match_token` or `command` (sweeps the session used to advance itself):
        a pass would raise on them, so `start` refuses and says what to do. Finished entries may lack both."""
        old = {"id": "exp_002", "log": "b.log", "gpu": 0, "status": "pending", "attempts": []}
        d = self.sweep([support.entry("exp_001", "a.log", "t", "true", status="completed"), old], name="old")
        rc, text = quiet(supervisor.start, d, 1)
        self.assertEqual(1, rc)
        self.assertIn("1 unfinished entries have no `match_token` or no `command` (first: exp_002)", text)
        self.assertIn("Put its unfinished runs into a new sweep.", text)
        self.assertFalse(os.path.exists(os.path.join(d, "state.json")), "refused before anything is written")
        self.assertIsNone(local.refusal(local.load(self.sweep([dict(old, status="completed")], name="finished"))))

    def test_a_start_that_loses_the_lock_race_reports_failure(self):
        """Another supervisor took supervisor.lock between `start`'s check and the child's own take, and is
        beating: its beats are not this start's success. The child exits at once, and so does the wait."""
        d = self.sweep([support.entry("exp_001", "x.log", "t", "true", status="completed")])
        winner = {"ts": time.time() + 3600, "pid": os.getpid(), "start_ticks": common.proc_start_ticks(os.getpid()), "pass": 1}
        common.atomic_write_json(os.path.join(d, "heartbeat"), winner)
        started = time.time()
        with (
            common.lock(os.path.join(d, "supervisor.lock"), 0),
            mock.patch.object(supervisor, "lock_busy", return_value=False),
        ):
            rc, proc, text = self.start_supervisor(d)
            self.assertEqual(1, support.child_exit(proc, 10), "the child lost the lock")
        self.assertEqual((1, True), (rc, f"no heartbeat from the child pid={proc.pid}" in text), text)
        self.assertLess(time.time() - started, supervisor.START_WAIT_SECS / 2, "an exited child ends the wait")

    def test_resume_acknowledged_halt_starts(self):
        d = self.sweep([support.entry("exp_001", "x.log", "t", "true", status="completed")])
        common.atomic_write_json(os.path.join(d, "state.json"), {"sweep_status": "halted"})
        supervisor.LAST_CHILD = None
        rc, text = quiet(supervisor.resume, d, acknowledge_halt=True, interval=1)
        self.assertEqual(0, rc, text)
        proc = supervisor.LAST_CHILD
        self.addCleanup(self.stop_supervisor, d, proc)
        self.assertEqual(0, support.child_exit(proc, 30))
        self.assertEqual("done", self.state_of(d)["sweep_status"])

    def test_a_restart_closes_the_items_that_named_why_the_clock_stopped(self):
        """A user session's restart of a crashed or halted sweep closes the cause items before the new supervisor
        exists: left open, its first pass handed them to one more check-in."""

        def stopped_sweep(name: str, status: str, items: tuple, **top) -> str:
            d = self.sweep([support.entry("exp_001", "x.log", "t", "true", status="completed")], name=name, **top)
            sw = local.load(d)
            for key, category in items:
                outbox.park(sw, outbox.Flag(category, key=key, reason="r", excerpt="e", severity="error"))
            common.atomic_write_json(os.path.join(d, "state.json"), {"sweep_status": status})
            return d

        def resolved_by(d: str) -> dict:
            folder = os.path.join(d, "attention", "resolved")
            docs = [support.read_json(os.path.join(folder, name)) for name in sorted(os.listdir(folder))]
            return {doc["id"]: doc["resolved_by"] for doc in docs}

        crashed_items = (
            ("supervisor_error-pass", "supervisor_error"),
            ("manifest_corrupt", "manifest_corrupt"),
            ("supervisor_error-spawn", "supervisor_error"),
        )
        # refused (headless) -> nothing is closed
        d = stopped_sweep("crashed", "crashed", crashed_items)
        with mock.patch.dict(os.environ, {"RX_LOCAL_CHECKIN": "1"}):
            rc, _text = quiet(supervisor.resume, d, interval=1)
        self.assertEqual((1, 3), (rc, len(self.items(d))))
        # crashed: the failed pass and the unreadable manifest close; an error outside the pass is not the cause
        supervisor.LAST_CHILD = None
        rc, text = quiet(supervisor.resume, d, interval=1)
        self.assertEqual(0, rc, text)
        self.addCleanup(self.stop_supervisor, d, supervisor.LAST_CHILD)
        self.assertIn("closed with the restart: ", text)
        self.assertEqual({"supervisor_error-pass": "user", "manifest_corrupt": "user"}, resolved_by(d))
        self.assertEqual(0, support.child_exit(supervisor.LAST_CHILD, 30))
        self.assertIn("supervisor_error-spawn", self.items(d))
        # halted: the breaker's item and the failing tick close; a pass error is not what halted it
        d = stopped_sweep(
            "halted",
            "halted",
            (
                ("first_wave_halt", "first_wave_halt"),
                ("tick_error", "tick_error"),
                ("supervisor_error-pass", "supervisor_error"),
            ),
        )
        supervisor.LAST_CHILD = None
        rc, text = quiet(supervisor.resume, d, acknowledge_halt=True, interval=1)
        self.assertEqual(0, rc, text)
        self.addCleanup(self.stop_supervisor, d, supervisor.LAST_CHILD)
        self.assertEqual({"first_wave_halt": "user", "tick_error": "user"}, resolved_by(d))
        self.assertEqual(0, support.child_exit(supervisor.LAST_CHILD, 30))
        self.assertIn("supervisor_error-pass", self.items(d))
        # a refused restart leaves a halted sweep halted, with its item open
        d = stopped_sweep(
            "refused", "halted", (("first_wave_halt", "first_wave_halt"),), project_root=os.path.join(self.tmp.name, "nowhere")
        )
        rc, text = quiet(supervisor.resume, d, acknowledge_halt=True, interval=1)
        self.assertEqual((1, True), (rc, "project_root" in text))
        self.assertEqual(("halted", ["first_wave_halt"]), (self.state_of(d)["sweep_status"], sorted(self.items(d))))
        # a dead supervisor on a RUNNING sweep (the survey's restart, or a check-in's): no cause to close
        d = stopped_sweep("running", "running", crashed_items)
        supervisor.LAST_CHILD = None
        rc, text = quiet(supervisor.start, d, 1)
        self.assertEqual(0, rc, text)
        self.addCleanup(self.stop_supervisor, d, supervisor.LAST_CHILD)
        self.assertNotIn("closed with the restart", text)
        self.assertEqual(0, support.child_exit(supervisor.LAST_CHILD, 30))
        self.assertFalse(os.path.isdir(os.path.join(d, "attention", "resolved")) and resolved_by(d))


class HeadlessRestartTests(support.SlurmCase):
    """A headless check-in's one restart is a dead supervisor on a `running` sweep (Invariant 14). `start` and `resume` refuse it a stopped, crashed, done or halted sweep on both backends
    (a local sweep restarts with `start`, a mirror with `resume`) and change nothing; a user session's restart
    is unchanged."""

    def set_status(self, sweep_dir: str, status: str) -> None:
        common.atomic_write_json(
            os.path.join(sweep_dir, "state.json"), {**supervisor.read_state(sweep_dir), "sweep_status": status}
        )

    def assert_refused(self, sweep_dir: str, marker: str, verb: str, refusal: str) -> None:
        """`rx.py <verb>` under the marker: rc 1 and the refusal, no supervisor detached, state.json as it was, and
        a stale stop file still in place (a start that went ahead would have removed it)."""
        stop_file = os.path.join(sweep_dir, "supervisor.stop")
        with open(stop_file, "a"):
            pass
        state = support.read_bytes(os.path.join(sweep_dir, "state.json"))
        supervisor.LAST_CHILD = None
        with mock.patch.dict(os.environ, {marker: "1"}):
            rc, text = quiet(cli.main, [verb, "--sweep-dir", sweep_dir])
        self.assertEqual((1, f"refused: {refusal}\n"), (rc, text), (marker, verb))
        self.assertIsNone(supervisor.LAST_CHILD, f"{verb}: no supervisor may be detached")
        self.assertTrue(os.path.exists(stop_file), f"{verb}: the refusal came after the start's first change")
        self.assertEqual(state, support.read_bytes(os.path.join(sweep_dir, "state.json")))
        os.remove(stop_file)

    def refusals(self) -> tuple:
        return (
            ("stopped", supervisor.HEADLESS_STOPPED_REFUSAL),
            ("crashed", supervisor.HEADLESS_CRASHED_REFUSAL),
            ("done", supervisor.HEADLESS_DONE_REFUSAL),
        )

    def test_local_sweep(self):
        d = self.sweep([support.entry("exp_001", "x.log", "t", "true", status="completed")])
        for status, refusal in self.refusals():
            self.set_status(d, status)
            for verb in ("start", "resume"):
                self.assert_refused(d, "RX_LOCAL_CHECKIN", verb, refusal)
        self.set_status(d, "halted")  # halted keeps the refusals it already had, headless or not
        self.assert_refused(
            d, "RX_LOCAL_CHECKIN", "start", "the sweep is halted — `rx.py resume --acknowledge-halt` after fixing the cause"
        )
        self.assert_refused(
            d,
            "RX_LOCAL_CHECKIN",
            "resume",
            "the sweep is halted — fix the parked cause, then `rx.py resume --acknowledge-halt`",
        )
        # a user session still starts a crashed sweep
        self.set_status(d, "crashed")
        rc, proc, text = self.start_supervisor(d, interval=1)
        self.assertEqual(0, rc, text)
        self.assertEqual(0, support.child_exit(proc, 30))
        self.assertEqual("done", self.state_of(d)["sweep_status"])
        # the allowed case: `running` with a dead supervisor (the last one exited) — a headless start restarts it
        self.set_status(d, "running")
        self.assertFalse(supervisor.supervisor_alive(d)[0])
        with mock.patch.dict(os.environ, {"RX_LOCAL_CHECKIN": "1"}):
            rc, proc, text = self.start_supervisor(d, interval=1)
        self.assertEqual(0, rc, text)
        self.assertEqual(0, support.child_exit(proc, 30))
        self.assertEqual("done", self.state_of(d)["sweep_status"])

    def test_a_restarted_supervisor_runs_without_the_marker(self):
        """A check-in's restart of a dead supervisor on a `running` sweep detaches a supervisor that carries neither
        check-in marker, so `headless()` reads false inside it, and the experiments it launches inherit none either.
        The markers dropped are the ones `headless` reads and `rx.checkin` sets, one per backend."""
        from rx import checkin  # noqa: PLC0415 — only this case needs it

        self.assertEqual({text["marker"] for text in checkin.BACKENDS.values()}, set(supervisor.HEADLESS_MARKERS))
        token = self.token()
        log = os.path.join(self.tmp.name, "env.log")
        command = (
            "bash -c 'echo local=${RX_LOCAL_CHECKIN:-unset} slurm=${RX_SLURM_CHECKIN:-unset}; "
            f"for i in $(seq 1 120); do sleep 1; done' {token}"
        )
        d = self.sweep([support.entry("exp_001", log, token, command)])
        with mock.patch.dict(os.environ, {"RX_LOCAL_CHECKIN": "1", "RX_SLURM_CHECKIN": "1"}):
            self.assertTrue(supervisor.headless())
            rc, proc, text = self.start_supervisor(d, interval=1)
        self.assertEqual(0, rc, text)
        with open(f"/proc/{proc.pid}/environ", "rb") as f:
            names = {entry.split(b"=", 1)[0].decode() for entry in f.read().split(b"\0") if entry}
        self.assertIn("RX_STATE_DIR", names, "the rest of the environment is kept")
        self.assertEqual(set(), names & set(supervisor.HEADLESS_MARKERS), "the supervisor runs without the marker")

        def experiment_env() -> str:
            with contextlib.suppress(OSError), open(log) as f:
                return next((line.strip() for line in f if line.startswith("local=")), "")
            return ""

        self.assertTrue(support.wait_until(lambda: experiment_env() != "", 30), "the experiment never started")
        self.assertEqual("local=unset slurm=unset", experiment_env(), "nor does the experiment it launched")

    def test_slurm_mirror(self):
        d = self.mirror("hr")
        self.tick(support.tick_line("done", d=1))
        for status, refusal in self.refusals():
            self.set_status(d, status)
            for verb in ("resume", "start"):
                self.assert_refused(d, "RX_SLURM_CHECKIN", verb, refusal)
        # the allowed case: a dead supervisor on a `running` mirror — a headless resume restarts it
        self.set_status(d, "running")
        supervisor.LAST_CHILD = None
        with mock.patch.dict(os.environ, {"RX_SLURM_CHECKIN": "1"}):
            rc, text = quiet(cli.main, ["resume", "--sweep-dir", d, "--interval", "1"])
        self.assertEqual(0, rc, text)
        proc = supervisor.LAST_CHILD
        self.addCleanup(self.stop_supervisor, d, proc)
        self.assertEqual(0, support.child_exit(proc, 30))
        self.assertEqual("done", self.state_of(d)["sweep_status"])


class HeadlessStopTests(support.SlurmCase):
    """`rx.py stop`, with or without --cancel, is refused under either headless marker before anything is touched:
    no stop file, no cancel.sh on the cluster. A user session's stop and stop --cancel are unchanged."""

    def test_local_stop(self):
        token = self.token()
        d = self.sweep([support.entry("exp_001", os.path.join(self.tmp.name, "long.log"), token, support.loop_cmd(token))])
        rc, proc, text = self.start_supervisor(d, interval=1)
        self.assertEqual(0, rc, text)
        for marker in ("RX_LOCAL_CHECKIN", "RX_SLURM_CHECKIN"):
            for extra in ([], ["--cancel"]):
                with mock.patch.dict(os.environ, {marker: "1"}):
                    rc, text = quiet(cli.main, ["stop", "--sweep-dir", d, *extra])
                self.assertEqual((2, cli.HEADLESS_STOP_REFUSAL + "\n"), (rc, text), (marker, extra))
        self.assertFalse(os.path.exists(os.path.join(d, "supervisor.stop")), "a refused stop writes no stop file")
        self.assertTrue(supervisor.supervisor_alive(d)[0], "the supervisor still runs")
        self.assertEqual("running", self.state_of(d)["sweep_status"])
        rc, text = quiet(cli.main, ["stop", "--sweep-dir", d])
        self.assertEqual((0, True), (rc, f"stopped pid={proc.pid}" in text), text)
        self.assertEqual(0, support.child_exit(proc, 10))
        self.assertEqual("stopped", self.state_of(d)["sweep_status"])

    def test_slurm_stop_cancel(self):
        d = self.mirror("hs")
        support.write_atomic(
            os.path.join(self.ctl, "manifest_out.json"),
            json.dumps(
                {
                    "experiments": [
                        {"id": "exp_1", "status": "queued", "slurm_array_jobid": "900123", "slurm_array_taskid": 0},
                        {"id": "exp_2", "status": "pending"},
                    ]
                }
            ),
        )
        self.tick(support.tick_line("ok", d=1))
        since = len(self.ssh_calls())
        for extra in ([], ["--cancel"]):
            with mock.patch.dict(os.environ, {"RX_SLURM_CHECKIN": "1"}):
                rc, text = quiet(cli.main, ["stop", "--sweep-dir", d, *extra])
            self.assertEqual((2, cli.HEADLESS_STOP_REFUSAL + "\n"), (rc, text), extra)
        self.assertEqual([], self.ssh_calls()[since:], "a refused stop --cancel reached the cluster")
        rc, text = quiet(cli.main, ["stop", "--sweep-dir", d, "--cancel"])
        self.assertEqual(0, rc, text)
        self.assertTrue(any("cancel.sh" in c and "900123_0" in c for c in self.ssh_calls()[since:]), text)


class StopWithoutSupervisorTests(support.SlurmCase):
    """`rx.py stop` with no supervisor alive. A `running` sweep is recorded stopped exactly as a live stop leaves
    it — otherwise the survey reads the silence as a dead clock and restarts the supervisor the caller meant to
    stop. Every other status is the sweep's own and is kept. Both backends go through the same verb."""

    def dead_beat(self, sweep_dir: str) -> int:
        """A heartbeat naming a pid that has exited (a reaped child of ours): the supervisor is gone."""
        proc = subprocess.Popen(["true"])
        proc.wait()
        support.beat(sweep_dir, 3600, pid=proc.pid, ticks=1)
        return proc.pid

    def row(self, sweep_dir: str) -> dict:
        return next(r for r in registry.active_sweeps(self.state) if r["logdir"] == sweep_dir)

    def test_running_local_sweep_is_recorded_stopped(self):
        d = self.sweep([support.entry("exp_001", "x.log", "t", "true", status="running")])
        common.atomic_write_json(
            os.path.join(d, "state.json"), {"sweep_status": "running", "ticks": 7, "last_tick_line": "TICK ok pending=1"}
        )
        registry.register(d, "local", "sw", self.state)
        pid = self.dead_beat(d)
        self.assertEqual("dead", survey.classify(self.row(d), "running")[0], "before: the survey would restart it")
        with open(os.path.join(d, "supervisor.stop"), "w"):
            pass  # a request a supervisor died before consuming: a live stop leaves none behind either
        rc, text = quiet(cli.main, ["stop", "--sweep-dir", d])
        self.assertEqual((0, f"no live supervisor (heartbeat: pid {pid} is gone): {RECORDED_STOP}\n"), (rc, text))
        stored = common.read_json(os.path.join(d, "state.json"))
        self.assertEqual(
            ("stopped", 7, "TICK ok pending=1"), (stored["sweep_status"], stored["ticks"], stored["last_tick_line"])
        )
        self.assertFalse(os.path.exists(os.path.join(d, "supervisor.stop")), "no stop file left behind, as a live stop")
        self.assertTrue(registry.deliberate_stop(d))
        self.assertEqual(("terminal", "sweep_status=stopped"), survey.classify(self.row(d), "stopped"))
        self.assertIn("running -> stopped", self.events(d, "supervisor")[-1]["detail"])
        self.assertEqual("running", self.entries(d)["exp_001"]["status"], "the manifest is untouched")
        rc, text = quiet(cli.main, ["status", "--sweep-dir", d])
        self.assertIn("sweep_status=stopped ", text)
        rc, text = quiet(cli.main, ["stop", "--sweep-dir", d])
        self.assertEqual(
            (0, f"no supervisor running (heartbeat: pid {pid} is gone); sweep_status=stopped unchanged\n"), (rc, text)
        )

    def test_other_statuses_are_kept(self):
        """done, halted, crashed and stopped are verdicts the sweep reached itself: `stop` leaves state.json
        byte-identical and still names the status — `halted` keeps reading `no supervisor running`."""
        for status in ("done", "halted", "crashed", "stopped"):
            d = self.sweep([support.entry("exp_001", "x.log", "t", "true", status="running")], name=f"kept-{status}")
            common.atomic_write_json(os.path.join(d, "state.json"), {"sweep_status": status, "ticks": 3})
            before = support.read_bytes(os.path.join(d, "state.json"))
            pid = self.dead_beat(d)
            rc, text = quiet(cli.main, ["stop", "--sweep-dir", d])
            self.assertEqual(
                (0, f"no supervisor running (heartbeat: pid {pid} is gone); sweep_status={status} unchanged\n"),
                (rc, text),
                status,
            )
            self.assertEqual(before, support.read_bytes(os.path.join(d, "state.json")), status)
            self.assertFalse(os.path.exists(os.path.join(d, "supervisor.stop")), status)
            self.assertEqual([], self.events(d, "supervisor"), status)

    def test_slurm_mirror_same_verb(self):
        d = self.mirror("stopdead", state={"sweep_status": "running", "ticks": 4, "backend": {"transport_streak": 2}})
        pid = self.dead_beat(d)
        since = len(self.ssh_calls())
        rc, text = quiet(cli.main, ["stop", "--sweep-dir", d])
        self.assertEqual(
            (0, f"no live supervisor (heartbeat: pid {pid} is gone): {RECORDED_STOP}\n{SLURM_STOP_NOTE}"), (rc, text)
        )
        stored = common.read_json(os.path.join(d, "state.json"))
        self.assertEqual(("stopped", {"transport_streak": 2}), (stored["sweep_status"], stored["backend"]))
        self.assertEqual([], self.ssh_calls()[since:], "a stop never reaches the cluster")
        halted = self.mirror("stophalted", state={"sweep_status": "halted"})
        rc, text = quiet(cli.main, ["stop", "--sweep-dir", halted])
        self.assertEqual(
            (0, f"no supervisor running (heartbeat: none); sweep_status=halted unchanged\n{SLURM_STOP_NOTE}"), (rc, text)
        )
        self.assertEqual("halted", self.state_of(halted)["sweep_status"])

    def test_a_supervisor_mid_start_is_stopped_through_the_file(self):
        """`supervisor.lock` held with no live heartbeat yet is a supervisor starting: `stop` must not write
        state.json under it (the starting loop would overwrite it with `running`) — it touches the stop file the
        loop reads at its first turn, and waits for the status or the lock."""
        d = self.sweep([support.entry("exp_001", "x.log", "t", "true", status="running")])
        common.atomic_write_json(os.path.join(d, "state.json"), {"sweep_status": "running"})
        with common.lock(os.path.join(d, "supervisor.lock"), 0), mock.patch.object(supervisor, "STOP_WAIT_SECS", 1.0):
            rc, text = quiet(supervisor.stop, d)
        self.assertEqual(
            (1, "still running pid=unknown after 1s; the stop file is in place and will be honored\n"), (rc, text)
        )
        self.assertEqual("running", self.state_of(d)["sweep_status"])
        self.assertTrue(os.path.exists(os.path.join(d, "supervisor.stop")))
        rc, text = quiet(supervisor.stop, d)  # the lock is free now: nothing is starting
        self.assertEqual((0, f"no live supervisor (heartbeat: none): {RECORDED_STOP}\n"), (rc, text))
        self.assertFalse(os.path.exists(os.path.join(d, "supervisor.stop")))

    def test_missing_dir_changes_nothing(self):
        gone = os.path.join(self.tmp.name, "no-such-sweep")
        rc, text = quiet(supervisor.stop, gone)
        self.assertEqual((0, "no supervisor running (heartbeat: none)\n"), (rc, text))
        self.assertFalse(os.path.exists(gone))

    def test_a_stop_file_left_by_an_earlier_stop_is_removed(self):
        """A halted sweep that still carries a stop file from an earlier stop (the survey reads it as stopping,
        silent about the halt): `rx.py stop` keeps the status and removes the file, which no supervisor will read."""
        d = self.sweep([support.entry("exp_001", "x.log", "t", "true", status="running")])
        common.atomic_write_json(os.path.join(d, "state.json"), {"sweep_status": "halted"})
        registry.register(d, "local", "sw", self.state)
        with open(os.path.join(d, "supervisor.stop"), "w"):
            pass
        self.assertEqual("stopping", survey.classify(self.row(d), "halted")[0])
        rc, text = quiet(cli.main, ["stop", "--sweep-dir", d])
        self.assertEqual((0, "no supervisor running (heartbeat: none); sweep_status=halted unchanged\n"), (rc, text))
        self.assertFalse(os.path.exists(os.path.join(d, "supervisor.stop")))
        self.assertEqual(("halted", "sweep_status=halted"), survey.classify(self.row(d), "halted"))


class StopRaceTests(support.SlurmCase):
    """`rx.py stop` against a supervisor that leaves without reading the stop file. Whatever ends it — a breaker,
    the sweep finishing, a kill — no stop file may stay behind: the survey tests `supervisor.stop` before
    `halted`, so a leftover file keeps it silent about a halted sweep for good."""

    def row(self, sweep_dir: str) -> dict:
        return next(r for r in registry.active_sweeps(self.state) if r["logdir"] == sweep_dir)

    def test_the_wait_ends_on_a_supervisor_that_is_gone(self):
        """`stop` saw a live supervisor and touched the file; before the loop read it the supervisor ended. Halted:
        the status is kept and the file removed. Killed (`running` still on disk): recorded `stopped`, as a stop with
        no supervisor records it, so the watchdog does not restart it."""
        for final, kept, words in (
            ("halted", "halted", "exited with sweep_status=halted before it read the stop file: the status is kept"),
            ("running", "stopped", "exited without reading the stop file: recorded sweep_status=stopped (was running)"),
        ):
            d = self.sweep([support.entry("exp_001", "x.log", "t", "true", status="running")], name=f"gone-{final}")
            state_path = os.path.join(d, "state.json")
            common.atomic_write_json(state_path, {"sweep_status": "running", "ticks": 5})
            registry.register(d, "local", "sw", self.state)
            beat = {"pid": 4242, "start_ticks": 7}
            looks = []

            def alive(_sweep_dir, final=final):
                looks.append(1)
                if len(looks) == 1:
                    return True, beat  # the look before the stop file is touched
                common.atomic_write_json(state_path, {"sweep_status": final, "ticks": 6})  # it ended meanwhile
                return False, beat

            with mock.patch.object(supervisor, "supervisor_alive", alive):
                rc, text = quiet(supervisor.stop, d)
            self.assertEqual((0, True), (rc, f"supervisor pid=4242 {words}" in text), (final, text))
            self.assertFalse(os.path.exists(os.path.join(d, "supervisor.stop")), f"{final}: a stop file was left behind")
            self.assertEqual((kept, 6), (self.state_of(d)["sweep_status"], self.state_of(d)["ticks"]), final)
            self.assertEqual(kept if kept == "halted" else "terminal", survey.classify(self.row(d), kept)[0], final)

    def test_a_stale_stopped_under_a_held_lock_is_not_a_finished_stop(self):
        """A supervisor that holds the lock but has not yet written `running` over an old `stopped`: the stop is
        not done until the lock is free, so `stop` waits (here it times out) instead of reporting `stopped`."""
        d = self.sweep([support.entry("exp_001", "x.log", "t", "true", status="pending")], name="starting")
        common.atomic_write_json(os.path.join(d, "state.json"), {"sweep_status": "stopped"})
        with common.lock(os.path.join(d, "supervisor.lock"), 0), mock.patch.object(supervisor, "STOP_WAIT_SECS", 1.0):
            rc, text = quiet(supervisor.stop, d)
        self.assertEqual((1, True), (rc, text.startswith("still running pid=unknown")), text)
        self.assertTrue(os.path.exists(os.path.join(d, "supervisor.stop")), "the file stays for the starting supervisor")

    def test_a_stop_that_timed_out_is_honored_by_the_exit(self):
        """The neighboring case: `stop` times out on a supervisor still inside a long pass (rc 1, "the stop file is
        in place and will be honored"), and that pass then halts it on a tick error. The loop's next turn, which
        reads the file, never comes, so the exit removes the file, keeps `halted` and says so in an event."""
        gate = os.path.join(self.ctl, "go")
        slow = os.path.join(self.ctl, "slow_ssh.sh")
        with open(slow, "w") as f:
            f.write(
                "#!/usr/bin/env bash\n"
                f"while [ ! -e {shlex.quote(gate)} ]; do sleep 0.1; done\n"
                f'exec bash {shlex.quote(self.stub)} "$@"\n'
            )
        d = self.mirror("slowhalt", ssh_base=["bash", slow])
        self.tick("TICK error missing_cluster_or_account\n", rc=4)
        rc, proc, text = self.start_supervisor(d, interval=1)
        self.assertEqual(0, rc, text)
        with mock.patch.object(supervisor, "STOP_WAIT_SECS", 1.0):
            rc, text = quiet(supervisor.stop, d)
        self.assertEqual(
            (1, f"still running pid={proc.pid} after 1s; the stop file is in place and will be honored\n"), (rc, text)
        )
        with open(gate, "w"):
            pass
        self.assertEqual(0, support.child_exit(proc, 30))
        self.assertEqual("halted", self.state_of(d)["sweep_status"])
        self.assertFalse(os.path.exists(os.path.join(d, "supervisor.stop")), "the exit left the stop file behind")
        self.assertIn(
            "stop file seen at exit with sweep_status=halted — removed, the status kept",
            [ev["detail"] for ev in self.events(d, "supervisor")],
        )
        self.assertEqual(("halted", "sweep_status=halted"), survey.classify(self.row(d), "halted"))


class PassPolicyTests(support.SweepCase):
    def make(self, entries=None, **top) -> tuple[str, supervisor.Supervisor]:
        d = self.sweep(entries or [support.entry("exp_001", "x.log", "t", "true", status="completed")], **top)
        return d, supervisor.Supervisor(d, interval=1)

    def run_quietly(self, sup) -> int:
        rc, _text = quiet(sup.run)
        return rc

    def test_pass_exception_parks_and_retries(self):
        d, sup = self.make()
        real_poll = local.poll
        failures = []

        def poll_broken_once(sw):
            if not failures:
                failures.append(1)
                raise RuntimeError("boom once")
            return real_poll(sw)

        snapshots = []
        sup.wait = lambda seconds: snapshots.append(common.read_heartbeat(d)) or False
        with mock.patch.object(local, "poll", poll_broken_once):
            rc = self.run_quietly(sup)
        self.assertEqual(0, rc)
        items = self.items(d)
        self.assertIn("supervisor_error-pass", items)
        err = items["supervisor_error-pass"]
        self.assertEqual(("R4", "error", 1), (err["kind"], err["severity"], err["count"]))
        self.assertIn("boom once", err["excerpt"])
        self.assertEqual(1, len(snapshots), "one wait between the failed pass and the good one")
        self.assertEqual(0, snapshots[0]["pass"], "no heartbeat for the failed pass: the startup beat still stands")
        self.assertEqual(0, sup.strikes, "a good pass resets the strikes")
        self.assertEqual(("done", 1), (sup.state["sweep_status"], sup.state["ticks"]))
        self.assertEqual(1, common.read_heartbeat(d)["pass"])
        self.assertEqual(
            [common.alert_body("done", tally="1 completed")],
            [ev["detail"] for ev in self.events(d, "alert")],
            "one strike is not a crash: the only alert is the sweep's own done",
        )

    def test_three_strikes_crash_path(self):
        d, sup = self.make(checkin={"enabled": True})
        recorder = Recorder()
        sup.wait = lambda seconds: False
        with (
            mock.patch.object(local, "poll", side_effect=RuntimeError("always")),
            mock.patch.object(supervisor, "spawn", recorder),
        ):
            rc = self.run_quietly(sup)
        self.assertEqual(1, rc, "the process exits 1")
        self.assertEqual("crashed", self.state_of(d)["sweep_status"])
        self.assertEqual(3, self.items(d)["supervisor_error-pass"]["count"])
        self.assertEqual(
            ("R4", triage.clock_guard(sup.sw, "supervisor_error")),
            (self.items(d)["supervisor_error-pass"]["kind"], self.items(d)["supervisor_error-pass"]["guard"]),
            "the item carries its instruction for the check-in prompt",
        )
        self.assertIn(f"rx.py status --sweep-dir {d}`", self.items(d)["supervisor_error-pass"]["guard"])
        self.assertEqual([common.alert_body("clock_crash", rc=1)], [ev["detail"] for ev in self.events(d, "alert")])
        self.assertEqual([(["supervisor_error-pass"], True)], recorder.calls, "one final spawn attempt, forced by `final`")
        self.assertEqual("completed", self.entries(d)["exp_001"]["status"], "the manifest is untouched by a crashed clock")
        self.assertEqual(0, common.read_heartbeat(d)["pass"], "no pass ever beat")

    def test_manifest_unreadable_is_the_crashed_path_at_once(self):
        d, sup = self.make(checkin={"enabled": True})
        manifest_path = os.path.join(d, "manifest.json")
        with open(manifest_path, "w") as f:
            f.write("{bad json")
        before = support.read_bytes(manifest_path)
        recorder = Recorder()
        sup.wait = lambda seconds: False
        with mock.patch.object(supervisor, "spawn", recorder):
            rc = self.run_quietly(sup)
        self.assertEqual(4, rc)
        self.assertEqual(before, support.read_bytes(manifest_path), "never written")
        self.assertEqual("crashed", self.state_of(d)["sweep_status"])
        item = self.items(d)["manifest_corrupt"]
        self.assertEqual(("R4", "manifest_unreadable JSONDecodeError"), (item["kind"], item["excerpt"]))
        self.assertEqual([common.alert_body("manifest_unreadable")], [ev["detail"] for ev in self.events(d, "alert")])
        self.assertEqual([(["manifest_corrupt"], True)], recorder.calls)

    def test_a_pass_remembers_the_owner_for_the_day_the_manifest_is_unreadable(self):
        d, sup = self.make(owner_session_id="sid-1", owner_session_name="owner-x")
        quiet(sup.pass_once)
        self.assertEqual({"session_id": "sid-1", "name": "owner-x"}, self.state_of(d)["owner"])
        manifest_path = os.path.join(d, "manifest.json")
        good = support.read_bytes(manifest_path)
        with open(manifest_path, "w") as f:
            f.write("{bad json")
        sup._remember_owner()
        self.assertEqual("owner-x", sup.state["owner"]["name"], "an unreadable file leaves the copy as it is")
        with mock.patch.object(supervisor, "spawn", Recorder()):
            quiet(sup.tick)
        self.assertEqual(
            ("crashed", "owner-x"),
            (self.state_of(d)["sweep_status"], self.state_of(d)["owner"]["name"]),
            "the copy survives the crashed path, where the check-in needs it",
        )
        # a readable manifest without a claim removes the copy: the note has no address then
        doc = json.loads(good)
        for key in ("owner_session_id", "owner_session_name"):
            doc.pop(key)
        support.write_json(manifest_path, doc)
        sup._remember_owner()
        self.assertNotIn("owner", sup.state)

    def test_poison_item_quarantines(self):
        d, sup = self.make([support.entry(f"exp_00{i}", f"x{i}.log", f"t{i}", "true", status="crashed") for i in (1, 2)])
        real_park = outbox.park

        def poisoned_park(sw, flag, now=None):
            if flag.key == "crashed-exp_002-a0":
                raise ValueError("poison")
            return real_park(sw, flag, now)

        with mock.patch.object(outbox, "park", poisoned_park):
            quiet(sup.pass_once)
            items = self.items(d)
            self.assertEqual({"crashed-exp_001-a0", "supervisor_error-crashed-exp_002-a0"}, set(items))
            quarantined = items["supervisor_error-crashed-exp_002-a0"]
            self.assertEqual(
                ("R4", "error", "exp_002", "crashed"),
                (quarantined["kind"], quarantined["severity"], quarantined["experiment_id"], quarantined["reason"]),
            )
            self.assertIn("ValueError: poison", quarantined["excerpt"])
            self.assertTrue(quarantined["guard"].startswith("SUPERVISOR ERROR: "), "it carries its instruction too")
            self.assertEqual(1, common.read_heartbeat(d)["pass"], "the pass completed with a heartbeat")
            # exp_001 (no log, no row) is escalated by the pass that parked it; exp_002 never got that far
            self.assertEqual(
                "TICK attention pending=0 running=0 crashed=1 completed=0 failed=0 escalated=1", sup.state["last_tick_line"]
            )
            self.assertEqual("R4", items["crashed-exp_001-a0"]["kind"])
            self.assertEqual([common.alert_body("flags", kinds="crashed")], [ev["detail"] for ev in self.events(d, "alert")])
            quiet(sup.pass_once)
        self.assertEqual(1, len(self.events(d, "alert")), "a re-parked item is not new news")
        self.assertEqual(2, self.items(d)["supervisor_error-crashed-exp_002-a0"]["count"], "the same quarantine, upserted")
        self.assertEqual(2, common.read_heartbeat(d)["pass"])

    def test_error_and_transport_verdicts(self):
        d, sup = self.make()
        with mock.patch.object(local, "poll", return_value=Observation(verdict="error", detail="tick rc=2")):
            rc = self.run_quietly(sup)
        self.assertEqual(0, rc)
        self.assertEqual("halted", self.state_of(d)["sweep_status"])
        items = self.items(d)
        # `tick_error` is the thing that happened, and the halt parks no second item for it —
        # one event, one item, one alert (the `tick_error_halt` body)
        self.assertEqual({"tick_error"}, set(items))
        self.assertEqual(("R4", "tick rc=2"), (items["tick_error"]["kind"], items["tick_error"]["excerpt"]))
        self.assertTrue(common.is_forced("tick_error"))
        self.assertEqual(["tick_error"], [ev["detail"] for ev in self.events(d, "halt")])
        self.assertEqual([common.alert_body("tick_error_halt")], [ev["detail"] for ev in self.events(d, "alert")])
        d2, sup2 = self.make(name="transport")
        with mock.patch.object(local, "poll", return_value=Observation(verdict="transport", detail="ssh 255")):
            for _ in range(supervisor.TRANSPORT_PARK_AT):
                quiet(sup2.pass_once)
        self.assertEqual(["transport"], list(self.items(d2)))
        self.assertEqual("warning", self.items(d2)["transport"]["severity"])
        self.assertEqual(0, sup2.state["ticks"], "a transport pass is not a tick")

    def test_done_item_kind_follows_report(self):
        d, sup = self.make()
        with open(os.path.join(d, "report.md"), "w") as f:
            f.write("# report\n")
        sup.wait = lambda seconds: False
        self.assertEqual(0, self.run_quietly(sup))
        self.assertEqual("R4", self.items(d)["done"]["kind"], "with a report.md the done item is describe-only")

    def test_a_breaker_never_halts_the_final_pass(self):
        """A breaker that would trip on the pass that finds the sweep done (SLURM's first-wave count can)
        may not turn `done` into `halted` and park a halt item for a sweep with no work left."""
        d, sup = self.make()
        with mock.patch.object(local, "breakers", return_value="first_wave"):
            quiet(sup.pass_once)
        self.assertEqual("done", self.state_of(d)["sweep_status"])
        self.assertEqual([], [key for key in self.items(d) if key.endswith("_halt")])
        self.assertEqual([], self.events(d, "halt"))


class SpawnDecisionTests(support.SweepCase):
    def setUp(self):
        super().setUp()
        self.recorder = Recorder()
        patch = mock.patch.object(supervisor, "spawn", self.recorder)
        patch.start()
        self.addCleanup(patch.stop)

    def make(self, name: str, enabled: bool = True, **limits) -> tuple[str, supervisor.Supervisor]:
        d = self.sweep(
            [support.entry("exp_001", "x.log", "t", "true", status="crashed")],
            name=name,
            checkin={"enabled": enabled, "min_gap_secs": 600, "max_per_day": 12, **limits},
        )
        return d, supervisor.Supervisor(d, interval=1)

    def item(self, sup, key="crashed-exp_001-a1", category="crashed", kind="R1") -> dict:
        item, _created = outbox.park(
            sup.sw, outbox.Flag(category, key=key, experiment_id="exp_001", reason="oom", attempt=1, excerpt="x")
        )
        return outbox.mark(sup.sw, item, kind=kind)

    def spent(self, sweep_dir: str, ago: float, n: int = 1) -> None:
        with open(os.path.join(sweep_dir, "checkins.jsonl"), "a") as f:
            for i in range(n):
                f.write(json.dumps({"stamp": f"s{ago}-{i}", "outcome": "ok", "finished_at": time.time() - ago}) + "\n")

    def test_maybe_spawn_decisions(self):
        with self.subTest("enabled off"):
            d, sup = self.make("off", enabled=False)
            self.item(sup)
            sup.maybe_spawn()
            self.assertEqual([], self.recorder.calls)
        with self.subTest("due item, nothing spent: spawn"):
            d, sup = self.make("due")
            self.item(sup)
            sup.maybe_spawn()
            self.assertEqual([(["crashed-exp_001-a1"], False)], self.recorder.calls)
            self.recorder.calls.clear()
        with self.subTest("in flight: no call"):
            d, sup = self.make("flight")
            item = self.item(sup)
            outbox.hand(sup.sw, [item], "stamp-1", time.time())
            sup.maybe_spawn()
            self.assertEqual([], self.recorder.calls)
        with self.subTest("checkin.lock busy: no call"):
            d, sup = self.make("busy")
            self.item(sup)
            with common.lock(os.path.join(d, "checkin.lock"), 0):
                sup.maybe_spawn()
            self.assertEqual([], self.recorder.calls)
        with self.subTest("per-sweep cap: delayed, one daily_cap alert per 24 h, items stay open"):
            d, sup = self.make("cap")
            self.item(sup)
            self.spent(d, ago=100, n=12)
            sup.maybe_spawn()
            sup.maybe_spawn()
            self.assertEqual([], self.recorder.calls)
            self.assertEqual([common.alert_body("daily_cap")], [ev["detail"] for ev in self.events(d, "alert")])
            self.assertIn("crashed-exp_001-a1", self.items(d))
        with self.subTest("machine cap: delayed"):
            d, sup = self.make("machine")
            self.item(sup)
            for n in range(3):
                other = os.path.join(self.tmp.name, f"other{n}")
                os.makedirs(other)
                registry.register(other, "local", f"other{n}")
                self.spent(other, ago=100, n=8)
            self.assertEqual(24, registry.machine_daily_count(time.time()))
            sup.maybe_spawn()
            self.assertEqual([], self.recorder.calls)
            self.assertEqual([common.alert_body("daily_cap")], [ev["detail"] for ev in self.events(d, "alert")])
            for n in range(3):
                registry.remove(os.path.join(self.tmp.name, f"other{n}"))
        with self.subTest("min_gap holds an unforced item"):
            d, sup = self.make("gap")
            self.item(sup)
            self.spent(d, ago=10)
            sup.maybe_spawn()
            self.assertEqual([], self.recorder.calls)
        with self.subTest("a forced category bypasses min_gap"):
            d, sup = self.make("forced")
            self.item(sup, key="done", category="done", kind="R3")
            self.spent(d, ago=10)
            sup.maybe_spawn()
            self.assertEqual([(["done"], False)], self.recorder.calls)
            self.recorder.calls.clear()
        with self.subTest("final bypasses min_gap and is passed through"):
            d, sup = self.make("final")
            self.item(sup)
            self.spent(d, ago=10)
            sup.maybe_spawn(final=True)
            self.assertEqual([(["crashed-exp_001-a1"], True)], self.recorder.calls)
            self.recorder.calls.clear()
        with self.subTest("a null kind is mechanical: never handed"):
            d, sup = self.make("nullkind")
            self.item(sup, kind=None)
            sup.maybe_spawn()
            self.assertEqual([], self.recorder.calls)

    def test_on_done_false_drops_a_done_only_due_set(self):
        d, sup = self.make("ondone", on_done=False)
        self.item(sup, key="done", category="done", kind="R3")
        sup.maybe_spawn(final=True)
        sup.maybe_spawn(final=True)
        self.assertEqual([], self.recorder.calls)
        self.assertEqual(
            ["on_done false — the finished sweep gets no check-in"],
            [ev["detail"] for ev in self.events(d, "checkin_skipped")],
            "said once, not once per pass",
        )
        self.assertIn("done", self.items(d), "the item stays open for a human")
        # `done` beside another due item is not a done-only request: v1 spawned, so does v2.
        self.item(sup)
        sup.maybe_spawn(final=True)
        self.assertEqual(1, len(self.recorder.calls))
        self.assertEqual(({"crashed-exp_001-a1", "done"}, True), (set(self.recorder.calls[0][0]), self.recorder.calls[0][1]))

    def test_w2_spawn_stand_in_hands_nothing(self):
        mock.patch.stopall()
        patch = mock.patch.object(supervisor, "spawn", supervisor._spawn_unavailable)
        patch.start()
        self.addCleanup(patch.stop)
        d, sup = self.make("standin")
        self.item(sup)
        self.assertIs(supervisor._resolve_spawn(), supervisor._spawn_unavailable)
        sup.maybe_spawn()
        sup.maybe_spawn()
        self.assertEqual(
            ["wrapper not available items=crashed-exp_001-a1"],
            [ev["detail"] for ev in self.events(d, "checkin_skipped")],
        )
        item = self.items(d)["crashed-exp_001-a1"]
        self.assertEqual((None, 0), (item["handed_stamp"], item["hands"]), "nothing is handed without the wrapper")
        self.assertIsNone(sup.state["last_spawn_at"])


def crash_attempt(reason: str) -> dict:
    return {
        "pid": None,
        "gpu": 0,
        "started": "2026-09-02T10:00:00+02:00",
        "ended": "2026-09-02T10:01:00+02:00",
        "status": "crashed",
        "error_type": reason,
    }


class TriageWiringTests(support.SweepCase):
    """The triage step inside `pass_once` — a scriptable crash is fixed and relaunched in the pass that
    saw it, a judgment is parked with its kind, the hold cycle, the spawn decision at the end of the pass,
    the done kinds. Every relaunched worker is a token-carrying bash loop the cleanup TERMs."""

    def crashed(self, eid: str, tail: str, reason: str, command: str, token: str | None = None) -> dict:
        """`token` must be the one the command carries: check.sh finds the relaunched worker by it."""
        log = os.path.join(self.tmp.name, f"{eid}.log")
        with open(log, "w") as f:
            f.write(tail + "\n")
        return support.entry(
            eid, log, token or self.token(), command, status="crashed", error_type=reason, attempts=[crash_attempt(reason)]
        )

    def fixes(self, sweep_dir) -> list:
        path = os.path.join(sweep_dir, "fix_log.json")
        return support.read_json(path) if os.path.isfile(path) else []

    def resolved(self, sweep_dir) -> dict:
        directory = os.path.join(sweep_dir, "attention", "resolved")
        names = sorted(os.listdir(directory)) if os.path.isdir(directory) else []
        return {name: support.read_json(os.path.join(directory, name)) for name in names}

    def two_entries(self, **top) -> tuple[str, str]:
        """A cuda crash that relaunches for $0 (a real worker) beside an unpatterned traceback (R1)."""
        token = self.token()
        entries = [
            self.crashed(
                "e1", "CUDA error: unspecified launch failure\nRX_EXIT_CODE=1", "cuda", support.loop_cmd(token), token
            ),
            self.crashed(
                "e2", 'Traceback (most recent call last)\n  File "t.py"\nValueError: x\nRX_EXIT_CODE=1', "exit", "true"
            ),
        ]
        return self.sweep(entries, **top), token

    def test_reset_relaunches_same_pass(self):
        token = self.token()
        d = self.sweep(
            [
                self.crashed(
                    "e1", "CUDA error: unspecified launch failure\nRX_EXIT_CODE=1", "cuda", support.loop_cmd(token), token
                )
            ]
        )
        sup = supervisor.Supervisor(d, interval=60)
        quiet(sup.pass_once)
        e = self.entries(d)["e1"]
        self.assertEqual(("running", 2, False), (e["status"], len(e["attempts"]), "error_type" in e))
        self.assertTrue(support.workers_alive(token), "relaunched in the pass that saw the crash")
        (fix,) = self.fixes(d)
        self.assertEqual(
            ("e1", 1, "cuda", "transient CUDA error: relaunched unchanged", 1, "tick"),
            (fix["experiment_id"], fix["tier"], fix["error_type"], fix["fix"], fix["attempt"], fix["by"]),
        )
        self.assertEqual({}, self.items(d), "an item never survives its own fix")
        ((name, item),) = self.resolved(d).items()
        self.assertTrue(name.startswith("crashed-e1-a1."))
        self.assertEqual(
            ("supervisor", None, "act", "cuda"),
            (item["resolved_by"], item["kind"], item["triage"]["verdict"], item["triage"]["row"]),
        )
        self.assertEqual("first transient CUDA error — relaunch unchanged", item["triage"]["why"])
        (acted,) = item["triage"]["acted"]
        self.assertEqual(("reset", True, "e1 status=pending"), (acted["action"], acted["ok"], acted["detail"]))
        self.assertEqual(
            "TICK attention pending=0 running=1 crashed=0 completed=0 failed=0 escalated=0", sup.state["last_tick_line"]
        )
        self.assertEqual([], self.events(d, "alert"), "a crash the pass fixed is provenance, not an alert")
        self.assertEqual(["crashed-e1-a1 reset ok=True e1 status=pending"], [ev["detail"] for ev in self.events(d, "triage")])
        self.assertEqual(1, common.read_heartbeat(d)["pass"])
        # the next pass: the relaunched entry is alive, nothing to triage, nothing re-derived
        quiet(sup.pass_once)
        self.assertEqual({}, self.items(d))
        self.assertEqual(1, len(self.fixes(d)))

    def test_hermetic_one_spawn(self):
        d, token = self.two_entries(checkin={"enabled": True})
        recorder = Recorder()
        sup = supervisor.Supervisor(d, interval=60)
        with mock.patch.object(supervisor, "spawn", recorder):
            rc, _text = quiet(sup.tick)
        self.assertIsNone(rc)
        entries = self.entries(d)
        self.assertEqual(("running", "escalated"), (entries["e1"]["status"], entries["e2"]["status"]))
        self.assertTrue(support.workers_alive(token))
        items = self.items(d)
        self.assertEqual(["crashed-e2-a1"], list(items))
        item = items["crashed-e2-a1"]
        self.assertEqual(
            ("R1", "act", "no Tier-1 row matched"), (item["kind"], item["triage"]["verdict"], item["triage"]["why"])
        )
        self.assertIn("root-cause this traceback", item["guard"])
        self.assertIn("ValueError: x", item["excerpt"])
        self.assertEqual([("escalate", True)], [(a["action"], a["ok"]) for a in item["triage"]["acted"]])
        self.assertEqual([(["crashed-e2-a1"], False)], recorder.calls, "exactly one spawn decision, carrying only the residue")
        self.assertEqual(
            [("e1", 1, "tick"), ("e2", 2, "tick")], [(f["experiment_id"], f["tier"], f["by"]) for f in self.fixes(d)]
        )
        self.assertEqual([common.alert_body("flags", kinds="crashed")], [ev["detail"] for ev in self.events(d, "alert")])

    def test_cap_delays_never_drops(self):
        """V3, the audit's fixture: run 1 under the daily cap — the mechanical fix lands by tick, the R1
        item is parked and stays open, one daily_cap alert; run 2 with the cap lifted and the state
        unchanged — the item is due with R1 intact and the spawn sees exactly it."""
        d, token = self.two_entries(checkin={"enabled": True})
        with open(os.path.join(d, "checkins.jsonl"), "w") as f:
            for i in range(12):
                f.write(json.dumps({"stamp": f"s{i}", "outcome": "ok", "finished_at": time.time() - 100}) + "\n")
        recorder = Recorder()
        sup = supervisor.Supervisor(d, interval=60)
        with mock.patch.object(supervisor, "spawn", recorder):
            self.assertIsNone(quiet(sup.tick)[0])
            entries = self.entries(d)
            self.assertEqual(("running", "escalated"), (entries["e1"]["status"], entries["e2"]["status"]))
            self.assertEqual(("e1", "tick"), (self.fixes(d)[0]["experiment_id"], self.fixes(d)[0]["by"]))
            item = self.items(d)["crashed-e2-a1"]
            self.assertEqual(("R1", 0, None), (item["kind"], item["hands"], item["handed_stamp"]))
            self.assertEqual([], recorder.calls)
            alerts = [ev["detail"] for ev in self.events(d, "alert")]
            self.assertIn(common.alert_body("daily_cap"), alerts)
            # a second pass still under the cap: the escalated entry is not re-flagged, the item survives
            self.assertIsNone(quiet(sup.tick)[0])
            self.assertEqual([], recorder.calls)
            self.assertEqual(1, [ev["detail"] for ev in self.events(d, "alert")].count(common.alert_body("daily_cap")))
            self.assertEqual(
                "R1", self.items(d)["crashed-e2-a1"]["kind"], "unseen and terminal, but judged: never auto-resolved"
            )
            # run 2: the cap lifts, nothing else changed
            with open(os.path.join(d, "checkins.jsonl"), "w"):
                pass
            self.assertIsNone(quiet(sup.tick)[0])
        self.assertEqual([(["crashed-e2-a1"], False)], recorder.calls)
        item = self.items(d)["crashed-e2-a1"]
        self.assertEqual(("R1", "no Tier-1 row matched"), (item["kind"], item["triage"]["why"]))
        self.assertIn("root-cause this traceback", item["guard"])
        self.assertEqual(1, len(item["triage"]["acted"]), "the act history is intact")

    def test_hold_cycle(self):
        """P14/P14b/P14c at pass level: a saturated card holds (no fix_log, entry stays crashed), the gate
        is re-run every pass with `since` kept, and the pass the card frees lands the reset AND relaunches."""
        token = self.token()
        d = self.sweep([self.crashed("e1", "", "killed", support.loop_cmd(token), token)])
        sup = supervisor.Supervisor(d, interval=0)
        calls, free = [], [0.02]

        def card(gpu):
            calls.append(gpu)
            return free[0]

        with mock.patch.object(triage, "free_vram_fraction", card):
            quiet(sup.pass_once)
            item = self.items(d)["crashed-e1-a1"]
            self.assertEqual(("hold", None, "killed"), (item["triage"]["verdict"], item["kind"], item["triage"]["row"]))
            self.assertEqual("GPU 0 is saturated (2% free)", item["triage"]["why"])
            since = item["triage"]["since"]
            self.assertLessEqual(item["hold_until"], time.time())
            self.assertEqual("crashed", self.entries(d)["e1"]["status"])
            self.assertEqual([], self.fixes(d), "a hold writes no fix_log line")
            self.assertEqual([0], calls)
            self.assertEqual([common.alert_body("flags", kinds="crashed")], [ev["detail"] for ev in self.events(d, "alert")])
            quiet(sup.pass_once)
            item = self.items(d)["crashed-e1-a1"]
            self.assertEqual(
                (since, 2, [0, 0]), (item["triage"]["since"], item["count"], calls), "re-checked, dated from the first hold"
            )
            free[0] = 0.7
            quiet(sup.pass_once)
            self.assertEqual([0, 0, 0], calls)
        e = self.entries(d)["e1"]
        self.assertEqual(("running", 2), (e["status"], len(e["attempts"])))
        self.assertTrue(support.workers_alive(token), "the pass the card frees is the pass the reset lands and relaunches")
        self.assertEqual({}, self.items(d))
        self.assertEqual(("killed", "tick"), (self.fixes(d)[0]["error_type"], self.fixes(d)[0]["by"]))
        self.assertEqual(1, len(self.events(d, "alert")), "the hold was announced once; the fix is not news")

    def test_hold_max_becomes_residue(self):
        d = self.sweep([self.crashed("e1", "", "killed", "true")])
        sup = supervisor.Supervisor(d, interval=0)
        with mock.patch.object(triage, "free_vram_fraction", return_value=0.02):
            quiet(sup.pass_once)
            item = self.items(d)["crashed-e1-a1"]
            outbox.mark(sup.sw, item, triage=dict(item["triage"], since=time.time() - common.HOLD_MAX_SECS - 60))
            quiet(sup.pass_once)
        item = self.items(d)["crashed-e1-a1"]
        self.assertEqual(("R2", "residue"), (item["kind"], item["triage"]["verdict"]))
        self.assertRegex(
            item["guard"],
            r"^held 3\.0h: the card is still saturated \(GPU 0 is saturated \(2% free\)\) — relaunch it elsewhere",
        )
        self.assertEqual("crashed", self.entries(d)["e1"]["status"])
        self.assertEqual([], self.fixes(d))
        self.assertEqual(["crashed-e1-a1"], [i["id"] for i in outbox.due(sup.sw, time.time())], "residue now: due for a run")

    # -- a memory wait a session hands to the pass (`rx.py edit wait-memory`) ---------------------------

    def oom_sweep(self, **top) -> tuple[str, supervisor.Supervisor, str]:
        """An OOM'd entry after one pass: its item is R2 (the `oom` row has no act). Interval 0: every hold has
        run out by the next pass, so each pass re-plans it."""
        token = self.token()
        tail = "torch.cuda.OutOfMemoryError: CUDA out of memory\nRX_EXIT_CODE=1"
        d = self.sweep([self.crashed("e1", tail, "oom", support.loop_cmd(token), token)], **top)
        sup = supervisor.Supervisor(d, interval=0)
        quiet(sup.pass_once)
        self.assertEqual(
            ("R2", "oom"), (self.items(d)["crashed-e1-a1"]["kind"], self.items(d)["crashed-e1-a1"]["triage"]["row"])
        )
        return d, sup, token

    def wait_memory(self, d: str, *argv: str, headless: bool = False) -> None:
        env = {"RX_LOCAL_CHECKIN": "1"} if headless else {}
        with mock.patch.dict(os.environ, env):
            rc, text = quiet(
                cli.main, ["edit", "--sweep-dir", d, "wait-memory", "--id", "e1", *argv, "--fix", "transient co-tenant OOM"]
            )
        self.assertEqual(0, rc, text)

    def test_wait_memory_resets_once_the_card_has_room(self):
        """The pass that finds room resets the entry (`by: "tick"`, the requester's text), relaunches it and closes
        the item; the fix log holds the request and the reset."""
        d, sup, token = self.oom_sweep()
        self.wait_memory(d)
        with mock.patch.object(triage, "free_vram_fraction", return_value=0.7):
            quiet(sup.pass_once)
        e = self.entries(d)["e1"]
        self.assertEqual(("running", 2), (e["status"], len(e["attempts"])))
        self.assertTrue(support.workers_alive(token), "reset and relaunched in the pass that found room")
        self.assertEqual({}, self.items(d), "the reset closes the item")
        ((_name, item),) = self.resolved(d).items()
        self.assertEqual(("supervisor", "act", "oom"), (item["resolved_by"], item["triage"]["verdict"], item["triage"]["row"]))
        self.assertEqual("the requested memory wait is over: GPU 0 has 70% free (it waited for 20%)", item["triage"]["why"])
        self.assertEqual([("wait_memory", "user"), ("oom", "tick")], [(f["error_type"], f["by"]) for f in self.fixes(d)])
        self.assertEqual(
            "memory-gated reset to pending (GPU 0: 70% free, the wait asked for 20%); requested by user: transient co-tenant OOM",
            self.fixes(d)[1]["fix"],
        )

    def test_wait_memory_holds_while_the_card_is_short(self):
        """A card short of the wait holds the item with no kind (never handed), re-checked every pass with `since`
        kept from the request and no fix_log line; a card nothing can read counts as full; `--free 0.9` holds at
        half the card free and resets at 95 %."""
        d, sup, _token = self.oom_sweep()
        self.wait_memory(d, "--free", "0.9")
        since = self.items(d)["crashed-e1-a1"]["wait_memory"]["at"]
        calls, free = [], [None]

        def card(gpu):
            calls.append(gpu)
            return free[0]

        with mock.patch.object(triage, "free_vram_fraction", card):
            for value, why in (
                (0.02, "GPU 0 has 2% free; the requested memory wait resets at 90%"),
                (None, "nothing here can read GPU 0 (nvidia-smi missing or failing)"),
                (0.5, "GPU 0 has 50% free; the requested memory wait resets at 90%"),
            ):
                free[0] = value
                quiet(sup.pass_once)
                item = self.items(d)["crashed-e1-a1"]
                self.assertEqual(
                    ("hold", since, None, why),
                    (item["triage"]["verdict"], item["triage"]["since"], item["kind"], item["triage"]["why"]),
                )
                self.assertEqual("crashed", self.entries(d)["e1"]["status"])
                self.assertEqual([], outbox.due(sup.sw, time.time()), "a hold of the pass's is never handed")
            self.assertEqual(([0, 0, 0], 1), (calls, len(self.fixes(d))), "re-checked every pass; the one line is the request")
            free[0] = 0.95
            quiet(sup.pass_once)
        self.assertEqual(("running", {}), (self.entries(d)["e1"]["status"], self.items(d)))

    def test_wait_memory_past_hold_max_is_r2_and_handed_again(self):
        """The check-in that asked for the wait (headless) finished with an `ok` record for the item, which
        `outbox.handed` counts as handed-and-done. A wait past HOLD_MAX_SECS turns the item into the R2 a pass-made
        hold becomes, and the pass moves `changed_at`, so the next spawn hands it again."""
        d, sup, _token = self.oom_sweep(checkin={"enabled": True, "min_gap_secs": 0})
        handed_at = time.time()
        outbox.hand(sup.sw, [self.items(d)["crashed-e1-a1"]], "stamp-1", handed_at)
        with open(os.path.join(d, "checkins.jsonl"), "w") as f:
            f.write(
                json.dumps({"stamp": "stamp-1", "outcome": "ok", "finished_at": handed_at, "delivery": {"ok": None}}) + "\n"
            )
        self.wait_memory(d, headless=True)
        recorder = Recorder()
        with (
            mock.patch.object(supervisor, "spawn", recorder),
            mock.patch.object(triage, "free_vram_fraction", return_value=0.02),
        ):
            self.assertIsNone(quiet(sup.tick)[0])
            item = self.items(d)["crashed-e1-a1"]
            self.assertEqual(("hold", None, "checkin"), (item["triage"]["verdict"], item["kind"], item["wait_memory"]["by"]))
            self.assertEqual([], recorder.calls, "held: nothing to hand")
            outbox.mark(sup.sw, item, triage=dict(item["triage"], since=time.time() - common.HOLD_MAX_SECS - 60))
            self.assertIsNone(quiet(sup.tick)[0])
        item = self.items(d)["crashed-e1-a1"]
        self.assertEqual(("R2", "residue"), (item["kind"], item["triage"]["verdict"]))
        self.assertRegex(
            item["guard"],
            r"^held 3\.0h: the card is still saturated \(GPU 0 has 2% free; the requested memory wait resets at 20%\) — "
            "relaunch it elsewhere",
        )
        self.assertGreater(item["changed_at"], handed_at, "news for the next run, not for the run that asked")
        self.assertEqual([(["crashed-e1-a1"], False)], recorder.calls, "handed again")
        self.assertEqual("crashed", self.entries(d)["e1"]["status"])

    def test_p19_garbled_checkin_never_crashes(self):
        token = self.token()
        d = self.sweep(
            [
                self.crashed(
                    "e1", "CUDA error: unspecified launch failure\nRX_EXIT_CODE=1", "cuda", support.loop_cmd(token), token
                )
            ],
            checkin="yes",
        )
        recorder = Recorder()
        sup = supervisor.Supervisor(d, interval=60)
        self.assertFalse(sup.sw.limits["enabled"], "a garbled block reads as off at the gate")
        with mock.patch.object(supervisor, "spawn", recorder):
            rc, _text = quiet(sup.tick)
        self.assertEqual((None, 0, 1), (rc, sup.strikes, common.read_heartbeat(d)["pass"]))
        self.assertEqual("running", self.entries(d)["e1"]["status"], "the $0 fix does not depend on the paid rung")
        self.assertEqual([], recorder.calls)
        self.assertEqual([], self.events(d, "checkin_skipped"))

    def test_done_kinds_local_skeleton_and_slurm_none(self):
        """P9: a finished local sweep gets the SLOT skeleton once and a `done` R3; the narrative filled -> R4.
        P24/P24b: a SLURM sweep gets NO skeleton and its `done` R3 points at resources/report.md."""
        d = self.sweep(
            [
                support.entry("e1", "x.log", "t", "python train.py", status="completed", runtime_min=23),
                support.entry("e2", "y.log", "t2", "python train.py --seed 2", status="failed"),
            ]
        )
        support.write_json(
            os.path.join(d, "fix_log.json"),
            [{"experiment_id": "e2", "error_type": "cuda", "fix": "relaunched once", "tier": 1, "by": "tick"}],
        )
        sup = supervisor.Supervisor(d, interval=1)
        sup.wait = lambda seconds: False
        self.assertEqual(0, quiet(sup.run)[0])
        with open(os.path.join(d, "report.md")) as f:
            report = f.read()
        self.assertIn("<!-- SLOT: headline", report)
        self.assertIn("- e2: cuda -> relaunched once (tier 1, by tick)", report)
        self.assertIn("| e1 | python train.py | completed | 23 | 0 |  |", report)
        self.assertIn("Provenance: 1 completed, 1 failed/escalated, 1 recorded fixes.", report)
        item = self.items(d)["done"]
        self.assertEqual(("R3", supervisor.SLOT_GUARD), (item["kind"], item["guard"]))
        # a later pass: no second writer, R3 while the SLOT lines remain
        quiet(supervisor.Supervisor(d, interval=1).pass_once)
        with open(os.path.join(d, "report.md")) as f:
            self.assertEqual(report, f.read())
        self.assertEqual("R3", self.items(d)["done"]["kind"])
        # the narrative filled: describe-only
        with open(os.path.join(d, "report.md"), "w") as f:
            f.write("# Experiment Report\n\nAll done.\n")
        quiet(supervisor.Supervisor(d, interval=1).pass_once)
        item = self.items(d)["done"]
        self.assertEqual(("R4", supervisor.REPORTED_GUARD), (item["kind"], item["guard"]))
        # P24: a slurm sweep through a stub backend whose report_skeleton returns None
        mirror = os.path.join(self.tmp.name, "mirror")
        os.makedirs(mirror)
        stub = mock.Mock()
        stub.name = "slurm"
        stub.supervisable = True
        stub.load = lambda sweep_dir: common.Sweep(dir=sweep_dir, backend="slurm", name="p24", limits={"enabled": False})
        stub.poll = lambda sw: Observation()
        stub.launch = lambda sw: []
        stub.digest = lambda sw: ("done", "TICK done pending=0 running=0 crashed=0 completed=4 failed=0 escalated=0")
        stub.breakers = lambda sw, ob: None
        stub.terminal = lambda sw, experiment_id: False
        stub.report_skeleton = lambda sw: None
        stub.flag_lines = lambda flags: []
        sup = supervisor.Supervisor(mirror, interval=1, backend=stub)
        quiet(sup.pass_once)
        self.assertFalse(os.path.exists(os.path.join(mirror, "report.md")), "no local-shaped skeleton on a SLURM sweep")
        item = self.items(mirror)["done"]
        self.assertEqual("R3", item["kind"])
        self.assertIn("resources/report.md", item["guard"])
        self.assertIn(
            f"rx.py report --sweep-dir {mirror} --save", item["guard"], "the command renders it, no hand-written report"
        )
        with open(os.path.join(mirror, "report.md"), "w") as f:
            f.write("# report\n")
        quiet(sup.pass_once)
        self.assertEqual("R4", self.items(mirror)["done"]["kind"])

    def test_one_remote_act_per_pass(self):
        d = self.sweep([self.crashed(f"e{i}", "x", "cuda", "true") for i in (1, 2)])
        sup = supervisor.Supervisor(d, interval=60)
        applied = []

        def burst_plan(sw, item, now=None):
            return triage.Plan(
                decision="act", action="slurm_escalate", params={"experiment_id": item["experiment_id"]}, cost="burst", why="w"
            )

        def fake_apply(sw, plan, by="tick", locked=False):
            applied.append((plan.action, plan.params["experiment_id"], by, locked))
            # a real act moves the entry, so the next poll does not re-flag it (the pass holds tick.lock)
            local.edit_manifest(
                sw,
                lambda m: [e.update(status="escalated") for e in m["experiments"] if e["id"] == plan.params["experiment_id"]],
                locked=True,
            )
            return True, "burst ok"

        with mock.patch.object(triage, "plan", burst_plan), mock.patch.object(local, "apply", fake_apply):
            quiet(sup.pass_once)
            self.assertEqual([("slurm_escalate", "e1", "tick", True)], applied, "ONE remote-writing act per pass")
            items = self.items(d)
            self.assertEqual(["crashed-e2-a1"], list(items), "the applied one closed itself; the deferred one waits")
            self.assertIsNone(items["crashed-e2-a1"]["triage"])
            self.assertAlmostEqual(time.time() + 60, items["crashed-e2-a1"]["next_attempt_after"], delta=5)
            quiet(sup.pass_once)
            self.assertEqual(["e1", "e2"], [a[1] for a in applied])
            # past half the interval nothing remote starts at all
            sup0 = supervisor.Supervisor(self.sweep([self.crashed("e3", "x", "cuda", "true")], name="late"), interval=0)
            quiet(sup0.pass_once)
            self.assertEqual(2, len(applied))

    def test_triage_exception_is_quarantined(self):
        d = self.sweep([self.crashed("e1", "CUDA error: x", "cuda", "true")])
        sup = supervisor.Supervisor(d, interval=60)
        with mock.patch.object(triage, "plan", side_effect=RuntimeError("planner broke")):
            quiet(sup.pass_once)
        items = self.items(d)
        self.assertEqual({"crashed-e1-a1", "supervisor_error-crashed-e1-a1"}, set(items))
        self.assertIsNone(items["crashed-e1-a1"]["kind"], "the item itself stays mechanical")
        self.assertEqual("R4", items["supervisor_error-crashed-e1-a1"]["kind"])
        self.assertIn("planner broke", items["supervisor_error-crashed-e1-a1"]["excerpt"])
        self.assertEqual((1, "crashed"), (common.read_heartbeat(d)["pass"], self.entries(d)["e1"]["status"]))

    def test_contradictory_window_holds_then_closes(self):
        """The idle-floor window: a GPU-less exit is `contradictory` while its log is fresher than
        RX_IDLE_THRESHOLD_S, and the pass HOLDS that item (kind null, never due) instead of classifying it
        R2; once the floor has passed check.sh says `dead`, the crash lands under its own key and the
        contradictory item closes itself as transient, `by: supervisor` — no run was ever due for it."""
        if shutil.which("nvidia-smi"):
            self.skipTest("a GPU box corroborates an exit through GPU=released at once: there is no window")
        token = self.token()
        log = os.path.join(self.tmp.name, "fresh.log")
        with open(log, "w") as f:
            f.write(
                "step 1\nTraceback (most recent call last):\n  File train.py, line 1\nRuntimeError: boom\nRX_EXIT_CODE=1\n"
            )
        d = self.sweep([support.entry("exp_001", log, token, "true", status="running", pid=None)], checkin={"enabled": False})
        sup = supervisor.Supervisor(d, interval=0)
        quiet(sup.pass_once)
        item = self.items(d)["contradictory-exp_001"]
        self.assertEqual(("hold", None, None), (item["triage"]["verdict"], item["kind"], item["triage"]["row"]))
        self.assertEqual(item["created_at"], item["triage"]["since"])
        self.assertIn(f"idle floor {support.IDLE_S}s", item["triage"]["why"])
        self.assertEqual([], outbox.due(sup.sw, time.time()), "a held moment is never handed to a run")
        quiet(sup.pass_once)  # interval 0: the hold ran out at once; still inside the floor -> held again, same date
        item = self.items(d)["contradictory-exp_001"]
        self.assertEqual(("hold", item["created_at"], 2), (item["triage"]["verdict"], item["triage"]["since"], item["count"]))
        time.sleep(support.IDLE_S + 1)
        quiet(sup.pass_once)
        # the crash lands under its own key and, an unpatterned traceback, is escalated with R1 residue in the same pass
        self.assertEqual("escalated", self.entries(d)["exp_001"]["status"])
        self.assertNotIn("contradictory-exp_001", self.items(d))
        crashed = [v for k, v in self.items(d).items() if k.startswith("crashed-exp_001-")]
        self.assertEqual(["R1"], [v["kind"] for v in crashed], list(self.items(d)))
        closed = [v for k, v in self.resolved(d).items() if k.startswith("contradictory-exp_001.")]
        self.assertEqual(["supervisor"], [v["resolved_by"] for v in closed])


def crashed_line(exp_id: str, attempt: int = 1, reason: str = "failed", log: str = "", extra: str = "") -> str:
    return f"CRASHED={exp_id} attempt={attempt} reason={reason} log={log}{extra}\n"


class SlurmFlowTests(support.SlurmCase):
    """v1's `selftest_supervisor_flow` and `selftest_breaker_and_lifecycle`, slurm-flavored: the same
    supervisor over a fake mirror and the STUB_SSH transport (`Supervisor(mirror, interval=…)`)."""

    def test_selftest_supervisor_flow(self):
        """Happy path + auto-requeue + parking + dedup + contradictory + quota + done (v1's s1)."""
        d = self.mirror("s1")
        self.tick(support.tick_line("ok", q=4))
        sup = self.sup(d, interval=60)
        self.pass_once(sup)
        self.assertEqual(
            (1, 4, "TICK ok " + support.counts(q=4)),
            (sup.state["ticks"], sup.state["counts"]["queued"], sup.state["last_tick_line"]),
        )
        self.assertGreater(common.read_heartbeat(d)["ts"], time.time() - 5)
        # auto-requeue: preempted -> helper called, RESULT=requeued, nothing parked
        self.helper("RESULT=requeued\n")
        self.tick(
            support.tick_line("attention", q=3, c=1) + "\n" + crashed_line("exp_001", reason="preempted", log="/fake/x.log")
        )
        self.pass_once(sup)
        self.assertTrue(any("requeue-verbatim" in c for c in self.helper_calls()), "helper not called with requeue-verbatim")
        self.assertNotIn("crashed-exp_001-a1", self.open_keys(d), "auto-requeued crash wrongly parked")
        self.assertEqual(("exp_001", "tick"), (self.fixes(d)[0]["experiment_id"], self.fixes(d)[0]["by"]))
        # park: plain failed -> attention item with the stub-fetched excerpt
        self.tick(support.tick_line("attention", q=2, c=1, d=1) + "\n" + crashed_line("exp_002", log="/fake/y.log"))
        self.pass_once(sup)
        item = self.items(d)["crashed-exp_002-a1"]
        self.assertIn("fake log tail", item["excerpt"], f"excerpt not fetched: {item['excerpt']!r}")
        self.assertEqual(("failed", "exp_002", "R2"), (item["reason"], item["experiment_id"], item["kind"]))
        # embedded excerpt: a CRASHED line carrying excerpt_b64 parks with it directly — no remote fetch
        embedded = base64.b64encode(b"EMBEDDED-EXCERPT: NameError boom").decode()
        self.tick(
            support.tick_line("attention", q=2, c=1, d=1)
            + "\n"
            + crashed_line("exp_005", log="/fake/z.log", extra=f" excerpt_b64={embedded}")
        )
        tails = len([c for c in self.ssh_calls() if "tail -c" in c])
        self.pass_once(sup)
        item5 = self.items(d)["crashed-exp_005-a1"]
        self.assertIn("EMBEDDED-EXCERPT", item5["excerpt"])
        self.assertNotIn("fake log tail", item5["excerpt"], "supervisor fetched remotely despite an embedded excerpt")
        self.assertEqual(tails, len([c for c in self.ssh_calls() if "tail -c" in c]))
        # refused requeue: node_fail budget exhausted -> parked; a re-flagged key is the SAME item (v2's dedup is
        # the upsert: `count` grows, `changed_at` does not — v1 kept count at 1 by skipping the park)
        self.helper("RESULT=refused\nREASON=class_budget_exhausted_needs_exclude\n")
        changed = self.items(d)["crashed-exp_002-a1"]["changed_at"]
        self.tick(
            support.tick_line("attention", q=1, c=2, d=1)
            + "\n"
            + crashed_line("exp_002", log="/fake/y.log")
            + crashed_line("exp_003", attempt=2, reason="node_fail")
        )
        self.pass_once(sup)
        self.assertIn("crashed-exp_003-a2", self.open_keys(d), "refused node_fail parked")
        item = self.items(d)["crashed-exp_002-a1"]
        self.assertEqual((2, changed), (item["count"], item["changed_at"]), "dedup: the re-flag is the same item, not news")
        # contradictory: parked only on the 2nd consecutive tick
        contra = 'CONTRADICTORY=exp_004 jobid=900001_3 check="STATE=COMPLETED SQ=PENDING SA=COMPLETED"\n'
        self.tick(
            support.tick_line("attention", q=1, c=2, d=1)
            + "\n"
            + crashed_line("exp_002", log="/fake/y.log")
            + crashed_line("exp_003", attempt=2, reason="node_fail")
            + contra
        )
        self.pass_once(sup)
        self.assertNotIn("contradictory-exp_004", self.open_keys(d))
        self.pass_once(sup)
        self.assertIn("contradictory-exp_004", self.open_keys(d), "contradictory parked after 2 ticks")
        # quota flag parked
        self.tick(
            support.tick_line("attention", p=2, q=1, c=2, d=1)
            + "\n"
            + crashed_line("exp_002", log="/fake/y.log")
            + crashed_line("exp_003", attempt=2, reason="node_fail")
            + 'QUOTA=2 over=8.0>rem=3.0 note="Meluxina over budget; needs override-quota"\n'
        )
        self.pass_once(sup)
        self.assertIn("quota-b2", self.open_keys(d), "quota parked")
        # done -> the supervisor exits 0 by itself, done item parked (R3, the report guard), state done
        self.tick(support.tick_line("done", d=4))
        rc, _text = quiet(sup.tick)
        self.assertEqual((0, "done"), (rc, self.state_of(d)["sweep_status"]))
        done = self.items(d)["done"]
        self.assertEqual(
            ("R3", supervisor.NO_REPORT_GUARD_SLURM.replace("<dir>", d), "TICK done " + support.counts(d=4)),
            (done["kind"], done["guard"], done["excerpt"]),
        )
        self.assertIn(f"`{paths.RX_CMD} report --sweep-dir {d} --save`", done["guard"])
        alerts = self.alerts(d)
        self.assertIn(common.alert_body("done", tally="4 completed"), alerts)
        self.assertIn(common.alert_body("flags", kinds="crashed"), alerts, "the new-item park alert")
        self.assertTrue(all('say: "check experiments"' in a for a in alerts), "alert missing the check-in phrase")
        # stateless check-in + resolve
        rc, out = quiet(cli.main, ["status", "--sweep-dir", d])
        self.assertEqual(0, rc, out)
        self.assertIn("sweep_status=done", out)
        self.assertIn("open items:", out)
        self.assertIn("crashed-exp_002-a1", out)
        rc, out = quiet(cli.main, ["resolve", "--sweep-dir", d, "--item", "crashed-exp_002-a1"])
        self.assertEqual(0, rc, out)
        self.assertNotIn("crashed-exp_002-a1", self.open_keys(d), "resolve did not move the item")

    def test_selftest_breaker_and_lifecycle(self):
        """First-wave halt -> resume gate; singleton lock; stop file; stopped -> resume; SIGTERM provenance;
        s7/s8 `stop --cancel`'s finalizing tick (v1's s2/s3/s6/s7/s8)."""
        d = self.mirror("s2", knobs={"first_wave_frac": 0.5})
        self.tick(support.tick_line("attention", q=2, c=2) + "\n" + crashed_line("exp_a") + crashed_line("exp_b"))
        sup = self.sup(d, interval=60)
        self.assertIsNone(quiet(sup.tick)[0])
        self.assertEqual({"n": 4, "results": [True, True], "done": False}, sup.state["backend"]["first_wave"])
        self.tick(support.tick_line("ok", q=2, c=2, d=2))  # 2 fails + 2 dones -> 2/4
        rc, _text = quiet(sup.tick)
        self.assertEqual((0, "halted"), (rc, self.state_of(d)["sweep_status"]), "first-wave halt")
        self.assertIn("first_wave_halt", self.open_keys(d), f"halt item missing: {self.open_keys(d)}")
        halts = [a for a in self.alerts(d) if "Halted:" in a and "(first_wave_halt)" in a]
        self.assertEqual(1, len(halts), f"expected exactly 1 first-wave halt alert, got {halts}")
        self.assertEqual(
            ["first_wave_halt: 2/4 of the first wave crashed"], [ev["detail"] for ev in self.events(d, "breaker")]
        )
        rc, text = quiet(cli.main, ["resume", "--sweep-dir", d])
        self.assertEqual((1, True), (rc, "acknowledge-halt" in text), "resume without --acknowledge-halt should refuse")
        self.tick(support.tick_line("done", d=4))
        supervisor.LAST_CHILD = None
        rc, text = quiet(cli.main, ["resume", "--sweep-dir", d, "--acknowledge-halt"])
        self.assertEqual(0, rc, text)
        proc = supervisor.LAST_CHILD
        self.addCleanup(self.stop_supervisor, d, proc)
        self.assertEqual(0, support.child_exit(proc, 30), "post-ack run to done")
        self.assertEqual("done", self.state_of(d)["sweep_status"])
        self.assertEqual(1, len([ev for ev in self.events(d, "halt")]), "the acknowledged wave never re-trips")
        # singleton + stop-file + stopped->resume on a fresh mirror
        d2 = self.mirror("s3")
        self.tick(support.tick_line("ok", q=1))
        rc, proc2, text = self.start_supervisor(d2, interval=1)
        self.assertEqual(0, rc, text)
        rc, text = quiet(supervisor.Supervisor(d2, interval=1).run)
        self.assertEqual(
            (1, True), (rc, "another supervisor holds the lock" in text), "second supervisor should exit 1 (lock)"
        )
        self.assertTrue(support.wait_until(lambda: self.state_of(d2).get("ticks", 0) >= 1, 20))
        rc, text = quiet(cli.main, ["stop", "--sweep-dir", d2])
        self.assertEqual((0, True), (rc, "SLURM jobs untouched" in text), text)
        self.assertEqual(0, support.child_exit(proc2, 10))
        self.assertEqual("stopped", self.state_of(d2)["sweep_status"], "stop file did not stop the supervisor")
        self.tick(support.tick_line("done", d=1))
        supervisor.LAST_CHILD = None
        rc, text = quiet(cli.main, ["resume", "--sweep-dir", d2])
        self.assertEqual(0, rc, text)
        proc3 = supervisor.LAST_CHILD
        self.addCleanup(self.stop_supervisor, d2, proc3)
        self.assertEqual(0, support.child_exit(proc3, 30), "stopped -> resume -> done")
        self.assertEqual("done", self.state_of(d2)["sweep_status"])
        # every real remote call suppresses the login banner; the selftest's stub override is untouched
        self.assertIn("LogLevel=ERROR", " ".join(slurm.ssh_base({"ssh_host": "example", "ssh_port": 22})))
        self.assertNotIn("LogLevel", " ".join(slurm.ssh_base({"ssh_base": ["bash", "stub"]})))
        # external SIGTERM leaves a provenance line in events.jsonl before the process dies
        d3 = self.mirror("s6")
        self.tick(support.tick_line("ok", q=1))
        rc, proc4, text = self.start_supervisor(d3, interval=1)
        self.assertEqual(0, rc, text)
        os.kill(proc4.pid, signal.SIGTERM)
        self.assertEqual(0, support.child_exit(proc4, 15), "supervisor exit on SIGTERM")
        self.assertTrue(any("SIGTERM received" in ev["detail"] for ev in self.events(d3, "supervisor")))
        self.assertEqual("running", self.state_of(d3)["sweep_status"], "SIGTERM must not rewrite sweep_status")
        # s7 `stop --cancel` finalizes with --cancel-pending; s8 a pending-only sweep still runs that tick, no cancel.sh
        d4 = self.mirror("s7")
        support.write_atomic(
            os.path.join(self.ctl, "manifest_out.json"),
            json.dumps(
                {
                    "experiments": [
                        {"id": "exp_1", "status": "queued", "slurm_array_jobid": "900123", "slurm_array_taskid": 0},
                        {"id": "exp_2", "status": "pending"},
                    ]
                }
            ),
        )
        self.tick(support.tick_line("ok", d=1))
        since = len(self.ssh_calls())
        rc, text = quiet(cli.main, ["stop", "--sweep-dir", d4, "--cancel"])
        self.assertEqual(0, rc, text)
        calls = self.ssh_calls()[since:]
        ticks = [c for c in calls if "slurm_tick.py" in c]
        self.assertEqual(
            (1, True), (len(ticks), "--cancel-pending" in ticks[0]), f"s7 expected exactly one finalizing tick: {calls}"
        )
        self.assertTrue(
            any("cancel.sh" in c and "900123_0" in c and "--manifest" in c for c in calls),
            f"s7 active jobid not scancelled with --manifest (pending elements would never finalize): {calls}",
        )
        self.assertIn("CANCELLED=900123_0", text)
        self.assertIn("# finalizing tick", text)
        d5 = self.mirror("s8")
        support.write_atomic(
            os.path.join(self.ctl, "manifest_out.json"),
            json.dumps({"experiments": [{"id": "exp_1", "status": "pending"}, {"id": "exp_2", "status": "pending"}]}),
        )
        since = len(self.ssh_calls())
        rc, text = quiet(cli.main, ["stop", "--sweep-dir", d5, "--cancel"])
        calls = self.ssh_calls()[since:]
        ticks = [c for c in calls if "slurm_tick.py" in c]
        self.assertEqual(
            (0, 1, True),
            (rc, len(ticks), "--cancel-pending" in ticks[0]),
            f"s8 pending-only cancel must run the --cancel-pending tick: {calls}",
        )
        self.assertFalse(any("cancel.sh" in c for c in calls), f"s8 cancel.sh ran with no active jobids: {calls}")
        self.assertIn("CANCELLED= (no active jobids in the manifest)", text)
        local_dir = self.sweep([support.entry("e1", "x.log", "t", "true", status="completed")], name="localstop")
        rc, text = quiet(cli.main, ["stop", "--sweep-dir", local_dir, "--cancel"])
        self.assertEqual(2, rc, "--cancel is a SLURM verb")


class VerbTests(support.SweepCase):
    def test_start_via_cli_is_0_whatever_the_survey_warning_does(self):
        """`rx.py start` exits 0 for a started supervisor: the post-start `warn_if_no_cron` call is
        advisory — its module missing (a SystemExit refusal, not an Exception) or raising never turns a
        started sweep into a failed verb."""
        d = self.sweep([support.entry("exp_001", "x.log", "t", "true", status="completed")])
        supervisor.LAST_CHILD = None
        rc, text = quiet(cli.main, ["start", "--sweep-dir", d, "--interval", "1"])
        proc = supervisor.LAST_CHILD
        if proc is not None:
            self.addCleanup(self.stop_supervisor, d, proc)
        self.assertEqual(0, rc, text)
        self.assertIn("supervisor_pid=", text)

    def test_a_headless_run_may_not_resolve_a_crash_item_whose_entry_still_reads_crashed(self):
        """The edit verbs close a crash item with its entry, and a memory wait keeps it open for the pass. A run
        that resolves it instead loses the wait, and the next pass parks the crash again."""
        d = self.sweep([support.entry("exp_001", "x.log", "t", "true", status="crashed")])
        sw = local.load(d)
        key = "crashed-exp_001-a1"
        item, _created = outbox.park(sw, outbox.Flag("crashed", key=key, experiment_id="exp_001", reason="oom", attempt=1))
        outbox.hand(sw, [item], "stamp-1", time.time())
        with mock.patch.dict(os.environ, {"RX_LOCAL_CHECKIN": "1"}):
            rc, text = quiet(cli.main, ["resolve", "--sweep-dir", d, "--item", key])
        self.assertEqual((3, True), (rc, "its entry still reads `crashed`" in text), text)
        self.assertIn("after `rx.py edit wait-memory` it stays open", text)
        self.assertEqual([key], [i["id"] for i in outbox.open_items(sw)], "left open")
        rc, text = quiet(cli.main, ["resolve", "--sweep-dir", d, "--item", key])
        self.assertEqual((0, f"resolved {key} by=user\n"), (rc, text), "a user session is not refused")

    def test_resolve_by_is_from_marker(self):
        # the entry is `escalated`, as the pass leaves it for a crash it hands on: a run may close that item
        d = self.sweep([support.entry("exp_001", "x.log", "t", "true", status="escalated")])
        sw = local.load(d)
        item, _created = outbox.park(
            sw, outbox.Flag("crashed", key="crashed-exp_001-a1", experiment_id="exp_001", reason="oom", attempt=1)
        )
        outbox.hand(sw, [item], "stamp-1", time.time())
        with mock.patch.dict(os.environ, {"RX_LOCAL_CHECKIN": "1"}):
            rc, text = quiet(cli.main, ["resolve", "--sweep-dir", d, "--item", "crashed-exp_001-a1"])
        self.assertEqual((0, "resolved crashed-exp_001-a1 by=model\n"), (rc, text))
        resolved = os.listdir(os.path.join(d, "attention", "resolved"))
        self.assertEqual(1, len(resolved))
        self.assertEqual("model", support.read_json(os.path.join(d, "attention", "resolved", resolved[0]))["resolved_by"])
        outbox.park(sw, outbox.Flag("crashed", key="crashed-exp_001-a2", experiment_id="exp_001", reason="oom", attempt=2))
        with mock.patch.dict(os.environ, {"RX_SLURM_CHECKIN": "1"}):
            rc, text = quiet(cli.main, ["resolve", "--sweep-dir", d, "--item", "crashed-exp_001-a2"])
        self.assertEqual(3, rc, "a run that was never handed the item may not close it")
        self.assertIn("never handed", text)
        rc, text = quiet(cli.main, ["resolve", "--sweep-dir", d, "--item", "crashed-exp_001-a2"])
        self.assertEqual((0, "resolved crashed-exp_001-a2 by=user\n"), (rc, text))
        rc, text = quiet(cli.main, ["resolve", "--sweep-dir", d, "--item", "crashed-exp_001-a2"])
        self.assertEqual(1, rc, "closing twice is reported, not an error in the outbox")

    def test_status_of_a_missing_folder_names_the_path_not_a_corrupt_manifest(self):
        missing = os.path.join(self.tmp.name, "nope")
        rc, text = quiet(cli.main, ["status", "--sweep-dir", missing])
        self.assertEqual(2, rc, text)
        self.assertIn(f"no such sweep folder: {missing}", text)
        self.assertNotIn("manifest", text)

    def test_status_attention_and_registry(self):
        log = os.path.join(self.tmp.name, "oom.log")
        with open(log, "w") as f:
            f.write("CUDA out of memory\nRX_EXIT_CODE=1\n")  # a guarded row: the entry stays crashed, the item is R2
        d = self.sweep([support.entry("exp_001", log, "t", "true", status="crashed")])
        sup = supervisor.Supervisor(d, interval=1)
        quiet(sup.pass_once)
        rc, text = quiet(cli.main, ["status", "--sweep-dir", d])
        self.assertEqual(0, rc, text)
        self.assertIn("last_tick_line: TICK attention pending=0 running=0 crashed=1 completed=0 failed=0 escalated=0", text)
        self.assertIn("crashed-exp_001-a0  crashed  kind=R2  error  hands=0", text)
        self.assertIn(f"pid={os.getpid()} pass=1 alive=yes", text, "the in-process pass beat with this process's pid")
        rc, text = quiet(cli.main, ["status", "--sweep-dir", d, "--json", "--refresh"])
        self.assertEqual(0, rc, text)
        facts = json.loads(text)
        self.assertEqual(["crashed-exp_001-a0"], [i["id"] for i in facts["open_items"]])
        self.assertEqual(
            "TICK attention pending=0 running=0 crashed=1 completed=0 failed=0 escalated=0", facts["refreshed"]["line"]
        )
        self.assertEqual([f"CRASHED=exp_001 attempt=0 reason=exit log={log}"], facts["refreshed"]["flags"])
        rc, text = quiet(cli.main, ["attention", "--sweep-dir", d])
        self.assertEqual(0, rc)
        self.assertIn("crashed-exp_001-a0", text)
        with contextlib.chdir(d):
            rc, text = quiet(cli.main, ["attention"])
        self.assertEqual((0, True), (rc, "crashed-exp_001-a0" in text), "--sweep-dir defaults to a cwd holding a manifest")
        gone = os.path.join(self.tmp.name, "gone")
        done = self.sweep([support.entry("exp_001", "x.log", "t", "true", status="completed")], name="done")
        common.atomic_write_json(os.path.join(done, "state.json"), {"sweep_status": "done"})
        for path in (gone, done, d):
            registry.register(path, "local", os.path.basename(path))
        rc, text = quiet(cli.main, ["registry"])
        self.assertEqual(3, sum(1 for line in text.splitlines() if "backend=local" in line))
        rc, text = quiet(cli.main, ["registry", "--prune"])
        self.assertEqual(0, rc)
        self.assertEqual([d], [row["dir"] for row in registry.rows()])
        self.assertEqual(
            {f"pruned {gone}", f"pruned {done}"}, {line for line in text.splitlines() if line.startswith("pruned ")}
        )

    def test_selftest_and_measure_are_verbs(self):
        """The two developer verbs, both registered and both parsing.

        `selftest` is deliberately not EXECUTED here: it runs `scripts/rx/tests/run_all.sh`, which runs
        this suite, so a case that called the handler would recurse. What is pinned is that the verb
        exists, that its parser is clean, and that `measure` really is the script's own entry point
        (same argv, same JSON) rather than a second copy of it.
        """
        self.assertEqual({"selftest", "measure"}, {"selftest", "measure"} & set(cli.VERBS))
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as ctx:
            cli.main(["selftest", "--help"])
        self.assertEqual(0, ctx.exception.code, "`rx.py selftest --help` exits 0 without running the gate")
        self.assertTrue(os.path.isfile(cli.RUN_ALL_SH), cli.RUN_ALL_SH)
        rc, text = quiet(cli.main, ["measure", "--json"])
        if not os.path.isfile(os.path.join(os.path.dirname(cli.__file__), "measure.py")):
            # a distribution without measure.py: the verb stays registered and refuses with rc 2
            self.assertEqual((2, True), (rc, "not included in this distribution" in text), text)
            return
        self.assertEqual(0, rc, text)
        facts = json.loads(text)
        self.assertEqual("working tree", facts["rev"])
        self.assertIn("rx.py", facts["processes"])
        self.assertTrue(facts["files"], "the file set is never empty")
        rc, text = quiet(cli.main, ["measure"])
        self.assertEqual((0, True), (rc, text.startswith("rx measure — revision working tree")), text)

    def test_no_report_guard_names_sections_report_md_has(self):
        """The R3 guard sends a check-in to `resources/report.md` BY SECTION NAME, so a name that file
        does not carry sends the run looking for a heading that is not there (RT lens 1, finding 7)."""
        with open(os.path.join(local.CLAUDE_DIR, "skills", "run-experiments", "resources", "report.md")) as f:
            report_md = f.read()
        for name in ("Template", "Fill rule"):
            self.assertIn(name, supervisor.NO_REPORT_GUARD, f"the guard no longer names {name!r}")
            self.assertIn(name, report_md, f"the R3 guard names a section report.md does not have: {name!r}")

    def test_no_sweep_dir_is_a_usage_error(self):
        with contextlib.chdir(self.tmp.name):
            rc, text = quiet(cli.main, ["status"])
        self.assertEqual((2, True), (rc, "--sweep-dir is required" in text))


if __name__ == "__main__":
    unittest.main()
