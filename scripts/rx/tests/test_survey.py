"""rx.survey: the cron rung — the walk, the $0 restart, the alerts, the crontab verbs.

The acceptance suite is v1's watchdog/survey story (its probe's `selftest`, cases C1–C17 and
N1–N8), ported case for case. Three families FLIP, because v2 answers a dead clock differently:

    C16 / C17 / N1   v1 spawned the paid wrapper on a dead clock. v2 RESTARTS the supervisor
                     in-process for $0 and spawns only when that failed with nothing alive — so
                     these assert the restart happened AND that the stub `claude` recorded no call.
    N4               v1's "foreign" was the owner SESSION. v2's is the HOST ($HOME is NFS-shared),
                     which is the hole the host field closes; the "never writes an owner_* field" half is
                     kept verbatim.
    N6               inverted: a supervisor never surveys a peer. v1 wired the survey into both
                     clocks (`SURVEY_EVERY`); v2 has exactly one surveyor, the cron line.
    N8               RETIRED with the reaper (v2 retires `checkin.running`/`checkin.request`).
                     Its guarantee — a run that died leaves its items due again — is now
                     `outbox.handed`, asserted here at the survey level as `no_reaper_needed`.

No case runs the real `claude` (`RX_CLAUDE_BIN` -> stub_claude.py), the real `crontab` for anything
but `-l` (`RX_CRONTAB_BIN` -> a stub written into the case's tempdir), or a real `rx.py start`
(`local.RX_PY` -> a fake that records its argv) — except the dead-supervisor case, which starts a real
supervisor in a tempdir and stops it again, because a $0 restart that is never really performed is
not a receipt.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from rx import (
    checkin,
    common,
    outbox,
    paths,
    registry,
    site_defaults,
    supervisor,
    survey,
)
from rx.backends import local
from rx.tests import support

HERE = os.path.dirname(os.path.abspath(__file__))
STUB_CLAUDE = os.path.join(HERE, "stub_claude.py")

# A stand-in for `rx.py`: records the argv the survey's restart ran and returns the rc the case
# chose. `local.start_argv` builds [python, RX_PY, "start", ...], so patching the module constant is
# the whole seam — the argv the survey renders is unchanged.
FAKE_RX = """#!/usr/bin/env python3
import json, os, sys

ctl = os.environ["RX_FAKE_RX_DIR"]
with open(os.path.join(ctl, "start_calls"), "a") as f:
    f.write(json.dumps(sys.argv[1:]) + "\\n")
try:
    with open(os.path.join(ctl, "start_rc")) as f:
        rc = int((f.read().strip() or "0"))
except OSError:
    rc = 0
if rc:
    print("refused: the fake rx.py was told to refuse", file=sys.stderr)
else:
    print("supervisor_pid=1 log=fake")
sys.exit(rc)
"""

# A stand-in for `crontab`: `-l` serves the canned file (absent -> rc 1, which is how cron says "no
# crontab for this user"), `-` records what was written. Nothing else is accepted, so a test can
# never reach the real crontab with a mutating verb. A `read_fails` file makes `-l` fail the way its
# content says: `hang` outlives the caller's timeout, anything else is printed as an rc-1 error.
FAKE_CRONTAB = """#!/usr/bin/env python3
import os, sys, time

ctl = os.environ["RX_FAKE_CRON_DIR"]
args = sys.argv[1:]
if args == ["-l"] and os.path.exists(os.path.join(ctl, "read_fails")):
    with open(os.path.join(ctl, "read_fails")) as f:
        how = f.read()
    if how == "hang":
        time.sleep(5)
    print(how, file=sys.stderr)
    sys.exit(1)
if args == ["-l"]:
    try:
        with open(os.path.join(ctl, "crontab_l")) as f:
            sys.stdout.write(f.read())
    except OSError:
        print("no crontab for nobody", file=sys.stderr)
        sys.exit(1)
    sys.exit(0)
if args == ["-"]:
    body = sys.stdin.read()
    with open(os.path.join(ctl, "crontab_written"), "w") as f:
        f.write(body)
    sys.exit(0)
print(f"the stub crontab refuses {args!r}", file=sys.stderr)
sys.exit(2)
"""


class Args:
    """What `cli.py` hands `survey.command`."""

    def __init__(self, state_dir=None, json=False):
        self.state_dir = state_dir
        self.json = json


class SurveyCase(support.SweepCase):
    def setUp(self):
        super().setUp()
        self.ctl = os.path.join(self.tmp.name, "stub")
        self.cron = os.path.join(self.tmp.name, "cron")
        self.fake = os.path.join(self.tmp.name, "fakerx")
        for d in (self.ctl, self.cron, self.fake):
            os.makedirs(d)
        self.fake_rx = self._script(os.path.join(self.fake, "rx.py"), FAKE_RX)
        self.fake_crontab = self._script(os.path.join(self.cron, "crontab"), FAKE_CRONTAB)
        env = mock.patch.dict(
            os.environ,
            {
                "RX_CLAUDE_BIN": STUB_CLAUDE,
                "RX_STUB_DIR": self.ctl,
                "RX_CRONTAB_BIN": self.fake_crontab,
                "RX_FAKE_CRON_DIR": self.cron,
                "RX_FAKE_RX_DIR": self.fake,
            },
        )
        env.start()
        self.addCleanup(env.stop)
        # Every case but the dead-supervisor case restarts through the fake; that one patches it back.
        rx_py = mock.patch.object(local, "RX_PY", self.fake_rx)
        rx_py.start()
        self.addCleanup(rx_py.stop)
        checkin.LAST_CHILD = None
        self.addCleanup(self.reap_child)

    @staticmethod
    def _script(path: str, body: str) -> str:
        with open(path, "w") as f:
            f.write(body)
        os.chmod(path, 0o755)
        return path

    def reap_child(self) -> None:
        proc = checkin.LAST_CHILD
        if proc is not None and proc.poll() is None:
            proc.terminate()  # SIGTERM, never KILL
            support.child_exit(proc, 10)

    # -- fixtures ---------------------------------------------------------------

    def v2_local(self, name: str, statuses, beat_age=None, checkin_block=None, register=True) -> str:
        """A v2 local sweep: manifest + (optionally) the ONE heartbeat, registered in sweeps.json."""
        entries = [
            support.entry(f"exp_{i}", os.path.join(self.tmp.name, name, f"{i}.log"), f"tok{i}", "true", status=s)
            for i, s in enumerate(statuses)
        ]
        sweep_dir = self.sweep(entries, name=name, checkin=checkin_block)
        if beat_age is not None:
            support.beat(sweep_dir, beat_age)
        if register:
            registry.register(sweep_dir, "local", name, self.state)
        return sweep_dir

    def v2_slurm(self, name: str, status: str = "running", beat_age=None, checkin_block=None, register=True) -> str:
        sweep_dir = os.path.join(self.tmp.name, name)
        support.mirror(sweep_dir, name, status, checkin=checkin_block)
        if beat_age is not None:
            support.beat(sweep_dir, beat_age)
        if register:
            registry.register(sweep_dir, "slurm", name, self.state)
        return sweep_dir

    # -- driving ----------------------------------------------------------------

    def survey(self, json_mode: bool = False):
        """`rx.py survey` in-process: (rc, stdout+stderr)."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            rc = survey.command(Args(state_dir=self.state, json=json_mode))
        return rc, out.getvalue()

    def report(self):
        """The `--json` report, parsed. The log goes to stderr under --json, so stdout is the object."""
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = survey.command(Args(state_dir=self.state, json=True))
        return rc, json.loads(out.getvalue()), err.getvalue()

    def set_restart_rc(self, rc: int) -> None:
        with open(os.path.join(self.fake, "start_rc"), "w") as f:
            f.write(str(rc))

    def start_calls(self) -> list:
        try:
            with open(os.path.join(self.fake, "start_calls")) as f:
                return [json.loads(line) for line in f if line.strip()]
        except OSError:
            return []

    def claude_calls(self) -> list:
        try:
            with open(os.path.join(self.ctl, "claude_calls")) as f:
                return [line for line in f if line.strip()]
        except OSError:
            return []

    def alerts(self, sweep_dir: str) -> list:
        return [ev["detail"] for ev in self.events(sweep_dir, "alert")]

    def survey_state(self) -> dict:
        return common.read_json(registry.survey_state_path(self.state)) or {}


# ---------------------------------------------------------------- C1-C10: the base walk


class WalkTests(SurveyCase):
    """v1's block 1, one fixture, ten assertions — the shape of one survey run."""

    def setUp(self):
        super().setUp()
        off = {"enabled": False}  # these assert ALERTS only; none of them may reach a wrapper
        self.s_halted = self.v2_slurm("s-halted", "halted", 7200, off)
        self.s_dead = self.v2_slurm("s-dead", "running", 3600, off)
        self.s_ok = self.v2_slurm("s-ok", "running", 5, off)
        self.s_done = self.v2_slurm("s-done", "done", 99999, off)
        self.l_dead = self.v2_local("l-dead", ["running", "pending"], 3600, off)
        self.l_done = self.v2_local("l-done", ["completed", "failed"], 99999, off)

    def test_run_exits_zero(self):
        rc, _out = self.survey()
        self.assertEqual(rc, 0)

    def test_halted_sweep_alerts_and_is_never_restarted(self):
        self.survey()
        self.assertTrue(any("Still halted" in a for a in self.alerts(self.s_halted)))
        restarted = [call[-1] for call in self.start_calls()]
        self.assertNotIn(self.s_halted, restarted, "a halted sweep is waiting for a human, not a restart")

    def test_dead_supervisor_clock_alerts(self):
        self.survey()
        self.assertTrue(any("Unwatched" in a for a in self.alerts(self.s_dead)))

    def test_live_supervisor_is_silent(self):
        self.survey()
        self.assertEqual(self.alerts(self.s_ok), [], "5s is inside 3 x 300s")

    def test_dead_local_clock_alerts(self):
        self.survey()
        self.assertTrue(any("Stalled" in a for a in self.alerts(self.l_dead)))

    def test_alerts_carry_the_checkin_phrase(self):
        self.survey()
        self.assertIn(common.CTA, self.alerts(self.l_dead)[0])

    def test_terminal_slurm_sweep_is_fully_silent(self):
        self.survey()
        self.assertEqual(self.alerts(self.s_done), [])

    def test_terminal_local_sweep_is_silent(self):
        self.survey()
        self.assertEqual(self.alerts(self.l_done), [])

    def test_exactly_three_alerts_fired(self):
        self.survey()
        fired = sum(
            len(self.alerts(d)) for d in (self.s_halted, self.s_dead, self.s_ok, self.s_done, self.l_dead, self.l_done)
        )
        self.assertEqual(fired, 3, "s-halted, s-dead, l-dead — and nothing else")

    def test_terminal_rows_are_pruned_from_the_registry(self):
        self.survey()
        rows = {row["dir"] for row in registry.rows(state_dir=self.state)}
        self.assertNotIn(self.s_done, rows)
        self.assertNotIn(self.l_done, rows)
        self.assertIn(self.l_dead, rows, "a sweep with work left keeps its row")
        self.assertIn(self.s_halted, rows, "a halt is not an ending")

    # -- C11-C12: the dedup re-run --------------------------------------------

    def test_immediate_rerun_fires_nothing(self):
        self.survey()
        before = [self.alerts(d) for d in (self.s_halted, self.s_dead, self.l_dead)]
        self.survey()
        after = [self.alerts(d) for d in (self.s_halted, self.s_dead, self.l_dead)]
        self.assertEqual(before, after, "12 h dedup: the same condition says nothing new")

    def test_survey_state_carries_last_run_ts(self):
        self.survey()
        self.assertTrue(self.survey_state().get("last_run_ts"))

    def test_state_file_is_per_host(self):
        self.survey()
        self.assertTrue(os.path.basename(registry.survey_state_path(self.state)).startswith("survey."))
        self.assertIn(registry.LOCAL_HOST or "unknown", registry.survey_state_path(self.state))

    # -- N7: the status check's read -------------------------------------------

    def test_json_prints_one_parseable_report(self):
        rc, report, _log = self.report()
        self.assertEqual(rc, 0)
        self.assertIsInstance(report, dict)
        for key in ("rows", "alerts", "pruned", "restarted", "spawned", "errors", "host", "at"):
            self.assertIn(key, report)

    def test_json_report_names_the_sweeps_it_walked(self):
        _rc, report, _log = self.report()
        self.assertTrue(any(row.get("backend") == "slurm" for row in report["rows"]))
        by_dir = {row["dir"]: row for row in report["rows"]}
        self.assertEqual(by_dir[self.s_halted]["verdict"], "halted")
        self.assertEqual(by_dir[self.s_dead]["verdict"], "dead")
        self.assertEqual(by_dir[self.s_ok]["verdict"], "ok")

    def test_json_log_lines_never_pollute_the_report(self):
        """v1 parsed from the first `{` of stdout, so any log line with a brace broke it."""
        _rc, _report, log = self.report()
        self.assertIn("ALERT", log, "the human log still happens — it moves to stderr, it is not dropped")


# ---------------------------------------------------------------- C13-C16: alerts and stamping


class AlertStampingTests(SurveyCase):
    """A FAILED record must not stamp the 12 h dedup (the alert retries next run); a SUCCESSFUL one
    must (else the same alert re-fires every fifteen minutes forever)."""

    def setUp(self):
        super().setUp()
        self.sweep_dir = self.v2_local("l-failrec", ["running", "pending"], 3600, {"enabled": False})
        # events.jsonl as a DIRECTORY is the unwritable target: the append can only fail.
        os.mkdir(os.path.join(self.sweep_dir, "events.jsonl"))

    def test_unwritable_sweep_dir_is_logged_as_record_fail(self):
        _rc, out = self.survey()
        self.assertIn("RECORD fail", out)

    def test_nothing_recorded_when_the_append_fails(self):
        self.survey()
        self.assertFalse(os.path.isfile(os.path.join(self.sweep_dir, "events.jsonl")))

    def test_a_failed_record_is_not_stamped_and_retries(self):
        self.survey()
        os.rmdir(os.path.join(self.sweep_dir, "events.jsonl"))  # writable again
        self.survey()
        self.assertEqual(len(self.alerts(self.sweep_dir)), 1)

    def test_a_recorded_alert_is_stamped(self):
        self.survey()
        os.rmdir(os.path.join(self.sweep_dir, "events.jsonl"))
        self.survey()
        self.survey()
        self.assertEqual(len(self.alerts(self.sweep_dir)), 1, "no re-fire every 15 min")

    def test_alerts_per_run_are_bounded(self):
        for i in range(common.MAX_ALERTS_PER_RUN + 3):
            self.v2_local(f"many-{i}", ["running"], 3600, {"enabled": False})
        _rc, out = self.survey()
        self.assertEqual(out.count("ALERT "), common.MAX_ALERTS_PER_RUN)


# ---------------------------------------------------------------- C16/C17/N1 flipped: the $0 restart


class RestartTests(SurveyCase):
    """The flip. v1 answered a dead clock by spending; v2 answers it by restarting, and only pays
    when the restart failed and nothing is alive."""

    def test_dead_supervisor_restart_is_free(self):
        """C16/C17, flipped: the dead clock is restarted in-process and NO wrapper is invoked."""
        sweep_dir = self.v2_local("lci-dead", ["running", "pending"], 3600)  # no block -> check-ins ON
        rc, out = self.survey()
        self.assertEqual(rc, 0)
        self.assertEqual(
            self.start_calls(), [["start", "--sweep-dir", sweep_dir]], "one `rx.py start`, addressed by directory"
        )
        self.assertEqual(self.claude_calls(), [], "$0: the paid wrapper was never invoked")
        self.assertIn("RESTART", out)

    def test_the_restart_is_parked_as_r4_saying_which_way_it_went(self):
        sweep_dir = self.v2_local("lci-dead", ["running"], 3600)
        self.survey()
        item = self.items(sweep_dir)["supervisor_dead"]
        self.assertEqual(item["kind"], "R4")
        self.assertEqual(item["category"], "supervisor_dead")
        self.assertTrue(item["guard"].startswith("SUPERVISOR DEAD: "), "the item carries its instruction")
        self.assertIn(survey.RESTARTED, item["excerpt"])

    def test_a_failed_restart_says_so_in_the_same_item(self):
        sweep_dir = self.v2_local("lci-dead", ["running"], 3600, {"enabled": False})
        self.set_restart_rc(1)
        self.survey()
        self.assertIn(survey.RESTART_FAILED, self.items(sweep_dir)["supervisor_dead"]["excerpt"])

    def test_a_failed_restart_with_nothing_alive_spawns_the_checkin(self):
        """The one path that spends: `rx.py start` refused and no supervisor is alive to try again."""
        self.v2_local("lci-dead", ["running"], 3600, {"enabled": True})
        self.set_restart_rc(1)
        _rc, out = self.survey()
        self.assertIn("CHECKIN spawn", out)
        self.assertTrue(support.wait_until(lambda: bool(self.claude_calls()), 20))
        self.assertEqual(len(self.claude_calls()), 1, "exactly one model run")

    def test_an_explicit_optout_never_spawns_even_when_the_restart_failed(self):
        """C16b's rule, kept: the block decides, and only an explicit false holds the spawn back."""
        off = self.v2_local("lci-off", ["running"], 3600, {"enabled": False})
        self.set_restart_rc(1)
        _rc, out = self.survey()
        self.assertNotIn("CHECKIN spawn", out)
        self.assertEqual(self.claude_calls(), [])
        self.assertIn(survey.RESTART_FAILED, self.items(off)["supervisor_dead"]["excerpt"])

    def test_a_knobs_only_block_still_spawns(self):
        """C16b/C17: a block WITHOUT `enabled` merges to the default (site_defaults.CHECKIN_ENABLED),
        exactly as the wrapper merges it: spawns where that is on, holds back where it is off."""
        self.v2_local("lci-knobs", ["running"], 3600, {"min_gap_secs": 0})
        self.set_restart_rc(1)
        _rc, out = self.survey()
        if site_defaults.CHECKIN_ENABLED:
            self.assertIn("CHECKIN spawn", out)
        else:
            self.assertNotIn("CHECKIN spawn", out)
            self.assertEqual(self.claude_calls(), [])

    def test_a_second_run_inside_the_window_does_not_respawn(self):
        self.v2_local("lci-dead", ["running"], 3600, {"enabled": True})
        self.set_restart_rc(1)
        self.survey()
        self.assertTrue(support.wait_until(lambda: bool(self.claude_calls()), 20))
        _rc, out = self.survey()
        self.assertNotIn("CHECKIN spawn", out)
        self.assertEqual(len(self.claude_calls()), 1, "one dead-clock check-in per sweep per 12 h")

    def test_the_spawn_is_stamped_in_the_survey_state(self):
        sweep_dir = self.v2_local("lci-dead", ["running"], 3600, {"enabled": True})
        self.set_restart_rc(1)
        self.survey()
        self.assertIn(sweep_dir, self.survey_state().get("checkin_spawned_at") or {})

    def test_a_deliberate_stop_is_pruned_rather_than_restarted(self):
        """C17: v1 alerted on a stop and never spawned. v2 has no marker file — a stop is
        `sweep_status: stopped`, which is terminal, so the row is pruned and nothing is said."""
        sweep_dir = self.v2_local("lci-stopped", ["running"], 3600)
        common.atomic_write_json(os.path.join(sweep_dir, "state.json"), {"sweep_status": "stopped"})
        self.survey()
        self.assertEqual(self.start_calls(), [])
        self.assertEqual(self.alerts(sweep_dir), [])
        self.assertNotIn(sweep_dir, {row["dir"] for row in registry.rows(state_dir=self.state)})

    def test_a_pending_stop_request_is_left_alone(self):
        """The race the marker-less design opens: `rx.py stop` wrote the request and the loop has not
        consumed it yet. Restarting it there would undo the user's stop."""
        sweep_dir = self.v2_local("lci-stopping", ["running"], 3600)
        with open(os.path.join(sweep_dir, "supervisor.stop"), "w"):
            pass
        self.survey()
        self.assertEqual(self.start_calls(), [])
        self.assertEqual(self.alerts(sweep_dir), [])

    def test_a_crashed_supervisor_alerts_and_is_never_restarted(self):
        sweep_dir = self.v2_local("lci-crashed", ["running"], 3600)
        common.atomic_write_json(os.path.join(sweep_dir, "state.json"), {"sweep_status": "crashed"})
        self.survey()
        self.assertEqual(self.start_calls(), [], "three failed passes in a row is not a restart loop")
        self.assertTrue(any("three failed attempts" in a for a in self.alerts(sweep_dir)))

    def test_a_corrupt_manifest_is_parked_r4_and_never_restarted(self):
        sweep_dir = self.v2_local("lci-corrupt", ["running"], 3600)
        with open(os.path.join(sweep_dir, "manifest.json"), "w") as f:
            f.write('{"experiments": [')
        self.survey()
        self.assertEqual(self.start_calls(), [])
        item = self.items(sweep_dir)["manifest_corrupt"]
        self.assertEqual(item["kind"], "R4")
        self.assertTrue(item["guard"].startswith("MANIFEST UNREADABLE: "), "the item carries its instruction")
        self.assertTrue(any("Broken" in a for a in self.alerts(sweep_dir)))

    def test_a_registry_row_whose_directory_is_gone_is_pruned(self):
        sweep_dir = self.v2_local("lci-gone", ["running"], 3600)
        for name in os.listdir(sweep_dir):
            os.remove(os.path.join(sweep_dir, name))
        os.rmdir(sweep_dir)
        self.survey()
        self.assertEqual(registry.rows(state_dir=self.state), [])


# ---------------------------------------------------------------- N1/N2/N4/N5/N6


class GuaranteeTests(SurveyCase):
    def test_the_survey_covers_a_peer_whose_clock_is_gone(self):
        """N1, flipped: v1 needed a LIVE clock to run the survey for its peer. v2 has one surveyor,
        and the peer's answer is a $0 restart rather than the peer's clock spending on it."""
        live = self.v2_local("peer-live", ["running"], 5)
        dead = self.v2_local("peer-dead", ["running"], 3600)
        self.survey()
        self.assertEqual(self.alerts(live), [], "the live peer stays silent")
        self.assertTrue(any("Stalled" in a for a in self.alerts(dead)))
        self.assertEqual(self.start_calls(), [["start", "--sweep-dir", dead]])
        self.assertEqual(self.claude_calls(), [], "$0")

    def test_no_peer_survey(self):
        """N6, inverted. v1 wired the survey into BOTH clocks (a `SURVEY_EVERY` in its local daemon, a
        `peer_survey` in its SLURM one), so every clock paid for every other sweep. v2 has one
        surveyor: the cron line. Half a source assertion, half a behavioral one."""
        with open(os.path.join(os.path.dirname(HERE), "supervisor.py")) as f:
            source = f.read()
        self.assertNotIn("survey", source, "a supervisor pass may not survey anything but its own sweep")

        peer = self.v2_local("peer-dead", ["running"], 3600, {"enabled": False})
        mine = self.v2_local("mine", ["completed"], 1, {"enabled": False})
        sup = supervisor.Supervisor(mine, interval=0)
        with contextlib.redirect_stdout(io.StringIO()):
            sup.pass_once()  # its own `TICK ...` line is the child's stdout, not this suite's
        self.assertEqual(self.alerts(peer), [], "a pass says nothing about a sweep that is not its own")
        self.survey()
        self.assertTrue(any("Stalled" in a for a in self.alerts(peer)), "the survey is what covers it")

    def test_a_disappeared_condition_drops_its_stamp(self):
        """N2 verbatim: the survey owns every key in its state file, which is what makes the drop safe."""
        sweep_dir = self.v2_local("l-recovers", ["running"], 3600, {"enabled": False})
        self.survey()
        self.assertEqual(len(self.alerts(sweep_dir)), 1)
        support.beat(sweep_dir, 1)  # the clock came back
        self.survey()
        self.assertEqual(len(self.alerts(sweep_dir)), 1, "a recovered clock is silent")
        support.beat(sweep_dir, 3600)  # and dies again
        self.survey()
        self.assertEqual(len(self.alerts(sweep_dir)), 2, "the recurrence alerts at once — the stamp was dropped")

    def test_host_gate_refuses_foreign_rows(self):
        """N4's replacement. v1's `check_local` had no host gate and could spawn the paid wrapper for
        a sweep running on the OTHER machine ($HOME is NFS-shared). Nothing about a foreign row is
        walked: not the alert, not the restart, not the prune."""
        sweep_dir = self.v2_local("foreign", ["running"], 3600, register=False)
        rows = common.read_json(registry.registry_path(self.state)) or {}
        rows[sweep_dir] = {"backend": "local", "name": "foreign", "host": "another-machine", "registered_at": 0}
        common.atomic_write_json(registry.registry_path(self.state), rows)
        self.survey()
        self.assertEqual(self.alerts(sweep_dir), [])
        self.assertEqual(self.start_calls(), [])
        self.assertEqual(self.claude_calls(), [])
        self.assertIn(sweep_dir, common.read_json(registry.registry_path(self.state)), "never pruned either")

    def test_a_foreign_claim_is_refused_the_same_way(self):
        """The second half of the gate: the row is this host's, but the sweep's own claim names another."""
        sweep_dir = self.v2_local("claimed-elsewhere", ["running"], 3600)
        manifest = self.manifest_of(sweep_dir)
        manifest["owner_host"] = "another-machine"
        support.write_json(os.path.join(sweep_dir, "manifest.json"), manifest)
        self.survey()
        self.assertEqual(self.start_calls(), [])
        self.assertEqual(self.alerts(sweep_dir), [])

    def test_the_survey_never_writes_an_owner_field(self):
        """N4, kept verbatim: `sweep_owner` is the sole writer of the claim, and the survey is not it."""
        sweep_dir = self.v2_local("owned", ["running"], 3600, {"enabled": False})
        manifest = self.manifest_of(sweep_dir)
        manifest.update(owner_session_id="sess-live-owner", owner_session_name="someone", owner_pid=1)
        support.write_json(os.path.join(sweep_dir, "manifest.json"), manifest)
        with open(os.path.join(sweep_dir, "manifest.json")) as f:
            before = f.read()
        self.survey()
        with open(os.path.join(sweep_dir, "manifest.json")) as f:
            self.assertEqual(f.read(), before)

    def test_a_garbled_heartbeat_written_this_second_reads_as_a_live_clock(self):
        """N5 verbatim: the body is unreadable, but a file written this second is a beating clock."""
        sweep_dir = self.v2_local("l-garbled", ["running"], None, {"enabled": False})
        with open(os.path.join(sweep_dir, "heartbeat"), "w") as f:
            f.write("not-an-epoch")
        self.survey()
        self.assertEqual(self.alerts(sweep_dir), [])
        self.assertEqual(self.start_calls(), [])

    def test_no_reaper_needed(self):
        """N8's replacement. v1 reaped a dead wrapper (`checkin.running` -> a `lost` record -> re-queue).
        v2 retires all three files: an item handed to a run that left no record simply falls out of
        `handed` once the timeout has passed, and the next spawn takes it again."""
        sweep_dir = self.v2_local("l-reap", ["running"], 3600)
        sw = checkin._load_any(sweep_dir)
        item, _created = outbox.park(sw, outbox.Flag("crashed", key="crashed-exp_0-a1", reason="oom"))
        outbox.mark(sw, item, kind="R1")
        outbox.hand(sw, [item], "20260901T000000", time.time() - 10_000)  # a run that never came back
        self.assertTrue(outbox.due(sw, time.time()), "the item is due again with no reaper in sight")
        self.assertFalse(os.path.exists(os.path.join(sweep_dir, "checkin.running")))


# ---------------------------------------------------------------- the lock and the report


class LockTests(SurveyCase):
    def test_a_busy_lock_exits_three_with_one_line(self):
        os.makedirs(self.state, exist_ok=True)
        with common.lock(os.path.join(self.state, survey.LOCK_NAME), 0):
            rc, out = self.survey()
        self.assertEqual(rc, 3)
        self.assertEqual(len([line for line in out.splitlines() if line.strip()]), 1)

    def test_the_lock_is_released_for_the_next_run(self):
        self.v2_local("l", ["running"], 3600, {"enabled": False})
        self.assertEqual(self.survey()[0], 0)
        self.assertEqual(self.survey()[0], 0)


# ---------------------------------------------------------------- watchdog-install


class CrontabTests(SurveyCase):
    def written(self):
        try:
            with open(os.path.join(self.cron, "crontab_written")) as f:
                return f.read()
        except OSError:
            return None

    def set_crontab(self, text: str) -> None:
        with open(os.path.join(self.cron, "crontab_l"), "w") as f:
            f.write(text)

    def install(self, print_only: bool = False):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            rc = survey.install(print_only=print_only)
        return rc, out.getvalue()

    def test_the_cron_line_is_byte_exact(self):
        """The installed line is paths' one spelling; test_paths pins that spelling for ~/.claude byte for byte."""
        self.assertEqual(survey.CRON_LINE, paths.CRON_LINE)

    def test_print_installs_nothing(self):
        self.set_crontab("# existing\n")
        rc, out = self.install(print_only=True)
        self.assertEqual(rc, 0)
        self.assertEqual(out.strip(), survey.CRON_LINE)
        self.assertIsNone(self.written())

    def test_install_with_no_crontab_at_all(self):
        rc, _out = self.install()  # no crontab_l file -> the stub exits 1, as cron does
        self.assertEqual(rc, 0)
        self.assertEqual(self.written(), survey.CRON_LINE + "\n")

    def test_install_keeps_unrelated_lines(self):
        self.set_crontab("0 3 * * * /usr/bin/backup\n# a comment\n")
        self.install()
        self.assertEqual(self.written(), "0 3 * * * /usr/bin/backup\n# a comment\n" + survey.CRON_LINE + "\n")

    def test_install_replaces_an_older_generation(self):
        self.set_crontab(f"*/30 * * * * {paths.RX_CMD} survey >> ~/.claude/state/old.log 2>&1\n0 3 * * * /usr/bin/backup\n")
        _rc, out = self.install()
        self.assertEqual(self.written(), "0 3 * * * /usr/bin/backup\n" + survey.CRON_LINE + "\n")
        self.assertIn("replaced 1 older survey line(s)", out)

    def test_install_is_idempotent(self):
        self.install()
        first = self.written()
        self.set_crontab(first)
        self.install()
        self.assertEqual(self.written(), first, "a second install leaves a byte-identical crontab")

    def test_a_crontab_that_refuses_the_write_is_reported_not_raised(self):
        with mock.patch.dict(os.environ, {"RX_CRONTAB_BIN": os.path.join(self.cron, "no-such-crontab")}):
            rc, out = self.install()
        self.assertEqual(rc, 1)
        self.assertIn("watchdog-install failed", out)

    def read_fails(self, how: str) -> None:
        with open(os.path.join(self.cron, "read_fails"), "w") as f:
            f.write(how)

    def test_an_unreadable_crontab_is_never_overwritten(self):
        """A crontab that exists but cannot be read this moment (a slow spool, a permission error) is
        not an empty one: writing only our line would replace the whole of it."""
        self.set_crontab("0 3 * * * /usr/bin/backup\n")
        for how in ("hang", "crontabs/nobody: Permission denied"):
            with self.subTest(how=how), mock.patch.object(survey, "CRONTAB_TIMEOUT_S", 0.5):
                self.read_fails(how)
                rc, out = self.install()
                self.assertEqual(rc, 1)
                self.assertIn("watchdog-install failed", out)
                self.assertIsNone(self.written(), "no `crontab -` after a failed read")

    def test_no_crontab_is_matched_whatever_the_wording(self):
        self.read_fails("No crontab for user nobody")
        rc, _out = self.install()
        self.assertEqual(rc, 0)
        self.assertEqual(self.written(), survey.CRON_LINE + "\n")

    # -- warn_if_no_cron -------------------------------------------------------

    def warn(self, sweep_dir="/tmp/x"):
        out = io.StringIO()
        with contextlib.redirect_stderr(out), contextlib.redirect_stdout(io.StringIO()):
            survey.warn_if_no_cron(sweep_dir)
        return out.getvalue()

    def test_warn_when_no_survey_line_is_installed(self):
        self.set_crontab("0 3 * * * /usr/bin/backup\n")
        self.assertIn(survey.INSTALL_HINT, self.warn())

    def test_warn_when_there_is_no_crontab_at_all(self):
        self.assertIn(survey.INSTALL_HINT, self.warn())

    def test_silent_when_the_line_is_there(self):
        self.set_crontab(survey.CRON_LINE + "\n")
        self.assertEqual(self.warn(), "")

    def test_silent_when_crontab_is_missing_entirely(self):
        """No crontab program means "cannot tell" (the docstring's rule), and the hint could not be acted on."""
        with mock.patch.dict(os.environ, {"RX_CRONTAB_BIN": "/nonexistent/crontab"}):
            self.assertEqual(self.warn(), "")

    def test_silent_when_the_crontab_cannot_be_read(self):
        self.read_fails("crontabs/nobody: Permission denied")
        self.assertEqual(self.warn(), "")

    def test_cmd_start_calls_it_without_being_able_to_fail(self):
        """`cli.cmd_start` wraps this in a try/except; prove the wrapped call cannot raise either."""
        with mock.patch.object(survey, "read_crontab", side_effect=RuntimeError("boom")):
            self.assertEqual(self.warn(), "")


# ---------------------------------------------------------------- a dead supervisor, restarted for real


class DeadSupervisorRealRestartTests(SurveyCase):
    """The one case that runs the REAL `rx.py start`: a $0 restart that is never really performed is
    not a receipt. A tempdir sweep, a real detached supervisor, stopped again by the cleanup."""

    def test_dead_supervisor_is_restarted_in_process_for_zero(self):
        with mock.patch.object(local, "RX_PY", os.path.join(os.path.dirname(os.path.dirname(HERE)), "rx.py")):
            token = self.token()
            sweep_dir = self.sweep(
                [support.entry("exp_001", os.path.join(self.tmp.name, "d4", "e.log"), token, support.loop_cmd(token, 30))],
                name="d4",
            )
            support.beat(sweep_dir, 9999, pid=999_999)  # a stale beat naming a pid that is not there
            registry.register(sweep_dir, "local", "d4", self.state)
            alive_before, _b = supervisor.supervisor_alive(sweep_dir)
            self.assertFalse(alive_before)

            rc, out = self.survey()

        self.assertEqual(rc, 0)
        self.assertIn("RESTART", out)
        self.assertIn(survey.RESTARTED, out)
        beat = common.read_heartbeat(sweep_dir)
        self.addCleanup(self._stop_real_supervisor, sweep_dir)
        self.assertTrue(support.wait_until(lambda: supervisor.supervisor_alive(sweep_dir)[0], 15))
        self.assertNotEqual(beat.get("pid"), 999_999, "a new supervisor, not the corpse in the old beat")
        item = self.items(sweep_dir)["supervisor_dead"]
        self.assertEqual(item["kind"], "R4")
        self.assertIn(survey.RESTARTED, item["excerpt"])
        self.assertEqual(self.claude_calls(), [], "$0 — no wrapper was invoked")

    def _stop_real_supervisor(self, sweep_dir: str) -> None:
        with open(os.path.join(sweep_dir, "supervisor.stop"), "a"):
            pass
        support.wait_until(lambda: not supervisor.supervisor_alive(sweep_dir)[0], 20)


if __name__ == "__main__":
    unittest.main()
