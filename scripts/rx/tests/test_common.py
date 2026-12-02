"""rx.common: the plumbing every other module trusts.

Each case is named for the guarantee it pins, not for the function it calls.
"""

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from rx import common, site_defaults  # noqa: E402

GOLDEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden")


class TempSweepCase(unittest.TestCase):
    """A throwaway sweep dir plus a state dir, with the real paths sealed off behind the seams."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="rx-common-")
        self.addCleanup(self.tmp.cleanup)
        self.dir = os.path.join(self.tmp.name, "sweep")
        self.state = os.path.join(self.tmp.name, "state")
        os.makedirs(self.dir)
        os.makedirs(self.state)
        env = mock.patch.dict(
            os.environ,
            {"RX_STATE_DIR": self.state, "RX_REGISTRY": os.path.join(self.state, "sweeps.json")},
        )
        env.start()
        self.addCleanup(env.stop)


class LockTests(TempSweepCase):
    def test_lock_busy_raises_at_deadline(self):
        """A second holder waits for the deadline and then raises, rather than blocking forever."""
        path = os.path.join(self.dir, "tick.lock")
        with common.lock(path, 5):
            started = time.time()
            with self.assertRaises(common.LockBusy):
                with common.lock(path, 0.4, poll=0.05):
                    self.fail("the second holder must not get the lock")
            self.assertGreaterEqual(time.time() - started, 0.4)
        # released on the way out of the block: the next caller gets it at once
        with common.lock(path, 0):
            pass

    def test_lock_zero_deadline_tries_once(self):
        path = os.path.join(self.dir, "checkin.lock")
        with common.lock(path, 5):
            with self.assertRaises(common.LockBusy):
                with common.lock(path, 0):
                    pass


class PrivateStateTests(TempSweepCase):
    def test_state_dir_is_created_0700_and_lock_0600(self):
        fresh = os.path.join(self.dir, "state")
        common.ensure_private_dir(fresh)
        self.assertEqual(0o700, os.stat(fresh).st_mode & 0o777)
        existing = os.path.join(self.dir, "mine")
        os.mkdir(existing, 0o755)
        os.chmod(existing, 0o755)
        common.ensure_private_dir(existing)
        self.assertEqual(0o755, os.stat(existing).st_mode & 0o777, "an existing directory keeps its mode")
        old = os.umask(0o022)
        try:
            with common.lock(os.path.join(self.dir, "x.lock"), 0):
                pass
        finally:
            os.umask(old)
        self.assertEqual(0o600, os.stat(os.path.join(self.dir, "x.lock")).st_mode & 0o777)


class HeartbeatTests(TempSweepCase):
    def test_heartbeat_roundtrip(self):
        """One file, one shape: ts, pid, start_ticks, pass — and nothing before the first beat."""
        self.assertIsNone(common.read_heartbeat(self.dir))
        written = common.write_heartbeat(self.dir, pid=4242, start_ticks=99, pass_n=7)
        beat = common.read_heartbeat(self.dir)
        self.assertEqual(beat, written)
        self.assertEqual({"ts", "pid", "start_ticks", "pass"}, set(beat))
        self.assertEqual((4242, 99, 7), (beat["pid"], beat["start_ticks"], beat["pass"]))
        self.assertLess(abs(beat["ts"] - time.time()), 5)
        common.write_heartbeat(self.dir, pid=4242, start_ticks=99, pass_n=8)
        self.assertEqual(8, common.read_heartbeat(self.dir)["pass"])

    def test_unreadable_heartbeat_reads_as_none(self):
        with open(os.path.join(self.dir, "heartbeat"), "w") as f:
            f.write("not json")
        self.assertIsNone(common.read_heartbeat(self.dir))


class AtomicWriteTests(TempSweepCase):
    def test_each_writer_gets_its_own_temp_name_beside_the_target(self):
        """Two writers that share no lock (pointer.json has two) may not share a temp file: one would truncate the
        other's half-written copy. The name stays in the target's folder (the rename is atomic only there) and
        ends in `.tmp`, which the outbox scan and every other `.json` scan skip."""
        path = os.path.join(self.dir, "pointer.json")
        temps = []
        real_replace = os.replace

        def recording_replace(src, dst):
            temps.append(src)
            return real_replace(src, dst)

        with mock.patch.object(os, "replace", recording_replace):
            common.atomic_write_json(path, {"n": 1})
            common.atomic_write_json(path, {"n": 2})
        self.assertEqual(2, len(set(temps)), temps)
        for tmp in temps:
            self.assertEqual(self.dir, os.path.dirname(tmp))
            self.assertTrue(tmp.endswith(".tmp") and f".{os.getpid()}." in tmp, tmp)
        self.assertEqual({"n": 2}, common.read_json(path))
        self.assertEqual(["pointer.json"], os.listdir(self.dir))


class ProcStartTests(unittest.TestCase):
    def test_a_zombie_is_gone(self):
        """An exited child nobody has reaped keeps its pid and start time in /proc, state `Z`: it is not alive."""
        proc = subprocess.Popen([sys.executable, "-c", "pass"])
        self.addCleanup(proc.wait)
        self.assertIsNotNone(common.proc_start_ticks(os.getpid()))
        deadline = time.time() + 10
        state = ""
        while time.time() < deadline and state != "Z":
            with open(f"/proc/{proc.pid}/stat") as f:
                state = f.read().rsplit(")", 1)[1].split()[0]
            time.sleep(0.05)
        self.assertEqual("Z", state, "the child never became a zombie")
        self.assertIsNone(common.proc_start_ticks(proc.pid))


class SpendWindowTests(TempSweepCase):
    def test_daily_count_window(self):
        """Only SPENT outcomes inside 24 h count; skips and older runs do not."""
        now = time.time()
        records = [
            {"stamp": "a", "outcome": "ok", "finished_at": now - 10},
            {"stamp": "b", "outcome": "timeout", "finished_at": now - 20},
            {"stamp": "c", "outcome": "lost:wrapper-died", "finished_at": now - 30},
            {"stamp": "d", "outcome": "error:budget", "finished_at": now - 40},
            {"stamp": "e", "outcome": "skipped:daily-cap", "finished_at": now - 50},
            {"stamp": "f", "outcome": "ok", "finished_at": now - common.DAY_SECS - 60},
            {"stamp": "g", "outcome": "failed:no-binary", "finished_at": now - 70},
        ]
        with open(os.path.join(self.dir, "checkins.jsonl"), "w") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")
            f.write("{torn line\n")
        self.assertEqual(4, common.daily_count(self.dir, now))
        self.assertEqual(len(records), len(common.read_records(self.dir)))


class EnvTests(unittest.TestCase):
    def test_scrub_claude_env_drops_prefixes(self):
        """The session markers go; everything else, RX_ seams included, stays."""
        source = {
            "CLAUDECODE": "1",
            "CLAUDE_PID": "9",
            "CLAUDE_EFFORT": "high",
            "CLAUDE_CODE_SESSION_ID": "s1",
            "ANTHROPIC_API_KEY": "k",
            "HOME": "/home/x",
            "RX_STATE_DIR": "/tmp/state",
            "PATH": "/usr/bin",
        }
        env = common.scrub_claude_env(source)
        for dropped in ("CLAUDECODE", "CLAUDE_PID", "CLAUDE_EFFORT", "CLAUDE_CODE_SESSION_ID", "ANTHROPIC_API_KEY"):
            self.assertNotIn(dropped, env)
        self.assertEqual("/home/x", env["HOME"])
        self.assertEqual("/tmp/state", env["RX_STATE_DIR"])
        self.assertTrue(env["PATH"].endswith("/usr/bin"))
        self.assertIn(os.path.expanduser("~/.local/bin"), env["PATH"].split(os.pathsep))


# The v1 golden the case below reads. It used to import v1's check-in module and compare against the
# live file; that file no longer exists, so its ten default keys and values are pinned here instead.
# Generated from the tag `v1-final` (= 5af7c5b), after v1-final:scripts/checkin_common.py matched
# HEAD's copy byte for byte:
#
#   golden/checkin_limits_v1.json  <- v1-final:scripts/checkin_common.py, DEFAULT_CHECKIN_LIMITS:54-65:
#     python3 -c 'import importlib.util as u, json, os, subprocess, sys, tempfile;
#     d=os.path.expanduser("~/.claude"); src=subprocess.run(["git","-C",d,"show",
#     "v1-final:scripts/checkin_common.py"],capture_output=True,text=True,check=True).stdout;
#     t=os.path.join(tempfile.mkdtemp(),"v1_checkin_common.py"); open(t,"w").write(src);
#     sys.path.insert(0,os.path.join(d,"scripts"));
#     s=u.spec_from_file_location("v1_checkin_common",t); m=u.module_from_spec(s); s.loader.exec_module(m);
#     json.dump(m.DEFAULT_CHECKIN_LIMITS,
#     open(os.path.join(d,"scripts/rx/tests/golden/checkin_limits_v1.json"),"w"),indent=1)'


class LimitsTests(unittest.TestCase):
    def test_merge_limits_keeps_v1_keys(self):
        """A live sweep's `checkin` block must stay readable: every v1 key except `max_budget_usd`
        survives the port verbatim.

        The GOLDEN keeps all ten v1 keys and is not edited: it is a snapshot of the tag `v1-final`,
        regenerated by the recipe above, and it records what `checkin` blocks on disk still say.
        `max_budget_usd` was dropped from the defaults on 2026-09-04 (a run killed at the per-run
        dollar cap has paid full price and lost its note), so the case asserts the two things that
        must hold instead: the defaults are the golden minus exactly that key, and a live block still
        carrying it merges through unread rather than breaking the load.
        """
        dropped = {"max_budget_usd"}
        with open(os.path.join(GOLDEN, "checkin_limits_v1.json")) as f:  # v1-final:scripts/checkin_common.py
            v1_limits = json.load(f)
        # `enabled` is the distribution's choice (site_defaults.CHECKIN_ENABLED; on in v1),
        # so it is compared with that constant and every other key with the golden.
        self.assertIs(site_defaults.CHECKIN_ENABLED, common.DEFAULT_CHECKIN_LIMITS["enabled"])
        v1_limits["enabled"] = site_defaults.CHECKIN_ENABLED
        self.assertEqual(dropped, set(v1_limits) - set(common.DEFAULT_CHECKIN_LIMITS))
        self.assertEqual({k: v for k, v in v1_limits.items() if k not in dropped}, common.DEFAULT_CHECKIN_LIMITS)
        merged = common.merge(common.DEFAULT_CHECKIN_LIMITS, {"model": "haiku", "excerpt_chars": 40})
        self.assertGreaterEqual(set(merged) | dropped, set(v1_limits))
        self.assertEqual("haiku", merged["model"])
        self.assertEqual(40, merged["excerpt_chars"])
        self.assertEqual(1800, merged["timeout_secs"])
        # a live block that still carries the dropped key loads: merged in, never read
        live = common.merge(common.DEFAULT_CHECKIN_LIMITS, {"max_budget_usd": 4.0})
        self.assertEqual(v1_limits, live)
        # a garbled block is ignored, never raised on
        self.assertEqual(common.DEFAULT_CHECKIN_LIMITS, common.merge(common.DEFAULT_CHECKIN_LIMITS, "yes"))

    def test_enabled_default_follows_site_defaults(self):
        """`enabled` in the defaults IS site_defaults.CHECKIN_ENABLED, and so is the reading of a sweep with
        no `checkin` block or a block without the key (the merge the hooks and the survey use). An explicit
        value and a garbled block do not follow it. Both values are tried in a child process with a
        stand-in site_defaults module, so the modules this process loaded stay as they are."""
        self.assertIs(site_defaults.CHECKIN_ENABLED, common.DEFAULT_CHECKIN_LIMITS["enabled"])
        probe = (
            "import json, sys, types\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "fake = types.ModuleType('rx.site_defaults')\n"
            "fake.CHECKIN_ENABLED = sys.argv[2] == 'on'\n"
            "sys.modules['rx.site_defaults'] = fake\n"
            "import rx\n"
            "rx.site_defaults = fake\n"
            "from rx import common, registry\n"
            "read = registry.checkin_block_enabled\n"
            "print(json.dumps([common.DEFAULT_CHECKIN_LIMITS['enabled'], read(None), read({'model': 'opus'}),\n"
            "                  read({'enabled': True}), read({'enabled': False}), read('yes')]))\n"
        )
        scripts = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        for word, value in (("on", True), ("off", False)):
            out = subprocess.run(
                [sys.executable, "-c", probe, scripts, word], capture_output=True, text=True, check=True
            ).stdout
            self.assertEqual([value, value, value, True, False, False], json.loads(out), word)

    def test_forced_categories_cover_every_halt(self):
        for category in common.FORCED_CATEGORIES:
            self.assertTrue(common.is_forced(category))
        self.assertTrue(common.is_forced("first_wave_halt"))
        self.assertTrue(common.is_forced("attention_overflow_halt"))
        self.assertFalse(common.is_forced("crashed"))
        self.assertFalse(common.is_forced(None))


class ReportStateTests(TempSweepCase):
    """The one reader of report.md: what the supervisor's done-kind and the outbox's refusal both ask."""

    def report(self, text):
        path = os.path.join(self.dir, "report.md")
        with open(path, "w") as f:
            f.write(text)
        return path

    def test_missing_file_is_absent(self):
        self.assertEqual("absent", common.report_state(os.path.join(self.dir, "report.md")))

    def test_a_slot_line_is_slots(self):
        self.assertEqual("slots", common.report_state(self.report("# Report\n\n<!-- SLOT: headline -->\n")))

    def test_a_filled_report_is_written(self):
        self.assertEqual("written", common.report_state(self.report("# Report\n\nBoth arms matched.\n")))

    def test_a_directory_named_report_md_is_absent(self):
        path = os.path.join(self.dir, "report.md")
        os.makedirs(path)
        self.assertEqual("absent", common.report_state(path))


class SweepHandleTests(TempSweepCase):
    def test_sweep_merges_limits_and_addresses_the_dir(self):
        sweep = common.Sweep(dir=self.dir, backend="local", name="sw", limits={"max_per_day": 3})
        self.assertEqual(3, sweep.limits["max_per_day"])
        self.assertEqual(1800, sweep.limits["timeout_secs"])
        self.assertEqual(os.path.join(self.dir, "attention", "k.json"), sweep.path("attention", "k.json"))
        sweep.event("attention", "error:crashed key=k")
        with open(os.path.join(self.dir, "events.jsonl")) as f:
            self.assertIn("error:crashed key=k", f.read())
        with sweep.lock("tick.lock", 1):
            with self.assertRaises(common.LockBusy):
                with sweep.lock("tick.lock", 0):
                    pass


if __name__ == "__main__":
    unittest.main()
