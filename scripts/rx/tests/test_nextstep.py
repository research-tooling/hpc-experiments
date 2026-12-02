"""`rx.py status`'s `next:`, `in flight:` and `waiting fixes:` lines, and `rx.py attention`'s instruction lines.

The lines replace a table a session used to apply from the skill text, so every state of that table has a case
here, for a user session and for a headless check-in where the two differ.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import time
from unittest import mock

from rx import cli, common, nextstep, outbox, supervisor, survey
from rx.backends import local, slurm
from rx.tests import support


def quiet(fn, *args, **kw):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        result = fn(*args, **kw)
    return result, out.getvalue()


class NextStepCase(support.SlurmCase):
    def local_sweep(self, status: str | None = "running", entry_status: str = "running", name: str = "sw") -> str:
        d = self.sweep([support.entry("exp_001", "x.log", "tok", "true", status=entry_status)], name=name)
        if status is not None:
            common.atomic_write_json(os.path.join(d, "state.json"), {"sweep_status": status})
        return d

    def live_beat(self, d: str, age_s: float) -> None:
        """A heartbeat whose process is alive: this test process, with its real start ticks."""
        support.beat(d, age_s, pid=os.getpid(), ticks=common.proc_start_ticks(os.getpid()))

    def park(self, d: str, category: str, key: str, exp_id: str | None = None, **fields) -> dict:
        sw = supervisor.backends.for_dir(d).load(d)
        item, _created = outbox.park(sw, outbox.Flag(category, key=key, experiment_id=exp_id, reason="why"))
        if fields:
            outbox.mark(sw, item, **fields)
        return item

    def facts(self, d: str, headless: str | None = None) -> dict:
        env = {headless: "1"} if headless else {}
        with mock.patch.dict(os.environ, env):
            return supervisor.status_facts(d)

    def next(self, d: str, headless: str | None = None) -> str:
        return self.facts(d, headless)["next"]


class ClockStateTests(NextStepCase):
    def test_running_and_alive_owns_the_clock_and_names_a_stale_dead_item(self):
        d = self.local_sweep()
        self.live_beat(d, 5)
        self.assertEqual(f"none for the clock: the supervisor (pid {os.getpid()}) owns it.", self.next(d))
        self.park(d, "supervisor_dead", "supervisor_dead")
        line = self.next(d)
        self.assertIn("The open supervisor_dead is stale", line)
        self.assertIn(f"`rx.py resolve --sweep-dir {d} --item supervisor_dead`", line)

    def test_alive_with_an_old_heartbeat_hangs(self):
        d = self.local_sweep()
        self.live_beat(d, common.LOCAL_STALE_SECS + 60)
        line = self.next(d)
        self.assertIn(f"the supervisor hangs: pid {os.getpid()} is alive", line)
        self.assertIn("limit 300s", line)
        self.assertIn("Ending the process is a kill", line)
        self.assertNotIn("rx.py start", line)

    def test_a_mirror_is_stale_after_three_polls(self):
        d = self.mirror("m-poll", knobs={"poll_secs": 600}, state={"sweep_status": "running"})
        self.live_beat(d, 1500)  # over the local 300 s, under 3 x 600 s
        self.assertIn("owns it", self.next(d))
        self.live_beat(d, 1900)
        self.assertIn("limit 1800s", self.next(d))
        self.assertEqual(1800.0, survey.stale_after({"kind": "slurm", "poll_secs": 600}), "one rule for survey and status")

    def test_dead_on_a_running_sweep_names_the_restart_of_its_runner(self):
        d = self.local_sweep()
        support.beat(d, 900)  # pid 1 with start ticks 1: not this supervisor
        self.assertIn(f"`rx.py start --sweep-dir {d}` restarts it (run it alone, in a foreground call)", self.next(d))
        self.assertIn("`rx.py start", self.next(d, "RX_LOCAL_CHECKIN"), "a headless check-in may restart a dead clock")
        m = self.mirror("m-dead", state={"sweep_status": "running"})
        self.assertIn(f"`rx.py resume --sweep-dir {m}` restarts it", self.next(m))
        self.assertIn("refused: already running", self.next(m))

    def test_stopped(self):
        d = self.local_sweep("stopped")
        self.assertEqual(
            f"stopped on purpose. Report it; `rx.py resume --sweep-dir {d}` only when the user asks.", self.next(d)
        )
        self.assertEqual("stopped on purpose. Report it and restart nothing.", self.next(d, "RX_LOCAL_CHECKIN"))

    def test_halted_names_the_halt_item(self):
        m = self.mirror("m-halt", state={"sweep_status": "halted"})
        self.park(m, "first_wave_halt", "first_wave_halt")
        self.park(m, "crashed", "crashed-exp_a-a1", exp_id="exp_a")
        user = self.next(m)
        self.assertIn("halted by first_wave_halt.", user)
        self.assertNotIn("crashed-exp_a-a1", user)
        self.assertIn(f"`rx.py resume --sweep-dir {m} --acknowledge-halt`, which closes the item", user)
        self.assertIn("unless the fix needs clearly more compute than the approved plan", user)
        headless = self.next(m, "RX_SLURM_CHECKIN")
        self.assertIn("halted by first_wave_halt.", headless)
        self.assertIn("Never resume", headless)
        self.assertNotIn("--acknowledge-halt", headless)

    def test_halted_by_a_failing_tick_and_with_no_item(self):
        m = self.mirror("m-halt2", state={"sweep_status": "halted"})
        self.assertIn("no open item names the cause", self.next(m))
        self.park(m, "tick_error", "tick_error")
        self.assertIn("halted by tick_error.", self.next(m))

    def test_crashed_names_the_cause_item(self):
        d = self.local_sweep("crashed")
        self.park(d, "supervisor_error", "supervisor_error-pass")
        self.park(d, "supervisor_error", "supervisor_error-spawn")
        user = self.next(d)
        self.assertIn("the supervisor gave up: supervisor_error-pass.", user)
        self.assertIn(f"`rx.py resume --sweep-dir {d}`, which closes it, without asking", user)
        self.assertIn("The resume leaves supervisor_error-spawn open", user, "only the pass item is closed by a resume")
        headless = self.next(d, "RX_LOCAL_CHECKIN")
        self.assertIn("Report it and restart nothing", headless)
        self.assertNotIn("rx.py resume", headless)

    def test_done(self):
        d = self.local_sweep("done", entry_status="completed")
        self.assertIn("finished.", self.next(d))
        self.assertIn("Never resume, except after a diagnosed fix reset entries", self.next(d))

    def test_another_hosts_sweep_is_not_restarted_from_here(self):
        m = self.mirror("m-host", state={"sweep_status": "running"}, owner_host="other-box", owner_session_id="s1")
        line = self.next(m)
        self.assertIn("runs on host other-box", line)
        self.assertNotIn("restarts it", line)
        common.atomic_write_json(os.path.join(m, "state.json"), {"sweep_status": "stopped"})
        self.assertIn("On host other-box: this machine may not start or resume it.", self.next(m))


class NeverStartedTests(NextStepCase):
    def test_courier_mirror(self):
        m = self.mirror("m-cour", cluster="tundra")
        line = self.next(m)
        self.assertIn("no supervisor by design (courier cluster)", line)
        self.assertIn("remote_manifest.json", line)

    def test_mirror_staged_pushed_and_bare(self):
        m = self.mirror("m-new")
        self.assertIn("no supervisor has run on this mirror and nothing is staged", self.next(m))
        self.assertIn(f"`rx.py resume --sweep-dir {m}`", self.next(m))
        staged = os.path.join(m, "stage", "manifest.json")
        support.write_json(staged, {"experiments": []})
        self.assertIn("never approved", self.next(m))
        self.assertIn("setup.md Steps 3.6-3.7", self.next(m))
        os.replace(staged, os.path.join(m, "stage", "manifest.pushed.json"))
        self.assertIn(f"`rx.py tick --sweep-dir {m}`, then `rx.py start --sweep-dir {m}`", self.next(m))
        self.assertIn("starting a sweep is a user session's", self.next(m, "RX_SLURM_CHECKIN"))

    def test_local_folder_from_before_the_supervisor(self):
        entry = support.entry("exp_001", "x.log", "tok", "true", status="running")
        del entry["match_token"]
        d = self.sweep([entry], name="old")
        line = self.next(d)
        self.assertIn("not continued, and `rx.py start` refuses it", line)
        self.assertIn("from before the supervisor", line)

    def test_local_never_started_and_all_terminal(self):
        d = self.local_sweep(status=None, entry_status="pending", name="fresh")
        self.assertIn(f"no supervisor was ever started: `rx.py start --sweep-dir {d}`", self.next(d))
        self.assertIn("starting a sweep is a user session's", self.next(d, "RX_LOCAL_CHECKIN"))
        t = self.local_sweep(status=None, entry_status="completed", name="over")
        self.assertEqual("every experiment is terminal and no supervisor ever ran: nothing to start.", self.next(t))


class InFlightTests(NextStepCase):
    def hand(self, d: str, age_s: float, stamp: str = "20261111T100000-1") -> None:
        self.park(
            d, "crashed", "crashed-exp_001-a1", exp_id="exp_001", handed_stamp=stamp, handed_at=time.time() - age_s, hands=1
        )

    def test_a_running_check_in_holds_its_items(self):
        d = self.local_sweep()
        self.hand(d, 400)
        self.assertIsNone(self.facts(d)["in_flight"], "no lock held and the hand-out is minutes old: that run is gone")
        with common.lock(os.path.join(d, "checkin.lock"), 0):
            held = self.facts(d)["in_flight"]
            self.assertEqual((["crashed-exp_001-a1"], "20261111T100000-1"), (held["ids"], held["stamp"]))
            self.assertTrue(395 <= held["age_s"] <= 410, held)
            bound = common.DEFAULT_CHECKIN_LIMITS["timeout_secs"] + common.HANDED_GRACE_SECS
            self.assertTrue(bound - 410 <= held["wait_s"] <= bound - 395, held)
            _rc, text = quiet(cli.main, ["status", "--sweep-dir", d])
            self.assertIn("in flight: crashed-exp_001-a1 — a check-in started ", text)
            self.assertIn("leave them to that run until its note: do not triage them in parallel.", text)
            with mock.patch.dict(os.environ, {"RX_LOCAL_CHECKIN": "1"}):
                _rc, text = quiet(cli.main, ["status", "--sweep-dir", d])
            self.assertIn("A headless run is that check-in: these are its items.", text)

    def test_the_step_for_a_halt_waits_for_the_run_that_holds_its_item(self):
        m = self.mirror("m-held", state={"sweep_status": "halted"})
        handed = {"handed_stamp": "20261111T100000-2", "handed_at": time.time() - 30, "hands": 1}
        self.park(m, "first_wave_halt", "first_wave_halt", **handed)
        wait = "After the note of the check-in that holds it now (the `in flight:` line): Fix the cause"
        self.assertIn(wait, self.next(m))
        self.assertNotIn("After the note", self.next(m, "RX_SLURM_CHECKIN"), "a headless run is that check-in")
        common.atomic_write_json(os.path.join(m, "state.json"), {"sweep_status": "crashed"})
        self.park(m, "supervisor_error", "supervisor_error-pass")
        self.assertNotIn("After the note", self.next(m), "the run holds another item, not the one this step works on")

    def test_a_record_ends_the_flight(self):
        d = self.local_sweep()
        self.hand(d, 400)
        with open(os.path.join(d, "checkins.jsonl"), "a") as f:
            f.write(json.dumps({"stamp": "20261111T100000-1", "outcome": "ok", "items": ["crashed-exp_001-a1"]}) + "\n")
        with common.lock(os.path.join(d, "checkin.lock"), 0):  # another, later run
            self.assertIsNone(self.facts(d)["in_flight"])

    def test_a_hand_out_seconds_old_counts_before_the_child_holds_the_lock(self):
        d = self.local_sweep()
        self.hand(d, 5)
        self.assertEqual(["crashed-exp_001-a1"], self.facts(d)["in_flight"]["ids"])

    def test_a_hand_out_past_the_longest_run_is_not_in_flight(self):
        d = self.local_sweep()
        self.hand(d, common.DEFAULT_CHECKIN_LIMITS["timeout_secs"] + common.HANDED_GRACE_SECS + 5)
        with common.lock(os.path.join(d, "checkin.lock"), 0):
            self.assertIsNone(self.facts(d)["in_flight"])


class SupervisorHoldTests(NextStepCase):
    HOLD = {"row": "killed", "verdict": "hold", "why": "GPU 2 is saturated (6% free)", "acted": []}

    def hold(self, d: str, held_s: float, **fields) -> None:
        self.park(
            d,
            "crashed",
            "crashed-exp_001-a1",
            exp_id="exp_001",
            hold_until=time.time() + 30,
            triage={**self.HOLD, "since": time.time() - held_s},
            **fields,
        )

    def test_a_live_supervisor_says_nobody_has_to_act_on_what_it_holds(self):
        d = self.local_sweep()
        self.live_beat(d, 3)
        self.hold(d, 1532)
        (held,) = self.facts(d)["supervisor_holds"]
        self.assertEqual(("crashed-exp_001-a1", "GPU 2 is saturated (6% free)"), (held["id"], held["why"]))
        self.assertTrue(1530 <= held["held_s"] <= 1540, held)
        for env in ({}, {"RX_LOCAL_CHECKIN": "1"}):
            with mock.patch.dict(os.environ, env):
                _rc, text = quiet(cli.main, ["status", "--sweep-dir", d])
            (line,) = [ln for ln in text.splitlines() if ln.startswith("holds: ")]
            self.assertTrue(line.startswith("holds: crashed-exp_001-a1 (GPU 2 is saturated (6% free), for 153"), line)
            self.assertIn("Nobody has to act on them now.", line)
            self.assertIn(f"after {common.HOLD_MAX_SECS // 3600} h", line)

    def test_a_dead_supervisor_holds_nothing_for_anyone(self):
        d = self.local_sweep()
        self.hold(d, 600)
        self.assertEqual(1, len(self.facts(d)["supervisor_holds"]), "the fact is the item's, alive or not")
        _rc, text = quiet(cli.main, ["status", "--sweep-dir", d])
        self.assertNotIn("holds: ", text, "no pass looks at the item again: the `next:` line names the restart")

    def test_an_item_with_a_kind_or_without_a_hold_is_not_held(self):
        d = self.local_sweep()
        self.live_beat(d, 3)
        self.hold(d, 4 * 3600, kind="R2", guard="held 4.0h: the card is still saturated")
        self.park(d, "stalled", "stalled-exp_001")
        self.assertEqual([], self.facts(d)["supervisor_holds"], "a hold that became a question is an item like any other")
        _rc, text = quiet(cli.main, ["status", "--sweep-dir", d])
        self.assertNotIn("holds: ", text)


class WaitingFixTests(NextStepCase):
    def diagnose(self, d: str, exp_id: str) -> None:
        with open(os.path.join(d, f"diagnosis_{exp_id}.md"), "w") as f:
            f.write("ROOT CAUSE: …\n")

    def test_local_escalated_with_a_diagnosis_and_no_item(self):
        d = self.local_sweep(entry_status="escalated")
        self.assertEqual({"ids": [], "unknown": [], "manifest_age_s": None}, self.facts(d)["waiting_fixes"])
        self.diagnose(d, "exp_001")
        self.assertEqual(["exp_001"], self.facts(d)["waiting_fixes"]["ids"])
        _rc, text = quiet(cli.main, ["status", "--sweep-dir", d])
        self.assertIn("waiting fixes: exp_001 — escalated with a written diagnosis", text)
        self.assertIn("A user session takes each up (crash.md, Escalation (Tier-2+)); a headless check-in applies", text)
        self.park(d, "crashed", "crashed-exp_001-a1", exp_id="exp_001")  # an open item still covers the entry
        self.assertEqual([], self.facts(d)["waiting_fixes"]["ids"])

    def test_an_entry_that_was_reset_or_failed_is_not_waiting(self):
        for status in ("pending", "failed", "completed", "crashed"):
            d = self.local_sweep(entry_status=status, name=f"sw-{status}")
            self.diagnose(d, "exp_001")
            self.assertEqual([], self.facts(d)["waiting_fixes"]["ids"], status)

    def test_mirror_reads_the_fetched_manifest_or_says_unknown(self):
        m = self.mirror("m-fix", state={"sweep_status": "running"})
        self.diagnose(m, "exp_a")
        fixes = self.facts(m)["waiting_fixes"]
        self.assertEqual(([], ["exp_a"]), (fixes["ids"], fixes["unknown"]))
        _rc, text = quiet(cli.main, ["status", "--sweep-dir", m])
        self.assertIn("waiting fixes: status unknown for exp_a", text)
        support.write_json(
            os.path.join(m, "remote_manifest.json"),
            {"experiments": [{"id": "exp_a", "status": "escalated"}, {"id": "exp_b", "status": "escalated"}]},
        )
        fixes = self.facts(m)["waiting_fixes"]
        self.assertEqual((["exp_a"], []), (fixes["ids"], fixes["unknown"]), "exp_b has no diagnosis")
        self.assertTrue(0 <= fixes["manifest_age_s"] < 60, fixes)
        _rc, text = quiet(cli.main, ["status", "--sweep-dir", m])
        self.assertIn("(remote_manifest.json fetched ", text)


class OutputTests(NextStepCase):
    def test_status_prints_next_last_and_json_carries_the_facts(self):
        d = self.local_sweep("stopped")
        rc, text = quiet(cli.main, ["status", "--sweep-dir", d])
        self.assertEqual(0, rc, text)
        lines = text.splitlines()
        self.assertTrue(lines[-1].startswith("next: stopped on purpose."), lines)
        self.assertEqual(1, sum(line.startswith("next: ") for line in lines))
        rc, text = quiet(cli.main, ["status", "--sweep-dir", d, "--json"])
        doc = json.loads(text)
        self.assertEqual((True, None), (doc["next"].startswith("stopped on purpose."), doc["in_flight"]))
        self.assertEqual({"ids": [], "unknown": [], "manifest_age_s": None}, doc["waiting_fixes"])

    def test_an_unreadable_manifest_still_gets_a_step(self):
        d = self.local_sweep()
        with open(os.path.join(d, "manifest.json"), "w") as f:
            f.write('{"experiments": [')
        rc, text = quiet(cli.main, ["status", "--sweep-dir", d])
        self.assertEqual(4, rc, text)
        self.assertIn("next: manifest.json cannot be read", text)
        self.assertIn(f"then `rx.py resume --sweep-dir {d}`", text)
        with mock.patch.dict(os.environ, {"RX_LOCAL_CHECKIN": "1"}):
            _rc, text = quiet(cli.main, ["status", "--sweep-dir", d])
        self.assertIn("the repair is a user session's", text)
        m = self.mirror("m-torn")
        with open(os.path.join(m, "pointer.json"), "w") as f:
            f.write("{")
        rc, text = quiet(cli.main, ["status", "--sweep-dir", m])
        self.assertEqual((4, True), (rc, "next: pointer.json cannot be read" in text), text)

    def test_attention_prints_each_items_instruction_and_files(self):
        d = self.local_sweep()
        sw = local.load(d)
        item, _created = outbox.park(
            sw, outbox.Flag("crashed", key="crashed-exp_001-a1", experiment_id="exp_001", reason="oom", log="/x/run.log")
        )
        outbox.mark(sw, item, kind="R2", guard="OOM: halve the batch size once, else escalate", err="/x/run.err")
        outbox.park(sw, outbox.Flag("stalled", key="stalled-exp_002", reason="no step for 40 min"))
        rc, text = quiet(cli.main, ["attention", "--sweep-dir", d])
        self.assertEqual(0, rc, text)
        self.assertIn("    do: OOM: halve the batch size once, else escalate\n", text)
        self.assertIn(
            f"    files: item={os.path.join(d, 'attention', 'crashed-exp_001-a1.json')} log=/x/run.log stderr=/x/run.err\n",
            text,
        )
        self.assertIn("    do: no step for 40 min\n", text, "no guard yet: the reason is what the item asks")
        self.assertIn(f"    files: item={os.path.join(d, 'attention', 'stalled-exp_002.json')}\n", text)

    def test_the_check_in_prompt_and_attention_share_one_wording(self):
        item = {"id": "k", "kind": "R2", "guard": "do the thing.", "reason": "r", "category": "c"}
        self.assertEqual("do the thing.", outbox.item_question(item))
        self.assertEqual("r", outbox.item_question({**item, "guard": None}))
        self.assertEqual("c", outbox.item_question({"category": "c"}))
        self.assertEqual("see the item", outbox.item_question({}))

    def test_courier_predicate_is_the_backends(self):
        m = self.mirror("m-c2", cluster="tundra", state={"sweep_status": "running"})
        self.assertTrue(slurm.is_courier(slurm.load(m)))
        self.assertIn("courier cluster", self.next(m), "a courier mirror never reads as a dead clock to restart")
        self.assertEqual(300.0, nextstep.stale_after(local.load(self.local_sweep(name="sw2"))))
