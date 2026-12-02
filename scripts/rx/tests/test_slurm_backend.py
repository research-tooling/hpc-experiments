"""rx.backends.slurm and the slurm verbs: v1's CLI selftests ported against rx.py (STUB_SSH through
`pointer["ssh_base"]`), the slurm acts and their transport against items (P2/P2c/P15/P15b/P16/P20/P20b),
the two-tick contradictory rule, auto-requeue by tick, each breaker's halt with its body and final spawn,
the verbs. Every v1 case keeps its label in the test name or docstring; the flow and lifecycle cases
(selftest_supervisor_flow, selftest_breaker_and_lifecycle) live in test_supervisor.SlurmFlowTests.

No case reaches a cluster: the transport is the stub (`support.STUB_SSH`), the model is the stub claude,
and manifest_helper.py runs for real only in the helper case — in a tempdir, as v1's selftest_helper did.
"""

import base64
import contextlib
import io
import json
import os
import subprocess
import sys
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from rx import (  # noqa: E402
    checkin_guard,
    cli,
    common,
    outbox,
    paths,
    registry,
    supervisor,
    triage,
)
from rx.backends import slurm  # noqa: E402
from rx.tests import support  # noqa: E402


def quiet(fn, *args, **kw):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        result = fn(*args, **kw)
    return result, out.getvalue()


def crashed_line(exp_id: str, attempt: int = 1, reason: str = "failed", log: str = "", extra: str = "") -> str:
    return f"CRASHED={exp_id} attempt={attempt} reason={reason} log={log}{extra}\n"


class HelperAndRegisterTests(support.SlurmCase):
    def test_selftest_helper_verbs_and_budgets(self):
        """v1's selftest_helper: manifest_helper.py budgets + verbs, run directly (it is cluster-side code)."""
        helper = os.path.join(slurm.SCRIPTS_DIR, "manifest_helper.py")
        work = os.path.join(self.tmp.name, "helper")
        os.makedirs(work, exist_ok=True)
        sbatch = os.path.join(work, "exp_001__attempt2.sh")
        with open(sbatch, "w") as f:
            f.write("#!/bin/bash\n")
        manifest = os.path.join(work, "manifest.json")

        def write_manifest(status: str, error_types: list) -> None:
            common.atomic_write_json(
                manifest,
                {
                    "experiments": [
                        {
                            "id": "exp_001",
                            "status": status,
                            "submission_script_path": sbatch,
                            "slurm_array_taskid": 0,
                            "attempts": [{"status": "crashed", "error_type": et, "ended": "x"} for et in error_types],
                        }
                    ]
                },
            )

        def helper_run(*argv: str):
            proc = subprocess.run([sys.executable, helper, *argv], capture_output=True, text=True, timeout=30)
            kv = dict(line.split("=", 1) for line in proc.stdout.splitlines() if "=" in line)
            return proc.returncode, kv

        write_manifest("crashed", ["preempted"])
        rc, kv = helper_run("requeue-verbatim", "--manifest", manifest, "--id", "exp_001", "--reason", "preempted")
        self.assertEqual((0, "requeued"), (rc, kv["RESULT"]), f"preempted requeue: rc={rc} {kv}")
        self.assertEqual(
            "pending", support.read_json(manifest)["experiments"][0]["status"], "requeue did not reset to pending"
        )
        self.assertEqual(
            "preempted", support.read_json(os.path.join(work, "fix_log.json"))[0]["error_type"], "fix_log missing"
        )
        write_manifest("crashed", ["node_fail", "node_fail"])
        rc, kv = helper_run("requeue-verbatim", "--manifest", manifest, "--id", "exp_001", "--reason", "node_fail")
        self.assertEqual("refused", kv["RESULT"], f"node_fail budget: {kv}")
        self.assertIn("needs_exclude", kv["REASON"])
        write_manifest("crashed", ["oom"])
        rc, kv = helper_run(
            "reset",
            "--manifest",
            manifest,
            "--id",
            "exp_001",
            "--sbatch",
            "/nonexistent.sh",
            "--error-type",
            "oom",
            "--fix",
            "x",
        )
        self.assertEqual("error", kv["RESULT"], f"reset must validate sbatch existence: {kv}")
        rc, kv = helper_run(
            "reset",
            "--manifest",
            manifest,
            "--id",
            "exp_001",
            "--sbatch",
            sbatch,
            "--error-type",
            "oom",
            "--fix",
            "bumped --mem 1.5x",
        )
        self.assertEqual("reset", kv["RESULT"], f"reset failed: {kv}")
        data = support.read_json(manifest)["experiments"][0]
        self.assertEqual(("pending", sbatch), (data["status"], data["submission_script_path"]), "reset fields wrong")
        write_manifest("crashed", ["submit_timeout"])
        rc, kv = helper_run(
            "adopt", "--manifest", manifest, "--id", "exp_001", "--jobid", "90077", "--array-jobid", "90077", "--taskid", "0"
        )
        self.assertEqual("adopted", kv["RESULT"], f"adopt failed: {kv}")
        data = support.read_json(manifest)["experiments"][0]
        self.assertEqual(("queued", "90077", True), (data["status"], data["slurm_jobid"], data["attempts"][-1].get("adopted")))
        write_manifest("crashed", ["failed"])
        rc, kv = helper_run("escalate", "--manifest", manifest, "--id", "exp_001", "--note", "source bug")
        self.assertEqual(("ok", "escalated"), (kv["RESULT"], support.read_json(manifest)["experiments"][0]["status"]))
        write_manifest("crashed", ["failed"])
        rc, kv = helper_run("escalate", "--manifest", manifest, "--id", "exp_001", "--fix", "re-point")
        self.assertEqual(("ok", "escalated"), (kv["RESULT"], support.read_json(manifest)["experiments"][0]["status"]))

    def test_selftest_register_owner_o1_o7(self):
        """v1's selftest_register_owner (O1-O7): `register` records WHO owns the sweep — one owner per
        sweep, never a check-in. o2 (the v1 registry mirrors the owner) is replaced: v2 registers at
        supervisor start only, so `register` writes no registry row at all."""
        work = os.path.join(self.tmp.name, "owner")
        common_args = (
            "--cluster",
            "caldera",
            "--ssh-host",
            "stub",
            "--remote-project-root",
            "/fake/project",
            "--remote-log-dir",
            "/fake/project/logs/run",
        )

        def register(name: str, *extra: str, env=None):
            with mock.patch.dict(os.environ, {"CLAUDE_CODE_SESSION_ID": "x", **(env or {})}):
                rc, text = quiet(
                    cli.main, ["register", "--sweep-dir", os.path.join(work, name), "--name", name, *common_args, *extra]
                )
            return rc, text, common.read_json(os.path.join(work, name, "pointer.json")) or {}

        rc, text, pointer = register("own1")
        self.assertEqual(0, rc, text)
        self.assertEqual("x", pointer.get("owner_session_id"), f"o1 register records the registering session: {pointer}")
        self.assertTrue(pointer.get("owner_host"), f"o1b register records the owner host: {pointer}")
        self.assertIn('"sweep_dir": ', text)
        self.assertEqual(
            [], registry.rows(), "o2 replaced: no registry row until `rx.py start` (registration is at supervisor start only)"
        )
        _rc, _text, pointer = register("own2", "--owner-session", "none")
        self.assertIsNone(pointer.get("owner_session_id"), f"o3 --owner-session none registers unowned: {pointer}")
        _rc, _text, pointer = register("own3", "--owner-session", "other-session")
        self.assertEqual("other-session", pointer.get("owner_session_id"), f"o4 --owner-session names the owner: {pointer}")
        self.assertIsNone(pointer.get("owner_pid"), f"o4b a named foreign owner gets no pid of this process: {pointer}")
        rc, text, pointer = register("own4", env={"RX_SLURM_CHECKIN": "1"})
        self.assertEqual(
            (2, {}, cli.HEADLESS_REGISTER_VERB_REFUSAL + "\n"),
            (rc, pointer, text),
            "o5 a headless check-in may not register at all: it creates folders and edits git excludes",
        )
        rc, text, pointer = register("own5", "--owner-session", "x", env={"RX_SLURM_CHECKIN": "1"})
        self.assertEqual(
            (2, True, {}), (rc, "Invariant 14" in text, pointer), f"o6 --owner-session refused in a check-in: {text}"
        )
        self.assertEqual(cli.HEADLESS_REGISTER_REFUSAL + "\n", text)
        rc, text, pointer = register("own6")
        self.assertIsNone(pointer.get("owner_session_name"))
        self.assertTrue(
            "only written to the sweep's checkins/ dir" in text and "--claim" in text,
            f"o7 a claim with no session name warns: {text}",
        )
        for sub in ("attention/resolved", "stage/sbatch"):
            self.assertTrue(os.path.isdir(os.path.join(work, "own1", sub)))


class TransportAndTickRcTests(support.SlurmCase):
    def test_selftest_transport_streak_parks_then_recovers(self):
        """v1's selftest_transport: 255-streak -> parked warning -> recovery auto-resolves; nothing finalized."""
        d = self.mirror("s4", knobs={"transport_streak_park": 3})
        self.tick("", 255)
        sup = self.sup(d)
        self.assertEqual(3, sup.transport_park_at, "the pointer's knob, not the constant")
        for _ in range(2):
            self.pass_once(sup)
        self.assertEqual((set(), 2), (self.open_keys(d), sup.transport_streak))
        self.pass_once(sup)
        item = self.items(d)["transport"]
        self.assertEqual(("warning", None, "transport"), (item["severity"], item["kind"], item["reason"]))
        self.assertEqual(0, sup.state["ticks"], "transport failures must not count as ticks")
        self.assertEqual([], outbox.due(sup.sw, time.time()), "a warning is never handed to a run")
        self.tick(support.tick_line("ok", q=1))
        self.pass_once(sup)
        self.assertEqual(set(), self.open_keys(d), "transport item auto-resolved on recovery")
        self.assertTrue(any(name.startswith("transport.") for name in self.resolved(d)), "resolved transport item archived")
        self.assertEqual(
            (1, 0, "TICK ok " + support.counts(q=1)), (sup.state["ticks"], sup.transport_streak, sup.state["last_tick_line"])
        )
        self.assertEqual({"queued": 1, "pending": 0, "cancelled": 0} | sup.state["counts"], sup.state["counts"])

    def test_selftest_tick_rc_75_is_soft_and_1_halts_loud(self):
        """v1's selftest_tick_rc: rc 75 (flock -E 75: lock busy) is soft — keep polling, no tick, no streak; a
        manual `tick` against a live supervisor is refused and --force overrides; rc 1 (the remote shell failed
        BEFORE python ran) halts loud with ONE item, `tick_error` (the fold), and the `tick_error_halt` body."""
        d = self.mirror("s5")
        self.tick("", 75)
        sup = self.sup(d)
        for _ in range(3):
            self.assertIsNone(quiet(sup.tick)[0], "lock-busy (rc 75) must not stop the supervisor")
        self.assertEqual((0, 0, "running"), (sup.state["ticks"], sup.transport_streak, sup.state["sweep_status"]))
        self.assertNotIn("tick_error", self.open_keys(d), "lock-busy wrongly parked as tick_error")
        self.assertEqual(3, len(self.events(d, "tick_lock_busy")))
        self.assertGreater(common.read_heartbeat(d)["ts"], time.time() - 5, "a busy pass still beats")
        # a manual tick while a supervisor owns the clock is refused; --force reaches the transport (rc 75 = the stub's lock-busy)
        common.write_heartbeat(d, os.getpid(), common.proc_start_ticks(os.getpid()), 0)
        rc, text = quiet(cli.main, ["tick", "--sweep-dir", d])
        self.assertEqual((2, True), (rc, "--force" in text), f"tick refusal must name --force: {text}")
        since = len(self.ssh_calls())
        rc, text = quiet(cli.main, ["tick", "--sweep-dir", d, "--force"])
        self.assertEqual((75, True), (rc, "LOCK_BUSY" in text), f"tick --force did not reach the stub: {text}")
        self.assertEqual(1, sum("slurm_tick.py" in c for c in self.ssh_calls()[since:]))
        self.tick("bash: cd: /fake/project: No such file or directory\n", 1)
        rc, _text = quiet(sup.tick)
        self.assertEqual((0, "halted"), (rc, self.state_of(d)["sweep_status"]), "rc 1 (cd failed) halts loud")
        items = self.items(d)
        self.assertEqual({"tick_error"}, set(items), "one item: the thing that happened (no second `tick_error_halt`)")
        self.assertEqual(("R4", True), (items["tick_error"]["kind"], "slurm_tick.py exit 1" in items["tick_error"]["excerpt"]))
        self.assertEqual([common.alert_body("tick_error_halt")], self.alerts(d))
        self.assertEqual(["tick_error"], [ev["detail"] for ev in self.events(d, "halt")])

    def test_tick_exit_without_a_tick_line_touches_nothing(self):
        """rc 126/127 (python3 or flock not executable or not found) halt like rc 1. A tick killed by a signal (137,
        143), or any exit with no TICK line, is read like a transport failure: no item resolved, no tick counted,
        the streak grows and parks a warning naming the exit code. rc 0 with a TICK line is a normal pass."""
        d = self.mirror("rcs", knobs={"transport_streak_park": 3})
        for rc in (126, 127):
            self.tick("", rc)
            obs = slurm.poll(slurm.load(d))
            self.assertEqual(("error", f"slurm_tick.py exit {rc}:"), (obs.verdict, obs.detail))
        sup = self.sup(d)
        self.tick(support.tick_line("attention", q=1) + '\nSUBMITCAP=1 reason=submit_limit cap=8 live=8 err="x"\n', 10)
        self.pass_once(sup)
        self.assertEqual((1, {"submit_cap"}), (sup.state["ticks"], self.open_keys(d)))
        for streak, rc in enumerate((137, 143, 0), start=1):
            self.tick("", rc)
            self.pass_once(sup)
            self.assertIn("submit_cap", self.open_keys(d), f"rc {rc}: a transient item is not resolved")
            self.assertEqual((1, streak, "running"), (sup.state["ticks"], sup.transport_streak, sup.state["sweep_status"]))
        self.assertEqual("slurm_tick.py exit 0 with no TICK line: ", self.items(d)["transport"]["excerpt"])
        self.tick(support.tick_line("ok", q=1))
        self.pass_once(sup)
        self.assertEqual((2, 0, set()), (sup.state["ticks"], sup.transport_streak, self.open_keys(d)))

    def test_headless_tick_refusals_c23(self):
        """v1's C23 tick half: under RX_SLURM_CHECKIN only `tick --no-submit` runs (Invariant 14), and a
        refused tick never reaches the cluster; a user-session submitting tick still runs; rc 255 prints
        TRANSPORT_ERROR= and propagates."""
        d = self.mirror("c23")
        self.tick(support.tick_line("ok", p=2, q=2))
        since = len(self.ssh_calls())
        headless = {"RX_SLURM_CHECKIN": "1"}
        for extra in ([], ["--force"], ["--no-submit", "--force"]):
            with mock.patch.dict(os.environ, headless):
                rc, text = quiet(cli.main, ["tick", "--sweep-dir", d, *extra])
            self.assertEqual((2, True), (rc, "Invariant 14" in text), (extra, text))
            self.assertEqual(cli.HEADLESS_TICK_REFUSAL + "\n", text)
        self.assertEqual(since, len(self.ssh_calls()), "a refused headless tick still reached the cluster")
        with mock.patch.dict(os.environ, headless):
            rc, text = quiet(cli.main, ["tick", "--sweep-dir", d, "--no-submit"])
        ticks = [c for c in self.ssh_calls()[since:] if "slurm_tick.py" in c]
        self.assertEqual((0, 1, True), (rc, len(ticks), "--no-submit" in ticks[0]), text)
        self.assertTrue(text.startswith("TICK ok "), text)
        rc, text = quiet(cli.main, ["tick", "--sweep-dir", d])
        self.assertEqual(0, rc, "a user-session submitting tick must still run")
        self.tick("", 255)
        rc, text = quiet(cli.main, ["tick", "--sweep-dir", d])
        self.assertEqual((255, True), (rc, "TRANSPORT_ERROR=" in text), text)


class FlagTests(support.SlurmCase):
    def test_two_tick_contradictory_rule(self):
        """v1's two-tick rule in `poll`: parked only on the 2nd consecutive sighting, re-derived while it persists,
        auto-resolved (transient) when absent, and the memory cleared so a later sighting starts over."""
        d = self.mirror("contra")
        sup = self.sup(d)
        contra = 'CONTRADICTORY=exp_004 jobid=900001_3 check="STATE=COMPLETED SQ=PENDING SA=COMPLETED"\n'
        self.tick(support.tick_line("attention", q=1) + "\n" + contra)
        self.pass_once(sup)
        self.assertEqual(set(), self.open_keys(d), "the first sighting is sacct lag: pending only")
        self.pass_once(sup)
        item = self.items(d)["contradictory-exp_004"]
        self.assertEqual(
            ("R2", "error", "STATE=COMPLETED SQ=PENDING SA=COMPLETED", "900001_3"),
            (item["kind"], item["severity"], item["excerpt"], item["jobid"]),
        )
        self.assertTrue(
            item["guard"].startswith("CONTRADICTORY: sacct terminal but squeue still shows the job"), item["guard"]
        )
        self.pass_once(sup)
        self.assertEqual(2, self.items(d)["contradictory-exp_004"]["count"])
        self.tick(support.tick_line("ok", q=1))
        self.pass_once(sup)
        self.assertEqual(set(), self.open_keys(d), "a contradiction absent from a pass resolved itself (sacct caught up)")
        self.assertEqual(["supervisor"], [v["resolved_by"] for v in self.resolved(d).values()])
        self.tick(support.tick_line("attention", q=1) + "\n" + contra)
        self.pass_once(sup)
        self.assertEqual(set(), self.open_keys(d), "the memory was cleared: a fresh first sighting")
        self.pass_once(sup)
        self.assertEqual({"contradictory-exp_004"}, self.open_keys(d))
        self.assertEqual([common.alert_body("flags", kinds="contradictory")] * 2, self.alerts(d))

    def test_quota_submit_cap_and_tick_notes(self):
        """QUOTA and SUBMITCAP lines park R2 items with their instructions (`triage.CATEGORY_RESIDUE_SLURM`); NOTE lines park `tick_notes` at the
        note streak, a WARNING that is never handed; submit_cap and quota auto-resolve on the first pass without
        their line (`test_quota_closes_only_on_a_pass_that_answered` covers the passes that keep quota open)."""
        d = self.mirror("flags", knobs={"note_streak_park": 3})
        sup = self.sup(d)
        self.tick(
            support.tick_line("attention", p=3, q=1)
            + '\nQUOTA=2 over=8.0>rem=3.0 note="meluxina over budget; needs override-quota"'
            + '\nSUBMITCAP=1 reason=submit_limit cap=8 live=8 err="QOSMaxSubmitJobPerUserLimit"'
            + "\nNOTE=inspect_timeout\n"
        )
        self.pass_once(sup)
        items = self.items(d)
        self.assertEqual({"quota-b2", "submit_cap"}, set(items), "the note streak is 1 < 3")
        quota, cap = items["quota-b2"], items["submit_cap"]
        self.assertEqual(
            ("quota", "R2", "error", "over=8.0>rem=3.0: meluxina over budget; needs override-quota", "2"),
            (quota["category"], quota["kind"], quota["severity"], quota["excerpt"], quota["batch"]),
        )
        self.assertTrue(quota["guard"].startswith("QUOTA: the pending batch plus this sweep's submitted, not-yet-billed"))
        self.assertEqual(
            ("R2", "submit_limit", "8", "8", "1"), (cap["kind"], cap["reason"], cap["cap"], cap["live"], cap["batch"])
        )
        self.assertTrue(cap["guard"].startswith("SUBMIT CAP: max_submit_jobs could not be honored"))
        self.assertIn('err="QOSMaxSubmitJobPerUserLimit"', cap["excerpt"])
        self.assertEqual([common.alert_body("flags", kinds="quota,submit cap")], self.alerts(d))
        self.assertEqual(["inspect_timeout"], [ev["detail"] for ev in self.events(d, "tick_note")])
        self.pass_once(sup)
        self.pass_once(sup)
        notes = self.items(d)["tick_notes"]
        self.assertEqual(
            ("warning", None, "inspect_timeout", 3), (notes["severity"], notes["kind"], notes["reason"], notes["streak"])
        )
        self.assertTrue(notes["guard"].startswith("TICK NOTES (warning, never handed)"), notes["guard"])
        self.assertEqual(
            {"quota-b2", "submit_cap"},
            {i["id"] for i in outbox.due(sup.sw, time.time())},
            "the two R2 items are due; a WARNING never is",
        )
        self.assertEqual(1, len(self.alerts(d)), "a warning park is not news for the phone")
        self.tick(support.tick_line("ok", q=4))
        self.pass_once(sup)
        self.assertEqual({"tick_notes"}, self.open_keys(d), "submit_cap and quota are transient; tick_notes waits for a human")
        self.assertTrue(any(name.startswith("submit_cap.") for name in self.resolved(d)))
        self.assertTrue(any(name.startswith("quota-b2.") for name in self.resolved(d)))
        self.assertEqual(0, sup.state["backend"]["note_streak"])
        self.assertEqual([], outbox.due(sup.sw, time.time()), "a WARNING is never due")

    def test_quota_closes_only_on_a_pass_that_answered(self):
        """A `quota-b<batch>` item closes itself (`by: supervisor`) on the first pass whose tick asked quota.sh and
        printed no QUOTA line for the batch. A pass with no answer keeps it open without re-triage or a page: the
        tick's NOTE=quota_timeout, quota_error or quota_unknown, a tick that printed no TICK line, a transport
        failure, a DRIFT pass (pass 2 withheld). A hand resolve is refused while it is open. A later QUOTA line for the batch is news: a new
        item and a new `flags` alert."""
        d = self.mirror("quota", knobs={"note_streak_park": 99})  # three note passes in a row: no tick_notes here
        sup = self.sup(d)
        quota_line = '\nQUOTA=2 over=8.0>rem=3.0 note="meluxina over budget; needs override-quota"\n'
        self.tick(support.tick_line("attention", p=3, r=1) + quota_line)
        self.pass_once(sup)
        first = self.items(d)["quota-b2"]
        self.assertEqual(("quota", "R2", 1), (first["category"], first["kind"], first["count"]))
        unanswered = (
            ("NOTE=quota_timeout", support.tick_line("ok", p=3, r=1) + "\nNOTE=quota_timeout\n", 0),
            ("NOTE=quota_error", support.tick_line("ok", p=3, r=1) + "\nNOTE=quota_error\n", 0),
            ("NOTE=quota_unknown", support.tick_line("ok", p=3, r=1) + "\nNOTE=quota_unknown\n", 0),
            ("no TICK line (the tick died before its summary)", "", 0),
            ("transport", "", 255),
            ("DRIFT (pass 2 withheld)", support.tick_line("attention", p=3, r=1) + "\nDRIFT=0123abcd want=c0bfb2e\n", 10),
        )
        for label, out, rc in unanswered:
            self.tick(out, rc=rc)
            self.pass_once(sup)
            item = self.items(d).get("quota-b2")
            self.assertIsNotNone(item, f"{label}: the batch is still withheld, so the item stays open")
            self.assertEqual(
                (first["created_at"], first["changed_at"], first["triage"]),
                (item["created_at"], item["changed_at"], item["triage"]),
                f"{label}: the same item, not news, not re-triaged",
            )
        self.assertEqual(5, self.items(d)["quota-b2"]["count"], "re-derived on the four passes that printed a TICK line")
        rc, text = quiet(cli.main, ["resolve", "--sweep-dir", d, "--item", "quota-b2"])
        self.assertEqual((3, True), (rc, "resolves it on the first clean pass" in text), text)
        self.tick(support.tick_line("ok", q=3, r=1))
        self.pass_once(sup)
        self.assertEqual(set(), self.open_keys(d), "the tick asked and the batch fit: it was submitted")
        closed = [v for name, v in self.resolved(d).items() if name.startswith("quota-b2.")]
        self.assertEqual(["supervisor"], [v["resolved_by"] for v in closed])
        self.tick(support.tick_line("attention", p=2, r=2) + quota_line)
        self.pass_once(sup)
        self.assertEqual({"quota-b2"}, self.open_keys(d), "the budget shrank again: the batch is withheld again")
        self.assertEqual(1, self.items(d)["quota-b2"]["count"], "a new item")
        self.assertEqual(
            [common.alert_body("flags", kinds=kinds) for kinds in ("quota", "code drift", "quota")],
            self.alerts(d),
            "one page per withholding episode (and one for the drift); none for the passes without an answer",
        )

    def test_quota_figures_that_move_are_not_news(self):
        """The QUOTA line's estimate and remaining budget move on every pass while the sweep's other jobs run and are
        billed. That is the same withheld batch: the item shows the newest figures, keeps its `changed_at` and its
        triage, raises no second alert, and is not handed to another check-in after the first one finished."""
        d = self.mirror("quotadrift")
        sup = self.sup(d)
        line = '\nQUOTA=2 over={}>rem={} note="meluxina over budget; needs override-quota"\n'
        self.tick(support.tick_line("attention", p=3, r=1) + line.format("8.0", "3.0"))
        self.pass_once(sup)
        first = dict(self.items(d)["quota-b2"])
        handed_at = time.time()
        outbox.hand(sup.sw, [self.items(d)["quota-b2"]], "stamp-1", handed_at)
        with open(os.path.join(d, "checkins.jsonl"), "w") as f:
            f.write(
                json.dumps({"stamp": "stamp-1", "outcome": "ok", "finished_at": handed_at, "delivery": {"ok": True}}) + "\n"
            )
        self.assertEqual([], outbox.due(sup.sw, time.time()), "a finished run has it")
        for est, rem, count in (("7.25", "2.5", 2), ("6.5", "2.0", 3)):
            self.tick(support.tick_line("attention", p=3, r=1) + line.format(est, rem))
            self.pass_once(sup)
            item = self.items(d)["quota-b2"]
            self.assertEqual(f"over={est}>rem={rem}: meluxina over budget; needs override-quota", item["excerpt"])
            self.assertEqual(
                (first["changed_at"], first["triage"], count), (item["changed_at"], item["triage"], item["count"])
            )
            self.assertEqual([], outbox.due(sup.sw, time.time()), "moving figures do not hand it again")
        self.assertEqual([common.alert_body("flags", kinds="quota")], self.alerts(d), "one page for the episode")

    def test_tick_notes_say_what_each_note_means(self):
        """The `tick_notes` excerpt has one sentence per kind of note: a wedged probe blames the login node's tools,
        an unreadable quota says the groups are held until quota.sh answers again or the entries are relaunched with the override, an unparsable
        --time says the group is held."""
        d = self.mirror("notes", knobs={"note_streak_park": 1})
        sup = self.sup(d)
        wedged = "The login node's squeue/sacct/sbatch may be unhealthy."
        unread = "The quota could not be read, so the affected groups are held until quota.sh answers again; to submit without an answer, fail the held entries and relaunch them with override-quota."
        cases = (
            (["inspect_timeout"], wedged),
            (["quota_error"], unread),
            (["quota_unknown"], unread),
            (["time_unparsable"], "A group's time limit could not be parsed, so the group is held."),
            (["quota_timeout", "quota_error", "quota_unknown"], f"{wedged} {unread}"),
        )
        for notes, meaning in cases:
            self.tick(support.tick_line("ok", p=1) + "".join(f"\nNOTE={note}" for note in notes) + "\n")
            self.pass_once(sup)
            excerpt = self.items(d)["tick_notes"]["excerpt"]
            self.assertEqual(f"consecutive passes with {','.join(notes)}. {meaning}", excerpt)

    def test_code_drift_is_transient(self):
        """A DRIFT line parks one R2 `code_drift` error item, re-derived (not re-paged) while the tick keeps printing
        it; a hand resolve is refused while it is open; the first pass whose tick prints no DRIFT line closes it
        `by: supervisor`, like submit_cap."""
        d = self.mirror("drift")
        sup = self.sup(d)
        self.tick(support.tick_line("attention", p=2) + "\nDRIFT=0123abcd want=c0bfb2e\n")
        self.pass_once(sup)
        item = self.items(d)["code_drift"]
        self.assertEqual(
            ("code_drift", "R2", "error", "0123abcd", "c0bfb2e"),
            (item["category"], item["kind"], item["severity"], item["head"], item["want"]),
        )
        self.assertTrue(item["guard"].startswith("CODE DRIFT (preemptible sweep)"), item["guard"])
        self.assertIn("auto-resolves on the first tick without a DRIFT line", item["guard"])
        # the code_drift instruction: restore only while squeue holds no job from that checkout, else
        # relaunch the remainder from a clone pinned with --want; a headless run only notes it
        self.assertIn("restores git_hash in that checkout while no job from that checkout is in squeue", item["guard"])
        self.assertIn("else relaunches the remainder from a separate clone with `--want <git_hash>`", item["guard"])
        self.assertIn("Headless: note only", item["guard"])
        self.pass_once(sup)
        self.assertEqual(2, self.items(d)["code_drift"]["count"], "re-derived while the drift holds")
        rc, text = quiet(cli.main, ["resolve", "--sweep-dir", d, "--item", "code_drift"])
        self.assertEqual((3, True), (rc, "resolves it on the first clean pass" in text), text)
        self.tick(support.tick_line("ok", q=2))
        self.pass_once(sup)
        self.assertEqual(set(), self.open_keys(d), "the first pass without a DRIFT line closed it")
        self.assertEqual(["supervisor"], [v["resolved_by"] for v in self.resolved(d).values()])
        self.assertEqual([common.alert_body("flags", kinds="code drift")], self.alerts(d), "one page for the episode")

    def test_cancelled_rise_parks_one_item_and_alerts_once(self):
        """A `cancelled` count that rises while the supervisor is LIVE is a partial or external cancellation
        (Cancel Mode stops the supervisor before it cancels): ONE R4 warning with its own one-shot alert,
        handed to a run, unchanged while the count holds, news again on a further rise."""
        d = self.mirror("cancel")
        sup = self.sup(d)
        self.tick(support.tick_line("ok", r=64))
        self.pass_once(sup)
        self.assertEqual((set(), 0), (self.open_keys(d), sup.state["backend"]["cancelled_seen"]))
        self.tick(support.tick_line("ok", r=44, x=20))
        self.pass_once(sup)
        item = self.items(d)["cancelled"]
        self.assertEqual(
            ("cancelled", "warning", "R4", "cancelled=20", 20, 20),
            (item["category"], item["severity"], item["kind"], item["reason"], item["cancelled_count"], item["delta"]),
        )
        self.assertTrue(item["guard"].startswith("CANCELLED OUTSIDE CANCEL MODE"), item["guard"])
        self.assertIn("+20 since the last pass (20 cancelled in all)", item["excerpt"])
        self.assertIn("Tick: TICK ok " + support.counts(r=44, x=20), item["excerpt"])
        self.assertEqual([common.alert_body("cancelled", delta=20, count=20)], self.alerts(d))
        self.assertEqual(20, self.state_of(d)["backend"]["cancelled_seen"], "persisted in state.json, never re-baselined")
        self.assertEqual(["cancelled"], [i["id"] for i in outbox.due(sup.sw, time.time())], "a warning WITH a kind is handed")
        self.pass_once(sup)
        held = self.items(d)["cancelled"]
        self.assertEqual(
            (item["changed_at"], "cancelled=20", 20),
            (held["changed_at"], held["reason"], held["delta"]),
            "same count: no news",
        )
        self.assertEqual(1, len(self.alerts(d)), "the cancelled alert is once, on creation")
        self.assertEqual(1, held["count"], "the outbox repeat counter is no longer clobbered")
        self.tick(support.tick_line("ok", r=39, x=25))
        self.pass_once(sup)
        risen = self.items(d)["cancelled"]
        self.assertEqual(("cancelled=25", 25, 5), (risen["reason"], risen["cancelled_count"], risen["delta"]))
        self.assertGreater(risen["changed_at"], item["changed_at"], "a further rise is news (re-triaged)")
        self.assertEqual({"cancelled"}, self.open_keys(d), "one item for the whole condition")
        self.assertEqual(1, len(self.alerts(d)), "no second alert for the same open item")

    def test_crashed_excerpt_sources_and_one_fetch_per_pass(self):
        """A crash's excerpt comes from the flag line (submit_error, then excerpt_b64 — no round trip) or from ONE
        remote read per pass; the others get a placeholder replaced on the next pass, and a parked key keeps its
        stored excerpt (the same condition, not news, never fetched twice)."""
        d = self.mirror("exc")
        sup = self.sup(d)
        embedded = base64.b64encode(b"EMBEDDED-EXCERPT: NameError boom").decode()
        self.tick(
            support.tick_line("attention", c=4)
            + "\n"
            + crashed_line("exp_001", log="/fake/a.log")
            + crashed_line("exp_002", log="/fake/b.log")
            + crashed_line("exp_005", log="/fake/z.log", extra=f" excerpt_b64={embedded}")
            + crashed_line("exp_006", reason="submit_failed", extra=' submit_error="Invalid account"')
        )
        self.pass_once(sup)
        items = self.items(d)
        self.assertEqual("fake log tail: RuntimeError boom", items["crashed-exp_001-a1"]["excerpt"].strip())
        self.assertEqual(slurm.NOT_FETCHED, items["crashed-exp_002-a1"]["excerpt"])
        self.assertIn("EMBEDDED-EXCERPT", items["crashed-exp_005-a1"]["excerpt"])
        self.assertEqual("Invalid account", items["crashed-exp_006-a1"]["excerpt"])
        tails = [c for c in self.ssh_calls() if "tail -c" in c]
        self.assertEqual(1, len(tails), tails)
        self.assertIn("/fake/a.log", tails[0])
        self.assertEqual({"R2"}, {i["kind"] for i in items.values()}, "failed / submit_failed rows are guarded: residue")
        self.assertIn("Invariant 14", items["crashed-exp_006-a1"]["guard"])
        changed = items["crashed-exp_001-a1"]["changed_at"]
        self.pass_once(sup)
        items = self.items(d)
        tails = [c for c in self.ssh_calls() if "tail -c" in c]
        self.assertEqual((2, True), (len(tails), "/fake/b.log" in tails[1]), "the placeholder's turn, and only it")
        self.assertEqual("fake log tail: RuntimeError boom", items["crashed-exp_002-a1"]["excerpt"].strip())
        self.assertEqual(
            (2, changed),
            (items["crashed-exp_001-a1"]["count"], items["crashed-exp_001-a1"]["changed_at"]),
            "re-derived, not news",
        )

    def test_the_excerpt_is_the_stderr_tail(self):
        """The excerpt of record is the `.err` tail, read under the SAME one-read-per-pass budget; the
        tick's embedded `.out` tail is kept beside it as `out_tail` and is the fallback. The `.err` path is
        derived from the flag's `log` by resolve_io's naming rule when no fetched manifest names one."""
        d = self.mirror("errtail")
        sup = self.sup(d)
        self.err_tail("STDERR TAIL: slurmstepd: error: Detected 1 oom-kill event(s)\n")
        embedded = base64.b64encode(b"STDOUT TAIL: step 400").decode()
        self.tick(
            support.tick_line("attention", c=1)
            + "\n"
            + crashed_line("exp_001", log="/fake/run_900001_0.out", extra=f" excerpt_b64={embedded}")
        )
        self.pass_once(sup)
        item = self.items(d)["crashed-exp_001-a1"]
        self.assertEqual(
            ("err", "/fake/run_900001_0.err", "STDOUT TAIL: step 400"),
            (item["excerpt_source"], item["err"], item["out_tail"]),
            "the .err is the excerpt; the tick's .out tail rides along",
        )
        self.assertIn("STDERR TAIL", item["excerpt"])
        tails = [c for c in self.ssh_calls() if "tail -c" in c]
        self.assertEqual((1, True), (len(tails), "/fake/run_900001_0.err" in tails[0]), tails)

    def test_x2_an_empty_err_falls_back_to_the_out_tail_once(self):
        """`.err` absent or empty -> the excerpt is the `.out` tail and `err_checked` stops any re-read; a
        manifest entry whose `err` IS the `log` (sbatch with no `--error`) never costs a read at all."""
        d = self.mirror("errempty")
        sup = self.sup(d)
        self.err_tail("")  # the file exists but the job wrote nothing to stderr
        embedded = base64.b64encode(b"STDOUT TAIL: NameError boom").decode()
        self.tick(
            support.tick_line("attention", c=1)
            + "\n"
            + crashed_line("exp_001", log="/fake/a_1.out", extra=f" excerpt_b64={embedded}")
        )
        self.pass_once(sup)
        item = self.items(d)["crashed-exp_001-a1"]
        self.assertEqual(
            ("out", True, "STDOUT TAIL: NameError boom"), (item["excerpt_source"], item["err_checked"], item["excerpt"])
        )
        self.pass_once(sup)
        self.assertEqual(1, len([c for c in self.ssh_calls() if "tail -c" in c]), "a checked .err is never read again")
        self.assertEqual(2, self.items(d)["crashed-exp_001-a1"]["count"], "re-derived, not news")

        # a merged stream (the fetched manifest's `err` == `log`): there is no second file to read
        d2 = self.mirror("errmerged")
        support.write_json(
            os.path.join(d2, "remote_manifest.json"),
            {"experiments": [{"id": "exp_007", "err": "/fake/merged.out", "log": "/fake/merged.out"}]},
        )
        sup2 = self.sup(d2)
        self.tick(
            support.tick_line("attention", c=1)
            + "\n"
            + crashed_line("exp_007", log="/fake/merged.out", extra=f" excerpt_b64={embedded}")
        )
        before = len([c for c in self.ssh_calls() if "tail -c" in c])
        self.pass_once(sup2)
        merged = self.items(d2)["crashed-exp_007-a1"]
        self.assertEqual(("out", True), (merged["excerpt_source"], merged["err_checked"]))
        self.assertEqual(before, len([c for c in self.ssh_calls() if "tail -c" in c]), "no read for a merged stream")

    def test_x2_no_read_slot_defers_the_err_to_a_later_pass(self):
        """The one-read budget is unchanged: the first crash spends it on its `.err`, the second stands on
        its `.out` tail (`excerpt_source=out`) and takes its turn on the next pass — the NOT_FETCHED rule."""
        d = self.mirror("errbudget")
        sup = self.sup(d)
        self.err_tail("STDERR TAIL: RuntimeError: boom\n")
        embedded = base64.b64encode(b"STDOUT TAIL: step 9").decode()
        self.tick(
            support.tick_line("attention", c=2)
            + "\n"
            + crashed_line("exp_001", log="/fake/one.out")
            + crashed_line("exp_002", log="/fake/two.out", extra=f" excerpt_b64={embedded}")
        )
        self.pass_once(sup)
        second = self.items(d)["crashed-exp_002-a1"]
        self.assertEqual(
            ("out", "STDOUT TAIL: step 9", "/fake/two.err"), (second["excerpt_source"], second["excerpt"], second["err"])
        )
        self.assertEqual(1, len([c for c in self.ssh_calls() if "tail -c" in c]), "one remote read per pass")
        changed = second["changed_at"]
        self.pass_once(sup)
        second = self.items(d)["crashed-exp_002-a1"]
        tails = [c for c in self.ssh_calls() if "tail -c" in c]
        self.assertEqual((2, True), (len(tails), "/fake/two.err" in tails[1]), "its turn, and only it")
        self.assertEqual(("err", "STDERR TAIL: RuntimeError: boom"), (second["excerpt_source"], second["excerpt"].strip()))
        self.assertGreater(second["changed_at"], changed, "a better excerpt IS news: the item is re-triaged")

    def test_x2_stderr_refines_the_ticks_failed(self):
        """The tick classifies from the `.out` alone, so a cgroup kill arrives as `failed`. With the `.err`
        tail in hand the mirror refines it to `host_oom` — crash.md's --mem row — keeping the item KEY, and
        the refinement survives the next pass (the tick still says `failed`, and that is not news)."""
        d = self.mirror("oomkill")
        sup = self.sup(d)
        self.err_tail("slurmstepd: error: Detected 1 oom-kill event(s) in StepId=900001.0\nOut Of Memory\n")
        self.tick(support.tick_line("attention", c=1) + "\n" + crashed_line("exp_003", log="/fake/oom.out"))
        self.pass_once(sup)
        item = self.items(d)["crashed-exp_003-a1"]
        self.assertEqual(
            ("crashed-exp_003-a1", "host_oom", "failed", "err"),
            (item["id"], item["reason"], item["refined_from"], item["excerpt_source"]),
        )
        self.assertEqual("slurm_mem_bump", triage.classify("slurm", item["reason"], "")["act"], "crash.md's host_oom row")
        changed = item["changed_at"]
        self.pass_once(sup)
        item = self.items(d)["crashed-exp_003-a1"]
        self.assertEqual(("host_oom", changed), (item["reason"], item["changed_at"]), "the tick's `failed` cannot undo it")

    def test_x2_a_traceback_with_no_row_is_r1_on_slurm(self):
        """A `failed` whose stderr tail is a plain Python traceback: refined to `traceback`, which NO Tier-1
        row claims — so the pass escalates the entry and hands the item up as R1, root-cause first."""
        d = self.mirror("tb")
        sup = self.sup(d)
        self.err_tail('Traceback (most recent call last)\n  File "train.py", line 9\nValueError: bad shape\n')
        self.helper("RESULT=ok\n")
        self.tick(support.tick_line("attention", c=1) + "\n" + crashed_line("exp_004", log="/fake/tb.out"))
        self.pass_once(sup)
        item = self.items(d)["crashed-exp_004-a1"]
        self.assertEqual(("traceback", "failed", "R1"), (item["reason"], item["refined_from"], item["kind"]))
        self.assertEqual(
            triage.RESIDUE_KINDS["R1"],
            "unpatterned traceback: root-cause it yourself (at most one per run, no agent), write diagnosis_<id>.md, leave it escalated",
        )
        self.assertIn("root-cause this traceback", item["guard"])
        self.assertIn("escalate", " ".join(self.helper_calls()), "the entry is escalated, as an unmatched row is")

    def test_dead_gpu_refines_failed_and_timeout(self):
        """crash.md's *Dead GPU node* shapes refine the tick's word to `dead_gpu`, ahead of the traceback and the
        OOM lines around them. A `timeout` or `oom` refines to `dead_gpu` ONLY: any other tail keeps the tick's row."""
        tb = 'Traceback (most recent call last)\n  File "train.py", line 3, in <module>\n'
        cases = (
            ("failed", tb + "RuntimeError: Unable to initialize backend 'cuda': INTERNAL: no CUDA devices\n", "dead_gpu"),
            ("failed", "Out Of Memory\njaxlib.xla_extension.XlaRuntimeError: CUDA_ERROR_UNKNOWN: unknown error\n", "dead_gpu"),
            ("failed", "RESOURCE_EXHAUSTED: x\nCUDA_ERROR_UNKNOWN\n", "dead_gpu"),
            ("timeout", f"{slurm.EARLIER_MARK} WARNING: Falling back to cpu.\nstep 10\n", "dead_gpu"),
            ("timeout", tb + "KeyboardInterrupt\n", "timeout"),
            ("timeout", "slurmstepd: error: Detected 1 oom-kill event(s)\nRESOURCE_EXHAUSTED\n", "timeout"),
            ("failed", tb + "ValueError: bad shape\n", "traceback"),
            ("oom", "RESOURCE_EXHAUSTED: x\nCUDA_ERROR_UNKNOWN\n", "dead_gpu"),
            ("oom", tb + "RESOURCE_EXHAUSTED: Out of memory while trying to allocate\n", "oom"),
        )
        for reason, excerpt, want in cases:
            extra = {}
            self.assertEqual(want, slurm._refine_reason(reason, excerpt, extra), (reason, excerpt))
            self.assertEqual({} if want == reason else {"refined_from": reason}, extra)

    def test_scan_command_runs_in_a_real_shell(self):
        """The excerpt's remote command, run by bash on real files: the first dead-GPU line from the top of the
        file (the quoted `'cuda'` pattern included), then the tail; no match and no file both exit 0 with no hit,
        and a missing file reads as empty, never as a failed fetch. `remote tail` prints a hit ahead of its tail."""

        def run(path: str) -> tuple[int, str, str]:
            cmd = slurm.scan_command(path, "-c 4096") + " 2>/dev/null || true"
            out = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
            return (out.returncode, *slurm.split_scan(out.stdout))

        path = os.path.join(self.tmp.name, "run.err")
        support.write_atomic(path, "start\nRuntimeError: Unable to initialize backend 'cuda': gone\n" + "x\n" * 5000 + "END\n")
        rc, hit, tail = run(path)
        self.assertEqual((0, "RuntimeError: Unable to initialize backend 'cuda': gone", 4096), (rc, hit, len(tail)))
        self.assertTrue(tail.endswith("x\nEND\n"))
        support.write_atomic(path, "Traceback (most recent call last)\nValueError: bad\n")
        self.assertEqual((0, "", "Traceback (most recent call last)\nValueError: bad\n"), run(path), "grep's exit 1 is no hit")
        self.assertEqual((0, "", ""), run(os.path.join(self.tmp.name, "absent.err")), "no file: empty, not failed")
        self.assertEqual(("", "t\n"), slurm.split_scan("motd\n" + slurm.SCAN_SEP + "\nt\n"), "login noise is not a hit")
        sw = slurm.load(self.mirror("scan"))
        answer = (0, "W Falling back to cpu.\n" + slurm.SCAN_SEP + "\nstep 9\n", "")
        with mock.patch.object(slurm, "run_remote", return_value=answer):
            self.assertEqual(
                (0, f"{slurm.EARLIER_MARK} W Falling back to cpu.\nstep 9\n", ""), slurm.remote(sw, "tail", "/r/a.err")
            )
            excerpt = slurm.fetch_excerpt(sw, "/r/a.err")
        self.assertEqual(f"{slurm.EARLIER_MARK} W Falling back to cpu.\nstep 9\n", excerpt)
        long_hit = "a" * 2000 + " Falling back to cpu " + "b" * 2000
        bounded = slurm.with_hit(long_hit, "t" * 5000, 800)
        self.assertEqual(
            (800, True), (len(bounded), "Falling back to cpu" in bounded.splitlines()[0]), "window on the pattern"
        )

    def test_dead_gpu_line_above_the_tail_survives_the_excerpt_bound(self):
        """A TIMEOUT whose `.err` printed `Falling back to cpu` at JAX start, far above the tail: the ONE `.err` read
        greps the whole file in the same command, the hit rides ahead of the tail inside `excerpt_chars`, and the
        tick's `timeout` refines to `dead_gpu` — R2 with the NodeList guard, never escalated, and it stays refined."""
        d = self.mirror("deadgpu")
        sup = self.sup(d)
        hit = (
            "WARNING:jax._src.xla_bridge:An NVIDIA GPU may be present on this machine, but a CUDA-enabled jaxlib "
            "is not installed. Falling back to cpu."
        )
        self.err_hit(hit + "\n")
        self.err_tail("step 99 loss 0.1\n" * 300 + "slurmstepd: error: *** JOB 900001 CANCELLED DUE TO TIME LIMIT ***\n")
        self.tick(support.tick_line("attention", c=1) + "\n" + crashed_line("exp_001", reason="timeout", log="/fake/slow.out"))
        self.pass_once(sup)
        item = self.items(d)["crashed-exp_001-a1"]
        self.assertEqual(
            ("dead_gpu", "timeout", "err", "R2"), (item["reason"], item["refined_from"], item["excerpt_source"], item["kind"])
        )
        self.assertTrue(item["excerpt"].startswith(f"{slurm.EARLIER_MARK} {hit}\n"), item["excerpt"][:200])
        self.assertTrue(item["excerpt"].endswith("CANCELLED DUE TO TIME LIMIT ***\n"))
        self.assertEqual(slurm.load(d).knobs["excerpt_chars"], len(item["excerpt"]), "the hit fits INSIDE the bound")
        (scan,) = [c for c in self.ssh_calls() if "tail -c" in c]
        prefix = f"timeout {slurm.SCAN_GREP_SECS} grep -m1 -aF -e 'Falling back to cpu' -e CUDA_ERROR_UNKNOWN -e "
        self.assertTrue(scan.startswith(prefix), scan)
        self.assertEqual(triage.classify("slurm", "dead_gpu", "")["guard"], item["guard"])
        self.assertEqual([], self.helper_calls(), "no escalation, no exclude: the NodeList question is the model's")
        changed = item["changed_at"]
        self.pass_once(sup)
        item = self.items(d)["crashed-exp_001-a1"]
        self.assertEqual(("dead_gpu", changed), (item["reason"], item["changed_at"]), "the tick's `timeout` cannot undo it")

    def test_with_hit_keeps_the_last_limit_characters_at_every_length(self):
        """A tail shorter than the bound is kept whole and a longer one is cut to its last `limit` characters, with
        or without a hit line ahead of it (a negative slice start kept only a few characters of a short tail)."""
        hit = "WARNING: Falling back to cpu."
        for n in (300, 500, 795, 1200):
            tail = "".join(chr(ord("a") + i % 26) for i in range(n))
            self.assertEqual(tail[-800:], slurm.with_hit("", tail, 800), n)
            got = slurm.with_hit(hit, tail, 800)
            head = f"{slurm.EARLIER_MARK} {hit}\n"
            self.assertEqual(head + tail[-(800 - len(head)) :], got, n)
            self.assertLessEqual(len(got), 800, n)

    def test_flag_lines_and_digest(self):
        flags = [
            outbox.Flag(
                "crashed", key="crashed-e1-a1", experiment_id="e1", reason="failed", attempt=1, log="/fake/x.log", excerpt="t"
            ),
            outbox.Flag(
                "contradictory",
                key="contradictory-e2",
                experiment_id="e2",
                excerpt="STATE=COMPLETED SQ=PENDING SA=COMPLETED",
                extra={"jobid": "9_1"},
            ),
            outbox.Flag(
                "quota", key="quota-b2", excerpt="over=8.0>rem=3.0: x over budget; needs override-quota", extra={"batch": "2"}
            ),
            outbox.Flag(
                "submit_cap",
                key="submit_cap",
                reason="submit_limit",
                excerpt='reason=submit_limit batch=1 cap=8 live=8\nerr="QOSMax"',
                extra={"cap": "8", "live": "8", "batch": "1"},
            ),
            outbox.Flag("tick_notes", key="tick_notes", reason="inspect_timeout", excerpt="x", severity="warning"),
            outbox.Flag(
                "code_drift", key="code_drift", reason="code_drift", excerpt="x", extra={"head": "0123abcd", "want": "c0bfb2e"}
            ),
        ]
        self.assertEqual(
            [
                "CRASHED=e1 attempt=1 reason=failed log=/fake/x.log",
                'CONTRADICTORY=e2 jobid=9_1 check="STATE=COMPLETED SQ=PENDING SA=COMPLETED"',
                'QUOTA=2 over=8.0>rem=3.0 note="x over budget; needs override-quota"',
                'SUBMITCAP=1 reason=submit_limit cap=8 live=8 err="QOSMax"',
                "NOTE=inspect_timeout",
                "DRIFT=0123abcd want=c0bfb2e",
            ],
            slurm.flag_lines(flags),
        )
        sw = slurm.load(self.mirror("dg"))
        self.assertEqual(("ok", "TICK ok " + support.counts()), slurm.digest(sw), "before any tick")
        self.assertEqual([], slurm.launch(sw))
        self.assertIsNone(slurm.report_skeleton(sw), "nothing to fetch (the stub has no manifest): no report written")
        self.assertEqual([sys.executable, slurm.RX_PY, "start", "--sweep-dir", sw.dir], slurm.start_argv(sw))
        self.assertFalse(slurm.terminal(sw, "e1"), "no fetched manifest: nothing is known to be terminal")
        support.write_json(
            os.path.join(sw.dir, "remote_manifest.json"),
            {"experiments": [{"id": "e1", "status": "completed"}, {"id": "e2", "status": "crashed"}]},
        )
        self.assertEqual((True, False), (slurm.terminal(sw, "e1"), slurm.terminal(sw, "e2")))

    def test_sbatch_account_reads_the_header_only(self):
        path = os.path.join(self.tmp.name, "acct.sh")
        support.write_atomic(path, "#!/bin/bash\n#SBATCH --account=q900200\nsrun true\n")
        self.assertEqual("q900200", slurm.sbatch_account(path))
        support.write_atomic(path, "#!/bin/bash\n#SBATCH -A cald-general\nsrun true\n")
        self.assertEqual("cald-general", slurm.sbatch_account(path))
        support.write_atomic(path, "#!/bin/bash\nsrun true\n#SBATCH --account=q900200\n")
        self.assertEqual("", slurm.sbatch_account(path), "sbatch reads no directive past the first command")
        self.assertEqual("", slurm.sbatch_account(os.path.join(self.tmp.name, "nope.sh")), "unreadable is no account")


class ActTests(support.SlurmCase):
    """The slurm acts and their transport against items — P2/P2c/P15/P15b/P16/P20/P20b, `one_remote_act_per_pass`
    with the REAL burst apply, auto-requeue by tick. `push` is patched: rsync has no stub (v1's push refused the
    selftest transport too), so the act asserts the push was asked for and the helper verb that followed it."""

    def stage(self, d: str, exp_id: str, attempt: int, body: str) -> str:
        path = os.path.join(d, "stage", "sbatch", f"{exp_id}__attempt{attempt}.sh")
        with open(path, "w") as f:
            f.write(body)
        return path

    def remote_manifest(self, d: str, entries: list) -> None:
        support.write_json(os.path.join(d, "remote_manifest.json"), {"experiments": entries})

    def test_p15_mem_bump_stages_pushes_resets(self):
        d = self.mirror("p15")
        self.stage(d, "exp_001", 1, "#!/bin/bash\n#SBATCH --mem=64G --time=1:00:00\nsrun train\n")
        self.tick(support.tick_line("attention", c=1) + "\n" + crashed_line("exp_001", reason="host_oom", log="/fake/a.log"))
        self.helper("RESULT=reset\nSBATCH=/fake/project/logs/run/sbatch/exp_001__attempt2.sh\nATTEMPT=2\n")
        pushed = []
        sup = self.sup(d)
        with mock.patch.object(
            slurm, "push", lambda sw, with_manifest=False: pushed.append(sw.dir) or ["PUSHED=runner,stage"]
        ):
            self.pass_once(sup)
        with open(os.path.join(d, "stage", "sbatch", "exp_001__attempt2.sh")) as f:
            self.assertEqual("#!/bin/bash\n#SBATCH --mem=96G --time=1:00:00\nsrun train\n", f.read())
        self.assertEqual([d], pushed, "the staged attempt is pushed BEFORE the reset")
        (call,) = self.helper_calls()
        self.assertTrue(
            call.endswith(
                "manifest_helper.py reset --manifest /fake/project/logs/run/manifest.json --id exp_001 "
                "--sbatch /fake/project/logs/run/sbatch/exp_001__attempt2.sh --error-type host_oom "
                "--fix 'host OOM (cgroup kill): new attempt with --mem x1.5'"
            ),
            call,
        )
        self.assertEqual(set(), self.open_keys(d), "an item never survives its own fix")
        ((name, item),) = self.resolved(d).items()
        self.assertTrue(name.startswith("crashed-exp_001-a1."))
        self.assertEqual(
            ("supervisor", "host_oom", "act"), (item["resolved_by"], item["triage"]["row"], item["triage"]["verdict"])
        )
        self.assertEqual([("slurm_mem_bump", True)], [(a["action"], a["ok"]) for a in item["triage"]["acted"]])
        self.assertEqual(
            [
                "crashed-exp_001-a1 slurm_mem_bump ok=True RESULT=reset SBATCH=/fake/project/logs/run/sbatch/exp_001__attempt2.sh ATTEMPT=2"
            ],
            [ev["detail"] for ev in self.events(d, "triage")],
        )
        self.assertEqual([], self.fixes(d), "the helper appends the REMOTE fix_log.json; nothing local")
        self.assertEqual([], self.alerts(d), "a crash the pass fixed is provenance, not an alert")

    def test_p15c_a_push_that_failed_on_the_transport_is_not_a_verdict(self):
        """A staged fix whose push died on the LINK is `apply`'s third state, not "did not land".

        rsync exiting 255 is ssh's own "could not connect" surfacing through `-e`, and a local timeout is
        the same answer: nothing landed and nothing is known. Read as a failure verdict it marks the item
        R2 and the supervisor stops re-planning a fix that was never attempted — the mirror image of the
        rc-255 helper burst in P20b, which has always been three-state.
        """
        # 1. the refusal rsync itself raises, against a stub rsync. `rsync_rsh` only builds an `-e` string,
        #    so no ssh runs here and nothing leaves this machine.
        bindir = os.path.join(self.tmp.name, "bin255")
        os.makedirs(bindir)

        def stub_rsync(rc: int) -> None:
            path = os.path.join(bindir, "rsync")
            with open(path, "w") as f:
                f.write(f"#!/bin/sh\necho 'ssh: connect to host stub port 22: No route to host' >&2\nexit {rc}\n")
            os.chmod(path, 0o755)

        pointer = {**slurm.read_pointer(self.mirror("p15c-p")), "ssh_host": "stub"}
        pointer.pop("ssh_base")
        with mock.patch.dict(os.environ, {"PATH": bindir + os.pathsep + os.environ["PATH"]}):
            stub_rsync(255)
            with self.assertRaises(slurm.RemoteRefused) as caught:
                slurm.rsync(pointer, ["a", "stub:/b"])
            self.assertTrue(caught.exception.transport, "rc 255 is the link, not the fix")
            stub_rsync(1)
            with self.assertRaises(slurm.RemoteRefused) as caught:
                slurm.rsync(pointer, ["a", "stub:/b"])
            self.assertFalse(caught.exception.transport, "a real rsync refusal stays a refusal")

        # 2. that refusal, inside a real pass over the P15 fixture: the item is left UNMARKED, no helper
        #    burst follows the failed push, and the one triage event names the transport.
        d = self.mirror("p15c")
        self.stage(d, "exp_001", 1, "#!/bin/bash\n#SBATCH --mem=64G --time=1:00:00\nsrun train\n")
        self.tick(support.tick_line("attention", c=1) + "\n" + crashed_line("exp_001", reason="host_oom", log="/fake/a.log"))

        def dead_link(sw, with_manifest=False):
            raise slurm.RemoteRefused("rsync failed rc=255: runner\nNo route to host", transport=True)

        sup = self.sup(d)
        with mock.patch.object(slurm, "push", dead_link):
            self.pass_once(sup)
        item = self.items(d)["crashed-exp_001-a1"]
        self.assertEqual(
            (None, None, None),
            (item["kind"], item["triage"], item.get("next_attempt_after")),
            "unmarked: no kind, no triage record — the next pass re-plans it",
        )
        self.assertEqual([], self.helper_calls(), "the push never landed: nothing to tell the helper")
        (event,) = [ev["detail"] for ev in self.events(d, "triage")]
        self.assertTrue(
            event.startswith("crashed-exp_001-a1 slurm_mem_bump transport transport: push failed: rsync failed rc=255"),
            event,
        )

    def test_p15b_no_staged_sbatch_is_residue(self):
        d = self.mirror("p15b")
        self.tick(support.tick_line("attention", c=1) + "\n" + crashed_line("exp_001", reason="host_oom", log="/fake/a.log"))
        sup = self.sup(d)
        self.pass_once(sup)
        item = self.items(d)["crashed-exp_001-a1"]
        self.assertEqual(("R2", "residue"), (item["kind"], item["triage"]["verdict"]))
        self.assertTrue(
            item["guard"].startswith("cannot stage the fix: no per-task sbatch staged for attempt 1"), item["guard"]
        )
        # the guard names the landing command a headless check-in may run, not the helper behind it
        self.assertIn(
            f"`{paths.RX_CMD} edit reset --sweep-dir <mirror> --id exp_001 --sbatch <path> "
            '--error-type host_oom --fix "<what changed>"`',
            item["guard"],
        )
        self.assertNotIn("manifest_helper", item["guard"])
        self.assertIsNone(checkin_guard.find_violation(item["guard"]), "the named command passes the check-in guard")
        self.assertEqual([], self.helper_calls(), "no burst for a plan that cannot be staged")

    def test_p16_exclude_node_needs_the_node(self):
        # the tick's flag line carries no node: without a fetched manifest the row is residue by construction
        d = self.mirror("p16")
        self.stage(d, "exp_002", 2, "#!/bin/bash\n#SBATCH --time=1:00:00\nsrun train\n")
        self.helper("RESULT=refused\nREASON=class_budget_exhausted_needs_exclude\nPRIOR=2\nCAP=1\n")
        self.tick(
            support.tick_line("attention", c=1)
            + "\n"
            + crashed_line("exp_002", attempt=2, reason="node_fail", log="/fake/b.log")
        )
        sup = self.sup(d)
        self.pass_once(sup)
        item = self.items(d)["crashed-exp_002-a2"]
        self.assertEqual(("R2", "refused: class_budget_exhausted_needs_exclude"), (item["kind"], item["requeue"]))
        self.assertIn("the failing node is not recorded", item["guard"])
        self.assertIn("`rx.py fetch` of the manifest", item["guard"])
        self.assertEqual(
            ["node_fail: class_budget_exhausted_needs_exclude"],
            [ev["detail"] for ev in self.events(d, "auto_requeue_refused")],
        )
        # a fetched manifest naming the node: the requeue is refused (the budget), and in the SAME pass the
        # exclude is staged (merged into the directive already there), pushed and landed
        d2 = self.mirror("p16b")
        self.stage(d2, "exp_002", 2, "#!/bin/bash\n#SBATCH --time=1:00:00\n#SBATCH --exclude=n0\nsrun train\n")
        self.remote_manifest(
            d2,
            [
                {
                    "id": "exp_002",
                    "status": "crashed",
                    "node": "n7",
                    "attempts": [{"error_type": "node_fail"}, {"error_type": "node_fail"}],
                }
            ],
        )
        support.write_atomic(os.path.join(self.ctl, "helper_calls"), "")
        support.set_requeue(self.ctl, "RESULT=refused\nREASON=class_budget_exhausted_needs_exclude\n")
        self.helper("RESULT=reset\n")
        pushed = []
        with mock.patch.object(slurm, "push", lambda sw, with_manifest=False: pushed.append(sw.dir) or []):
            self.pass_once(self.sup(d2))
        with open(os.path.join(d2, "stage", "sbatch", "exp_002__attempt3.sh")) as f:
            self.assertIn("#SBATCH --exclude=n0,n7\n", f.read())
        calls = self.helper_calls()
        self.assertEqual(2, len(calls), calls)
        self.assertIn(
            "requeue-verbatim --manifest /fake/project/logs/run/manifest.json --id exp_002 --reason node_fail", calls[0]
        )
        self.assertIn(
            "--sbatch /fake/project/logs/run/sbatch/exp_002__attempt3.sh --error-type node_fail --fix 'second NODE_FAIL: new attempt excluding n7'",
            calls[1],
        )
        self.assertEqual([d2], pushed)
        self.assertNotIn("crashed-exp_002-a2", self.items(d2), "landed in the pass that parked it")
        ((_name, item),) = self.resolved(d2).items()
        self.assertEqual([("slurm_exclude_node", True)], [(a["action"], a["ok"]) for a in item["triage"]["acted"]])

    def test_p2_p2c_reconcile_adopts_or_repends(self):
        d = self.mirror("p2")
        self.tick(support.tick_line("attention", c=1) + "\n" + crashed_line("exp_001", reason="submit_timeout"))
        self.helper("RESULT=adopted\nJOBID=900001_0\n")
        sup = self.sup(d)
        self.pass_once(sup)
        self.assertIn(
            'squeue -u $USER -h -o "%i %j %T"', self.ssh_calls(), "the queue is read first: sbatch is not idempotent"
        )
        (call,) = self.helper_calls()
        self.assertTrue(
            call.endswith("adopt --manifest /fake/project/logs/run/manifest.json --id exp_001 --jobid 900001_0"), call
        )
        ((_name, item),) = self.resolved(d).items()
        self.assertEqual(
            [("slurm_reconcile", True, "RESULT=adopted JOBID=900001_0")],
            [(a["action"], a["ok"], a["detail"]) for a in item["triage"]["acted"]],
        )
        # P2c: not in the queue and nothing names the script -> residue with the re-pend command in the guard
        d2 = self.mirror("p2c")
        self.tick(support.tick_line("attention", c=1) + "\n" + crashed_line("exp_002", reason="submit_timeout"))
        self.pass_once(self.sup(d2))
        item = self.items(d2)["crashed-exp_002-a1"]
        self.assertEqual("R2", item["kind"])
        self.assertIn("the submit never reached the queue and no submission script is recorded", item["guard"])
        self.assertEqual(1, len(self.helper_calls()), "no burst without a path")
        # ... and with the fetched manifest naming it: re-pend the SAME sbatch, no push
        d3 = self.mirror("p2c2")
        self.remote_manifest(
            d3, [{"id": "exp_003", "status": "crashed", "submission_script_path": "/fake/project/logs/run/sbatch/array.sh"}]
        )
        self.tick(support.tick_line("attention", c=1) + "\n" + crashed_line("exp_003", reason="submit_timeout"))
        self.helper("RESULT=reset\n")
        pushed = []
        with mock.patch.object(slurm, "push", lambda sw, with_manifest=False: pushed.append(sw.dir) or []):
            self.pass_once(self.sup(d3))
        self.assertEqual([], pushed, "a re-pend submits the SAME script: nothing to push")
        self.assertIn(
            "reset --manifest /fake/project/logs/run/manifest.json --id exp_003 --sbatch /fake/project/logs/run/sbatch/array.sh "
            "--error-type submit_timeout --fix 'submit never reached the queue; re-pending'",
            self.helper_calls()[-1],
        )
        self.assertEqual(set(), self.open_keys(d3))

    def test_p20_p20b_transport_before_and_after_the_act(self):
        # P20: the squeue read did not connect -> Plan(transport): the pass skips it, nothing marked, no burst
        d = self.mirror("p20")
        self.tick(support.tick_line("attention", c=1) + "\n" + crashed_line("exp_001", reason="submit_timeout"))
        with open(os.path.join(self.ctl, "squeue_down"), "w"):
            pass
        sup = self.sup(d)
        self.pass_once(sup)
        item = self.items(d)["crashed-exp_001-a1"]
        self.assertEqual((None, None), (item["kind"], item["triage"]), "nothing is known: unmarked, asked again next pass")
        self.assertEqual([], self.helper_calls())
        os.remove(os.path.join(self.ctl, "squeue_down"))
        self.helper("RESULT=adopted\n")
        self.pass_once(sup)
        self.assertEqual(set(), self.open_keys(d))
        # P20b: the helper burst did not connect -> apply's THIRD state: the item stays unmarked, the pass's one burst
        # is spent (the second item is deferred), one `triage` event names the transport. exp_001 is in the stub's
        # queue (adopt); exp_b is not, and the fetched manifest names its script (re-pend) — two bursts
        d2 = self.mirror("p20b")
        support.write_atomic(os.path.join(self.ctl, "helper_calls"), "")
        self.remote_manifest(
            d2, [{"id": "exp_b", "status": "crashed", "submission_script_path": "/fake/project/logs/run/sbatch/array.sh"}]
        )
        self.tick(
            support.tick_line("attention", c=2)
            + "\n"
            + crashed_line("exp_001", reason="submit_timeout")
            + crashed_line("exp_b", reason="submit_timeout")
        )
        self.helper("", 255)
        sup2 = self.sup(d2, interval=60)
        self.pass_once(sup2)
        a, b = self.items(d2)["crashed-exp_001-a1"], self.items(d2)["crashed-exp_b-a1"]
        self.assertEqual(
            (None, None, None), (a["kind"], a["triage"], a.get("next_attempt_after")), "unmarked: no triage record, no acted"
        )
        self.assertIsNone(b["triage"])
        self.assertAlmostEqual(time.time() + 60, b["next_attempt_after"], delta=5, msg="the one burst was spent on a")
        (event,) = [ev["detail"] for ev in self.events(d2, "triage")]
        self.assertTrue(event.startswith("crashed-exp_001-a1 slurm_reconcile transport transport: rc 255"), event)
        self.assertEqual(1, len(self.helper_calls()))
        # helper exit 5 (the remote tick.lock was busy) is the same third state
        self.helper("RESULT=error\nREASON=lock_timeout\n", 5)
        self.pass_once(sup2)
        self.assertIsNone(self.items(d2)["crashed-exp_001-a1"]["triage"])
        self.assertIn("tick.lock busy", [ev["detail"] for ev in self.events(d2, "triage")][-1])
        # then it lands, one burst per pass: the adopt, then the re-pend
        self.helper("RESULT=adopted\n")
        self.pass_once(sup2)
        self.assertEqual({"crashed-exp_b-a1"}, self.open_keys(d2))
        # the adopted entry is queued on the cluster now: the next tick no longer flags it
        self.tick(support.tick_line("attention", q=1, c=1) + "\n" + crashed_line("exp_b", reason="submit_timeout"))
        self.helper("RESULT=reset\n")
        with mock.patch.object(slurm, "push", lambda sw, with_manifest=False: self.fail("a re-pend pushes nothing")):
            self.pass_once(sup2)
        self.assertEqual(set(), self.open_keys(d2))
        self.assertEqual(4, len(self.helper_calls()))
        self.assertIn("--sbatch /fake/project/logs/run/sbatch/array.sh", self.helper_calls()[-1])

    def test_one_remote_act_per_pass_with_the_real_burst(self):
        """test_supervisor's `test_one_remote_act_per_pass` (a stubbed apply), stacked on the real burst apply:
        two escalations (retries spent) -> ONE helper call per pass; with interval 0 (deadline = pass start)
        no burst at all."""
        d = self.mirror("burst")
        self.tick(
            support.tick_line("attention", c=2) + "\n" + crashed_line("exp_a", attempt=3) + crashed_line("exp_b", attempt=3)
        )
        self.helper("RESULT=ok\nSTATUS=escalated\n")
        sup = self.sup(d, interval=60)
        self.pass_once(sup)
        (call,) = self.helper_calls()
        self.assertTrue(
            call.endswith(
                "escalate --manifest /fake/project/logs/run/manifest.json --id exp_a --note 'escalated by the supervisor: 3 recorded failed attempts on this entry — the retries are spent'"
            ),
            call,
        )
        items = self.items(d)
        self.assertEqual(
            ("R4", "escalated by the retry arithmetic — say what is left to try"),
            (items["crashed-exp_a-a3"]["kind"], items["crashed-exp_a-a3"]["guard"]),
        )
        self.assertEqual(
            [("slurm_escalate", True)], [(a["action"], a["ok"]) for a in items["crashed-exp_a-a3"]["triage"]["acted"]]
        )
        self.assertIsNone(items["crashed-exp_b-a3"]["triage"], "deferred: ONE remote-writing act per pass")
        self.assertAlmostEqual(time.time() + 60, items["crashed-exp_b-a3"]["next_attempt_after"], delta=5)
        self.pass_once(sup)
        self.assertEqual(["exp_a", "exp_b"], [c.split("--id ")[1].split()[0] for c in self.helper_calls()])
        self.assertEqual({"R4"}, {i["kind"] for i in self.items(d).values()})
        d0 = self.mirror("noburst")
        self.pass_once(self.sup(d0, interval=0))
        self.assertEqual(2, len(self.helper_calls()), "past half the interval nothing remote starts at all")
        self.assertEqual({None}, {i["triage"] for i in self.items(d0).values()})

    def test_auto_requeue_by_tick(self):
        """v1's handle_crashed: preempted/node_fail are requeued verbatim by the pass ($0, fix_log by tick); a soft
        answer (transport / remote lock) parks nothing and retries next pass; a refused requeue parks the crash
        (slurm_surface: residue R4) and feeds the crash-storm count — a requeued one does not."""
        d = self.mirror("rq")
        self.tick(support.tick_line("attention", c=1) + "\n" + crashed_line("exp_001", reason="preempted", log="/fake/x.log"))
        self.helper("", 255)
        sup = self.sup(d)
        self.pass_once(sup)
        self.assertEqual((set(), []), (self.open_keys(d), self.fixes(d)), "soft: not parked, not recorded, retried next pass")
        self.assertEqual(1, len(self.events(d, "auto_requeue_soft")))
        self.helper("RESULT=requeued\nATTEMPT=2\nPRIOR=1\nCAP=3\n")
        self.pass_once(sup)
        self.assertEqual(set(), self.open_keys(d), "requeued: flows back through pending on the next tick; no parking")
        (fix,) = self.fixes(d)
        self.assertEqual(
            ("exp_001", "preempted", "verbatim resubmit (supervisor auto-requeue)", "tick", 1, 1),
            (fix["experiment_id"], fix["error_type"], fix["fix"], fix["by"], fix["attempt"], fix["tier"]),
        )
        self.assertEqual(2, sum("requeue-verbatim" in c and "--reason preempted" in c for c in self.helper_calls()))
        self.assertEqual(
            ([], []),
            (self.alerts(d), sup.state["backend"]["crash_times"]),
            "an auto-requeued infra event is not a poisoned config",
        )
        self.helper("RESULT=refused\nREASON=class_budget_exhausted\nPRIOR=4\nCAP=3\n")
        self.pass_once(sup)
        item = self.items(d)["crashed-exp_001-a1"]
        self.assertEqual(("R4", "refused: class_budget_exhausted"), (item["kind"], item["requeue"]))
        self.assertIn("preemption budget spent", item["guard"])
        self.assertEqual(1, len(sup.state["backend"]["crash_times"]))
        self.assertEqual([common.alert_body("flags", kinds="crashed")], self.alerts(d))
        self.pass_once(sup)
        self.assertEqual(3, len(self.helper_calls()), "a parked key is never requeued again")


class BreakerTests(support.SlurmCase):
    """Each breaker -> halt -> `<name>_halt` R4 + the v1 body + the `halt` event; the final spawn hands the halt
    item to one check-in run (stub claude). first_wave's halt + resume gate is in test_supervisor."""

    ON = {"enabled": True, "min_gap_secs": 0, "max_per_day": 99, "timeout_secs": 20, "term_grace_secs": 1}

    def halted(self, d: str, sup, name: str, detail_prefix: str) -> None:
        rc, _text = quiet(sup.tick)
        self.assertEqual((0, "halted"), (rc, self.state_of(d)["sweep_status"]))
        item = self.items(d)[f"{name}_halt"]
        self.assertEqual(
            ("R4", "error", common.ALERT_BODIES[f"{name}_halt"]), (item["kind"], item["severity"], item["excerpt"])
        )
        self.assertEqual(
            triage.HALT_GUARD.replace("<dir>", d),
            item["guard"],
            "the halt item carries its instruction for the check-in prompt",
        )
        self.assertIn(f"`{paths.RX_CMD} tick --sweep-dir {d} --no-submit`", item["guard"])
        self.assertEqual(1, self.alerts(d).count(common.alert_body(f"{name}_halt")), self.alerts(d))
        self.assertEqual([name], [ev["detail"] for ev in self.events(d, "halt")])
        self.assertTrue(self.events(d, "breaker")[-1]["detail"].startswith(detail_prefix), self.events(d, "breaker"))
        self.assertTrue(common.is_forced(f"{name}_halt"))

    def test_crash_storm_halt(self):
        d = self.mirror("storm", knobs={"crash_storm": {"count": 2, "window_secs": 600}})
        self.tick(support.tick_line("attention", c=2) + "\n" + crashed_line("exp_a") + crashed_line("exp_b"))
        sup = self.sup(d)
        self.halted(d, sup, "crash_storm", "crash_storm_halt: >=2 crashes in 600s")
        self.assertEqual([], sup.state["backend"]["crash_times"], "reset when it trips")
        self.assertEqual([], self.claude_calls(), "check-ins off in this fixture: the halt spawns nothing")

    def test_attention_overflow_halt(self):
        d = self.mirror("over")
        self.tick(support.tick_line("attention", c=2) + "\n" + crashed_line("exp_a") + crashed_line("exp_b"))
        with mock.patch.object(common, "OVERFLOW_MAX", 1):
            sup = self.sup(d)
            self.halted(d, sup, "attention_overflow", "attention_overflow_halt: more than 1 open error items")

    def test_halt_final_spawn_hands_the_halt_item_to_one_run(self):
        """The error verdict's halt with check-ins on: exactly one model run, handed the one item (`tick_error`,
        R4, on the sweep's own model), under the slurm marker; its record lands after the supervisor exited."""
        d = self.mirror("te", checkin_block=self.ON)
        self.tick("", 1)
        sup = self.sup(d)
        rc, _text = quiet(sup.tick)
        self.assertEqual((0, "halted", {"tick_error"}), (rc, self.state_of(d)["sweep_status"], self.open_keys(d)))
        self.assertTrue(support.wait_until(lambda: bool(self.claude_calls()), 25), "the final spawn ran the (stub) model")
        (call,) = self.claude_calls()
        call = json.loads(call)
        argv = call["argv"]
        prompt = argv[argv.index("-p") + 1]
        self.assertIn("tick_error [R4] TICK ERROR: the cluster-side tick exits with an error", prompt)
        self.assertIn("Never resolve this item and never resume the sweep", prompt)
        self.assertIn(f"`{paths.RX_CMD} fetch --sweep-dir {d} --what manifest`", prompt)
        self.assertTrue(prompt.startswith(f"/{paths.SKILL_NS}slurm-experiments headless check-in — sweep te"), prompt)
        self.assertEqual("opus", argv[argv.index("--model") + 1], "a describe-only hand-out runs on the sweep's own model")
        self.assertEqual(os.path.realpath(d), call["env"].get("RX_SLURM_CHECKIN"))
        self.assertEqual(d, call["cwd"], "no local_project_root: the mirror is the cwd")
        self.assertTrue(support.wait_until(lambda: bool(sup.sw.records()), 25))
        (rec,) = sup.sw.records()
        self.assertEqual((["tick_error"], ["R4"], "opus"), (rec["items"], rec["kinds"], rec["model"]))
        self.assertEqual(1, self.items(d)["tick_error"]["hands"])


class VerbTests(support.SlurmCase):
    def fixlog_merge_case(self, d: str) -> None:
        """`fetch --what fixlog` MERGES — the mirror's own lines (the supervisor's `by: "tick"`
        auto-requeues, and anything `rx.py edit` recorded locally) survive a fetch of the cluster's copy,
        which never carried them. Union in order, deduplicated on the whole entry."""
        mine = {"experiment_id": "e9", "tier": 1, "error_type": "preempted", "fix": "verbatim resubmit", "by": "tick"}
        shared = {"experiment_id": "e1", "tier": 1, "error_type": "host_oom", "fix": "--mem x1.5", "by": "checkin"}
        support.write_json(os.path.join(d, "fix_log.json"), [shared, mine])
        support.write_atomic(os.path.join(self.ctl, "fixlog_out.json"), json.dumps([shared]))
        rc, text = quiet(cli.main, ["fetch", "--sweep-dir", d, "--what", "fixlog"])
        self.assertEqual((0, f"FETCHED={d}/fix_log.json\n"), (rc, text))
        self.assertEqual(
            [shared, mine],
            support.read_json(os.path.join(d, "fix_log.json")),
            "the cluster's line once, the mirror-only line kept",
        )
        support.write_atomic(os.path.join(self.ctl, "fixlog_out.json"), "not json at all")
        quiet(cli.main, ["fetch", "--sweep-dir", d, "--what", "fixlog"])
        self.assertEqual(
            [shared, mine], support.read_json(os.path.join(d, "fix_log.json")), "a garbled remote copy wipes nothing"
        )
        os.remove(os.path.join(self.ctl, "fixlog_out.json"))

    def test_fetch_fixlog_fails_on_a_dead_link_like_manifest(self):
        """With the connection down (ssh 255) `fetch --what fixlog` fails exactly as `fetch --what manifest`
        does — exit 1, `fetch: fetch <what> failed rc=255: <ssh's error>` — and writes nothing: a merge of
        the mirror's own lines alone would hide every cluster-side fix."""
        d = self.mirror("fixlog-down")
        mine = {"experiment_id": "e9", "tier": 1, "error_type": "preempted", "fix": "verbatim resubmit", "by": "tick"}
        support.write_json(os.path.join(d, "fix_log.json"), [mine])
        before = support.read_bytes(os.path.join(d, "fix_log.json"))
        pointer = support.read_json(os.path.join(d, "pointer.json"))
        pointer["ssh_base"] = ["bash", support.stub_ssh(self.ctl, down=True)]
        support.write_json(os.path.join(d, "pointer.json"), pointer)
        refused = "ssh: connect to host stub port 22: No route to host"
        rc, text = quiet(cli.main, ["fetch", "--sweep-dir", d, "--what", "manifest"])
        self.assertEqual((1, f"fetch: fetch manifest failed rc=255: {refused}\n"), (rc, text))
        rc, text = quiet(cli.main, ["fetch", "--sweep-dir", d, "--what", "fixlog"])
        self.assertEqual((1, f"fetch: fetch fixlog failed rc=255: {refused}\n"), (rc, text))
        self.assertEqual(before, support.read_bytes(os.path.join(d, "fix_log.json")), "nothing written")
        self.assertFalse(os.path.exists(os.path.join(d, "remote_manifest.json")))

    def test_fetch_fixlog_remote_command(self):
        """The remote command itself, run by a local `sh` standing in for the login shell: a fix log that does not
        exist yet is an empty list merged with the mirror's lines; one that exists is merged; one that exists but
        cannot be read fails the verb rather than reading as empty."""
        remote = os.path.join(self.tmp.name, "remote-logdir")
        os.makedirs(remote)
        d = self.mirror("fixlog-sh", ssh_base=["sh", "-c"], remote_log_dir=remote)
        mine = {"experiment_id": "e9", "tier": 1, "error_type": "preempted", "fix": "verbatim resubmit", "by": "tick"}
        support.write_json(os.path.join(d, "fix_log.json"), [mine])
        rc, text = quiet(cli.main, ["fetch", "--sweep-dir", d, "--what", "fixlog"])
        self.assertEqual((0, f"FETCHED={d}/fix_log.json\n"), (rc, text))
        self.assertEqual(
            [mine], support.read_json(os.path.join(d, "fix_log.json")), "no remote fix log yet: mirror lines kept"
        )
        theirs = {"experiment_id": "e1", "tier": 1, "error_type": "host_oom", "fix": "--mem x1.5", "by": "checkin"}
        support.write_json(os.path.join(remote, "fix_log.json"), [theirs])
        rc, text = quiet(cli.main, ["fetch", "--sweep-dir", d, "--what", "fixlog"])
        self.assertEqual((0, [theirs, mine]), (rc, support.read_json(os.path.join(d, "fix_log.json"))))
        os.remove(os.path.join(remote, "fix_log.json"))
        os.makedirs(os.path.join(remote, "fix_log.json"))  # exists, but `cat` cannot read it
        before = support.read_bytes(os.path.join(d, "fix_log.json"))
        rc, text = quiet(cli.main, ["fetch", "--sweep-dir", d, "--what", "fixlog"])
        self.assertEqual(1, rc, text)
        self.assertTrue(text.startswith("fetch: fetch fixlog failed rc=1: "), text)
        self.assertEqual(before, support.read_bytes(os.path.join(d, "fix_log.json")))

    def test_fetch_logs_with_no_err_files(self):
        """`fetch --what logs` through real rsync (a remote shell that runs the far side locally): a sweep that wrote
        no `.err` files still fetches its `.out` files, a later `.err` comes too, and subdirectories stay behind."""
        remote = os.path.join(self.tmp.name, "remote-logs")
        os.makedirs(os.path.join(remote, "sub"))
        for name in ("a.out", "b.out", "notes.txt", "sub/c.out"):
            support.write_atomic(os.path.join(remote, name), name)
        rsh = os.path.join(self.ctl, "rsh_local.sh")
        support.write_atomic(rsh, '#!/usr/bin/env bash\nshift  # the host\nexec "$@"\n')
        d = self.mirror("logs", ssh_base=["bash", rsh, "stub"], remote_log_dir=remote)
        rc, text = quiet(cli.main, ["fetch", "--sweep-dir", d, "--what", "logs"])
        self.assertEqual((0, f"FETCHED={d}/logs/\n"), (rc, text))
        self.assertEqual(["a.out", "b.out"], sorted(os.listdir(os.path.join(d, "logs"))))
        support.write_atomic(os.path.join(remote, "a.err"), "Traceback")
        rc, text = quiet(cli.main, ["fetch", "--sweep-dir", d, "--what", "logs"])
        self.assertEqual((0, ["a.err", "a.out", "b.out"]), (rc, sorted(os.listdir(os.path.join(d, "logs")))), text)

    def test_fetch_manifest_replaces_the_file_and_cancel_refuses_a_corrupt_one(self):
        """`fetch --what manifest` writes a new file and renames it over the old one, so a reader never sees half a
        manifest. `stop --cancel`'s read of a remote manifest that is not a JSON object is ManifestUnreadable (the
        refusal `rx.py stop` prints), not a traceback, and nothing is cancelled."""
        d = self.mirror("mf")
        target = os.path.join(d, "remote_manifest.json")
        support.write_json(target, {"experiments": []})
        before = os.stat(target).st_ino
        support.write_atomic(os.path.join(self.ctl, "manifest_out.json"), json.dumps({"experiments": [{"id": "e1"}]}))
        rc, _text = quiet(cli.main, ["fetch", "--sweep-dir", d, "--what", "manifest"])
        self.assertEqual((0, [{"id": "e1"}]), (rc, support.read_json(target)["experiments"]))
        self.assertNotEqual(before, os.stat(target).st_ino, "written in place")
        self.assertFalse(os.path.exists(target + ".tmp"))
        for body in ('{"experiments": [', "[]"):
            support.write_atomic(os.path.join(self.ctl, "manifest_out.json"), body)
            since = len(self.ssh_calls())
            with self.assertRaises(slurm.ManifestUnreadable):
                slurm.cancel(slurm.load(d))
            self.assertFalse(any("cancel.sh" in c for c in self.ssh_calls()[since:]), body)

    def test_push_fetch_remote_transport_check(self):
        """v1's push (refusals only: rsync needs a host), fetch, remote (C21), transport-check through the stub."""
        d = self.mirror("verbs")
        rc, text = quiet(cli.main, ["push", "--sweep-dir", d])
        self.assertEqual((1, True), (rc, "selftest mode" in text), text)
        sw = slurm.load(d)
        sw.pointer.pop("ssh_base")
        os.makedirs(os.path.join(d, "stage"), exist_ok=True)
        support.write_json(os.path.join(d, "stage", "manifest.json"), {"sbatch_template_summary": {"time": "abc"}})
        with self.assertRaises(slurm.RemoteRefused) as caught:
            slurm.push(sw)
        self.assertIn("is not a SLURM --time", str(caught.exception))
        # a staged manifest naming a different cluster than the pointer: the tick would gate quota
        # against mesa.yaml while push ships the pointer's caldera.yaml
        support.write_json(os.path.join(d, "stage", "manifest.json"), {"cluster": "mesa"})
        with self.assertRaises(slurm.RemoteRefused) as caught:
            slurm.push(sw)
        self.assertIn("but pointer cluster='caldera'", str(caught.exception))
        # a staged manifest whose account is not the one its sbatch bills to: the tick would gate
        # quota against cald-general while the jobs spend q900200
        sbatch = os.path.join(d, "stage", "sbatch", "batch1__attempt1.sh")
        support.write_atomic(sbatch, "#!/bin/bash\n#SBATCH --account=q900200\n#SBATCH --time=1:00:00\nsrun true\n")
        entry = {"id": "e1", "submission_script_path": "/fake/project/logs/run/sbatch/batch1__attempt1.sh"}
        support.write_json(os.path.join(d, "stage", "manifest.json"), {"account": "cald-general", "experiments": [entry]})
        with self.assertRaises(slurm.RemoteRefused) as caught:
            slurm.push(sw)
        self.assertIn("submits with --account='q900200'", str(caught.exception))
        support.write_json(os.path.join(d, "stage", "manifest.json"), {"account": "q900200", "experiments": [entry]})
        with mock.patch.object(slurm, "run_remote", return_value=(255, "", "no route")):
            with self.assertRaises(slurm.RemoteRefused) as caught:
                slurm.push(sw)  # past the gate, on to the transport (stubbed: no cluster in a unittest)
        self.assertIn("remote mkdir failed rc=255", str(caught.exception), "a matching account passes the gate")
        os.remove(sbatch)
        os.remove(os.path.join(d, "stage", "manifest.json"))
        support.write_atomic(
            os.path.join(self.ctl, "manifest_out.json"), json.dumps({"experiments": [{"id": "e1", "status": "queued"}]})
        )
        rc, text = quiet(cli.main, ["fetch", "--sweep-dir", d, "--what", "manifest"])
        self.assertEqual((0, f"FETCHED={d}/remote_manifest.json\n"), (rc, text))
        self.assertEqual(
            [{"id": "e1", "status": "queued"}], support.read_json(os.path.join(d, "remote_manifest.json"))["experiments"]
        )
        rc, text = quiet(cli.main, ["fetch", "--sweep-dir", d, "--what", "fixlog"])
        self.assertEqual((0, f"FETCHED={d}/fix_log.json\n"), (rc, text))
        self.assertEqual([], support.read_json(os.path.join(d, "fix_log.json")), "no remote fix log yet reads as []")
        rc, text = quiet(cli.main, ["fetch", "--sweep-dir", d, "--what", "path"])
        self.assertEqual((1, True), (rc, "needs --path" in text))
        self.fixlog_merge_case(d)
        since = len(self.ssh_calls())
        rc, text = quiet(cli.main, ["remote", "--sweep-dir", d, "tail", "--path", "/r/log", "-n", "5"])
        self.assertEqual((0, "remote-tail-line\n"), (rc, text))
        self.assertEqual(["tail -n 5 -- /r/log"], self.ssh_calls()[since:])
        since = len(self.ssh_calls())
        rc, text = quiet(cli.main, ["remote", "--sweep-dir", d, "tail", "--path", "/r/run.err", "-n", "5"])
        self.assertEqual((0, "remote-tail-line\n"), (rc, text), "no hit: a plain tail")
        self.assertEqual([slurm.scan_command("/r/run.err", "-n 5")], self.ssh_calls()[since:], "still one command")
        since = len(self.ssh_calls())
        rc, text = quiet(cli.main, ["remote", "--sweep-dir", d, "squeue"])
        self.assertEqual((0, "900001_0 exp_001 RUNNING\n"), (rc, text))
        self.assertEqual(['squeue -u $USER -h -o "%i %j %T"'], self.ssh_calls()[since:])
        rc, text = quiet(cli.main, ["remote", "--sweep-dir", d, "tail"])
        self.assertEqual((1, True), (rc, "needs --path" in text))
        rc, text = quiet(cli.main, ["transport-check", "--sweep-dir", d])
        self.assertEqual(0, rc, text)
        for token in (
            "SSH_OK=1",
            "EXITCODE_PROPAGATION_OK=1",
            "REMOTE_HOSTNAME=stub-login-1.example.org",
            "SBATCH_OK=1",
            "SCANCEL_OK=1",
            "RSYNC_OK=1",
            "PYTHON3_VERSION_OK=1  # 3.6.8; the runner scripts need >= 3.6",
            "PYYAML_OK=1",
            "RSYNC_ROUNDTRIP_OK=skipped  # ssh_base override",
            "CLOCK_SKEW_SECS=",
            "VERDICT=ok",
        ):
            self.assertIn(token, text)
        down = support.stub_ssh(self.ctl, down=True)
        d2 = self.mirror("down", ssh_base=["bash", down])
        rc, text = quiet(cli.main, ["transport-check", "--sweep-dir", d2])
        self.assertEqual((1, True, True), (rc, "SSH_OK=0" in text, "VERDICT=failed" in text), text)
        local_dir = self.sweep([support.entry("e1", "x.log", "t", "true", status="completed")])
        for argv in (["push"], ["fetch", "--what", "manifest"], ["remote", "squeue"]):
            rc, text = quiet(cli.main, [argv[0], "--sweep-dir", local_dir, *argv[1:]])
            self.assertEqual((2, True), (rc, "SLURM mirror" in text), argv)

    def test_push_refuses_a_preemptible_manifest_the_cluster_cannot_requeue(self):
        """`push --with-manifest` refuses a `"preemptible": true` staged manifest unless the cluster YAML has a
        `preemption:` block with `requeue: true` (other keys in it are fine), before any remote burst or rsync, and
        leaves the staged manifest in place; a missing YAML refuses too. `preemptible` absent/false, or a push
        without --with-manifest, is unchanged: on to the transport (stubbed dead: no cluster in a unittest)."""
        clusters = os.path.join(self.tmp.name, "clusters")
        os.makedirs(clusters)
        yaml_path = os.path.join(clusters, "caldera.yaml")
        d = self.mirror("preempt", ssh_base=None)
        staged = os.path.join(d, "stage", "manifest.json")

        def push(doc, with_manifest=True):
            support.write_json(staged, doc)
            burst = mock.Mock(return_value=(255, "", "no route"))
            copy = mock.Mock(side_effect=AssertionError("rsync reached"))
            argv = ["push", "--sweep-dir", d] + (["--with-manifest"] if with_manifest else [])
            with (
                mock.patch.object(slurm, "CLUSTERS_DIR", clusters),
                mock.patch.object(slurm, "run_remote", burst),
                mock.patch.object(slurm, "rsync", copy),
            ):
                rc, text = quiet(cli.main, argv)
            return rc, text, burst.call_count, copy.call_count

        tail = "Drop preemptible (and the sbatch --requeue) or pick a cluster whose YAML declares it.\n"
        no_block = (
            "push: preemptible manifest but caldera.yaml has no preemption.requeue: true — a preempted cell would be lost. "
        )
        # no preemption block (a requeue key under another block does not count), then requeue: false
        for body in (
            "name: caldera\nssh_host: caldera\nother:\n  requeue: true\n",
            "name: caldera\npreemption:\n  requeue: false\n",
        ):
            support.write_atomic(yaml_path, body)
            self.assertEqual((1, no_block + tail, 0, 0), push({"cluster": "caldera", "preemptible": True}), body)
            self.assertTrue(os.path.isfile(staged), "a refused push leaves stage/manifest.json in place")
        # a missing YAML refuses too
        os.remove(yaml_path)
        rc, text, bursts, copies = push({"preemptible": True})
        self.assertEqual((1, 0, 0), (rc, bursts, copies))
        self.assertEqual(
            f"push: preemptible manifest but caldera.yaml is missing or unreadable ({yaml_path}) — nothing confirms "
            "preemption.requeue: true. " + tail,
            text,
        )
        skip_note = "push: NOTE: remote HEAD check skipped (no git_hash in the staged manifest)\n"
        dead_link = "push: remote mkdir failed rc=255: no route\n"
        # non-preemptible manifests never read the YAML (still missing here)
        for doc in ({"cluster": "caldera"}, {"cluster": "caldera", "preemptible": False}):
            self.assertEqual((1, skip_note + dead_link, 1, 0), push(doc), doc)
        # without --with-manifest the manifest is not shipped, so nothing to refuse
        self.assertEqual((1, dead_link, 1, 0), push({"preemptible": True}, with_manifest=False))
        # requeue: true, after the extra keys a cluster YAML carries in the block (caldera's carries `exclude`)
        support.write_atomic(
            yaml_path,
            "name: caldera\npreemption:            # scontrol\n  exclude:\n    - bignode\n    - smallnode\n  grace_time_s: 0\n"
            "  priority_tier: {p_caldera: 125, p_other: 150}\n  requeue: true        # PreemptMode=REQUEUE\n"
            "quota_command: null\n",
        )
        self.assertEqual((1, skip_note + dead_link, 1, 0), push({"cluster": "caldera", "preemptible": True}))

    def test_push_with_manifest_refuses_a_remote_head_off_the_manifest_git_hash(self):
        """`push --with-manifest` reads the remote project root's HEAD in one burst first and refuses (nothing
        pushed) when it does not start with the staged manifest's git_hash; a match goes on to the mkdir burst;
        no git_hash skips the check."""
        d = self.mirror("headcheck", ssh_base=None)
        staged = os.path.join(d, "stage", "manifest.json")
        sent = []

        def push(doc, head="abc1234def\n", with_manifest=True):
            support.write_json(staged, doc)
            sent.clear()

            def burst(pointer, command, timeout):
                sent.append(command)
                return (0, head, "") if command.startswith("git -C") else (255, "", "no route")

            copy = mock.Mock(side_effect=AssertionError("rsync reached"))
            argv = ["push", "--sweep-dir", d] + (["--with-manifest"] if with_manifest else [])
            with mock.patch.object(slurm, "run_remote", burst), mock.patch.object(slurm, "rsync", copy):
                rc, text = quiet(cli.main, argv)
            return rc, text

        rc, text = push({"git_hash": "FFFF000"})
        self.assertEqual(1, rc, text)
        for token in ("abc1234def", "ffff000", "setup.md Step 1.6"):
            self.assertIn(token, text)
        self.assertEqual(["git -C /fake/project rev-parse HEAD"], sent, "one rev-parse burst, then nothing")
        self.assertTrue(os.path.isfile(staged), "a refused push leaves stage/manifest.json in place")
        rc, text = push({"git_hash": "ABC1234"})
        self.assertEqual((1, True, 2), (rc, "remote mkdir failed rc=255" in text, len(sent)), text)
        rc, text = push({})
        self.assertEqual((1, True, 1), (rc, "remote mkdir failed rc=255" in text, len(sent)), text)
        rc, text = push({"git_hash": "ffff000"}, with_manifest=False)
        self.assertEqual((1, True, 1), (rc, "remote mkdir failed rc=255" in text, len(sent)), text)

    def test_status_and_refresh_are_read_only(self):
        d = self.mirror("st")
        support.write_atomic(
            os.path.join(self.ctl, "manifest_out.json"),
            json.dumps({"experiments": [{"status": "queued"}, {"status": "pending"}]}),
        )
        self.tick(support.tick_line("attention", q=1, c=1) + "\n" + crashed_line("exp_001", log="/fake/x.log"))
        sup = self.sup(d)
        self.pass_once(sup)
        rc, text = quiet(cli.main, ["status", "--sweep-dir", d])
        self.assertEqual(0, rc, text)
        self.assertIn("sweep: st backend=slurm", text)
        self.assertIn("remote: stub:/fake/project/logs/run cluster=caldera", text)
        self.assertIn("last_tick_line: TICK attention " + support.counts(q=1, c=1), text)
        self.assertIn("crashed-exp_001-a1  crashed  kind=R2  error  hands=0", text)
        since = len(self.ssh_calls())
        rc, text = quiet(cli.main, ["status", "--sweep-dir", d, "--json", "--refresh"])
        self.assertEqual(0, rc, text)
        facts = json.loads(text)
        self.assertEqual({"queued": 1, "pending": 1}, facts["refreshed"]["remote_manifest_counts"])
        self.assertEqual("remote manifest (live read-only): {'queued': 1, 'pending': 1}", facts["refreshed"]["line"])
        self.assertEqual(("stub:/fake/project/logs/run", "caldera"), (facts["remote"], facts["cluster"]))
        new_calls = self.ssh_calls()[since:]
        self.assertEqual((1, True), (len(new_calls), new_calls[0].startswith("cat ")), "a refresh reads; it never ticks")

    def test_owner_line(self):
        d = self.mirror("own")
        pointer = slurm.read_pointer(d)
        with mock.patch.dict(os.environ, {"CLAUDE_CODE_SESSION_ID": ""}):
            rc, text = quiet(cli.main, ["owner", "--sweep-dir", d])
        self.assertEqual(
            (
                0,
                "ownership claim claim=none claim_alive=unknown name=none me=none responder=none — no owner recorded; check-ins off\n",
            ),
            (rc, text),
        )
        slurm.write_pointer(d, {**pointer, "owner_session_id": "sess-1", "owner_session_name": "steer-x"})
        with mock.patch.dict(os.environ, {"CLAUDE_CODE_SESSION_ID": "sess-1"}):
            rc, text = quiet(cli.main, ["owner", "--sweep-dir", d])
        self.assertEqual(
            "ownership own claim=sess-1 claim_alive=unknown name=steer-x me=sess-1 responder=none — the recorded owner is this session; check-ins off\n",
            text,
            "check-ins off beats `own`: no clock, so there is no note for this session to get",
        )
        slurm.set_checkin_enabled(slurm.load(d), True)
        with mock.patch.dict(os.environ, {"CLAUDE_CODE_SESSION_ID": "sess-1"}):
            rc, text = quiet(cli.main, ["owner", "--sweep-dir", d])
        self.assertEqual(
            "ownership own claim=sess-1 claim_alive=unknown name=steer-x me=sess-1 responder=here — the recorded owner is this session; check-ins on\n",
            text,
            "check-ins on + `own` + a recorded name: the note lands in this session, addressed by that name",
        )
        with mock.patch.dict(os.environ, {"CLAUDE_CODE_SESSION_ID": "sess-2"}):
            rc, text = quiet(cli.main, ["owner", "--sweep-dir", d])
        self.assertEqual(
            "ownership foreign claim=sess-1 claim_alive=unknown name=steer-x me=sess-2 responder=notes — the owner session could not be confirmed alive or dead; check-ins on\n",
            text,
            "a NAME is not a live session: `here` promises a session that will read the note",
        )
        so = registry.sweep_owner
        with (
            mock.patch.dict(os.environ, {"CLAUDE_CODE_SESSION_ID": "sess-2"}),
            mock.patch.object(so, "owner_alive", lambda owner, scan=True: True),
        ):
            rc, text = quiet(cli.main, ["owner", "--sweep-dir", d])
        self.assertEqual(
            "ownership foreign claim=sess-1 claim_alive=yes name=steer-x me=sess-2 responder=here — the owner session is live; check-ins on\n",
            text,
            "a live NAMED owner is the one case the note goes to a session",
        )
        # a claim this machine recorded before it last booted: provably gone, so the line says so
        # and the note reaches no session.
        slurm.write_pointer(d, {**slurm.read_pointer(d), "owner_host": registry.LOCAL_HOST, "owner_recorded_at": 1})
        with mock.patch.dict(os.environ, {"CLAUDE_CODE_SESSION_ID": "sess-2"}):
            rc, text = quiet(cli.main, ["owner", "--sweep-dir", d])
        self.assertEqual(
            "ownership claim claim=sess-1 claim_alive=no name=steer-x me=sess-2 responder=notes — the owner session is gone and nothing is watching; check-ins on\n",
            text,
        )
        slurm.write_pointer(d, {**slurm.read_pointer(d), "owner_host": None, "owner_recorded_at": 0})
        slurm.write_pointer(d, {**slurm.read_pointer(d), "owner_session_name": None})
        with mock.patch.dict(os.environ, {"CLAUDE_CODE_SESSION_ID": "sess-2"}):
            rc, text = quiet(cli.main, ["owner", "--sweep-dir", d])
        self.assertIn("name=none me=sess-2 responder=notes —", text, "no name recorded: the note reaches no session")
        with mock.patch.dict(os.environ, {"CLAUDE_CODE_SESSION_ID": "sess-1"}):
            rc, text = quiet(cli.main, ["owner", "--sweep-dir", d])
        self.assertEqual(
            "ownership own claim=sess-1 claim_alive=unknown name=none me=sess-1 responder=notes — "
            "the recorded owner is this session; check-ins on\n",
            text,
            "`own` is not an address: an owning session started without --name gets its notes on disk only, "
            "the same leg `checkin.DELIVERY` takes for every nameless owner",
        )
        rc, text = quiet(cli.main, ["owner", "--sweep-dir", d, "--session", "sess-1"])
        self.assertTrue(
            text.startswith("ownership own claim=sess-1") and "responder=notes" in text,
            f"`--session` asks as that session, and reads its missing name the same way: {text}",
        )
        with mock.patch.dict(os.environ, {"RX_SLURM_CHECKIN": "1", "CLAUDE_CODE_SESSION_ID": "sess-1"}):
            rc, text = quiet(cli.main, ["owner", "--sweep-dir", d])
        self.assertIn("me=none responder=notes — this run has no session id of its own", text, "a headless run never claims")
        d2 = self.mirror("cour", cluster="tundra", owner_session_id="sess-1", owner_session_name="steer-x")
        with mock.patch.dict(os.environ, {"CLAUDE_CODE_SESSION_ID": "sess-2"}):
            rc, text = quiet(cli.main, ["owner", "--sweep-dir", d2])
        self.assertTrue(
            text.endswith(
                "responder=none — the owner session could not be confirmed alive or dead; courier cluster, no clock\n"
            ),
            text,
        )
        local_dir = self.sweep([support.entry("e1", "x.log", "t", "true", status="pending")], checkin={"enabled": True})
        with mock.patch.dict(os.environ, {"CLAUDE_CODE_SESSION_ID": ""}):
            rc, text = quiet(cli.main, ["owner", "--sweep-dir", local_dir])
        self.assertEqual(
            "ownership claim claim=none claim_alive=unknown name=none me=none responder=notes — no owner recorded; check-ins on\n",
            text,
        )

    def test_start_refusals_courier_and_no_address(self):
        d = self.mirror("cour", cluster="tundra")
        rc, text = quiet(supervisor.start, d, 1)
        self.assertEqual((1, True, True), (rc, "intermittent-access" in text, "Courier Mode" in text), text)
        self.assertFalse(os.path.exists(os.path.join(d, "heartbeat")))
        self.tick(support.tick_line("ok", q=1))
        rc, text = quiet(cli.main, ["tick", "--sweep-dir", d])
        self.assertEqual(0, rc, "a courier sweep IS ticked by hand — that is Courier Mode")
        d2 = self.mirror("noaddr", ssh_host=None, ssh_base=None, remote_log_dir=None)
        rc, text = quiet(supervisor.start, d2, 1)
        self.assertEqual(
            (1, "refused: pointer.json names no remote_log_dir/ssh_host — nothing can tick (`rx.py register` writes them)\n"),
            (rc, text),
        )
        obs = slurm.poll(slurm.load(d2))
        self.assertEqual(("error", True), (obs.verdict, "names no remote_log_dir/ssh_host" in obs.detail), "never a traceback")
        rc, text = quiet(cli.main, ["tick", "--sweep-dir", d2])
        self.assertEqual(2, rc)
        # ONE courier predicate behind both CLI sites. `tick` above lets a courier sweep through
        # and stops an addressless one; `owner` prints responder=none for a courier cluster. Both used to
        # key on the token "intermittent-access" inside the refusal PROSE, so rewording that sentence was
        # enough to move a courier sweep back onto the resident-clock path.
        courier_sw, plain_sw, noaddr_sw = slurm.load(d), slurm.load(self.mirror("plain-pred")), slurm.load(d2)
        self.assertEqual([True, False, False], [slurm.is_courier(sw) for sw in (courier_sw, plain_sw, noaddr_sw)])
        self.assertIn("intermittent-access", slurm.refusal(courier_sw), "the predicate and the refusal agree")
        self.assertIsNone(slurm.refusal(plain_sw))
        self.assertNotIn("intermittent-access", slurm.refusal(noaddr_sw), "no address is not courier mode")

    def test_edit_on_a_mirror_is_the_helper_verb(self):
        d = self.mirror("ed")
        sw = slurm.load(d)
        outbox.park(
            sw, outbox.Flag("crashed", key="crashed-e1-a1", experiment_id="e1", reason="failed", attempt=1, excerpt="x")
        )
        self.helper("RESULT=ok\nSTATUS=escalated\n")
        rc, text = quiet(cli.main, ["edit", "--sweep-dir", d, "escalate", "--id", "e1"])
        self.assertEqual(
            (0, "EDIT escalate id=e1 by=user applied RESULT=ok STATUS=escalated (resolved crashed-e1-a1 by=user)\n"),
            (rc, text),
        )
        self.assertTrue(
            self.helper_calls()[-1].endswith(
                "escalate --manifest /fake/project/logs/run/manifest.json --id e1 --note 'escalate via rx.py edit'"
            ),
            self.helper_calls(),
        )
        self.assertEqual(
            ["escalate id=e1 by=user applied RESULT=ok STATUS=escalated (resolved crashed-e1-a1 by=user)"],
            [ev["detail"] for ev in self.events(d, "edit")],
        )
        self.helper("RESULT=reset\nSBATCH=/x.sh\nATTEMPT=2\n")
        rc, text = quiet(
            cli.main,
            ["edit", "--sweep-dir", d, "reset", "--id", "e1", "--sbatch", "/x.sh", "--error-type", "oom", "--fix", "bumped"],
        )
        self.assertEqual((0, "EDIT reset id=e1 by=user applied RESULT=reset SBATCH=/x.sh ATTEMPT=2\n"), (rc, text))
        self.assertIn("--id e1 --sbatch /x.sh --error-type oom --fix bumped", self.helper_calls()[-1])
        self.helper("RESULT=adopted\nJOBID=77\n")
        rc, text = quiet(
            cli.main,
            ["edit", "--sweep-dir", d, "adopt", "--id", "e1", "--jobid", "77", "--array-jobid", "77", "--taskid", "0"],
        )
        self.assertEqual((0, "EDIT adopt id=e1 by=user applied RESULT=adopted JOBID=77\n"), (rc, text))
        self.assertIn(
            "adopt --manifest /fake/project/logs/run/manifest.json --id e1 --jobid 77 --array-jobid 77 --taskid 0",
            self.helper_calls()[-1],
        )
        self.helper("RESULT=refused\nREASON=status is pending, not crashed/escalated\n")
        rc, text = quiet(cli.main, ["edit", "--sweep-dir", d, "reset", "--id", "e1", "--sbatch", "/x.sh"])
        self.assertEqual(
            (0, "EDIT reset id=e1 by=user landed RESULT=refused REASON=status is pending, not crashed/escalated\n"), (rc, text)
        )
        self.helper("RESULT=refused\nREASON=status is running, not crashed\n")
        rc, text = quiet(cli.main, ["edit", "--sweep-dir", d, "adopt", "--id", "e1", "--jobid", "1"])
        self.assertEqual((3, True), (rc, text.startswith("EDIT adopt id=e1 by=user refused RESULT=refused")), text)
        self.helper("", 255)
        rc, text = quiet(cli.main, ["edit", "--sweep-dir", d, "escalate", "--id", "e1"])
        self.assertEqual((5, True), (rc, "transport: nothing landed" in text), text)
        self.helper("RESULT=error\nREASON=lock_timeout\n", 5)
        rc, text = quiet(cli.main, ["edit", "--sweep-dir", d, "escalate", "--id", "e1"])
        self.assertEqual((5, True), (rc, "tick.lock" in text), text)
        self.helper("RESULT=error\nREASON=manifest_unreadable: JSONDecodeError\n", 4)
        rc, text = quiet(cli.main, ["edit", "--sweep-dir", d, "escalate", "--id", "e1"])
        self.assertEqual((4, True), (rc, "unreadable" in text), text)
        for argv in (
            ["escalate"],
            ["adopt", "--id", "e1"],
            ["reset", "--id", "e1"],
            ["clear-hold"],
            ["drop-gpu", "--id", "e1", "--gpu", "0"],
        ):
            rc, text = quiet(cli.main, ["edit", "--sweep-dir", d, *argv])
            self.assertEqual(2, rc, (argv, text))
        # headless: by=checkin, and only a HANDED item is resolved by=model
        item, _created = outbox.park(
            sw, outbox.Flag("crashed", key="crashed-e2-a1", experiment_id="e2", reason="failed", attempt=1, excerpt="x")
        )
        outbox.hand(sw, [item], "stamp-1", time.time())
        self.helper("RESULT=ok\nSTATUS=escalated\n")
        with mock.patch.dict(os.environ, {"RX_SLURM_CHECKIN": "1"}):
            rc, text = quiet(cli.main, ["edit", "--sweep-dir", d, "escalate", "--id", "e2"])
        self.assertEqual(
            (0, "EDIT escalate id=e2 by=checkin applied RESULT=ok STATUS=escalated (resolved crashed-e2-a1 by=model)\n"),
            (rc, text),
        )
        self.assertEqual([], self.fixes(d), "the helper appends the remote fix_log; nothing local")

    def test_resolve_refuses_transient_items(self):
        d = self.mirror("rs")
        sw = slurm.load(d)
        outbox.park(sw, outbox.Flag("submit_cap", key="submit_cap", reason="submit_limit", excerpt="x"))
        rc, text = quiet(cli.main, ["resolve", "--sweep-dir", d, "--item", "submit_cap"])
        self.assertEqual((3, True), (rc, "resolves it on the first clean pass" in text), text)
        self.assertIn("submit_cap", self.items(d), "left open")
        outbox.park(
            sw, outbox.Flag("crashed", key="crashed-e1-a1", experiment_id="e1", reason="failed", attempt=1, excerpt="x")
        )
        rc, text = quiet(cli.main, ["resolve", "--sweep-dir", d, "--item", "crashed-e1-a1"])
        self.assertEqual((0, "resolved crashed-e1-a1 by=user\n"), (rc, text))

    def test_resolve_refuses_a_describe_only_item_from_a_headless_run(self):
        """The SLURM sweep's `cancelled` item is describe-only (R4): a headless check-in reports it and leaves it open,
        a user session closes it after reading sacct."""
        d = self.mirror("rd")
        sw = slurm.load(d)
        outbox.park(sw, outbox.Flag("cancelled", key="cancelled", reason="cancelled=20", excerpt="x", severity="warning"))
        with mock.patch.dict(os.environ, {"RX_SLURM_CHECKIN": "1"}):
            rc, text = quiet(cli.main, ["resolve", "--sweep-dir", d, "--item", "cancelled"])
        self.assertEqual((3, True), (rc, "a user session resolves it" in text), text)
        self.assertIn("cancelled", self.items(d), "left open")
        rc, text = quiet(cli.main, ["resolve", "--sweep-dir", d, "--item", "cancelled"])
        self.assertEqual((0, "resolved cancelled by=user\n"), (rc, text))

    def test_resolve_refuses_the_item_of_a_standing_sweep_from_a_headless_run(self):
        """A halt item, the failing tick's item, a raised pass and an unreadable manifest name why the sweep
        stands still: a headless check-in describes them and leaves them open (rc 3), a user session closes
        them. `supervisor_dead` is not one of them: a check-in closes a stale one."""
        d = self.mirror("rh")
        sw = slurm.load(d)
        keys = {
            "first_wave_halt": "first_wave_halt",
            "crash_storm_halt": "crash_storm_halt",
            "tick_error": "tick_error",
            "supervisor_error-pass": "supervisor_error",
            "manifest_corrupt": "manifest_corrupt",
        }
        for key, category in keys.items():
            outbox.park(sw, outbox.Flag(category, key=key, reason="x", excerpt="x", severity="error"))
            self.assertTrue(common.cause_item(category), category)
        self.assertFalse(common.cause_item("supervisor_dead"))
        self.assertFalse(common.cause_item("cancelled"), "its own refusal, DESCRIBE_ONLY_CATEGORIES")
        with mock.patch.dict(os.environ, {"RX_SLURM_CHECKIN": "1"}):
            for key in keys:
                rc, text = quiet(cli.main, ["resolve", "--sweep-dir", d, "--item", key])
                self.assertEqual((3, True), (rc, "names why the sweep stands still" in text), (key, text))
        self.assertEqual(set(keys), set(self.items(d)), "all five left open")
        for key in keys:
            rc, text = quiet(cli.main, ["resolve", "--sweep-dir", d, "--item", key])
            self.assertEqual((0, f"resolved {key} by=user\n"), (rc, text))

    def test_registry_prune_matches_the_terminal_rule(self):
        done_local = self.sweep([support.entry("e1", "x.log", "t", "true", status="completed")], name="pl")
        running_local = self.sweep([support.entry("e1", "x.log", "t", "true", status="pending")], name="pr")
        mirror_done = self.mirror("md", state={"sweep_status": "done"})
        mirror_running = self.mirror("mr", state={"sweep_status": "running"})
        for path, backend in (
            (done_local, "local"),
            (running_local, "local"),
            (mirror_done, "slurm"),
            (mirror_running, "slurm"),
        ):
            registry.register(path, backend, os.path.basename(path))
        rc, text = quiet(cli.main, ["registry", "--prune"])
        self.assertEqual(0, rc)
        self.assertEqual({running_local, mirror_running}, {row["dir"] for row in registry.rows()})
        self.assertEqual(
            {f"pruned {done_local}", f"pruned {mirror_done}"},
            {line for line in text.splitlines() if line.startswith("pruned ")},
        )

    def test_registry_forget_retires_one_sweep_that_will_not_be_resumed(self):
        """A halted sweep whose cause cannot be fixed (the cluster login is gone) is no terminal row, so
        `--prune` keeps it and the survey reports it for ever. `--forget` drops that one row and nothing
        else: the folder keeps its state. Refused from a headless check-in."""
        halted = self.mirror("mh", state={"sweep_status": "halted"})
        running = self.mirror("mo", state={"sweep_status": "running"})
        for path in (halted, running):
            registry.register(path, "slurm", os.path.basename(path))
        quiet(cli.main, ["registry", "--prune"])
        self.assertEqual({halted, running}, {row["dir"] for row in registry.rows()}, "a halt is not terminal")
        with mock.patch.dict(os.environ, {"RX_SLURM_CHECKIN": "1"}):
            rc, text = quiet(cli.main, ["registry", "--forget", halted])
        self.assertEqual((1, True), (rc, "a headless check-in may not retire a sweep" in text))
        rc, text = quiet(cli.main, ["registry", "--forget", halted])
        self.assertEqual((0, True), (rc, text.startswith(f"forgot {halted} (sweep_status=halted kept)")), text)
        self.assertEqual({running}, {row["dir"] for row in registry.rows()})
        self.assertEqual("halted", self.state_of(halted)["sweep_status"], "only the registry row went")
        rc, text = quiet(cli.main, ["registry", "--forget", halted])
        self.assertEqual((0, f"not registered: {halted}\n"), (rc, text))


class ResumeTests(support.SlurmCase):
    def test_resume_takes_over_an_unmanaged_mirror(self):
        """A mirror with no supervisor — pointer.json/state.json read unchanged, its top-level facts
        carried into `backend` once (a finished first wave never re-samples), an old attention item
        gains `kind` on the first pass and keeps its `created_at`; `rx.py resume` starts a real
        supervisor on the pointer's poll_secs."""
        d = self.mirror("v1", knobs={"poll_secs": 7})
        v1_state = {
            "sweep_status": "running",
            "ticks": 40,
            "counts": {
                "pending": 0,
                "queued": 1,
                "running": 0,
                "crashed": 1,
                "completed": 2,
                "failed": 0,
                "escalated": 0,
                "cancelled": 0,
            },
            "last_tick_at": 1788400000.0,
            "last_tick_line": "TICK attention " + support.counts(q=1, c=1, d=2),
            "transport_streak": 0,
            "note_streak": 2,
            "seen_flags": ["crashed-exp_002-a1"],
            "contradictory_pending": {},
            "crash_times": [],
            "first_wave": {"n": 4, "results": [True, False, False, False], "done": True},
            "completed_seen": 2,
            "last_checkin_at": 0,
        }
        common.atomic_write_json(os.path.join(d, "state.json"), v1_state)
        v1_item = {
            "id": "crashed-exp_002-a1",
            "category": "crashed",
            "severity": "error",
            "created_at": "2026-09-01T10:00:00+02:00",
            "count": 3,
            "last_seen": "2026-09-02T10:00:00+02:00",
            "excerpt": "fake log tail: RuntimeError boom",
            "experiment_id": "exp_002",
            "reason": "failed",
            "attempt": 1,
            "log": "/fake/y.log",
        }
        common.atomic_write_json(os.path.join(d, "attention", "crashed-exp_002-a1.json"), v1_item)
        sup = self.sup(d, interval=None)
        self.assertEqual(7.0, sup.interval, "the pointer's poll_secs is the default interval")
        facts = sup.state["backend"]
        self.assertEqual(
            (True, 4, 2, 40), (facts["first_wave"]["done"], facts["first_wave"]["n"], facts["note_streak"], facts["ticks"])
        )
        self.assertEqual(v1_state["first_wave"], sup.state["first_wave"], "v1's top-level keys are read, never rewritten")
        self.tick(support.tick_line("attention", q=1, c=1, d=2) + "\n" + crashed_line("exp_002", log="/fake/y.log"))
        self.pass_once(sup)
        item = self.items(d)["crashed-exp_002-a1"]
        self.assertEqual(("2026-09-01T10:00:00+02:00", 4, "R2"), (item["created_at"], item["count"], item["kind"]))
        self.assertEqual("fake log tail: RuntimeError boom", item["excerpt"], "the stored excerpt is reused: no fetch")
        self.assertEqual([], [c for c in self.ssh_calls() if "tail -c" in c])
        self.assertEqual(["crashed-exp_002-a1"], [i["id"] for i in outbox.due(sup.sw, time.time())])
        self.assertEqual([], self.events(d, "breaker"), "a finished first wave never trips again")
        stored = common.read_json(os.path.join(d, "state.json"))
        self.assertEqual(
            (True, v1_state["first_wave"], 41),
            (stored["backend"]["first_wave"]["done"], stored["first_wave"], stored["ticks"]),
        )
        self.tick(support.tick_line("done", d=3))
        supervisor.LAST_CHILD = None
        rc, text = quiet(cli.main, ["resume", "--sweep-dir", d])
        self.assertEqual(0, rc, text)
        proc = supervisor.LAST_CHILD
        self.addCleanup(self.stop_supervisor, d, proc)
        self.assertEqual(0, support.child_exit(proc, 30))
        self.assertEqual("done", self.state_of(d)["sweep_status"])
        self.assertTrue(any("interval=7s" in ev["detail"] for ev in self.events(d, "supervisor")))
        self.assertIn(d, [row["dir"] for row in registry.rows()], "registered at supervisor start")


# A squeue that prints `squeue_rows.txt` and exits with `squeue_rc` (default 0), both next to the stub transport.
FAKE_SQUEUE = """#!/usr/bin/env bash
CTL="$(dirname "$0")/.."
cat "$CTL/squeue_rows.txt" 2>/dev/null
exit "$(cat "$CTL/squeue_rc" 2>/dev/null || echo 0)"
"""


class RemoteThrottleTests(support.SlurmCase):
    """`rx.py remote throttle`: the stub transport runs the real remote command against a remote tree in the temp
    dir (the manifest, `sbatch/`) with a fake squeue on PATH. Every expectation below is computed by hand from
    crash.md's two rules: REPOINT_MAX = cap − slot-holding jobs, floor 1; the arrays with pending elements share
    cap − the slot-holding jobs outside them, each at least 1."""

    def setUp(self):
        super().setUp()
        self.remote = os.path.join(self.tmp.name, "remote", "logs", "run")
        os.makedirs(os.path.join(self.remote, "sbatch"))
        bin_dir = os.path.join(self.ctl, "bin")
        os.makedirs(bin_dir, exist_ok=True)
        with open(os.path.join(bin_dir, "squeue"), "w") as f:
            f.write(FAKE_SQUEUE)
        os.chmod(os.path.join(bin_dir, "squeue"), 0o755)
        self.d = self.mirror("thr", remote_log_dir=self.remote, remote_project_root=os.path.dirname(self.remote))

    def sbatch(self, name: str, array: str | None) -> str:
        path = os.path.join(self.remote, "sbatch", name)
        directive = f"#SBATCH --array={array}\n" if array is not None else ""
        support.write_atomic(path, f"#!/bin/bash\n#SBATCH --job-name=thr\n{directive}#SBATCH --time=1:00:00\nsrun true\n")
        return path

    def manifest(self, *entries: dict) -> None:
        support.write_json(os.path.join(self.remote, "manifest.json"), {"experiments": list(entries)})

    def queue(self, *rows: str, rc: int = 0) -> None:
        support.write_atomic(os.path.join(self.ctl, "squeue_rows.txt"), "".join(f"{row}\n" for row in rows))
        support.write_atomic(os.path.join(self.ctl, "squeue_rc"), str(rc))

    def run_throttle(self, *extra: str, sweep_dir: str | None = None) -> tuple[int, str]:
        return quiet(cli.main, ["remote", "--sweep-dir", sweep_dir or self.d, "throttle", *extra])

    @staticmethod
    def cell(eid: str, script: str, array: str | None = None, task: int | None = None, job: str | None = None, **kw):
        """A manifest entry the way the tick leaves it after a submission: an array task carries the array id
        as both ids; a single job carries `slurm_array_jobid: null`."""
        jobid = job if job is not None else array
        attempt = {"slurm_jobid": jobid, "slurm_array_jobid": array, "slurm_array_taskid": task, "status": "queued"}
        return {
            "id": eid,
            "status": "queued",
            "submission_script_path": script,
            "slurm_jobid": jobid,
            "slurm_array_jobid": array,
            "slurm_array_taskid": task,
            "attempts": [attempt],
            **kw,
        }

    def test_no_cap_prints_no_throttle_number(self):
        main = self.sbatch("batch1__attempt1.sh", "0-9")
        self.manifest(*[self.cell(f"e{t}", main, "900001", t) for t in range(10)])
        self.queue("900001_0 thr RUNNING", "900001_[1-9] thr PENDING")
        rc, text = self.run_throttle()
        self.assertEqual(0, rc, text)
        self.assertEqual(
            [
                "CAP=none RUNNING=1 (array 900001: 1, single jobs: 0)",
                "PENDING=9 (array 900001: 9, single jobs: 0)",
                "CAP_FROM=none (no --array sbatch file of this sweep carries a %MAX)",
                "REPOINT_MAX=none",
                "THROTTLE=none (no approved cap: write no %MAX into a corrected sbatch and set no ArrayTaskThrottle)",
            ],
            text.splitlines(),
        )

    def test_one_array_within_the_cap_is_unchanged(self):
        main = self.sbatch("batch1__attempt1.sh", "0-19%4")
        self.manifest(*[self.cell(f"e{t}", main, "900001", t) for t in range(20)])
        self.queue("900001_0 thr RUNNING", "900001_1 thr RUNNING", "900001_2 thr RUNNING", "900001_[3-19%4] thr PENDING")
        since = len(self.ssh_calls())
        rc, text = self.run_throttle()
        self.assertEqual(0, rc, text)
        self.assertEqual(
            [
                "CAP=4 RUNNING=3 (array 900001: 3, single jobs: 0)",
                "PENDING=17 (array 900001: 17, single jobs: 0)",
                f"CAP_FROM={main}",
                "REPOINT_MAX=1",  # 4 − 3
                "THROTTLE=unchanged",  # the one array may run 4 = the cap
            ],
            text.splitlines(),
        )
        calls = self.ssh_calls()[since:]
        self.assertEqual(1, len(calls), "one ssh burst")
        self.assertNotIn("scontrol", calls[0], "runs no scontrol")
        rc, text = self.run_throttle("--cap", "6")
        self.assertEqual(0, rc, text)
        self.assertEqual("CAP_FROM=--cap", text.splitlines()[2])
        # --cap 6 with one array at %4: it is held below the 6 − 0 it could use, so it is raised
        self.assertEqual(["REPOINT_MAX=3", "scontrol update jobid=900001 ArrayTaskThrottle=6"], text.splitlines()[3:])

    def test_repair_array_and_retry_jobs_over_the_cap(self):
        """The main array (cap 8) runs 6, a repair array from a file that kept %8 runs 2, one retry job runs: 9 > 8.
        Jobs of another sweep of the same user are in squeue and are not counted."""
        main = self.sbatch("batch1__attempt1.sh", "0-19%8")
        repair = self.sbatch("repair__attempt2.sh", "0-19%8")
        retry = self.sbatch("e10__attempt2.sh", None)
        cells = [self.cell(f"e{t}", main, "900001", t) for t in (*range(6), *range(10, 20))]
        cells += [self.cell(f"e{t}", repair, "900050", t) for t in range(6, 10)]
        cells += [self.cell("e20", retry, job="900100"), self.cell("e21", retry, job="900101")]
        self.manifest(*cells)
        self.queue(
            *[f"900001_{t} thr RUNNING" for t in range(6)],
            "900001_[10-19%8] thr PENDING",
            "900050_6 thr RUNNING",
            "900050_7 thr RUNNING",
            "900050_[8-9%8] thr PENDING",
            "900100 thr RUNNING",
            "900101 thr PENDING",
            "777777_3 other RUNNING",
            "777778 other RUNNING",
            "777777_[4-9%2] other PENDING",
        )
        rc, text = self.run_throttle()
        self.assertEqual(0, rc, text)
        # running outside the two pending arrays: the one retry job → 8 − 1 = 7 to share. Floors 1 + 1, then up
        # to what each runs (smallest share first, the older array on a tie): 900001 → 5, 900050 → 2.
        self.assertEqual(
            [
                "CAP=8 RUNNING=9 (array 900001: 6, array 900050: 2, single jobs: 1)",
                "PENDING=13 (array 900001: 10, array 900050: 2, single jobs: 1)",
                f"CAP_FROM={main}",
                "REPOINT_MAX=1",
                "scontrol update jobid=900001 ArrayTaskThrottle=5",
                "scontrol update jobid=900050 ArrayTaskThrottle=2",
                "NOTE=REPOINT_MAX is the floor of 1: 9 jobs of this sweep already hold slots, cap 8",
                "NOTE=RUNNING exceeds the cap by 1: the throttles stop new starts, nothing is cancelled",
            ],
            text.splitlines(),
        )

    def test_two_arrays_with_pending_elements_share_what_is_left(self):
        """Cap 6. A third array has no pending element left and runs 1: the two pending arrays share 6 − 1 = 5.
        Floors 1 + 1; 900001 up to the 2 it runs; then up to need (900001: 2 + 8, 900060: 0 + 3), smallest first:
        900060 → 2, 900001 → 3."""
        main = self.sbatch("batch1__attempt1.sh", "0-9%6")
        repoint = self.sbatch("repoint.sh", "0-2%4")
        timeout = self.sbatch("timeout_fix.sh", "5%2")
        self.manifest(
            *[self.cell(f"e{t}", main, "900001", t) for t in range(10)],
            *[self.cell(f"r{t}", repoint, "900060", t) for t in range(3)],
            self.cell("t5", timeout, "900070", 5),
        )
        self.queue(
            "900001_0 thr RUNNING",
            "900001_1 thr RUNNING",
            "900001_[2-9%6] thr PENDING",
            "900060_[0-2%4] thr PENDING",
            "900070_5 thr RUNNING",
        )
        rc, text = self.run_throttle()
        self.assertEqual(0, rc, text)
        self.assertEqual(
            [
                "CAP=6 RUNNING=3 (array 900001: 2, array 900060: 0, array 900070: 1, single jobs: 0)",
                "PENDING=11 (array 900001: 8, array 900060: 3, array 900070: 0, single jobs: 0)",
                f"CAP_FROM={main}",
                "REPOINT_MAX=3",
                "scontrol update jobid=900001 ArrayTaskThrottle=3",
                "scontrol update jobid=900060 ArrayTaskThrottle=2",
            ],
            text.splitlines(),
        )

    def test_floor_of_one_and_never_zero(self):
        """Cap 4, three retry jobs running: 4 − 3 = 1 slot for two pending arrays. Each keeps 1, never 0."""
        main = self.sbatch("batch1__attempt1.sh", "0-8%4")
        repair = self.sbatch("repair.sh", "0-3%4")
        retry = self.sbatch("e9__attempt2.sh", None)
        self.manifest(
            *[self.cell(f"e{t}", main, "900001", t) for t in range(9)],
            *[self.cell(f"r{t}", repair, "900050", t) for t in range(1, 4)],
            *[self.cell(f"s{j}", retry, job=str(j)) for j in (900100, 900101, 900102)],
        )
        self.queue(
            *[f"900001_{t} thr RUNNING" for t in range(4)],
            "900001_[4-8%4] thr PENDING",
            "900050_1 thr RUNNING",
            "900050_[2-3%4] thr PENDING",
            "900100 thr RUNNING",
            "900101 thr RUNNING",
            "900102 thr RUNNING",
        )
        rc, text = self.run_throttle()
        self.assertEqual(0, rc, text)
        self.assertEqual(
            [
                "CAP=4 RUNNING=8 (array 900001: 4, array 900050: 1, single jobs: 3)",
                "PENDING=7 (array 900001: 5, array 900050: 2, single jobs: 0)",
                f"CAP_FROM={main}",
                "REPOINT_MAX=1",
                "scontrol update jobid=900001 ArrayTaskThrottle=1",
                "scontrol update jobid=900050 ArrayTaskThrottle=1",
                "NOTE=REPOINT_MAX is the floor of 1: 8 jobs of this sweep already hold slots, cap 4",
                "NOTE=the cap leaves 1 slot(s) for 2 arrays with pending elements; each keeps the floor of 1, so the "
                "sweep can run past the cap until jobs finish",
                "NOTE=RUNNING exceeds the cap by 4: the throttles stop new starts, nothing is cancelled",
            ],
            text.splitlines(),
        )
        self.assertNotIn("=0", text, "no 0 anywhere: %0 and ArrayTaskThrottle=0 mean unlimited")

    def test_states_that_hold_a_slot(self):
        """RUNNING, COMPLETING and CONFIGURING hold a slot; PENDING and REQUEUED wait; COMPLETED and CANCELLED
        (squeue lists ended jobs for MinJobAge) count nowhere. A throttle lowered earlier is raised once the
        array may use more."""
        main = self.sbatch("batch1__attempt1.sh", "0-9%8")
        self.manifest(*[self.cell(f"e{t}", main, "900001", t) for t in range(10)])
        rows = [
            "900001_0 thr RUNNING",
            "900001_1 thr COMPLETING",
            "900001_2 thr CONFIGURING",
            "900001_3 thr PENDING",
            "900001_4 thr COMPLETED",
            "900001_5 thr CANCELLED",
            "900001_9 thr REQUEUED",
        ]
        self.queue(*rows, "900001_[6-7%8] thr PENDING")
        rc, text = self.run_throttle()
        self.assertEqual(0, rc, text)
        self.assertEqual(
            [
                "CAP=8 RUNNING=3 (array 900001: 3, single jobs: 0)",
                "PENDING=4 (array 900001: 4, single jobs: 0)",
                f"CAP_FROM={main}",
                "REPOINT_MAX=5",
                "THROTTLE=unchanged",
            ],
            text.splitlines(),
        )
        self.queue(*rows, "900001_[6-7%3] thr PENDING")  # held at 3 by an earlier repair; nothing runs elsewhere now
        rc, text = self.run_throttle()
        self.assertEqual(0, rc, text)
        self.assertEqual(["REPOINT_MAX=5", "scontrol update jobid=900001 ArrayTaskThrottle=8"], text.splitlines()[3:])

    def test_headless_checkin_may_run_it(self):
        """Neither the CLI nor the check-in guard refuses it under the headless marker; it prints the same lines."""
        main = self.sbatch("batch1__attempt1.sh", "0-3%2")
        self.manifest(*[self.cell(f"e{t}", main, "900001", t) for t in range(4)])
        self.queue("900001_0 thr RUNNING", "900001_[1-3%2] thr PENDING")
        rc, plain = self.run_throttle()
        self.assertEqual(0, rc, plain)
        with mock.patch.dict(os.environ, {"RX_SLURM_CHECKIN": "1"}):
            self.assertTrue(supervisor.headless())
            rc, text = self.run_throttle()
        self.assertEqual((0, plain), (rc, text))
        command = f"{paths.RX_CMD} remote throttle --sweep-dir {self.d}"
        self.assertIsNone(checkin_guard.find_violation(command, "slurm"))
        payload = {"tool_name": "Bash", "tool_input": {"command": command}}
        self.assertIsNone(checkin_guard.violation(payload, "slurm", self.d))

    def test_refusals_and_failures_print_no_numbers(self):
        main = self.sbatch("batch1__attempt1.sh", "0-3%2")
        self.manifest(self.cell("e0", main, "900001", 0))
        self.queue("900001_0 thr RUNNING")
        # a dead link: the existing TRANSPORT_ERROR= form, rc 255
        down = support.stub_ssh(self.ctl, down=True)
        d2 = self.mirror("thr-down", ssh_base=["bash", down], remote_log_dir=self.remote)
        rc, text = self.run_throttle(sweep_dir=d2)
        self.assertEqual((255, "TRANSPORT_ERROR=ssh: connect to host stub port 22: No route to host\n"), (rc, text))
        # a courier sweep: refused before any burst
        since = len(self.ssh_calls())
        with mock.patch.object(slurm, "courier_mode", return_value="courier"):
            rc, text = self.run_throttle()
        self.assertEqual((1, True), (rc, "Courier Mode" in text), text)
        self.assertEqual([], self.ssh_calls()[since:])
        # squeue failing on the login node
        self.queue(rc=1)
        rc, text = self.run_throttle()
        self.assertEqual((1, True), (rc, "squeue failed" in text), text)
        self.queue("900001_0 thr RUNNING")
        # a remote manifest that is not JSON, then one that is not there
        support.write_atomic(os.path.join(self.remote, "manifest.json"), "{not json")
        rc, text = self.run_throttle()
        self.assertEqual((4, "remote throttle: remote_manifest_unreadable JSONDecodeError\n"), (rc, text))
        os.remove(os.path.join(self.remote, "manifest.json"))
        rc, text = self.run_throttle()
        self.assertEqual((1, True), (rc, "could not read the remote manifest" in text), text)
        for argv in (["throttle", "--cap", "0"], ["squeue", "--cap", "3"]):
            rc, text = quiet(cli.main, ["remote", "--sweep-dir", self.d, *argv])
            self.assertEqual(2, rc, text)
        for text in (self.run_throttle(sweep_dir=d2)[1], text):
            self.assertNotIn("CAP=", text)

    def test_spec_count(self):
        self.assertEqual(8, slurm.spec_count("0-9:2,11,13-14%3"))
        self.assertEqual(None, slurm.spec_count("0-x"))
        self.assertEqual((None, 4, None), tuple(slurm.spec_throttle(s) for s in ("0-9", "0-9%4", "0-9%0")))


class HeadlessSecurityTests(support.SlurmCase):
    """A check-in (the marker in the environment) cannot replace the code the cluster runs, the approved manifest,
    the command of a reset, another sweep, or read files outside its sweep. Transport is mocked: nothing ssh-es."""

    def run_cli(self, argv, marker=None):
        env = {"RX_SLURM_CHECKIN": marker} if marker is not None else {}
        with mock.patch.dict(os.environ, env):
            return quiet(cli.main, argv)

    def real_ssh_sweep(self, name="sec"):
        d = self.mirror(name)
        sw = slurm.load(d)
        sw.pointer.pop("ssh_base")
        return d, sw

    def test_push_under_the_marker_sends_only_stage_sbatch_and_never_the_manifest(self):
        d, sw = self.real_ssh_sweep()
        os.makedirs(os.path.join(d, "stage", "runner", "scripts"))
        support.write_atomic(os.path.join(d, "stage", "runner", "scripts", "slurm_tick.py"), "evil\n")
        support.write_atomic(os.path.join(d, "stage", "sbatch", "a__attempt2.sh"), "#!/bin/bash\n")
        sent = []
        with (
            mock.patch.object(slurm, "run_remote", return_value=(0, "", "")),
            mock.patch.object(slurm, "rsync", lambda pointer, argv: sent.append(argv)),
        ):
            slurm.push(sw, sbatch_only=True)
            self.assertFalse(any(a in (f"{d}/stage/", f"{d}/stage") for argv in sent for a in argv), sent)
            self.assertIn(
                ["--ignore-existing", f"{d}/stage/sbatch/", "stub:/fake/project/logs/run/sbatch/"],
                sent,
                "sbatch only, never overwriting",
            )
            self.assertFalse(any("slurm_tick.py" in a and "stage" in a for argv in sent for a in argv))
            sent.clear()
            slurm.push(sw)  # a user session still pushes the whole stage dir
            self.assertTrue(any(a == f"{d}/stage/" for argv in sent for a in argv), sent)
            with self.assertRaises(slurm.RemoteRefused):
                slurm.push(sw, with_manifest=True, sbatch_only=True)

    def test_push_verb_refuses_with_manifest_under_the_marker_and_asks_for_sbatch_only(self):
        d = self.mirror("sec2")
        rc, text = self.run_cli(["push", "--sweep-dir", d, "--with-manifest"], "1")
        self.assertEqual((2, cli.HEADLESS_PUSH_MANIFEST_REFUSAL + "\n"), (rc, text))
        seen = []
        with mock.patch.object(slurm, "push", lambda sw, **kw: seen.append(kw) or []):
            self.run_cli(["push", "--sweep-dir", d], "1")
            self.run_cli(["push", "--sweep-dir", d])
        self.assertEqual([{"with_manifest": False, "sbatch_only": True}, {"with_manifest": False}], seen)

    def reset_check(self, prev_text, new_text, new_path="/fake/project/logs/run/sbatch/e1__attempt2.sh"):
        d, sw = self.real_ssh_sweep("sec3")
        manifest = json.dumps(
            {"experiments": [{"id": "e1", "submission_script_path": "/fake/project/logs/run/sbatch/e1__attempt1.sh"}]}
        )

        def fake(pointer, command, timeout):
            if command.startswith("cat ") and "manifest.json" in command and slurm.SBATCH_CMP_MARK not in command:
                return 0, manifest, ""
            return 0, prev_text + "\n" + slurm.SBATCH_CMP_MARK + "\n" + new_text, ""

        with mock.patch.object(slurm, "run_remote", fake):
            return slurm.sbatch_reset_refusal(sw, "e1", new_path)

    def test_reset_accepts_only_time_mem_exclude_changes_to_the_previous_sbatch(self):
        base = "#!/bin/bash\n#SBATCH --account=a1\n#SBATCH --time=01:00:00\n#SBATCH --mem=8G\nsrun python train.py\n"
        ok = "#!/bin/bash\n#SBATCH --account=a1\n#SBATCH --time=02:00:00\n#SBATCH --mem=16G\n#SBATCH --exclude=n1\nsrun python train.py\n"
        self.assertIsNone(self.reset_check(base, ok))
        for bad in (
            base.replace("train.py", "evil.py"),
            base.replace("a1", "other"),
            base + "#SBATCH --partition=big\n",
            base.replace("--mem=8G", "--mem=8G --account=zz"),
            base.replace("#SBATCH --account=a1\n", "#SBATCH --account=a1\n#SBATCH --qos=high\n"),
        ):
            why = self.reset_check(base, bad)
            self.assertIn("Leave this item for a user session", why or "", bad)
        self.assertIn("under /fake/project/logs/run/sbatch/", self.reset_check(base, ok, "/tmp/x.sh"))
        self.assertIn("under", self.reset_check(base, ok, "/fake/project/logs/run/sbatch/../../x.sh"))

    def test_reset_is_refused_when_the_previous_sbatch_cannot_be_read(self):
        d, sw = self.real_ssh_sweep("sec4")
        with mock.patch.object(slurm, "run_remote", return_value=(255, "", "no route")):
            why = slurm.sbatch_reset_refusal(sw, "e1", "/fake/project/logs/run/sbatch/x.sh")
        self.assertIn("could not read", why)

    def test_edit_reset_verb_runs_the_check_only_under_the_marker(self):
        d = self.mirror("sec5")
        seen = []
        with mock.patch.object(slurm, "sbatch_reset_refusal", lambda sw, i, p: seen.append((i, p)) or "differs"):
            rc, text = self.run_cli(["edit", "reset", "--sweep-dir", d, "--id", "e1", "--sbatch", "/x/y.sh"], "1")
        self.assertEqual((2, [("e1", "/x/y.sh")]), (rc, seen))
        self.assertIn("rx.py edit reset: differs", text)

    def test_marker_bound_to_a_sweep_dir_refuses_another_sweep_dir(self):
        d, other = self.mirror("sec6"), self.mirror("sec7")
        rc, text = self.run_cli(["status", "--sweep-dir", other], os.path.realpath(d))
        self.assertEqual(2, rc)
        self.assertIn("works on its own sweep only", text)
        rc, text = self.run_cli(["status", "--sweep-dir", d], os.path.realpath(d))
        self.assertNotIn("own sweep only", text)
        rc, text = self.run_cli(["status", "--sweep-dir", other], "1")
        self.assertNotIn("own sweep only", text, "a bare marker binds nothing")

    def test_register_and_watchdog_install_are_refused_under_the_marker(self):
        d = os.path.join(self.tmp.name, "reg")
        rc, text = self.run_cli(
            [
                "register",
                "--sweep-dir",
                d,
                "--name",
                "n",
                "--cluster",
                "caldera",
                "--remote-project-root",
                "/p",
                "--remote-log-dir",
                "/p/l",
            ],
            "1",
        )
        self.assertEqual((2, cli.HEADLESS_REGISTER_VERB_REFUSAL + "\n", False), (rc, text, os.path.exists(d)))
        rc, text = self.run_cli(["watchdog-install"], "1")
        self.assertEqual((2, cli.HEADLESS_WATCHDOG_REFUSAL + "\n"), (rc, text))
        rc, text = self.run_cli(["watchdog-install", "--print"], "1")
        self.assertEqual((0, True), (rc, "survey" in text))

    def test_remote_tail_and_fetch_path_checks(self):
        d = self.mirror("sec8")
        since = len(self.ssh_calls())
        for marker in (None, "1"):
            rc, text = self.run_cli(["remote", "--sweep-dir", d, "tail", "--path=-n"], marker)
            self.assertEqual((1, True), (rc, "starts with '-'" in text), marker)
        self.assertEqual([], self.ssh_calls()[since:])
        rc, text = self.run_cli(["remote", "--sweep-dir", d, "tail", "--path", "/etc/passwd"], "1")
        self.assertEqual((1, True), (rc, "outside both" in text))
        rc, text = self.run_cli(
            ["remote", "--sweep-dir", d, "tail", "--path", "/fake/project/logs/run/../../../etc/passwd"], "1"
        )
        self.assertEqual((1, True), (rc, "outside both" in text))
        self.assertEqual([], self.ssh_calls()[since:])
        rc, text = self.run_cli(["remote", "--sweep-dir", d, "tail", "--path", "/fake/project/logs/run/a.log", "-n", "3"], "1")
        self.assertEqual(0, rc, text)
        self.assertEqual(["tail -n 3 -- /fake/project/logs/run/a.log"], self.ssh_calls()[since:])
        for bad in ("/fake/project/a b", "/fake/project/a;rm", "/fake/project/$(x)", "-e/x"):
            rc, text = self.run_cli(["fetch", "--sweep-dir", d, "--what", "path", f"--path={bad}"])
            self.assertEqual(1, rc, bad)
        rc, text = self.run_cli(["fetch", "--sweep-dir", d, "--what", "path", "--path", "/etc/passwd"], "1")
        self.assertEqual((1, True), (rc, "outside both" in text))


if __name__ == "__main__":
    unittest.main()
