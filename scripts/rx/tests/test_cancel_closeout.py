"""`rx.py stop --cancel`'s record and last line, and `rx.py stop --close-out` (Cancel Mode's close-out as one command).

Two transports. `CloseOutStubTests` uses the stub (`support.STUB_SSH`): the remote answers are canned and every burst
is recorded, so the cases pin which bursts run and in which order. `CloseOutLocalClusterTests` runs every burst for
real through `bash -c` against a "cluster" in a temp dir: the real manifest_helper.py (and a copy without
`--expect-status`, as a sweep pushed before it existed holds), a fake slurm_tick.py and a fake `squeue` on PATH. Those
cases show what lands in the manifest, including when its status moves between the read and the edit.
"""

import json
import os
import shutil
import sys
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from rx import cli, common, outbox  # noqa: E402
from rx.backends import slurm  # noqa: E402
from rx.tests import support  # noqa: E402
from rx.tests.test_slurm_backend import quiet  # noqa: E402

QUEUED_GONE = {"id": "exp_1", "status": "queued", "slurm_array_jobid": "900123", "slurm_array_taskid": 1}
CRASHED = {"id": "exp_2", "status": "crashed", "slurm_array_jobid": "900123", "slurm_array_taskid": 2}
DONE = {"id": "exp_3", "status": "completed", "slurm_array_jobid": "900123", "slurm_array_taskid": 3}
CANCELLED = {"id": "exp_4", "status": "cancelled", "slurm_array_jobid": "900123", "slurm_array_taskid": 4}


def last_line(text: str) -> str:
    return text.rstrip("\n").splitlines()[-1]


def record_cancel(sweep_dir: str, age_s: float) -> None:
    """The `cancel` event `stop --cancel` writes, aged `age_s` seconds."""
    line = {"ts": time.time() - age_s, "kind": "cancel", "exp": None, "detail": f"{cli.CANCEL_RAN} finalizing_tick=landed"}
    with open(os.path.join(sweep_dir, "events.jsonl"), "a") as f:
        f.write(json.dumps(line) + "\n")


class CloseOutStubTests(support.SlurmCase):
    def setUp(self):
        super().setUp()
        self.tick(support.tick_line("ok", x=2) + "\n")
        self.squeue("")

    def squeue(self, text: str) -> None:
        support.write_atomic(os.path.join(self.ctl, "squeue_out.txt"), text)

    def remote_manifest(self, *entries) -> None:
        support.write_atomic(os.path.join(self.ctl, "manifest_out.json"), json.dumps({"experiments": list(entries)}))

    def cancelled_mirror(self, name: str = "co", age_s: float = 120) -> str:
        d = self.mirror(name, state={"sweep_status": "stopped"})
        record_cancel(d, age_s)
        return d

    def close_out(self, d: str, *extra: str):
        since = len(self.ssh_calls())
        rc, text = quiet(cli.main, ["stop", "--sweep-dir", d, "--close-out", *extra])
        return rc, text, self.ssh_calls()[since:]

    # -- stop --cancel: the record and the last line

    def test_cancel_records_itself_and_names_the_close_out(self):
        d = self.mirror("cx")
        self.remote_manifest(QUEUED_GONE, {"id": "exp_9", "status": "pending"})
        rc, text = quiet(cli.main, ["stop", "--sweep-dir", d, "--cancel"])
        self.assertEqual(0, rc, text)
        self.assertTrue(last_line(text).startswith("CANCEL finalizing_tick=landed next="), text)
        self.assertIn(f"rx.py stop --sweep-dir {d} --close-out", last_line(text))
        recorded = self.events(d, "cancel")
        self.assertEqual(1, len(recorded))
        self.assertTrue(recorded[0]["detail"].startswith(cli.CANCEL_RAN), recorded)
        # a finalizing tick that saw crashed entries says `attention` and exits 10: it landed
        self.tick(support.tick_line("attention", c=1) + "\n", 10)
        rc, text = quiet(cli.main, ["stop", "--sweep-dir", d, "--cancel"])
        self.assertEqual(0, rc, text)
        self.assertTrue(last_line(text).startswith("CANCEL finalizing_tick=landed next="), text)
        # the finalizing tick did not land: no TICK line, or a non-zero exit -> re-run the cancel, exit 1
        for out, tick_rc in (("", 0), (support.tick_line("ok") + "\n", 255)):
            self.tick(out, tick_rc)
            rc, text = quiet(cli.main, ["stop", "--sweep-dir", d, "--cancel"])
            self.assertEqual(1, rc, text)
            self.assertTrue(last_line(text).startswith(f"CANCEL finalizing_tick=missing rc={tick_rc} next="), text)
            self.assertIn("--cancel` again", last_line(text))

    def test_cancel_that_never_reached_the_cluster_records_nothing(self):
        d = self.mirror("cx2", ssh_base=["bash", support.stub_ssh(self.ctl, down=True)])
        rc, text = quiet(cli.main, ["stop", "--sweep-dir", d, "--cancel"])
        self.assertEqual(1, rc, text)
        self.assertEqual([], self.events(d, "cancel"))
        rc, text, calls = self.close_out(d)
        self.assertEqual(2, rc, text)
        self.assertIn("no confirmed cancel is recorded", text)

    # -- the refusals

    def test_refusals_touch_nothing(self):
        d = self.cancelled_mirror()
        self.remote_manifest(CRASHED)
        for marker in ("RX_LOCAL_CHECKIN", "RX_SLURM_CHECKIN"):
            with mock.patch.dict(os.environ, {marker: "1"}):
                rc, text, calls = self.close_out(d)
            self.assertEqual((2, cli.HEADLESS_STOP_REFUSAL + "\n", []), (rc, text, calls), marker)
        rc, text = quiet(cli.main, ["stop", "--sweep-dir", d, "--close-out", "--cancel"])
        self.assertEqual(2, rc, text)
        rc, text = quiet(cli.main, ["stop", "--sweep-dir", d, "--no-wait"])
        self.assertEqual(2, rc, text)
        # a live supervisor: this process's own heartbeat
        support.write_json(
            os.path.join(d, "heartbeat"),
            {"ts": time.time(), "pid": os.getpid(), "start_ticks": common.proc_start_ticks(os.getpid()), "pass": 1},
        )
        rc, text, calls = self.close_out(d)
        self.assertEqual((2, []), (rc, calls), text)
        self.assertIn("is alive", text)
        os.remove(os.path.join(d, "heartbeat"))
        # a sweep that was only stopped: no cancel record
        plain = self.mirror("plain", state={"sweep_status": "stopped"})
        rc, text, calls = self.close_out(plain)
        self.assertEqual((2, []), (rc, calls), text)
        self.assertIn("no confirmed cancel is recorded", text)
        # a supervisor started after the cancel: the record no longer licenses a close-out
        common.event(d, "supervisor", "started pid=4242 interval=300s")
        rc, text, calls = self.close_out(d)
        self.assertEqual((2, []), (rc, calls), text)
        self.assertIn("started after this sweep's last cancel", text)
        local_dir = self.sweep([support.entry("e1", "x.log", "t", "true", status="completed")], name="localco")
        rc, text = quiet(cli.main, ["stop", "--sweep-dir", local_dir, "--close-out"])
        self.assertEqual(2, rc, text)
        self.assertEqual([], self.helper_calls())
        record_cancel(d, 120)  # a new cancel after that restart licenses it again
        rc, text, calls = self.close_out(d)
        self.assertEqual((0, 1), (rc, len(self.helper_calls())), text)

    def test_wait_for_sacct_then_no_wait(self):
        d = self.cancelled_mirror(age_s=10)
        self.remote_manifest(CRASHED)
        rc, text, calls = self.close_out(d)
        self.assertEqual((3, []), (rc, calls), text)
        self.assertRegex(last_line(text), r"^CLOSEOUT verdict=wait seconds=(49|50) — ")
        rc, text, calls = self.close_out(d, "--no-wait")
        self.assertEqual(0, rc, text)
        self.assertEqual(1, len(self.helper_calls()))

    # -- the verdicts

    def test_clean(self):
        d = self.cancelled_mirror()
        self.remote_manifest(DONE, CANCELLED)
        self.squeue("777001_3 someone_elses RUNNING\n555 other PENDING\n")  # not this sweep's jobs
        rc, text, calls = self.close_out(d)
        self.assertEqual(0, rc, text)
        self.assertEqual(
            "CLOSEOUT verdict=clean listed=0 pending=0 open= escalated= failed= stray= — " + cli.CLOSEOUT_HINT["clean"],
            last_line(text),
        )
        self.assertIn(support.tick_line("ok", x=2), text, "the tick's lines are printed")
        kinds = ["tick" if "slurm_tick.py" in c else "squeue" if "squeue" in c else "cat" if "cat " in c else c for c in calls]
        self.assertEqual(["tick", "cat", "squeue"], kinds)
        self.assertIn("--no-submit", calls[0])
        self.assertNotIn("--cancel-pending", calls[0])
        self.assertFalse(any("cancel.sh" in c or "scancel" in c for c in calls), "the close-out never scancels")
        self.assertEqual([], self.helper_calls())
        self.assertTrue(self.events(d, "cancel")[-1]["detail"].startswith("close-out verdict=clean"))

    def test_job_still_listed_is_never_edited(self):
        d = self.cancelled_mirror()
        held = {"id": "exp_5", "status": "queued", "slurm_array_jobid": "900123", "slurm_array_taskid": 5}
        self.remote_manifest(held, CRASHED, DONE)
        self.squeue("900123_[5-7%2] sweep PENDING\n")  # squeue folds pending array tasks into one line
        rc, text, _calls = self.close_out(d)
        self.assertEqual(1, rc, text)
        self.assertIn("LISTED=900123_[5-7%2] sweep PENDING", text)
        self.assertRegex(last_line(text), r"^CLOSEOUT verdict=rerun-cancel listed=1 pending=0 open= escalated= failed=exp_2 ")
        self.assertFalse(any("--id exp_5 " in c for c in self.helper_calls()), self.helper_calls())

    def test_listed_job_of_a_crashed_entry_is_stray(self):
        d = self.cancelled_mirror()
        self.remote_manifest(CRASHED, DONE)
        self.squeue("900123_2 sweep RUNNING\n")
        rc, text, _calls = self.close_out(d)
        self.assertEqual(1, rc, text)
        self.assertRegex(last_line(text), r"^CLOSEOUT verdict=stray-jobs listed=1 .* failed= stray=900123_2 — ")
        self.assertEqual([], self.helper_calls(), "a crashed entry whose job is listed is not failed")

    def test_pending_entry_means_rerun_cancel(self):
        d = self.cancelled_mirror()
        self.remote_manifest({"id": "exp_6", "status": "pending"}, DONE)
        rc, text, _calls = self.close_out(d)
        self.assertEqual(1, rc, text)
        self.assertRegex(last_line(text), r"^CLOSEOUT verdict=rerun-cancel listed=0 pending=1 open= escalated= failed= ")
        self.assertEqual([], self.helper_calls())

    def test_queued_gone_is_escalated_and_crashed_is_failed(self):
        d = self.cancelled_mirror()
        self.remote_manifest(QUEUED_GONE, CRASHED, DONE)
        self.tick(support.tick_line("attention", q=1, c=1, d=1) + "\n", 10)  # a crashed entry: attention, exit 10
        sw = slurm.load(d)
        outbox.park(sw, outbox.Flag("crashed", key="crashed-exp_2-a1", reason="failed", excerpt="x", experiment_id="exp_2"))
        rc, text, _calls = self.close_out(d)
        self.assertEqual(0, rc, text)
        calls = self.helper_calls()
        self.assertEqual(2, len(calls), calls)
        escalate, fail = calls
        for want in ("manifest_helper.py escalate --manifest", "--id exp_1 ", "--note 'cancelled by user'"):
            self.assertIn(want, escalate)
        self.assertTrue(escalate.endswith(" --expect-status queued"), escalate)
        for want in ("manifest_helper.py fail --manifest", "--id exp_2 ", "--note 'sweep cancelled'"):
            self.assertIn(want, fail)
        self.assertTrue(fail.endswith(" --expect-status crashed"), fail)
        self.assertIn('EDIT escalate id=exp_1 by=user applied jobid=900123_1 fix="cancelled by user"', text)
        self.assertIn('EDIT fail id=exp_2 by=user applied jobid=900123_2 fix="sweep cancelled"', text)
        self.assertIn("resolved crashed-exp_2-a1 by=user", text)
        self.assertNotIn("crashed-exp_2-a1", self.open_keys(d))
        self.assertRegex(last_line(text), r"^CLOSEOUT verdict=clean listed=0 pending=0 open= escalated=exp_1 failed=exp_2 ")

    def test_status_moved_since_the_read_is_left_alone(self):
        d = self.cancelled_mirror()
        self.remote_manifest(QUEUED_GONE, CRASHED)
        os.makedirs(os.path.join(self.ctl, "helper_by_id"))
        support.write_atomic(
            os.path.join(self.ctl, "helper_by_id", "exp_1"), "REASON=status is cancelled, not queued\nRESULT=refused\n"
        )
        support.write_atomic(
            os.path.join(self.ctl, "helper_by_id", "exp_2"), "REASON=status is pending, not crashed\nRESULT=refused\n"
        )
        rc, text, _calls = self.close_out(d)
        self.assertEqual(1, rc, text)
        self.assertIn("EDIT escalate id=exp_1 by=user skipped", text)
        self.assertIn("status is now cancelled, not queued", text)
        self.assertIn("EDIT fail id=exp_2 by=user skipped", text)
        # cancelled is terminal; a reset back to pending (a check-in in flight) needs the cancel again
        self.assertRegex(last_line(text), r"^CLOSEOUT verdict=rerun-cancel listed=0 pending=1 open= escalated= failed= ")

    def test_running_entry_awaiting_sacct_is_open(self):
        d = self.cancelled_mirror()
        self.remote_manifest({"id": "exp_7", "status": "running", "slurm_jobid": "900200"}, DONE)
        rc, text, _calls = self.close_out(d)
        self.assertEqual(3, rc, text)
        self.assertRegex(last_line(text), r"^CLOSEOUT verdict=retry listed=0 pending=0 open=exp_7 escalated= failed= ")
        self.assertEqual([], self.helper_calls())

    def test_transport_failure_changes_nothing(self):
        d = self.cancelled_mirror()
        self.remote_manifest(QUEUED_GONE, CRASHED)
        # the link is down from the first burst
        down = self.mirror("down", ssh_base=["bash", support.stub_ssh(self.ctl, down=True)])
        record_cancel(down, 120)
        rc, text, _calls = self.close_out(down)
        self.assertEqual(3, rc, text)
        self.assertTrue(last_line(text).startswith("CLOSEOUT verdict=retry reason=transport — "), text)
        self.assertIn("TRANSPORT_ERROR=", text)
        # the squeue read fails
        support.write_atomic(os.path.join(self.ctl, "squeue_down"), "")
        rc, text, _calls = self.close_out(d)
        self.assertEqual(3, rc, text)
        self.assertTrue(last_line(text).startswith("CLOSEOUT verdict=retry reason=transport — "), text)
        self.assertEqual([], self.helper_calls(), "nothing is edited after a failed read")
        os.remove(os.path.join(self.ctl, "squeue_down"))
        # the link drops at the first edit: the second is not tried
        self.helper("", 255)
        rc, text, _calls = self.close_out(d)
        self.assertEqual(3, rc, text)
        self.assertEqual(1, len(self.helper_calls()))
        self.assertIn("EDIT escalate id=exp_1 by=user refused jobid=900123_1", text)
        self.assertIn("transport: nothing landed", text)
        self.assertRegex(last_line(text), r"^CLOSEOUT verdict=retry reason=transport listed=0 pending=0 open=exp_1,exp_2 ")
        # a busy tick lock and a failed tick are retries too
        for out, tick_rc, reason in (("", 75, "lock_busy"), ("TICK error inspect_unsupported\n", 1, "tick_failed")):
            self.tick(out, tick_rc)
            rc, text, calls = self.close_out(d)
            self.assertEqual(3, rc, text)
            self.assertTrue(last_line(text).startswith(f"CLOSEOUT verdict=retry reason={reason} — "), text)
            self.assertEqual(1, len(calls), "nothing past the tick")

    def test_twice(self):
        d = self.cancelled_mirror()
        self.remote_manifest(QUEUED_GONE, CRASHED, DONE)
        rc, text, _calls = self.close_out(d)
        self.assertEqual(0, rc, text)
        # what the two helper calls wrote on the cluster
        self.remote_manifest({**QUEUED_GONE, "status": "escalated"}, {**CRASHED, "status": "failed"}, DONE)
        rc, text, _calls = self.close_out(d)
        self.assertEqual(0, rc, text)
        self.assertEqual(2, len(self.helper_calls()), "the second run edits nothing")
        self.assertEqual(
            "CLOSEOUT verdict=clean listed=0 pending=0 open= escalated= failed= stray= — " + cli.CLOSEOUT_HINT["clean"],
            last_line(text),
        )


class CloseOutPlanTests(unittest.TestCase):
    def test_squeue_ids(self):
        self.assertEqual({1, 2, 3, 5, 9, 11}, slurm._task_set("[1-3,5,9-11:2%4]"))
        self.assertIsNone(slurm._task_set("[weird]"))
        manifest = {
            "experiments": [
                {"id": "a", "status": "queued", "slurm_array_jobid": "77", "slurm_array_taskid": 4},
                {"id": "b", "status": "queued", "slurm_jobid": "88"},
                {"id": "c", "status": "queued", "slurm_array_jobid": "77", "slurm_array_taskid": 9},
                {"id": "d", "status": "crashed", "slurm_array_jobid": "77", "slurm_array_taskid": 1},
            ]
        }
        plan = slurm.closeout_plan(manifest, "77_[weird] x PENDING\n")  # an unparseable range holds the whole array
        self.assertEqual((["a", "c", "d"], ["b"]), (plan.held, [e[0] for e in plan.edits]))
        plan = slurm.closeout_plan(manifest, "77_[3-5] x PENDING\n88 y RUNNING\n")
        self.assertEqual((["a", "b"], ["c", "d"], []), (plan.held, [e[0] for e in plan.edits], plan.stray))
        # an older attempt's job still listed belongs to the sweep, and holds its entry
        manifest["experiments"][1]["attempts"] = [{"slurm_jobid": "66"}, {"slurm_jobid": "88"}]
        plan = slurm.closeout_plan(manifest, "66 old RUNNING\n")
        self.assertEqual((["66 old RUNNING"], ["66"]), (plan.listed, plan.stray))


class CloseOutLocalClusterTests(support.SlurmCase):
    """Every burst runs for real through `bash -c` against a cluster in a temp dir."""

    def setUp(self):
        super().setUp()
        self.project = os.path.join(self.tmp.name, "cluster", "project")
        self.log_dir = os.path.join(self.project, "logs", "run")
        self.runner = os.path.join(self.log_dir, "runner", "scripts")
        os.makedirs(self.runner)
        shutil.copy(os.path.join(slurm.SCRIPTS_DIR, "manifest_helper.py"), self.runner)
        with open(os.path.join(self.runner, "slurm_tick.py"), "w") as f:
            f.write(  # a crashed entry: `attention`, exit 10, as slurm_tick.py answers
                "import sys\nprint('TICK attention pending=0 queued=1 running=0 crashed=1 completed=1 failed=0 "
                "escalated=0 cancelled=0')\nsys.exit(10)\n"
            )
        self.bin = os.path.join(self.tmp.name, "bin")
        os.makedirs(self.bin)
        self.fake_squeue("")
        env = mock.patch.dict(os.environ, {"PATH": f"{self.bin}{os.pathsep}{os.environ.get('PATH', '')}"})
        env.start()
        self.addCleanup(env.stop)
        self.manifest = os.path.join(self.log_dir, "manifest.json")
        common.atomic_write_json(self.manifest, {"experiments": [QUEUED_GONE, CRASHED, DONE]})
        self.d = self.mirror(
            "lc",
            state={"sweep_status": "stopped"},
            ssh_base=["bash", "-c"],
            remote_project_root=self.project,
            remote_log_dir=self.log_dir,
        )
        record_cancel(self.d, 120)

    def fake_squeue(self, body: str) -> None:
        path = os.path.join(self.bin, "squeue")
        with open(path, "w") as f:
            f.write("#!/usr/bin/env bash\n" + body + "\n")
        os.chmod(path, 0o755)

    def old_helper(self) -> None:
        """The runner's helper as a sweep pushed before `--expect-status` holds it: the flag is unknown to it."""
        path = os.path.join(self.runner, "manifest_helper.py")
        with open(path) as f:
            src = f.read()
        with open(path, "w") as f:
            f.write(src.replace("--expect-status", "--not-in-this-copy"))

    def statuses(self) -> dict:
        return {e["id"]: e["status"] for e in support.read_json(self.manifest)["experiments"]}

    def fix_log(self) -> list:
        path = os.path.join(self.log_dir, "fix_log.json")
        return support.read_json(path) if os.path.isfile(path) else []

    def test_close_out_lands_and_a_second_run_changes_nothing(self):
        rc, text = quiet(cli.main, ["stop", "--sweep-dir", self.d, "--close-out"])
        self.assertEqual(0, rc, text)
        self.assertEqual({"exp_1": "escalated", "exp_2": "failed", "exp_3": "completed"}, self.statuses())
        entries = {e["id"]: e for e in support.read_json(self.manifest)["experiments"]}
        self.assertEqual(("cancelled by user", "sweep cancelled"), (entries["exp_1"]["note"], entries["exp_2"]["note"]))
        self.assertEqual(["cancelled by user", "sweep cancelled"], [line["fix"] for line in self.fix_log()])
        rc, text = quiet(cli.main, ["stop", "--sweep-dir", self.d, "--close-out"])
        self.assertEqual(0, rc, text)
        self.assertNotIn("EDIT ", text)
        self.assertEqual(2, len(self.fix_log()), "the second run wrote nothing")

    def test_status_that_moves_between_the_read_and_the_edit_is_not_overwritten(self):
        """The fake squeue runs after the manifest fetch and before the edits: it is the other writer moving
        exp_1 to cancelled and exp_2 back to pending in that window."""
        mover = (
            "python3 - <<'EOF'\nimport json\np = " + json.dumps(self.manifest) + "\nm = json.load(open(p))\n"
            'for e in m["experiments"]:\n'
            '    e["status"] = {"exp_1": "cancelled", "exp_2": "pending"}.get(e["id"], e["status"])\n'
            "json.dump(m, open(p, 'w'))\nEOF"
        )
        self.fake_squeue(mover)
        rc, text = quiet(cli.main, ["stop", "--sweep-dir", self.d, "--close-out"])
        self.assertEqual(1, rc, text)
        self.assertEqual({"exp_1": "cancelled", "exp_2": "pending", "exp_3": "completed"}, self.statuses())
        self.assertEqual([], self.fix_log(), "no edit landed")
        self.assertIn("EDIT escalate id=exp_1 by=user skipped", text)
        self.assertIn("EDIT fail id=exp_2 by=user skipped", text)
        self.assertTrue(last_line(text).startswith("CLOSEOUT verdict=rerun-cancel listed=0 pending=1 "), text)

    def test_guarded_edit_applies_only_on_the_expected_status(self):
        sw = slurm.load(self.d)
        rc, _out, _err, result = slurm.guarded_status_edit(sw, "escalate", "exp_3", "cancelled by user", "queued")
        self.assertEqual((0, "refused", "status is completed, not queued"), (rc, result["RESULT"], result["REASON"]))
        rc, _out, _err, result = slurm.guarded_status_edit(sw, "escalate", "exp_1", "cancelled by user", "queued")
        self.assertEqual((0, "ok"), (rc, result["RESULT"]))
        self.assertEqual({"exp_1": "escalated", "exp_2": "crashed", "exp_3": "completed"}, self.statuses())

    def test_a_helper_from_before_expect_status_edits_nothing_and_names_the_push(self):
        """A sweep pushed before the helper knew `--expect-status`: the edit is refused by the helper's own
        argument check, nothing is overwritten, and the EDIT line says how the current helper gets there."""
        self.old_helper()
        rc, text = quiet(cli.main, ["stop", "--sweep-dir", self.d, "--close-out"])
        self.assertEqual(3, rc, text)
        self.assertEqual({"exp_1": "queued", "exp_2": "crashed", "exp_3": "completed"}, self.statuses())
        self.assertEqual([], self.fix_log(), "no edit landed")
        self.assertIn("EDIT escalate id=exp_1 by=user refused", text)
        self.assertIn(f"`rx.py push --sweep-dir {self.d}` brings the current one", text)
        self.assertTrue(last_line(text).startswith("CLOSEOUT verdict=retry "), text)


if __name__ == "__main__":
    unittest.main()
