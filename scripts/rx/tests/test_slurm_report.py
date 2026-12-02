"""rx/slurm_report.py — the SLURM `done` report rendered from data — and the two callers that gather its inputs:
`slurm.report_skeleton` (the supervisor's `done` pass) and `rx.py report` (a user session, a check-in).

Each fill rule of the slurm-experiments skill's `resources/report.md` has a case with a hand-computed expected value,
the edge cases the rules name included. The backend and CLI cases reach no cluster: the transport is
`support.STUB_SSH`, whose `cat manifest.json` / `cat fix_log.json` / `quota.sh` answers the case seeds.
"""

import contextlib
import io
import json
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from rx import cli, common, slurm_report  # noqa: E402
from rx.backends import slurm  # noqa: E402
from rx.tests import support  # noqa: E402

R = slurm_report
TZ = "+01:00"
SBATCH_GPU2 = (
    "#!/bin/bash\n#SBATCH --job-name=x\n#SBATCH --gres=gpu:2\n#SBATCH --partition=gpu\n#SBATCH --qos=normal\nsrun x\n"
)


def ts(clock: str, day: int = 1, month: int = 11) -> str:
    return f"2026-{month:02d}-{day:02d}T{clock}{TZ}"


def attempt(sub: str | None, start: str | None, end: str | None, jobid="900", **fields) -> dict:
    a = {"slurm_jobid": jobid, "submitted": sub and ts(sub), "started": start and ts(start), "ended": end and ts(end)}
    a.update(fields)
    return a


def entry(eid: str, attempts: list, status: str = "completed", **fields) -> dict:
    e = {
        "id": eid,
        "swept_values": {"seed": 0},
        "status": status,
        "submission_script_path": "/r/run/sbatch/batch1__attempt1.sh",
        "attempts": attempts,
    }
    e.update(fields)
    return e


def manifest(entries: list, **top) -> dict:
    m = {
        "experiment_name": "demo",
        "cluster": "mesa",
        "account": "p1",
        "launched_at": ts("10:00:00"),
        "git_hash": "abc1234",
        "git_dirty": False,
        "quota_snapshot_at_launch": 100,
        "sbatch_template_summary": {"time": "02:00:00", "billing_units_per_task_hour": None},
        "experiments": entries,
    }
    m.update(top)
    return m


def facts(**kw) -> R.Facts:
    base = {
        "sweep_name": "demo",
        "mirror": "/m",
        "remote_log_dir": "/r/run",
        "ssh_host": "melu",
        "quota_applicable": True,
        "sbatch": {"batch1__attempt1.sh": SBATCH_GPU2},
    }
    base.update(kw)
    return R.Facts(**base)


def lines_with(text: str, prefix: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith(prefix)]


class FormatTests(unittest.TestCase):
    def test_hms_is_days_dash_clock(self):
        self.assertEqual("01:02:05", R.hms(3725))
        self.assertEqual("1-01:01:01", R.hms(90061))
        self.assertEqual("not recorded", R.hms(None))

    def test_hms_to_hours_reads_slurm_time_like_the_tick(self):
        # a 2-part --time is MM:SS and a bare integer minutes (slurm_tick.hms_to_hours)
        self.assertEqual(
            (0.5, 26.0, 1.5, 2.5, None), tuple(R.hms_to_hours(t) for t in ("30:00", "1-02:00:00", "90", "02:30:00", "x"))
        )

    def test_parse_quota(self):
        closing = R.parse_quota(
            "CLUSTER=mesa\nQUOTA_APPLICABLE=1\nUSED_NODE_HOURS=160.5\nREMAINING_NODE_HOURS=339.5\nVERDICT=ok\n"
        )
        self.assertEqual((True, 160.5, 339.5), (closing.applicable, closing.used, closing.remaining))
        blank = R.parse_quota("QUOTA_APPLICABLE=1\nUSED_NODE_HOURS=\nREMAINING_NODE_HOURS=\nNOTE=myquota not on PATH\n")
        self.assertEqual((None, None, "myquota not on PATH"), (blank.used, blank.remaining, blank.note))
        with self.assertRaises(ValueError):
            R.parse_quota("Permission denied (publickey)")

    def test_unfinished_names_the_entries_a_report_waits_for(self):
        m = manifest([entry("a", []), entry("b", [], status="crashed"), entry("c", [], status="running"), {"id": "d"}])
        self.assertEqual(["b", "c", "d"], R.unfinished(m), "an entry without a status is pending")


class TimingTests(unittest.TestCase):
    def two_attempts(self, **fields) -> dict:
        return entry(
            "exp_001",
            [
                attempt("10:00:00", "10:05:00", "10:35:00", jobid="100", slurm_array_jobid="100", slurm_array_taskid=0),
                attempt("11:00:00", "11:10:00", "12:10:30", jobid="200", state_at_close="COMPLETED", exit_code="0:0"),
            ],
            runtime_min=60.5,
            finished=ts("12:10:30"),
            node="n7",
            **fields,
        )

    def test_row_uses_the_final_attempt_and_runtime_min(self):
        text = R.render(manifest([self.two_attempts()]), [], facts())
        # Queue = 11:10 - 11:00; Run = runtime_min 60.5 min; Total = 12:10:30 - 11:00
        self.assertIn("| 1 | 200 | COMPLETED | 00:10:00 | 01:00:30 | 01:10:30 | 0 | n7 | 0:0 |", text)
        self.assertIn("| 1 | exp_001 | seed=0 | 00:10:00 → 01:00:30 | n7 | completed |", text)

    def test_aggregates_add_every_attempt_span(self):
        text = R.render(manifest([self.two_attempts()]), [], facts())
        # queue 5 min + 10 min; run 30 min + 60.5 min; total 35 min + 70.5 min
        self.assertEqual(["- Aggregate wall (queued): 00:15:00"], lines_with(text, "- Aggregate wall (queued)"))
        self.assertEqual(["- Aggregate wall (running): 01:30:30"], lines_with(text, "- Aggregate wall (running)"))
        self.assertEqual(["- Aggregate wall (total): 01:45:30"], lines_with(text, "- Aggregate wall (total)"))

    def test_entry_with_restarts_uses_runtime_total_min(self):
        e = self.two_attempts(restarts=2, runtime_total_min=95.0)
        text = R.render(manifest([e]), [], facts())
        self.assertIn("| 1 | 200 | COMPLETED | 00:10:00 | 01:35:00 | 01:10:30 | 2 | n7 | 0:0 |", text)
        e.pop("runtime_total_min")
        text = R.render(manifest([e]), [], facts())
        self.assertIn("| 00:10:00 | not recorded | 01:10:30 | 2 |", text, "restarts but no runtime_total_min: no stand-in")

    def test_attempt_lacking_started_or_ended_is_k_of_n(self):
        cancelled = entry("exp_002", [attempt("10:00:00", None, "10:20:00", jobid="300")], status="cancelled")
        text = R.render(manifest([self.two_attempts(), cancelled]), [], facts())
        self.assertEqual(
            ["- Aggregate wall (queued): 00:15:00 (2 of 3 attempts recorded)"], lines_with(text, "- Aggregate wall (queued)")
        )
        self.assertIn("| 2 | 300 | not recorded | not recorded | not recorded | 00:20:00 | 0 |", text)

    def test_never_submitted_entry_and_attempts_without_jobid(self):
        # a submit_failed attempt (no slurm_jobid) is no SLURM attempt: no row timings, not in N
        e = entry(
            "exp_003",
            [{"status": "crashed", "error_type": "submit_failed", "submitted": ts("10:00:00"), "ended": ts("10:00:00")}],
            status="failed",
        )
        text = R.render(manifest([self.two_attempts(), e]), [], facts())
        self.assertIn("| 2 | none (never submitted) | — | — | — | — | 0 | not recorded | — |", text)
        self.assertEqual(["- Aggregate wall (queued): 00:15:00"], lines_with(text, "- Aggregate wall (queued)"))

    def test_stale_runtime_of_an_earlier_attempt_is_not_the_final_run(self):
        # the final attempt never started (cancelled before start): runtime_min belongs to attempt 1's job
        e = entry(
            "exp_004",
            [attempt("10:00:00", "10:05:00", "10:35:00", jobid="100"), attempt("11:00:00", None, "11:30:00", jobid="200")],
            status="cancelled",
            runtime_min=30,
        )
        text = R.render(manifest([e]), [], facts())
        self.assertIn("| 1 | 200 | not recorded | not recorded | not recorded | 00:30:00 | 0 |", text)

    def test_finished_total_wall_and_extremes(self):
        quick = entry("exp_009", [attempt("10:00:00", "10:00:30", "10:10:30")], runtime_min=10, finished=ts("10:10:30"))
        text = R.render(manifest([self.two_attempts(), quick]), [], facts())
        self.assertIn(f"- **Finished:** {ts('12:10:30')}", text)
        self.assertIn("- **Total wall time:** 02:10:30", text, "max finished - launched_at")
        self.assertIn("- Slowest task: exp_001 (01:00:30). Fastest: exp_009 (00:10:00).", text)
        self.assertIn("- Array job IDs: 100", text)
        self.assertIn("- Tasks: 2 total; 2 completed, 0 failed, 0 escalated, 0 cancelled.", text)

    def test_header_partition_qos_from_the_sbatch(self):
        text = R.render(manifest([self.two_attempts()]), [], facts())
        self.assertIn("- **Cluster / account:** mesa / p1 · partition gpu · QoS normal", text)
        text = R.render(manifest([self.two_attempts()], partition="cpu"), [], facts(sbatch={}))
        self.assertIn("- **Cluster / account:** mesa / p1 · partition cpu", text, "no sbatch readable: the manifest's")


class ComputeTests(unittest.TestCase):
    def gpu_line(self, text: str) -> str:
        return lines_with(text, "- GPU-hours:")[0]

    def test_gpu_hours_sum_attempts_times_gres(self):
        e = entry(
            "exp_001",
            [
                attempt("10:00:00", "10:00:00", "10:30:00", jobid="100"),
                attempt("11:00:00", "11:00:00", "12:00:00", jobid="200"),
            ],
            runtime_min=60,
            runtime_total_min=90,
        )
        # (0.5 h span of attempt 1 + 1.5 h runtime_total_min of the current job) x gpu:2 = 4.00; estimate 1 x 2 h x 2
        self.assertEqual(
            "- GPU-hours: 4.00 GPU-h used (estimate 4.00 GPU-h at full walltime)",
            self.gpu_line(R.render(manifest([e]), [], facts())),
        )
        # a Tier-1 fix staged attempt 2 with gpu:4: 0.5 x 2 + 1.5 x 4 = 7.00; the estimate keeps the launch file
        staged = facts(
            sbatch={"batch1__attempt1.sh": SBATCH_GPU2, "exp_001__attempt2.sh": "#!/bin/bash\n#SBATCH --gres=gpu:a100:4\n"}
        )
        self.assertEqual(
            "- GPU-hours: 7.00 GPU-h used (estimate 4.00 GPU-h at full walltime)",
            self.gpu_line(R.render(manifest([e]), [], staged)),
        )

    def test_gpu_hours_k_of_n(self):
        e = entry(
            "exp_001",
            [attempt("10:00:00", None, "10:30:00", jobid="100"), attempt("11:00:00", "11:00:00", "12:00:00", jobid="200")],
            runtime_min=60,
        )
        self.assertEqual(
            "- GPU-hours: 2.00 GPU-h (1 of 2 attempts recorded) used (estimate 4.00 GPU-h at full walltime)",
            self.gpu_line(R.render(manifest([e]), [], facts())),
        )

    def test_whole_node_job_holds_every_gpu_on_its_nodes(self):
        e = entry("exp_001", [attempt("10:00:00", "10:00:00", "10:30:00")], runtime_min=30)
        exclusive = facts(node_exclusive=True, gpus_per_node=4)
        # gpu:2 requested, but the node is the job's: 0.5 h x 4 GPUs; estimate 2 h x 4
        self.assertEqual(
            "- GPU-hours: 2.00 GPU-h used (estimate 8.00 GPU-h at full walltime)",
            self.gpu_line(R.render(manifest([e]), [], exclusive)),
        )
        self.assertEqual(8, R.gpus_held("#SBATCH --nodes=2\n#SBATCH --gres=gpu:1\n", True, 4))
        self.assertIsNone(R.gpus_held(SBATCH_GPU2, True, None), "per-node count unknown: no guess")

    def test_gres_parsing_header_only(self):
        self.assertEqual(1, R.gpus_held("#!/bin/bash\n#SBATCH --gres=gpu\n", False, None))
        self.assertEqual(3, R.gpus_held("#SBATCH --gpus=h100:3\n", False, None))
        self.assertEqual(0, R.gpus_held("#!/bin/bash\nsrun x\n#SBATCH --gres=gpu:4\n", False, None), "past the first command")

    def budget(self, closing, entries=None, **top) -> list[str]:
        e = entries or [
            entry("a", [attempt("10:00:00", "10:00:00", "11:00:00")], runtime_min=60, finished=ts("11:00:00")),
            entry("b", [attempt("10:00:00", "10:00:00", "11:00:00")], runtime_min=60, finished=ts("11:00:00")),
        ]
        text = R.render(manifest(e, **top), [], facts(), closing)
        return lines_with(text, "- Budget") + lines_with(text, "- Left after")

    def read(self, used=160.0, remaining=340.0, at="14:00:00", day=1, month=11) -> R.Closing:
        return R.Closing(True, used, remaining, read_at=R.parse_ts(ts(at, day, month)))

    def test_budget_shares_from_the_closing_read(self):
        # grant 160 + 340 = 500; left at launch 500 - 100 = 400; estimate 2 tasks x 2 h x 3.0 = 12 -> 3.0 %;
        # actual (160 - 100) / 400 = 15.0 %; left 340 / 500 = 68.0 %
        self.assertEqual(
            [
                "- Budget share: 15.0% of what p1 had left at launch (estimate 3.0%)",
                "- Left after this sweep: 68.0% of the grant  (closing quota.sh read)",
            ],
            self.budget(self.read(), sbatch_template_summary={"time": "02:00:00", "billing_units_per_task_hour": 3}),
        )

    def test_budget_share_labeled_approximate(self):
        within = self.budget(self.read(at="11:30:00"))[0]
        self.assertTrue(within.endswith(" — approximate: the closing read came within 1 h of the last task"), within)
        month = self.budget(self.read(day=2, month=12))[0]
        self.assertTrue(month.endswith(" — approximate: a month boundary lies between the launch and the closing read"), month)

    def test_no_launch_snapshot(self):
        self.assertEqual(
            [
                "- Budget share: not computable (no launch snapshot) (estimate: not computable (no launch snapshot)); "
                "quota at launch: not recorded at launch",
                "- Left after this sweep: 68.0% of the grant  (closing quota.sh read)",
            ],
            self.budget(self.read(), quota_snapshot_at_launch=None),
        )

    def test_launch_snapshot_recorded_as_an_object(self):
        """A session that records quota.sh's whole reading, not just the number, still gets its budget share."""
        as_number = self.budget(self.read())
        as_object = self.budget(
            self.read(), quota_snapshot_at_launch={"used_node_hours": 100, "remaining_node_hours": 900, "at": "x"}
        )
        self.assertEqual(as_number, as_object)
        self.assertNotIn("no launch snapshot", as_object[0])

    def test_headless_and_unreadable_closing_reads(self):
        self.assertEqual(
            ["- Budget share: not read (headless check-in)", "- Left after this sweep: not read (headless check-in)"],
            self.budget(R.HEADLESS_REASON),
        )
        blank = R.Closing(True, None, None, note="myquota not on PATH")
        self.assertEqual(
            "- Left after this sweep: not read (the closing quota.sh read returned no USED/REMAINING: myquota not on PATH)",
            self.budget(blank)[1],
        )

    def test_unmetered_cluster(self):
        self.assertEqual(
            ["- Budget: n/a (no compute budget on caldera)"], self.budget(R.Closing(False, None, None), cluster="caldera")
        )
        text = R.render(manifest([], cluster="caldera"), [], facts(quota_applicable=False), R.HEADLESS_REASON)
        self.assertIn("- Budget: n/a (no compute budget on caldera)", text, "the YAML decides when nothing was read")

    def test_no_native_unit_printed(self):
        lines = self.budget(self.read())
        self.assertFalse(any(word in " ".join(lines) for word in ("node-h", "160", "340", "500")), lines)


class FixLogTests(unittest.TestCase):
    def entries(self) -> list:
        return [entry("exp_001", [attempt("10:00:00", "10:00:00", "11:00:00")], status="escalated")]

    def test_empty_and_missing_fix_log(self):
        text = R.render(manifest(self.entries()), [], facts())
        self.assertIn("## Fixes applied\n\nNone.\n", text)
        self.assertIn("- Retries applied: 0 — ", text)
        text = R.render(manifest(self.entries()), None, facts())
        wording = "not fetched (courier down-sync, alternate-modes.md Courier step 5)"
        self.assertIn(f"## Fixes applied\n\n{wording}\n", text, "a missing courier copy is never None.")
        self.assertIn(f"- Retries applied: {wording} — ", text)

    def test_retries_skip_status_edits_and_count_each_requeue_once(self):
        rows = [
            {"experiment_id": "exp_001", "tier": 1, "error_type": "oom", "fix": "--mem 32G -> 64G", "attempt": 2},
            # the supervisor's auto-requeue, as the cluster helper and the mirror's log_fix both record it
            {"experiment_id": "exp_001", "tier": 1, "error_type": "node_fail", "fix": R.AUTO_REQUEUE_FIX, "attempt": 3},
            {
                "experiment_id": "exp_001",
                "tier": 1,
                "error_type": "node_fail",
                "fix": R.AUTO_REQUEUE_FIX,
                "attempt": 2,
                "by": "tick",
            },
            {"experiment_id": "exp_001", "tier": "edit", "error_type": "escalate", "fix": "needs a bigger GPU", "attempt": 3},
        ]
        self.assertEqual(2, R.retries(rows))
        staged = facts(sbatch={"batch1__attempt1.sh": SBATCH_GPU2, "exp_001__attempt2.sh": SBATCH_GPU2})
        text = R.render(manifest(self.entries()), rows, staged)
        self.assertIn("- Retries applied: 2 — ", text)
        self.assertIn("| 1 | exp_001 | 1 → 2 | oom | --mem 32G -> 64G | `…/sbatch/exp_001__attempt2.sh` |", text)
        self.assertIn(f"| 2 | exp_001 | 2 → 3 | node_fail | {R.AUTO_REQUEUE_FIX} | — (same sbatch) |", text)
        self.assertIn("| 3 | exp_001 | 3 (status edit) | escalate | status edit: needs a bigger GPU | — (status edit) |", text)
        self.assertNotIn("| 4 |", text)

    def test_a_lone_mirror_requeue_row_stays(self):
        # the cluster copy did not come down (or predates the requeue): the mirror's row is the only record
        rows = [{"experiment_id": "exp_001", "error_type": "preempted", "fix": R.AUTO_REQUEUE_FIX, "attempt": 1, "by": "tick"}]
        text = R.render(manifest(self.entries()), rows, facts())
        self.assertIn(f"| 1 | exp_001 | 1 → 2 | preempted | {R.AUTO_REQUEUE_FIX} | — (same sbatch) |", text)
        self.assertEqual(1, R.retries(rows))

    def test_new_sbatch_not_in_the_mirror(self):
        rows = [{"experiment_id": "exp_001", "error_type": "timeout", "fix": "--time 4h", "attempt": 2}]
        text = R.render(manifest(self.entries()), rows, facts())
        self.assertIn("| 1 | exp_001 | 1 → 2 | timeout | --time 4h | not recorded |", text)


class GitNoteTests(unittest.TestCase):
    def note(self, attempts: list, **top) -> str:
        m = manifest([entry("exp_001", attempts)], **top)
        return R.git_note(m, R.experiments(m), "/r/run")

    def test_clean_at_git_hash_is_empty(self):
        self.assertEqual("", self.note([attempt("10:00:00", None, None, git_head="abc1234fff", git_dirty=False)]))

    def test_other_commit_or_dirty_checkout(self):
        self.assertEqual(
            " — ran at 0123456789ab from a clean checkout: exp_001 attempt 1",
            self.note([attempt("10:00:00", None, None, git_head="0123456789abcdef", git_dirty=False)]),
        )
        self.assertEqual(
            " — ran at abc1234 from a dirty checkout, diff `/r/run/code_state/abc_def.patch`: exp_001 attempt 2",
            self.note(
                [
                    attempt("10:00:00", None, None, git_head="abc1234fff", git_dirty=False),
                    attempt(
                        "11:00:00", None, None, git_head="abc1234fff", git_dirty=True, git_patch="code_state/abc_def.patch"
                    ),
                ]
            ),
        )

    def test_unrecorded_code_state_and_the_launch_fallback(self):
        self.assertEqual(
            " — code state not recorded: exp_001 attempt 1, exp_001 attempt 2",
            self.note(
                [
                    attempt("10:00:00", None, None, git_head="abc1234fff", git_dirty=None),
                    attempt("11:00:00", None, None, git_head="unreadable", git_dirty=False),
                ]
            ),
        )
        self.assertEqual(
            " — dirty at launch, diff not recorded: exp_001 attempt 1",
            self.note([attempt("10:00:00", None, None)], git_dirty=True),
        )
        self.assertEqual("", self.note([attempt("10:00:00", None, None)]), "no fields, clean launch: ran at git_hash")


class SlotTests(unittest.TestCase):
    def test_only_narrative_is_a_slot(self):
        done = entry("exp_001", [attempt("10:00:00", "10:00:00", "11:00:00")])
        text = R.render(manifest([done]), [], facts())
        self.assertEqual(1, text.count(common.SLOT_MARK), "the headline only — the footer must not read as a slot")
        self.assertIn("## Escalations\n\nNone.\n", text)

    def test_escalated_entry_diagnosed_or_not(self):
        e = entry(
            "exp_002",
            [attempt("10:00:00", "10:00:00", "11:00:00", error_type="oom")],
            status="escalated",
            log="/r/run/x.out",
            err="/r/run/x.err",
            note="oom twice",
        )
        text = R.render(manifest([e]), [], facts())
        self.assertIn("### exp_002 — escalated\n- Status: escalated   error_type: oom   note: oom twice\n", text)
        self.assertIn("- Cause: escalated, not yet diagnosed", text)
        self.assertIn("<!-- SLOT: evidence exp_002 — the last lines of one tail of `/r/run/x.err`", text)
        self.assertIn("`ssh melu 'tail -n 200 /r/run/x.err'`", text)
        text = R.render(manifest([e]), [], facts(diagnoses=frozenset({"exp_002"})))
        self.assertNotIn("not yet diagnosed", text)
        self.assertIn("<!-- SLOT: cause exp_002 — the cause in one line, from diagnosis_exp_002.md", text)
        self.assertEqual("slots", "slots" if common.SLOT_MARK in text else "written")


class FillBudgetTests(unittest.TestCase):
    def test_fills_only_the_not_read_budget_lines(self):
        existing = (
            "# Experiment report — demo\n\nThe headline a session wrote.\n\n"
            "- Budget share: not read (headless check-in)\n"
            "- Left after this sweep: not read (headless check-in)\n\nNarrative kept.\n"
        )
        rendered = "x\n- Budget share: 15.0% of what p1 had left at launch (estimate 3.0%)\n- Left after this sweep: 68.0% of the grant\n"
        text, replaced = R.fill_budget(existing, rendered)
        self.assertEqual(
            existing.replace(
                "- Budget share: not read (headless check-in)",
                "- Budget share: 15.0% of what p1 had left at launch (estimate 3.0%)",
            ).replace("- Left after this sweep: not read (headless check-in)", "- Left after this sweep: 68.0% of the grant"),
            text,
        )
        self.assertEqual(2, len(replaced))

    def test_a_filled_or_unfillable_line_is_left_alone(self):
        existing = (
            "- Budget share: not computable (no launch snapshot)\n- Left after this sweep: not read (headless check-in)\n"
        )
        still_unread = "- Left after this sweep: not read (the closing quota.sh read returned no USED/REMAINING)\n"
        self.assertEqual((existing, []), R.fill_budget(existing, still_unread))
        text, replaced = R.fill_budget(existing, "- Budget share: 1.0%\n- Left after this sweep: 50.0% of the grant\n")
        self.assertEqual(
            "- Budget share: not computable (no launch snapshot)\n- Left after this sweep: 50.0% of the grant\n", text
        )
        self.assertEqual(1, len(replaced))


def quiet(fn, *args, **kw):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        result = fn(*args, **kw)
    return result, out.getvalue()


class SkeletonAndVerbTests(support.SlurmCase):
    """`slurm.report_skeleton` and `rx.py report` over the stub transport."""

    def seed(self, entries: list, fix_rows: list | None = None, **top) -> None:
        support.write_atomic(os.path.join(self.ctl, "manifest_out.json"), json.dumps(manifest(entries, **top)))
        support.write_atomic(os.path.join(self.ctl, "fixlog_out.json"), json.dumps(fix_rows or []))

    def done_entries(self) -> list:
        return [entry("exp_001", [attempt("10:00:00", "10:05:00", "11:05:00")], runtime_min=60, finished=ts("11:05:00"))]

    def test_skeleton_written_once_from_the_fetch(self):
        d = self.mirror("rs1")
        with open(os.path.join(d, "stage", "sbatch", "batch1__attempt1.sh"), "w") as f:
            f.write(SBATCH_GPU2)
        self.seed(self.done_entries())
        sw = slurm.load(d)
        path = slurm.report_skeleton(sw)
        self.assertEqual(os.path.join(d, "report.md"), path)
        with open(path) as f:
            text = f.read()
        self.assertIn("| 1 | 900 | not recorded | 00:05:00 | 01:00:00 | 01:05:00 | 0 | not recorded | not recorded |", text)
        # mesa.yaml: quota-bound, node_exclusive, 4 GPUs a node -> 1 h x 4 GPUs; the supervisor reads no quota
        self.assertIn("- GPU-hours: 4.00 GPU-h used (estimate 8.00 GPU-h at full walltime)", text)
        self.assertIn("- Left after this sweep: not read (headless check-in)", text)
        self.assertEqual("slots", common.report_state(path))
        self.assertTrue(os.path.isfile(os.path.join(d, "remote_manifest.json")), "the fetch landed in the mirror")
        self.assertIsNone(slurm.report_skeleton(sw), "present -> never a second writer")
        with open(path) as f:
            self.assertEqual(text, f.read())

    def test_skeleton_none_while_unfinished_or_unreachable(self):
        d = self.mirror("rs2")
        self.seed(self.done_entries() + [entry("exp_002", [], status="crashed")])
        sw = slurm.load(d)
        self.assertIsNone(slurm.report_skeleton(sw))
        self.assertFalse(os.path.exists(os.path.join(d, "report.md")))
        self.assertTrue(any("not finished" in ev["detail"] for ev in self.events(d, "report")))
        down = self.mirror("rs3", ssh_base=["bash", support.stub_ssh(self.ctl, down=True)])
        self.assertIsNone(slurm.report_skeleton(slurm.load(down)), "a transport failure is no report")
        self.assertFalse(os.path.exists(os.path.join(down, "report.md")))

    def test_a_manifest_the_renderer_cannot_handle_costs_the_report_not_the_pass(self):
        d = self.mirror("rs6")
        self.seed(self.done_entries())
        sw = slurm.load(d)
        real = slurm.slurm_report.render
        slurm.slurm_report.render = lambda *a, **kw: {}["an entry shape no fixture has"]
        try:
            self.assertIsNone(slurm.report_skeleton(sw), "a raise in the renderer is no report, never a raise")
        finally:
            slurm.slurm_report.render = real
        self.assertFalse(os.path.exists(os.path.join(d, "report.md")))
        self.assertTrue(any("KeyError" in ev["detail"] for ev in self.events(d, "report")))
        self.assertEqual(os.path.join(d, "report.md"), slurm.report_skeleton(sw), "the next pass writes it")

    def test_courier_uses_the_mirror_copies(self):
        d = self.mirror("rs4", cluster="tundra")
        sw = slurm.load(d)
        self.assertTrue(slurm.is_courier(sw))
        self.assertIsNone(slurm.report_skeleton(sw), "no down-synced manifest yet")
        support.write_json(os.path.join(d, "remote_manifest.json"), manifest(self.done_entries(), cluster="tundra"))
        path = slurm.report_skeleton(sw)
        with open(path) as f:
            text = f.read()
        self.assertIn("## Fixes applied\n\nnot fetched (courier down-sync, alternate-modes.md Courier step 5)\n", text)
        self.assertEqual([], self.ssh_calls(), "a courier sweep is never fetched")

    def test_report_facts_from_the_cluster_yaml(self):
        sw = slurm.load(self.mirror("rs5"))
        mesa = slurm.report_facts(sw, {"cluster": "mesa"})
        self.assertEqual((True, True, 4), (mesa.quota_applicable, mesa.node_exclusive, mesa.gpus_per_node))
        caldera = slurm.report_facts(sw, {"cluster": "caldera"})
        self.assertEqual((False, False, None), (caldera.quota_applicable, caldera.node_exclusive, caldera.gpus_per_node))
        self.assertIsNone(slurm.report_facts(sw, {"cluster": "nowhere"}).quota_applicable)

    def setUp(self):
        super().setUp()
        # the closing read's clock, so the "approximate" label never depends on the day the suite runs
        clock = mock.patch.object(slurm_report, "now", return_value=R.parse_ts(ts("12:00:00", day=5)))
        clock.start()
        self.addCleanup(clock.stop)

    def test_verb_prints_saves_and_fills(self):
        d = self.mirror("rs6")
        self.seed(self.done_entries())
        rc, out = quiet(cli.main, ["report", "--sweep-dir", d])
        self.assertEqual(0, rc, out)
        self.assertIn("- Budget share: not read (no closing quota read: `rx.py report --closing-quota`)", out)
        self.assertFalse(os.path.exists(os.path.join(d, "report.md")), "printing writes nothing")
        rc, out = quiet(cli.main, ["report", "--sweep-dir", d, "--save"])
        self.assertEqual((0, True), (rc, f"SAVED={os.path.join(d, 'report.md')}" in out), out)
        report = os.path.join(d, "report.md")
        with open(report) as f:
            saved = f.read()
        with open(report, "w") as f:
            f.write(saved.replace(R.HEADLINE_SLOT.format(n=1), "The narrative a check-in wrote."))
        support.write_atomic(
            os.path.join(self.ctl, "quota_out.txt"), "QUOTA_APPLICABLE=1\nUSED_NODE_HOURS=160\nREMAINING_NODE_HOURS=340\n"
        )
        rc, out = quiet(cli.main, ["report", "--sweep-dir", d, "--closing-quota", "--save"])
        self.assertEqual(0, rc, out)
        self.assertIn("FILLED - Budget share: 15.0% of what p1 had left at launch (estimate 0.5%)", out)
        self.assertIn(f"FILLED={report} lines=2", out)
        with open(report) as f:
            filled = f.read()
        self.assertIn("The narrative a check-in wrote.", filled, "every other line kept")
        self.assertIn("- Left after this sweep: 68.0% of the grant  (closing quota.sh read)", filled)
        self.assertTrue(any("quota.sh" in c and "--estimate-node-hours 0" in c for c in self.ssh_calls()))
        rc, out = quiet(cli.main, ["report", "--sweep-dir", d, "--closing-quota", "--save"])
        self.assertEqual((0, True), (rc, out.startswith("UNCHANGED=")), out)

    def test_verb_quota_file_and_refusals(self):
        d = self.mirror("rs7")
        self.seed(self.done_entries())
        paste = os.path.join(self.tmp.name, "quota.txt")
        support.write_atomic(paste, "QUOTA_APPLICABLE=1\nUSED_NODE_HOURS=160\nREMAINING_NODE_HOURS=340\n")
        rc, out = quiet(cli.main, ["report", "--sweep-dir", d, "--quota-file", paste])
        self.assertEqual(0, rc, out)
        self.assertIn("- Left after this sweep: 68.0% of the grant", out)
        with mock.patch.dict(os.environ, {"RX_SLURM_CHECKIN": "1"}):
            rc, out = quiet(cli.main, ["report", "--sweep-dir", d, "--closing-quota"])
            self.assertEqual((2, True), (rc, "headless check-in may not run the closing quota read" in out), out)
            rc, out = quiet(cli.main, ["report", "--sweep-dir", d])
            self.assertEqual((0, True), (rc, "- Budget share: not read (headless check-in)" in out), out)
        self.seed(self.done_entries() + [entry("exp_002", [], status="running")])
        rc, out = quiet(cli.main, ["report", "--sweep-dir", d])
        self.assertEqual((3, True), (rc, "exp_002" in out), out)
        down = self.mirror("rs8", ssh_base=["bash", support.stub_ssh(self.ctl, down=True)])
        rc, out = quiet(cli.main, ["report", "--sweep-dir", down, "--save"])
        self.assertEqual((1, True), (rc, "fetch manifest failed rc=255" in out), out)
        self.assertFalse(os.path.exists(os.path.join(down, "report.md")))


if __name__ == "__main__":
    unittest.main()
