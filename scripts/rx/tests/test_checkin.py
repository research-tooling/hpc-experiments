"""rx.checkin: the one wrapper — spawn, the `_checkin` child, the prompt, the model tier, the record, the verb.

Every case runs claude as `scripts/rx/tests/stub_claude.py` (RX_CLAUDE_BIN); the real binary is never run. The
v1 cases are named after the selftests they port (L1/L8/L9/L12/L13 from run-experiments, C2/C9/C13/C15 from
v1's SLURM CLI). The stub's control files live in a per-case dir (RX_STUB_DIR), so a held run never bleeds into
the next case.
"""

import ast
import contextlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from rx import (
    checkin,
    cli,
    common,
    outbox,
    paths,
    registry,
    site_defaults,
    supervisor,
    triage,
)
from rx.backends import local
from rx.tests import support

HERE = os.path.dirname(os.path.abspath(__file__))
STUB = os.path.join(HERE, "stub_claude.py")
RX_GUARD = os.path.join(os.path.dirname(HERE), "checkin_guard.py")

TOOLS = "Monitor,PushNotification,RemoteTrigger,ScheduleWakeup"
# The guard hook's matcher since the write check (2026-11-10): Bash plus the installed Claude Code's
# file-writing tools. Spelled out here, not read from rx.checkin, so a change to the list is a test change.
GUARD_MATCHER = "Bash|Edit|MultiEdit|Write|NotebookEdit"
RECORD_FIELDS = {
    "stamp",
    "started_at",
    "finished_at",
    "duration_s",
    "items",
    "kinds",
    "model",
    "rc",
    "outcome",
    "session_id",
    "num_turns",
    "cost_usd",
    "tokens",
    "delivery",
    "closed",
    "note",
    "note_path",
}
# A dirty parent, so every case proves the scrub instead of assuming an already-clean environment.
DIRTY_ENV = {
    "CLAUDECODE": "1",
    "CLAUDE_EFFORT": "max",
    "CLAUDE_CODE_SESSION_ID": "x",
    "CLAUDE_PID": "1",
    "ANTHROPIC_API_KEY": "k",
}
SESSION_MARKERS = ("CLAUDECODE", "CLAUDE_PID", "CLAUDE_EFFORT")
# What the end-to-end case had to do itself; the report reads it.
E2E_NOTES: list = []


def quiet(fn, *args, **kw):
    """Run `fn` with stdout/stderr captured; returns (result, text)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        result = fn(*args, **kw)
    return result, out.getvalue()


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def load_guard_module():
    spec = importlib.util.spec_from_file_location("rx_checkin_guard_under_test", RX_GUARD)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def spawn_allow(sweep_dir: str, cwd: str) -> list:
    """The allow list a spawn writes: writes in the sweep dir, reads in the sweep dir, the run's cwd (the project)
    and the two skill folders, and the rx command in both spellings."""
    reads = [f"Read(//{os.path.realpath(x).lstrip('/')}/**)" for x in (sweep_dir, cwd, *checkin.CHECKIN_SKILL_DIRS)]
    return (
        [f"Edit(//{sweep_dir.lstrip('/')}/**)", f"Write(//{sweep_dir.lstrip('/')}/**)"]
        + list(dict.fromkeys(reads))
        + [f"Bash({paths.RX_CMD}:*)", f"Bash(python3 {paths.LAYOUT.rx_py}:*)"]
    )


class CheckinCase(support.SweepCase):
    def setUp(self):
        super().setUp()
        self.ctl = os.path.join(self.tmp.name, "stub")
        os.makedirs(self.ctl)
        env = mock.patch.dict(os.environ, {"RX_CLAUDE_BIN": STUB, "RX_STUB_DIR": self.ctl, **DIRTY_ENV})
        env.start()
        self.addCleanup(env.stop)
        checkin.LAST_CHILD = None
        self.addCleanup(self.reap_child)
        self.addCleanup(self.release)  # runs first: a held stub finishes on its own once the hold is gone

    # -- the stub's control files ----------------------------------------------

    def ctl_path(self, name: str) -> str:
        return os.path.join(self.ctl, name)

    def write_ctl(self, name: str, text: str) -> None:
        with open(self.ctl_path(name), "w") as f:
            f.write(text)

    def hold(self) -> None:
        self.write_ctl("claude_hold", "")

    def release(self) -> None:
        try:
            os.remove(self.ctl_path("claude_hold"))
        except FileNotFoundError:
            pass

    def set_result(self, text: str) -> None:
        self.write_ctl("claude_result", text)

    def calls(self) -> list:
        try:
            with open(self.ctl_path("claude_calls")) as f:
                return [json.loads(line) for line in f if line.strip()]
        except FileNotFoundError:
            return []

    def lines(self, name: str) -> list:
        try:
            with open(self.ctl_path(name)) as f:
                return [line.rstrip("\n") for line in f if line.strip()]
        except FileNotFoundError:
            return []

    def wait_calls(self, n: int, timeout: float = 20) -> bool:
        return support.wait_until(lambda: len(self.calls()) >= n, timeout)

    def reap_child(self) -> None:
        proc = checkin.LAST_CHILD
        if proc is not None and proc.poll() is None:
            proc.terminate()  # SIGTERM, never KILL
            support.child_exit(proc, 10)

    # -- sweeps and items --------------------------------------------------------

    def limits(self, **override) -> dict:
        block = {"enabled": True, "min_gap_secs": 0, "max_per_day": 99, "timeout_secs": 20, "term_grace_secs": 1}
        block.update(override)
        return block

    def local_sweep(self, name: str = "sw", checkin_block: dict | None = None, **top):
        d = self.sweep(
            [support.entry("exp_001", "/logs/e1.log", "t", "true", status="crashed")],
            name=name,
            checkin=self.limits(**(checkin_block or {})),
            **top,
        )
        return d, local.load(d)

    def slurm_sweep(self, name: str = "mirror", checkin_block: dict | None = None, **pointer):
        d = os.path.join(self.tmp.name, name)
        os.makedirs(d)
        doc = {"sweep_name": name, "limits": {"poll_secs": 300, "checkin": self.limits(**(checkin_block or {}))}}
        doc.update(pointer)
        support.write_json(os.path.join(d, "pointer.json"), doc)
        return d, checkin._load_any(d)

    def parked(
        self, sw, key: str = "crashed-exp_001-a1", kind: str = "R1", category: str = "crashed", guard=None, **fields
    ) -> dict:
        flag = {
            "experiment_id": "exp_001",
            "reason": "exit",
            "attempt": 1,
            "log": "/logs/e1.log",
            "excerpt": "Traceback (most recent call last)\nRuntimeError: boom",
        }
        flag.update(fields)
        item, _created = outbox.park(sw, outbox.Flag(category, key=key, **flag))
        return outbox.mark(sw, item, kind=kind, guard=guard)

    def spawn_and_wait(self, sw, items, final: bool = False, timeout: float = 30):
        stamp, _text = quiet(checkin.spawn, sw, items, final)
        self.assertIsNotNone(stamp, "spawn detached nothing")
        rc = support.child_exit(checkin.LAST_CHILD, timeout)
        self.assertIsNotNone(rc, "the check-in child did not exit in time")
        return stamp, rc

    def record_of(self, sweep_dir: str, stamp: str) -> dict:
        records = [r for r in common.read_records(sweep_dir) if r.get("stamp") == stamp]
        self.assertEqual(1, len(records), f"expected one record for {stamp}: {records}")
        return records[0]


class ContractTests(CheckinCase):
    def test_L1_contract(self):
        project = os.path.join(self.tmp.name, "proj")
        os.makedirs(project)
        d, sw = self.local_sweep(project_root=project, owner_session_name="owner-1", owner_session_id="sess-1")
        # `extra={"err": ...}` is what a SLURM crash carries (the excerpt is the stderr tail):
        # the item line must name BOTH files, so a run that needs more than the excerpt tails the right one.
        item = self.parked(sw, guard="unpatterned traceback — root-cause it", extra={"err": "/logs/e1.err"})
        self.set_result("Root cause: boom.\nDELIVERY mode=sendmessage target=owner-1 ok=yes")
        t0 = time.time()
        stamp, rc = self.spawn_and_wait(sw, [item])
        self.assertEqual(0, rc)
        self.assertRegex(stamp, rf"^\d{{8}}T\d{{6}}-{os.getpid()}$", "v1's stamp shape, the spawner's pid")

        # argv, verbatim order
        calls = self.calls()
        self.assertEqual(1, len(calls), "exactly one claude run")
        call = calls[0]
        argv = call["argv"]
        settings_path = os.path.join(d, "checkin.settings.json")
        self.assertEqual("-p", argv[0])
        self.assertEqual(
            [
                "--model",
                "opus",
                "--permission-mode",
                "dontAsk",
                "--max-turns",
                "40",
                "--output-format",
                "json",
                "--name",
                f"{os.path.basename(d)}-checkin",
                "--settings",
                settings_path,
                "--disallowedTools",
                TOOLS,
            ],
            argv[2:],
        )
        prompt = argv[1]
        self.assertTrue(
            prompt.startswith(
                f"/{paths.SKILL_NS}run-experiments headless check-in — sweep rxv2test, dir {d}. Open items, newest first"
            ),
            prompt,
        )
        self.assertIn(
            "crashed-exp_001-a1 [R1] unpatterned traceback — root-cause it (log tail: /logs/e1.log; stderr: /logs/e1.err)",
            prompt,
        )
        # The rendered one-item prompt: 245 words, of which the `stderr:` clause is 3.
        self.assertLess(len(prompt.split()), 250, "the one-item prompt stays this side of 250 words")
        self.assertIn("if ListAgents lists exactly one session named exactly `owner-1`, SendMessage it the note", prompt)
        self.assertIn(
            "if none or several of that name are listed, send nothing and say which in your note.",
            prompt,
        )
        self.assertNotIn("PushNotification", prompt)
        self.assertIn(f"Close each finished item: `{paths.RX_CMD} resolve --sweep-dir {d} --item KEY`.", prompt)
        self.assertIn('The "Check-in bounds" section of SKILL.md bounds you; never ask a question.', prompt)
        self.assertTrue(
            prompt.endswith(
                "Final message = the note, and its LAST line exactly "
                "`DELIVERY mode=sendmessage|none target=<name|null> ok=yes|no` — ok=yes only when SendMessage's "
                "result says the message reached that session; ListAgents or SendMessage missing or erroring is "
                "`mode=sendmessage target=<name> ok=no`. `mode=none target=null ok=no` only when the listing "
                "worked and you sent nothing."
            ),
            prompt,
        )
        self.assertNotIn("Report only", prompt)
        self.assertNotIn("?", prompt.replace("[R1] unpatterned", ""), "the prompt never asks a question")
        self.assertEqual(prompt, checkin.build_prompt(sw, [item]))

        # the settings file: absolute allows, no deny rules locally, the rx guard with the local rules,
        # called for Bash and the write tools and told the sweep dir
        with open(settings_path) as f:
            settings = json.load(f)
        self.assertEqual(
            {
                "permissions": {"allow": spawn_allow(d, checkin._cwd(sw)), "deny": []},
                "hooks": {
                    "PreToolUse": [
                        {
                            "matcher": GUARD_MATCHER,
                            "hooks": [
                                {
                                    "type": "command",
                                    "command": f'python3 "{RX_GUARD}" --rules local --allow-dir {d}',
                                    "timeout": 10,
                                }
                            ],
                        }
                    ]
                },
            },
            settings,
        )

        # env scrubbed + the marker, cwd = project_root
        env = call["env"]
        leaked = [k for k in env if k.startswith(("CLAUDE_CODE_", "ANTHROPIC_")) or k in SESSION_MARKERS]
        self.assertEqual([], leaked)
        self.assertEqual(os.path.realpath(d), env.get("RX_LOCAL_CHECKIN"), "the marker is bound to the sweep dir")
        self.assertNotIn("RX_SLURM_CHECKIN", env)
        self.assertIn(os.path.expanduser("~/.local/bin"), env["PATH"].split(os.pathsep))
        self.assertEqual(project, call["cwd"])

        # the record's shape
        rec = self.record_of(d, stamp)
        self.assertEqual(RECORD_FIELDS, set(rec))
        self.assertEqual(
            ([item["id"]], ["R1"], "opus", 0, "ok", "stub-sess-0001", 2, 0.012),
            (
                rec["items"],
                rec["kinds"],
                rec["model"],
                rec["rc"],
                rec["outcome"],
                rec["session_id"],
                rec["num_turns"],
                rec["cost_usd"],
            ),
        )
        self.assertEqual({"input": 11, "output": 22, "cache_read": 33, "cache_write": 44}, rec["tokens"])
        self.assertEqual({"mode": "sendmessage", "target": "owner-1", "ok": True}, rec["delivery"])
        self.assertEqual("Root cause: boom. DELIVERY mode=sendmessage target=owner-1 ok=yes", rec["note"])
        self.assertIsInstance(rec["finished_at"], float)
        self.assertTrue(t0 <= rec["started_at"] <= rec["finished_at"] <= time.time(), rec)
        self.assertAlmostEqual(rec["finished_at"] - rec["started_at"], rec["duration_s"], places=1)
        self.assertEqual(1, common.daily_count(d, time.time()), "an ok run is a spent run")

        # the files beside it
        self.assertEqual(os.path.join(d, "checkins", f"{stamp}.md"), rec["note_path"])
        with open(rec["note_path"]) as f:
            self.assertEqual("Root cause: boom.\nDELIVERY mode=sendmessage target=owner-1 ok=yes\n", f.read())
        with open(os.path.join(d, "checkins", f"{stamp}.stdout")) as f:
            self.assertEqual("stub-sess-0001", json.loads(f.read())["session_id"], "the raw result JSON is kept")
        self.assertTrue(os.path.isfile(os.path.join(d, "checkins", f"{stamp}.stderr")))
        with open(os.path.join(d, "checkins", f"{stamp}.spawn.log")) as f:
            self.assertIn(f"CHECKIN outcome=ok items={item['id']} turns=2 cost=0.012 note={rec['note_path']}", f.read())

        # the event lines
        self.assertEqual(
            [f"stamp={stamp} items={item['id']} final=False"], [ev["detail"] for ev in self.events(d, "checkin_spawn")]
        )
        self.assertEqual([f"ok items={item['id']} turns=2 cost=0.012"], [ev["detail"] for ev in self.events(d, "checkin")])

        # the item is still open (the stub resolved nothing) but handed: nothing is due
        stored = self.items(d)[item["id"]]
        self.assertEqual((stamp, 1), (stored["handed_stamp"], stored["hands"]))
        self.assertTrue(outbox.handed(stored, common.read_records(d), time.time(), sw.limits))
        self.assertEqual([], outbox.due(sw, time.time()))
        self.assertFalse(supervisor.lock_busy(os.path.join(d, "checkin.lock")), "the lock is released")

        # what `rx.py status` and the hooks render
        last = registry.last_checkin(d)
        self.assertEqual(("ok", [item["id"]]), (last["outcome"], last["triggers"]))
        self.assertEqual(rec["note_path"], last["note_path"])

    def test_settings_file(self):
        """The settings file a spawn writes, for each rule set: the sweep dir writable through the absolute-path
        rule form (`//` and the path without its own leading `/`), the backend's deny rules, and the guard called for
        Bash and the write tools with the backend's rules and `--allow-dir`. The run gets it with `dontAsk`."""
        d, sw = self.local_sweep()
        rx_rules = [f"Bash({paths.RX_CMD}:*)", f"Bash(python3 {paths.LAYOUT.rx_py}:*)"]
        allow = [f"Edit(//{d.lstrip('/')}/**)", f"Write(//{d.lstrip('/')}/**)"] + rx_rules
        self.assertFalse(any("///" in rule for rule in allow), allow)
        for label, deny, guard_cmd in (
            ("local", [], f'python3 "{RX_GUARD}" --rules local'),
            ("slurm", ["Bash(scancel:*)", "Bash(scontrol:*)"], f'python3 "{RX_GUARD}"'),
        ):
            with self.subTest(label):
                text = checkin.BACKENDS[label]
                self.assertEqual((deny, guard_cmd), (text["deny"], text["guard_cmd"]))
                path = os.path.join(self.tmp.name, f"{label}.json")
                self.assertEqual(path, checkin.write_settings(path, d, deny, guard_cmd))
                with open(path) as f:
                    settings = json.load(f)
                self.assertEqual(
                    {
                        "permissions": {"allow": allow, "deny": deny},
                        "hooks": {
                            "PreToolUse": [
                                {
                                    "matcher": GUARD_MATCHER,
                                    "hooks": [{"type": "command", "command": f"{guard_cmd} --allow-dir {d}", "timeout": 10}],
                                }
                            ]
                        },
                    },
                    settings,
                )
        # and a real run regenerates that file and runs under dontAsk
        item = self.parked(sw)
        self.set_result("x\nDELIVERY mode=sendmessage target=owner-1 ok=yes")
        self.spawn_and_wait(sw, [item])
        with open(os.path.join(d, "checkin.settings.json")) as f:
            self.assertEqual(spawn_allow(d, checkin._cwd(sw)), json.load(f)["permissions"]["allow"])
        argv = self.calls()[-1]["argv"]
        self.assertEqual("dontAsk", argv[argv.index("--permission-mode") + 1])

    def test_settings_hook_confines_writes(self):
        """The hook command a spawn writes, run the way Claude Code runs a hook (a shell), denies a write tool
        whose target is outside the sweep dir or is one of the runner's own files in it (its own settings file
        here), and lets any other write inside it through; a sweep dir that needs shell quoting reaches the
        guard intact."""
        d, _sw = self.local_sweep()
        spaced = os.path.join(self.tmp.name, "sweep dir $x")
        os.makedirs(spaced)
        outside = os.path.join(self.tmp.name, "elsewhere.md")
        for allow_dir in (d, spaced):
            path = checkin.write_settings(
                os.path.join(allow_dir, checkin.SETTINGS_NAME), allow_dir, [], f'python3 "{RX_GUARD}" --rules local'
            )
            with open(path) as f:
                (entry,) = json.load(f)["hooks"]["PreToolUse"]
            self.assertTrue(re.fullmatch(entry["matcher"], "Edit") and not re.fullmatch(entry["matcher"], "Read"))
            for tool, target, denied in (
                ("Edit", os.path.join(allow_dir, "diagnosis_e1.md"), False),
                ("Write", outside, True),
                ("Write", path, True),
                ("Bash", None, True),
            ):
                tool_input = {"command": "kill -TERM 1"} if tool == "Bash" else {"file_path": target}
                payload = json.dumps({"tool_name": tool, "tool_input": tool_input, "cwd": allow_dir})
                proc = subprocess.run(
                    ["/bin/sh", "-c", entry["hooks"][0]["command"]], input=payload, capture_output=True, text=True, timeout=30
                )
                self.assertEqual(0, proc.returncode, proc.stderr)
                self.assertEqual(denied, '"permissionDecision": "deny"' in proc.stdout, (allow_dir, tool, proc.stdout))

    def test_every_hand_out_runs_on_the_sweeps_own_model(self):
        self.assertFalse(hasattr(checkin, "DESCRIBE_MODEL"), "no second model for describe-only hand-outs (2026-11-11)")
        self.assertEqual("opus", common.DEFAULT_CHECKIN_LIMITS["model"])
        # through a real spawn: a describe-only (R4) hand-out runs on the sweep's model and the record says which
        d, sw = self.local_sweep()
        self.set_result("all quiet\nDELIVERY mode=sendmessage target=owner-1 ok=yes")
        done = self.parked(sw, key="done", kind="R4", category="done", reason="done", log=None)
        stamp, _rc = self.spawn_and_wait(sw, [done])
        self.assertEqual(["--model", "opus"], self.calls()[-1]["argv"][2:4])
        self.assertEqual("opus", self.record_of(d, stamp)["model"])
        # the sweep's `checkin.model` is the one switch, for a mixed hand-out and a describe-only one alike
        d2, sw2 = self.local_sweep(name="sonnet", checkin_block={"model": "sonnet"})
        guarded = self.parked(sw2, kind="R2", guard="is --batch-size the study's axis")
        done2 = self.parked(sw2, key="done", kind="R4", category="done", reason="done", log=None)
        stamp, _rc = self.spawn_and_wait(sw2, [guarded, done2])
        self.assertEqual(["--model", "sonnet"], self.calls()[-1]["argv"][2:4])
        rec = self.record_of(d2, stamp)
        # the child lists the items as the outbox orders them — newest `last_seen` first — not in hand-out order
        self.assertEqual(("sonnet", ["R4", "R2"], ["done", guarded["id"]]), (rec["model"], rec["kinds"], rec["items"]))

    def test_item_line_tells_a_run_that_its_item_was_handed_before(self):
        item = {"id": "crashed-e1-a4", "kind": "R4", "guard": "escalated by the retry arithmetic.", "log": "/l/e1.out"}
        first = checkin.item_line(dict(item, hands=1))
        self.assertEqual("crashed-e1-a4 [R4] escalated by the retry arithmetic (log tail: /l/e1.out)", first)
        again = checkin.item_line(dict(item, hands=3))
        self.assertEqual(first + checkin.REHANDED.format(hands=3), again)
        self.assertIn("(handed 3 times: read the newest note under checkins/ first; if it already covers", again)
        self.assertIn("read no log for it again)", again)
        self.assertFalse(again.endswith("."), "the prompt closes the item list with its own period")

    def test_delivery_parse(self):
        self.assertEqual(
            {"mode": "sendmessage", "target": "owner-1", "ok": True},
            checkin.parse_delivery("note\nDELIVERY mode=sendmessage target=owner-1 ok=yes"),
        )
        # mode=none is NO_DELIVERY whatever the line's other fields say: nothing was sent, so ok is None
        for line in ("note\n\n`DELIVERY mode=none target=null ok=no`\n", "DELIVERY mode=none target=- ok=yes"):
            self.assertEqual({"mode": "none", "target": None, "ok": None}, checkin.parse_delivery(line), line)
        self.assertEqual(
            "my session", checkin.parse_delivery('DELIVERY mode=SendMessage target="my session" ok=YES')["target"]
        )
        for note in (
            "",
            "no line at all",
            "DELIVERY mode=sendmessage target=x ok=yes\nmore prose after it",
            "DELIVERY mode=carrier target=x ok=yes",
            "DELIVERY mode=sendmessage ok=yes",
            "DELIVERY mode=sendmessage target=x ok=maybe",
            "DELIVERY mode=push target=null ok=yes",  # no longer a mode a run may claim
        ):
            self.assertIsNone(checkin.parse_delivery(note), repr(note))

        # through the record: the three dispositions and what `handed` makes of each
        d, sw = self.local_sweep()
        with self.subTest("sendmessage ok=yes: handed for good"):
            item = self.parked(sw)
            self.set_result("done\nDELIVERY mode=sendmessage target=owner-1 ok=yes")
            stamp, rc = self.spawn_and_wait(sw, [item])
            rec = self.record_of(d, stamp)
            self.assertEqual(
                (0, "ok", {"mode": "sendmessage", "target": "owner-1", "ok": True}), (rc, rec["outcome"], rec["delivery"])
            )
            self.assertEqual([], outbox.due(sw, time.time() + 2 * common.REALERT_SECS))
        with self.subTest("sendmessage ok=no: handed for REALERT_SECS only"):
            item2 = self.parked(sw, key="crashed-exp_002-a1", experiment_id="exp_002")
            self.set_result("tried\nDELIVERY mode=sendmessage target=owner-1 ok=no")
            stamp, rc = self.spawn_and_wait(sw, [item2])
            rec = self.record_of(d, stamp)
            self.assertEqual(
                (0, "ok", {"mode": "sendmessage", "target": "owner-1", "ok": False}), (rc, rec["outcome"], rec["delivery"])
            )
            self.assertEqual([], [i["id"] for i in outbox.due(sw, time.time())])
            self.assertEqual(["crashed-exp_002-a1"], [i["id"] for i in outbox.due(sw, time.time() + common.REALERT_SECS + 1)])
        with self.subTest("missing line: error:no-delivery-line, due again at once"):
            item3 = self.parked(sw, key="crashed-exp_003-a1", experiment_id="exp_003")
            self.set_result("a note that never says how it delivered")
            stamp, rc = self.spawn_and_wait(sw, [item3])
            rec = self.record_of(d, stamp)
            self.assertEqual((5, "error:no-delivery-line", checkin.NO_DELIVERY), (rc, rec["outcome"], rec["delivery"]))
            self.assertEqual("a note that never says how it delivered", rec["note"])
            self.assertEqual(["crashed-exp_003-a1"], [i["id"] for i in outbox.due(sw, time.time())])
            self.assertEqual(1, self.items(d)["crashed-exp_003-a1"]["hands"])
            self.assertTrue(supervisor._spent(rec), "the run spent a model: it paces min_gap and counts toward the cap")
            self.assertIn(
                "error:no-delivery-line items=crashed-exp_003-a1", [ev["detail"] for ev in self.events(d, "checkin")][-1]
            )

    def test_no_session_to_reach_sends_nothing(self):
        """Owner not listed, or no owner name: no push anywhere, `mode=none`, the note on disk, no re-hand."""
        d, sw = self.local_sweep(owner_session_name="owner-1", owner_session_id="sess-1")
        _d2, nameless = self.local_sweep(name="nameless")
        item = self.parked(sw)
        for sweep, leg in (
            (
                sw,
                "if none or several of that name are listed, send nothing and say which in your note.",
            ),
            (nameless, "no owner session name is recorded for this sweep, so send nothing and say so in your note."),
        ):
            prompt = checkin.build_prompt(sweep, [item])
            self.assertIn(leg, prompt)
            self.assertNotIn("push", prompt.lower())
        self.assertIn("PushNotification", checkin.DISALLOWED_TOOLS.split(","))
        self.set_result("Root cause: boom. The owner session owner-1 was not listed.\nDELIVERY mode=none target=null ok=no")
        stamp, rc = self.spawn_and_wait(sw, [item])
        rec = self.record_of(d, stamp)
        self.assertEqual((0, "ok", checkin.NO_DELIVERY), (rc, rec["outcome"], rec["delivery"]))
        self.assertTrue(os.path.isfile(os.path.join(d, "checkins", f"{stamp}.md")), "the note is still written")
        self.assertEqual([], outbox.due(sw, time.time() + 2 * common.REALERT_SECS), "nobody to re-announce it to")

    def test_hand_then_record_lifecycle(self):
        d, sw = self.local_sweep()
        lock = os.path.join(d, "checkin.lock")
        item = self.parked(sw)
        self.hold()
        self.set_result("ok\nDELIVERY mode=sendmessage target=owner ok=yes")
        stamp, _text = quiet(checkin.spawn, sw, [item])
        records, now = common.read_records(d), time.time()
        stored = self.items(d)[item["id"]]
        self.assertEqual((stamp, 1), (stored["handed_stamp"], stored["hands"]))
        self.assertTrue(outbox.handed(stored, records, now, sw.limits), "in flight: handed with no record yet")
        self.assertTrue(supervisor._in_flight(stored, records, now, sw.limits))
        window = sw.limits["timeout_secs"] + common.HANDED_GRACE_SECS
        self.assertFalse(
            outbox.handed(stored, records, now + window + 1, sw.limits), "past the window with no record: due again"
        )
        self.assertTrue(self.wait_calls(1, 20))
        self.assertTrue(support.wait_until(lambda: supervisor.lock_busy(lock), 5), "the child holds checkin.lock for the run")
        self.release()
        self.assertEqual(0, support.child_exit(checkin.LAST_CHILD, 20))
        records, stored = common.read_records(d), self.items(d)[item["id"]]
        self.assertTrue(outbox.handed(stored, records, time.time(), sw.limits))
        self.assertFalse(supervisor._in_flight(stored, records, time.time(), sw.limits))
        self.assertFalse(supervisor.lock_busy(lock))

        # a run that exits non-zero is not handed
        item2 = self.parked(sw, key="crashed-exp_002-a1", experiment_id="exp_002")
        self.write_ctl("claude_rc", "1")
        stamp2, rc = self.spawn_and_wait(sw, [item2])
        rec = self.record_of(d, stamp2)
        self.assertEqual((5, "error:rc=1", 1, checkin.NO_DELIVERY), (rc, rec["outcome"], rec["rc"], rec["delivery"]))
        self.assertFalse(outbox.handed(self.items(d)[item2["id"]], common.read_records(d), time.time(), sw.limits))
        self.assertEqual([item2["id"]], [i["id"] for i in outbox.due(sw, time.time())])
        os.remove(self.ctl_path("claude_rc"))

        # is_error with rc 0 (a run that hit its turn bound), and no JSON at all
        item3 = self.parked(sw, key="crashed-exp_003-a1", experiment_id="exp_003")
        self.write_ctl(
            "claude_json", json.dumps({"type": "result", "subtype": "error_max_turns", "is_error": True, "result": "ran out"})
        )
        stamp3, rc = self.spawn_and_wait(sw, [item3])
        self.assertEqual(
            (5, "error:error_max_turns", "ran out"),
            (rc, self.record_of(d, stamp3)["outcome"], self.record_of(d, stamp3)["note"]),
        )
        item4 = self.parked(sw, key="crashed-exp_004-a1", experiment_id="exp_004")
        self.write_ctl("claude_json", "not json at all")
        stamp4, rc = self.spawn_and_wait(sw, [item4])
        self.assertEqual((5, "error:unparseable-output"), (rc, self.record_of(d, stamp4)["outcome"]))
        with open(os.path.join(d, "checkins", f"{stamp4}.stdout")) as f:
            self.assertEqual("not json at all", f.read(), "the raw stdout is kept beside the note")
        self.assertEqual({item2["id"], item3["id"], item4["id"]}, {i["id"] for i in outbox.due(sw, time.time())})
        self.assertEqual(4, common.daily_count(d, time.time()), "ok, rc=1, is_error and unparseable all spent a model")


class TimeoutAndLossTests(CheckinCase):
    def test_L8_timeout_term_never_kill(self):
        d, sw = self.local_sweep(checkin_block={"timeout_secs": 2, "term_grace_secs": 1})
        item = self.parked(sw)
        self.hold()
        stamp = "20260101T000000-1"
        outbox.hand(sw, [item], stamp, time.time())
        t0 = time.time()
        rc, text = quiet(checkin.run, d, stamp)
        elapsed = time.time() - t0
        self.assertEqual(5, rc, text)
        self.assertLess(elapsed, 2 + 1 + 5)
        self.assertTrue(self.wait_calls(1, 5))
        rec = self.record_of(d, stamp)
        self.assertEqual("timeout", rec["outcome"], "died inside the grace: not `timeout:still-running`")
        self.assertIn("did not finish within 2s (timeout)", rec["note"])
        self.assertEqual(checkin.NO_DELIVERY, rec["delivery"])
        self.assertEqual(["TERM"], self.lines("claude_signals"), "the run got TERM and nothing else")
        pid = self.calls()[0]["pid"]
        self.assertTrue(support.wait_until(lambda: not pid_alive(pid), 5), "no stub claude left behind")
        self.assertIn("CHECKIN outcome=timeout", text)
        self.assertTrue(supervisor._spent(rec))
        self.assertEqual([item["id"]], [i["id"] for i in outbox.due(sw, time.time())], "a timed-out run is not handed")
        self.assertFalse(supervisor.lock_busy(os.path.join(d, "checkin.lock")))

    def test_C9_slurm_timeout_detached(self):
        d, sw = self.slurm_sweep(name="c9", checkin_block={"timeout_secs": 2, "term_grace_secs": 1})
        item = self.parked(sw, key="crashed-exp_w-a1", experiment_id="exp_w")
        self.hold()
        stamp, rc = self.spawn_and_wait(sw, [item])
        self.assertEqual(5, rc)
        rec = self.record_of(d, stamp)
        self.assertEqual("timeout", rec["outcome"])
        self.assertNotIn("still-running", rec["outcome"], "the stub honored TERM")
        self.assertEqual(["TERM"], self.lines("claude_signals"))
        self.assertEqual(os.path.realpath(d), self.calls()[0]["env"].get("RX_SLURM_CHECKIN"))
        pid = self.calls()[0]["pid"]
        self.assertTrue(support.wait_until(lambda: not pid_alive(pid), 5), "no stub claude left behind")
        with open(os.path.join(d, "checkins", f"{stamp}.spawn.log")) as f:
            self.assertIn("CHECKIN outcome=timeout items=crashed-exp_w-a1", f.read())
        self.assertFalse(supervisor.lock_busy(os.path.join(d, "checkin.lock")))

    def test_kill_preserves_items(self):
        """The wrapper-level twin of the outbox's V4 case: a SIGTERM to the child mid-run costs a run,
        never a finding — the items are untouched on disk and due again, the loss is recorded."""
        d, sw = self.local_sweep()
        item = self.parked(sw)
        before = dict(self.items(d)[item["id"]])
        self.hold()
        stamp, _text = quiet(checkin.spawn, sw, [item])
        self.assertTrue(self.wait_calls(1, 20))
        proc = checkin.LAST_CHILD
        proc.terminate()  # SIGTERM to the wrapper while the model run is in flight
        rc = support.child_exit(proc, 20)
        self.assertEqual(5, rc)
        rec = self.record_of(d, stamp)
        self.assertEqual(checkin.LOST_OUTCOME, rec["outcome"])
        self.assertIn("told to stop (SIGTERM)", rec["note"])
        self.assertEqual(["TERM"], self.lines("claude_signals"), "the run was sent TERM (never KILL) and nothing else")
        pid = self.calls()[0]["pid"]
        self.assertTrue(support.wait_until(lambda: not pid_alive(pid), 5), "no stub claude left behind")
        after = self.items(d)[item["id"]]
        self.assertEqual(
            {**before, "handed_stamp": stamp, "handed_at": after["handed_at"], "hands": 1},
            after,
            "untouched but for the hand-out",
        )
        self.assertFalse(outbox.handed(after, common.read_records(d), time.time(), sw.limits))
        self.assertEqual([item["id"]], [i["id"] for i in outbox.due(sw, time.time())])
        self.assertTrue(supervisor._spent(rec), "a lost run spent a model: it paces min_gap and counts toward the cap")
        self.assertFalse(supervisor.lock_busy(os.path.join(d, "checkin.lock")))


class LostNoteTests(CheckinCase):
    """The lost-note guard: work without a note is still work."""

    ERROR_JSON = json.dumps({"type": "result", "subtype": "error_max_turns", "is_error": True, "result": "ran out"})

    def test_x2_a_run_that_closed_items_and_died_parks_one_describe_item(self):
        d, sw = self.local_sweep()
        item = self.parked(sw)
        # the pass escalated the entry before it handed the item on: `rx.py resolve` refuses a run while it reads `crashed`
        manifest = support.read_json(os.path.join(d, "manifest.json"))
        manifest["experiments"][0]["status"] = "escalated"
        support.write_json(os.path.join(d, "manifest.json"), manifest)
        self.write_ctl("claude_resolve", "")  # the run closes the item it was handed …
        self.write_ctl("claude_json", self.ERROR_JSON)  # … and then dies without a note
        stamp, rc = self.spawn_and_wait(sw, [item])
        self.assertEqual(5, rc)
        rec = self.record_of(d, stamp)
        self.assertEqual(("error:error_max_turns", [item["id"]]), (rec["outcome"], rec["closed"]))
        self.assertEqual([f"{item['id']} rc=0 resolved {item['id']} by=model"], self.lines("claude_resolves"))

        key = f"checkin_lost-{stamp}"
        self.assertEqual([key], sorted(self.items(d)), "exactly one item, and the closed one is gone")
        lost = self.items(d)[key]
        kind, guard = triage.CATEGORY_RESIDUE["checkin_lost"]
        self.assertEqual(
            ("checkin_lost", kind, guard, "warning", "error:error_max_turns", [item["id"]], stamp),
            (
                lost["category"],
                lost["kind"],
                lost["guard"],
                lost["severity"],
                lost["reason"],
                lost["closed"],
                lost["stamp"],
            ),
        )
        self.assertIn(f"ended error:error_max_turns after closing: {item['id']}", lost["excerpt"])
        self.assertIn(rec["note_path"], lost["excerpt"], "the note that never arrived is named")
        self.assertEqual([key], [i["id"] for i in outbox.due(sw, time.time())], "due: a supervisor hands it next pass")
        self.assertEqual("R4", kind, "the lost note is described, never diagnosed again")
        self.assertEqual([], self.events(d, "checkin_spawn")[1:], "the wrapper spawns nothing itself")
        _rc, text = quiet(cli.main, ["checkin", "--sweep-dir", d, "--log"])
        self.assertIn(f"closed={item['id']}", text)

        # depth 1: a run that dies having closed only the lost-note item mints no second one
        stamp2, rc2 = self.spawn_and_wait(sw, [lost])
        self.assertEqual((5, [key]), (rc2, self.record_of(d, stamp2)["closed"]))
        self.assertEqual([], sorted(self.items(d)), "the chain stops: the loss is in the record, not a new item")

    def test_x2_a_run_that_closed_nothing_parks_no_item(self):
        d, sw = self.local_sweep()
        item = self.parked(sw, key="crashed-exp_002-a1", experiment_id="exp_002")
        self.write_ctl("claude_json", self.ERROR_JSON)  # dies, having closed nothing
        stamp, rc = self.spawn_and_wait(sw, [item])
        self.assertEqual((5, []), (rc, self.record_of(d, stamp)["closed"]))
        self.assertEqual([item["id"]], sorted(self.items(d)), "no lost-note item: there is nothing to report")
        self.assertEqual([item["id"]], [i["id"] for i in outbox.due(sw, time.time())], "the item is due again as before")

    def test_x2_an_ok_run_records_what_it_closed_and_parks_nothing(self):
        d, sw = self.local_sweep()
        item = self.parked(sw, key="crashed-exp_003-a1", experiment_id="exp_003")
        self.write_ctl("claude_resolve", "")
        self.set_result("done\nDELIVERY mode=sendmessage target=owner-1 ok=yes")
        stamp, rc = self.spawn_and_wait(sw, [item])
        self.assertEqual((0, [item["id"]]), (rc, self.record_of(d, stamp)["closed"]))
        self.assertEqual([], sorted(self.items(d)), "an ok run delivered its own note: nothing to park")


class NoBinaryTests(CheckinCase):
    def test_L9_no_binary(self):
        with mock.patch.dict(os.environ, {"RX_CLAUDE_BIN": "/nonexistent/claude"}):
            d, sw = self.local_sweep()
            item = self.parked(sw)
            stamp, text = quiet(checkin.spawn, sw, [item], False)
            self.assertIsNone(stamp)
            self.assertIsNone(checkin.LAST_CHILD, "no Popen without a binary")
            self.assertEqual([], self.calls())
            records = common.read_records(d)
            self.assertEqual(1, len(records))
            rec = records[0]
            self.assertEqual(RECORD_FIELDS, set(rec))
            self.assertEqual(
                ("failed:no-binary", [item["id"]], ["R1"], "opus", None, None, checkin.NO_DELIVERY),
                (rec["outcome"], rec["items"], rec["kinds"], rec["model"], rec["rc"], rec["started_at"], rec["delivery"]),
            )
            self.assertIn("no claude binary (RX_CLAUDE_BIN / limits.claude_bin / PATH / ~/.local/bin)", rec["note"])
            self.assertIn("CHECKIN outcome=failed:no-binary", text)
            stored = self.items(d)[item["id"]]
            self.assertEqual(
                (rec["stamp"], 1), (stored["handed_stamp"], stored["hands"]), "handed, so the record is what says not handed"
            )
            self.assertEqual([item["id"]], [i["id"] for i in outbox.due(sw, time.time())], "due again at once")
            self.assertEqual(0, common.daily_count(d, time.time()), "nothing was spent")
            self.assertEqual([common.alert_body("no_binary")], [ev["detail"] for ev in self.events(d, "alert")])
            self.assertEqual([], self.events(d, "checkin_spawn"))
            # the supervisor's own decision path: the spawn returns None, so no last_spawn_at; the alert is not repeated
            sup = supervisor.Supervisor(d, interval=1)
            quiet(sup.maybe_spawn)
            self.assertIsNone(sup.state["last_spawn_at"])
            self.assertEqual(2, len(common.read_records(d)))
            self.assertEqual(2, self.items(d)[item["id"]]["hands"])
            self.assertEqual(1, len(self.events(d, "alert")), "one no_binary alert inside REALERT_SECS")
            # the child typed by hand: exit 4 and a record
            outbox.hand(sw, [self.items(d)[item["id"]]], "hand-stamp", time.time())
            rc, text = quiet(checkin.run, d, "hand-stamp")
            self.assertEqual(4, rc)
            self.assertEqual("failed:no-binary", self.record_of(d, "hand-stamp")["outcome"])
            self.assertEqual([], self.calls())

    def test_C15_no_binary_supervisor_keeps_beating(self):
        """A real supervisor whose spawns find no binary: one `failed:no-binary` record per hand, the
        item exhausted after three, the clock never misses a beat. The judgment item is one the pass
        never re-derives (attempt 7 of an entry that is running), so the in-pass triage — which
        classifies the flags of THIS pass — leaves it exactly as parked."""
        with mock.patch.dict(os.environ, {"RX_CLAUDE_BIN": "/nonexistent/claude"}):
            token = self.token()
            key = "crashed-exp_001-a7"
            d = self.sweep(
                [support.entry("exp_001", os.path.join(self.tmp.name, "long.log"), token, support.loop_cmd(token))],
                checkin=self.limits(),
            )
            self.parked(local.load(d), key=key, attempt=7, guard="root-cause it")
            rc, proc, text = self.start_supervisor(d, interval=1)
            self.assertEqual(0, rc, text)
            self.assertTrue(support.wait_until(lambda: len(common.read_records(d)) >= 3, 30), "one no-binary record per hand")
            self.assertTrue(
                support.wait_until(lambda: bool(self.items(d).get(key, {}).get("exhausted_at")), 15),
                "the fourth sighting exhausts the item",
            )
            self.assertIsNone(proc.poll(), "the supervisor is alive")
            beat = common.read_heartbeat(d)
            self.assertTrue(
                support.wait_until(lambda: common.read_heartbeat(d)["pass"] > beat["pass"], 10), "and still passing"
            )
            records = common.read_records(d)
            self.assertEqual(3, len(records), "no fourth hand")
            self.assertEqual({"failed:no-binary"}, {r["outcome"] for r in records})
            self.assertEqual([[key]] * 3, [r["items"] for r in records])
            stored = self.items(d)[key]
            self.assertEqual(("R4", 3, outbox.EXHAUSTED_GUARD), (stored["kind"], stored["hands"], stored["guard"]))
            alerts = [ev["detail"] for ev in self.events(d, "alert")]
            self.assertEqual(1, alerts.count(common.alert_body("no_binary")))
            self.assertEqual(1, alerts.count(common.alert_body("hands_exhausted", item=key)))
            self.assertEqual([], self.calls())
            self.assertIsNone(self.state_of(d)["last_spawn_at"])
            self.assertEqual("running", self.entries(d)["exp_001"]["status"])
            self.stop_supervisor(d, proc)
            self.assertEqual("stopped", self.state_of(d)["sweep_status"])


class GuardTests(unittest.TestCase):
    def guard(self, rules, command: str) -> str:
        argv = [sys.executable, RX_GUARD] + (["--rules", rules] if rules else [])
        payload = json.dumps({"tool_name": "Bash", "tool_input": {"command": command}})
        proc = subprocess.run(argv, input=payload, capture_output=True, text=True, timeout=30, check=False)
        self.assertEqual(0, proc.returncode, f"a hook must always exit 0: {command!r}")
        return proc.stdout

    def reason(self, out: str) -> str:
        decision = json.loads(out)["hookSpecificOutput"]
        self.assertEqual(("PreToolUse", "deny"), (decision["hookEventName"], decision["permissionDecision"]))
        return decision["permissionDecisionReason"]

    def test_marker_cannot_be_dropped_or_blanked(self):
        """`env -u RX_SLURM_CHECKIN rx.py stop` and its spellings lift every rx.py refusal: both rule sets deny them."""
        for command in (
            "env -u RX_SLURM_CHECKIN python3 rx.py stop --cancel --sweep-dir /m",
            "env -uRX_LOCAL_CHECKIN python3 rx.py stop",
            "RX_SLURM_CHECKIN= python3 rx.py stop --cancel",
            "RX_SLURM_CHECKIN=0 python3 rx.py stop",
            "export RX_LOCAL_CHECKIN=; python3 rx.py stop",
            "unset RX_SLURM_CHECKIN && python3 rx.py stop",
            "env -i python3 rx.py stop",
            "env -i PATH=$PATH python3 rx.py stop",
            "env FOO=1 -u X python3 rx.py stop",
            "env - python3 rx.py stop",
            "env --ignore-environment python3 rx.py stop",
            "env --unset=FOO python3 rx.py stop",
            "env -S 'python3 rx.py stop'",
            "exec -c python3 rx.py stop",
            "bash -c 'unset RX_SLURM_CHECKIN; python3 rx.py stop'",
        ):
            for rules in ("slurm", "local", None):
                self.assertIn("check-in markers", self.reason(self.guard(rules, command)), f"{rules}: {command}")
        for command in (
            "env FOO=1 python3 rx.py status",
            "env -C /d python3 x.py",
            "printenv PATH",
            "python3 rx.py edit --id e1 reset",
        ):
            for rules in ("slurm", "local"):
                self.assertEqual("", self.guard(rules, command), f"{rules}: {command}")

    def test_test_seam_variable_cannot_be_named(self):
        """`RX_TEST_SEAMS=1` would switch on the pointer `ssh_base` override: both rule sets deny a command naming it."""
        for command in (
            "RX_TEST_SEAMS=1 python3 rx.py status --sweep-dir /m",
            "export RX_TEST_SEAMS=1; python3 rx.py tick --no-submit",
            "env RX_TEST_SEAMS=1 python3 rx.py status",
        ):
            for rules in ("slurm", "local", None):
                self.assertIn("RX_TEST_SEAMS", self.reason(self.guard(rules, command)), f"{rules}: {command}")

    def test_respawn_outside_the_environment_is_denied(self):
        """A command re-spawned by tmux/screen/systemd-run/crontab/at/batch/nohup/setsid/disown/daemonize runs without
        the check-in marker: both rule sets deny it as a command, however it is prefixed. A mention in a note is not."""
        for command in (
            "tmux new-session -d 'python3 rx.py stop'",
            "screen -d -m python3 rx.py stop",
            "systemd-run --user python3 rx.py stop",
            "echo '* * * * * x' | crontab -",
            "crontab /tmp/cron",
            "echo x | at now + 1 minute",
            "batch < job.sh",
            "nohup python3 rx.py stop",
            "cd /m && setsid python3 rx.py stop",
            "sudo daemonize /bin/x",
            "(sleep 1; python3 rx.py stop) & disown",
            "FOO=1 /usr/bin/tmux new -d x",
            "bash -c 'nohup python3 rx.py stop'",
        ):
            for rules in ("slurm", "local", None):
                self.assertIn("check-in marker", self.reason(self.guard(rules, command)), f"{rules}: {command}")
        for command in ("echo 'look at the log at 5pm'", "python3 rx.py status --at x", "cat attach.txt", "grep batch log"):
            for rules in ("slurm", "local"):
                self.assertEqual("", self.guard(rules, command), f"{rules}: {command}")

    def test_namespace_and_sandbox_launchers_are_denied(self):
        """`unshare`, `nsenter`, `bwrap`, `chroot`, `firejail`, `systemd-nspawn`, `proot` hide the check-in's ancestors
        in a new PID or user namespace: denied as a command in both rule sets, allowed as a word in a note."""
        for command in (
            "unshare -rp --fork python3 rx.py stop --cancel",
            "sudo nsenter -t 1 -p python3 rx.py stop",
            "bwrap --unshare-pid --bind / / python3 rx.py stop",
            "cd /m && chroot /x python3 rx.py stop",
            "env -i firejail python3 rx.py stop",
            "systemd-nspawn -D /x python3 rx.py stop",
            "FOO=1 /usr/bin/proot -r /x python3 rx.py stop",
            "bash -c 'unshare -U python3 rx.py stop'",
        ):
            for rules in ("slurm", "local", None):
                self.assertIn("check-in marker", self.reason(self.guard(rules, command)), f"{rules}: {command}")
        for command in ("echo 'we should not unshare here'", "grep chroot log", "python3 rx.py status --root x"):
            for rules in ("slurm", "local"):
                self.assertEqual("", self.guard(rules, command), f"{rules}: {command}")

    def test_claude_files_and_pushed_code_are_denied(self):
        """CLAUDE.md, CLAUDE.local.md and `.claude/` (loaded into later sessions), `stage/runner/**` and
        `stage/manifest.json` (a push sends them to the cluster) are runner files for the write tools."""
        with tempfile.TemporaryDirectory(prefix="rx-guard-") as tmp:
            sweep = os.path.join(os.path.realpath(tmp), "sweep")
            os.makedirs(os.path.join(sweep, "stage", "sbatch"))
            module = load_guard_module()
            for path in (
                "CLAUDE.md",
                "CLAUDE.local.md",
                ".claude/settings.json",
                ".claude/agents/x.md",
                "sub/CLAUDE.md",
                "stage/runner/train.py",
                "stage/runner/a/b.py",
                "stage/manifest.json",
            ):
                for tool in ("Edit", "Write"):
                    out = module.write_violation(tool, {"file_path": os.path.join(sweep, path)}, sweep, sweep)
                    self.assertIn("belongs to the runner", out or "", path)
            for path in ("stage/sbatch/a.sh", "report.md", "stage/runner.md", "claude.md.txt", "notes/stage/manifest.json"):
                self.assertIsNone(
                    module.write_violation("Write", {"file_path": os.path.join(sweep, path)}, sweep, sweep), path
                )

    def test_L12_guard(self):
        module = load_guard_module()
        for command in ("kill -TERM 123", "pkill -f train", "killall python", "git push origin", 'ssh box "pkill -f train"'):
            self.assertIn("check-in bounds", self.reason(self.guard("local", command)), command)
        for command in (
            "echo killed",
            "grep stall_autokill x",
            "git log",
            "git stash push",
            "git log --grep push",
            "python3 rx.py edit --sweep-dir /x fail --id e",  # local keeps v1's rule set: no edit-fail rule
        ):
            self.assertEqual("", self.guard("local", command), command)
        for command in (
            "scancel 1",
            'ssh caldera "cd /x && scancel 123"',
            "scontrol show job 7",
            'ssh caldera "python3 r/manifest_helper.py fail --job 3"',
            "git push origin main",
            "git -C /p push",
            "git -c x=y push",
            "git -c x=y -C /p push",
            "git --git-dir /x push",
            "git --work-tree /x push",
            "git --git-dir .git push",
            "/usr/bin/git push",
            "sbatch x.sbatch && override-quota",
        ):
            self.assertIn("Invariant 14", self.reason(self.guard("slurm", command)), command)
        # the one added regex: `rx.py edit … fail` is denied with R_HELPER_FAIL's text, under --rules slurm and the default
        for command in (
            f"{paths.RX_CMD} edit --sweep-dir /m fail --id exp_007",
            "rx.py edit fail --id e",
            "rx.py edit --sweep-dir /m reset --id e; rx.py edit --sweep-dir /m fail --id e",
            "rx.py edit --sweep-dir=/m --id e fail",
        ):
            for rules in ("slurm", None):
                self.assertEqual(module.R_HELPER_FAIL, self.reason(self.guard(rules, command)), f"{rules}: {command}")
        # a raw remote command is denied in BOTH rule sets (slurm transports only through rx.py;
        # the local runner has no remote at all), while the rx.py transports and a mention stay allowed
        for command in (
            "ssh caldera 'sacct -j 1 -X -P'",
            "rsync -az host:/a /b",
            "cd x && ssh h ls",
            "env ssh h",
            "env -i ssh h",
            "env -u X ssh h",
            "VAR=1 ssh h",
            "exec ssh h",
            "timeout 5 ssh h",
            "timeout -s KILL 5 ssh h",
            "nice ssh h",
            "nice -n 5 ssh h",
            "setsid ssh h",
            "stdbuf -o0 ssh h",
            "/usr/bin/ssh h ls",
            "./scp a h:b",
            "\\ssh h",
            "x=$(rsync -az h:/a /b)",
            "sudo -u me sftp h",
            "if ! ssh h true; then echo down; fi",
            "for h in a b; do ssh $h ls; done",
            "true && ( ssh h ls )",
            "{ scp a h:b; }",
        ):
            for rules in ("slurm", "local"):
                self.assertEqual(module.R_RAW_REMOTE, self.reason(self.guard(rules, command)), f"{rules}: {command}")
        for command in (
            f"{paths.RX_CMD} remote tail --sweep-dir d --path p",
            f"{paths.RX_CMD} remote throttle --sweep-dir d",
            "python3 rx.py transport-check --ssh-host caldera",
            'echo "use rsync later"',
            'python3 rx.py edit --sweep-dir /m escalate --id e --fix "node unreachable (ssh rc 255)"',
            'python3 rx.py edit --sweep-dir /m escalate --id e --fix "if ssh fails again, do not retry"',
            "FOO=1 python3 rx.py fetch --sweep-dir d --what manifest",
            "sshfs h:/a /b",
            "/opt/rsync-tools/x",
            "cat ~/.ssh/config",
            "echo ${ssh_host}",
            "git --git-dir .git status",
        ):
            for rules in ("slurm", "local"):
                self.assertEqual("", self.guard(rules, command), f"{rules}: {command}")
        for command in (
            "rx.py edit --sweep-dir /m reset --id e",
            "rx.py edit --sweep-dir /m escalate --id e",
            "rx.py edit --sweep-dir /m --set fail_fast=1",
            'rx.py edit --sweep-dir /m reset --id e --fix "fail fast"',  # `fail` in the fix text, not the action
            "rx.py edit --sweep-dir /m escalate --id fail-3",  # nor in the entry's id
            "rx.py resolve --sweep-dir /m --item fail-1",
            "python3 m/manifest_helper.py reset --job 3",
            "squeue -u me",
            "sbatch stage/sbatch/a.sbatch",
            "python3 rx.py push --sweep-dir x",
        ):
            self.assertEqual("", self.guard("slurm", command), command)

        # fail-open: garbled stdin, a non-Bash tool, an unknown rule set (degrades to slurm)
        def raw(rules: str, stdin: str):
            argv = [sys.executable, RX_GUARD, "--rules", rules]
            return subprocess.run(argv, input=stdin, capture_output=True, text=True, timeout=30, check=False)

        proc = raw("local", "not json at all")
        self.assertEqual((0, ""), (proc.returncode, proc.stdout))
        proc = raw("local", json.dumps({"tool_name": "Read", "tool_input": {"file_path": "scancel"}}))
        self.assertEqual((0, ""), (proc.returncode, proc.stdout))
        proc = raw("bogus", json.dumps({"tool_name": "Bash", "tool_input": {"command": "scancel 1"}}))
        self.assertEqual(0, proc.returncode)
        self.assertIn("Invariant 14", self.reason(proc.stdout))

    def test_local_gpu_rules(self):
        """Freeing or resetting a GPU is a user-session action (run-experiments crash.md): `nvidia-smi
        --gpu-reset`/`-r` and `fuser -k` are denied by the local rules, whole-word and inside quoting."""
        module = load_guard_module()
        for command in (
            "nvidia-smi -r -i 0",
            "nvidia-smi -i 0 -r",
            "sudo nvidia-smi --gpu-reset -i 1",
            "/usr/bin/nvidia-smi --gpu-reset",
            'ssh box "nvidia-smi -r -i 0"',
            "fuser -k /dev/nvidia0",
            "fuser -vk /dev/nvidia1",
            "fuser -km /dev/nvidia*",
            "fuser --kill 8080/tcp",
            "nvidia-smi -q; fuser -k /dev/nvidia0",
        ):
            self.assertEqual(module.R_DEVICE, self.reason(self.guard("local", command)), command)
        for command in (
            "nvidia-smi",
            "nvidia-smi -q -i 0",
            "nvidia-smi --query-gpu=memory.used --format=csv",
            "nvidia-smi -rac",  # application clocks, not the device
            "nvidia-smi -q | grep -r Retired",  # that -r is grep's
            "fuser -v /dev/nvidia0",
            "fuser -v /dev/nvidia0 2>&1 | head -k",
            "ls /tmp/my-kfile && fuser -m /mnt",
        ):
            self.assertEqual("", self.guard("local", command), command)

    def test_kill_and_gpu_rules_in_both_rule_sets(self):
        """A SLURM check-in runs on the user's machine as well, beside the supervisor: killing a process and
        freeing or resetting a GPU are denied under `--rules slurm` (and the default) as under `--rules local`."""
        module = load_guard_module()
        for command, reason in (
            ("kill 123", module.R_KILL),
            ("pkill -f train", module.R_KILL),
            ("nvidia-smi -r -i 0", module.R_DEVICE),
            ("fuser -k /dev/nvidia0", module.R_DEVICE),
        ):
            for rules in ("local", "slurm", None):
                self.assertEqual(reason, self.reason(self.guard(rules, command)), f"{rules}: {command}")
        for command in ("echo killed", "grep stall_autokill x", "nvidia-smi -q -i 0", "fuser -v /dev/nvidia0"):
            self.assertEqual("", self.guard("slurm", command), command)

    def test_write_check(self):
        """Edit/Write/MultiEdit/NotebookEdit outside `--allow-dir` are denied under either rule set; inside it,
        relative to `cwd`, or with no `--allow-dir` at all (a settings file older than the check) they pass.
        Paths are resolved: `..`, `~`, a symlink out of the folder, a sibling sharing the folder's prefix."""
        module = load_guard_module()
        with tempfile.TemporaryDirectory(prefix="rx-guard-") as tmp:
            tmp = os.path.realpath(tmp)
            sweep = os.path.join(tmp, "sweep")
            os.makedirs(os.path.join(sweep, "checkins"))
            os.symlink(tmp, os.path.join(sweep, "out"))

            def write(tool, path, cwd=sweep, allow_dir=sweep, rules="local"):
                field = "notebook_path" if tool == "NotebookEdit" else "file_path"
                payload = {"tool_name": tool, "tool_input": {field: path}, "cwd": cwd}
                argv = [sys.executable, RX_GUARD, "--rules", rules] + (["--allow-dir", allow_dir] if allow_dir else [])
                proc = subprocess.run(argv, input=json.dumps(payload), capture_output=True, text=True, timeout=30)
                self.assertEqual(0, proc.returncode, "a hook must always exit 0")
                return proc.stdout

            for tool, path, cwd in (
                ("Edit", os.path.join(sweep, "diagnosis_exp_001.md"), sweep),
                ("Write", os.path.join(sweep, "report.md"), tmp),
                ("MultiEdit", os.path.join(sweep, "checkins", "x.md"), sweep),
                ("NotebookEdit", os.path.join(sweep, "a.ipynb"), sweep),
                ("Write", "report.md", sweep),  # relative to cwd
                ("Write", "sweep/report.md", tmp),
            ):
                for rules in ("local", "slurm"):
                    self.assertEqual("", write(tool, path, cwd, rules=rules), (tool, path, cwd, rules))
            for tool, path, cwd, resolved in (
                ("Edit", os.path.join(tmp, "train.py"), sweep, os.path.join(tmp, "train.py")),
                ("Write", "report.md", tmp, os.path.join(tmp, "report.md")),
                ("Write", "../escape.md", sweep, os.path.join(tmp, "escape.md")),
                ("Edit", os.path.join(sweep, "out", "train.py"), sweep, os.path.join(tmp, "train.py")),  # symlink
                ("Write", sweep + "2/x.md", sweep, sweep + "2/x.md"),  # a sibling with the same prefix
                ("NotebookEdit", os.path.join(tmp, "a.ipynb"), sweep, os.path.join(tmp, "a.ipynb")),
                (
                    "MultiEdit",
                    "~/.claude/settings.json",
                    sweep,
                    os.path.realpath(os.path.expanduser("~/.claude/settings.json")),
                ),
            ):
                for rules in ("local", "slurm"):
                    self.assertEqual(
                        module.R_WRITE_OUTSIDE.format(tool=tool, path=resolved, root=sweep),
                        self.reason(write(tool, path, cwd, rules=rules)),
                        (tool, path, cwd, rules),
                    )
            self.assertIn("writes stay under the sweep folder", module.R_WRITE_OUTSIDE)
            self.assertIn("goes into your note", module.R_WRITE_OUTSIDE)
            # no --allow-dir: no opinion on writes (a settings file written before the check), Bash still checked
            self.assertEqual("", write("Write", os.path.join(tmp, "train.py"), allow_dir=None))
            # a --rules value this build does not know drops to the slurm set, never the write check
            outside = os.path.join(tmp, "train.py")
            self.assertEqual(
                module.R_WRITE_OUTSIDE.format(tool="Write", path=outside, root=sweep),
                self.reason(write("Write", outside, rules="bogus")),
            )
            argv = [sys.executable, RX_GUARD, "--rules", "local", "--allow-dir", sweep]
            bash = {"tool_name": "Bash", "tool_input": {"command": "kill 1"}, "cwd": sweep}
            proc = subprocess.run(argv, input=json.dumps(bash), capture_output=True, text=True, timeout=30)
            self.assertEqual(module.R_KILL, self.reason(proc.stdout))
            # fail open: a garbled tool_input, a missing path, a non-write tool
            for payload in (
                {"tool_name": "Write", "tool_input": "not a dict", "cwd": sweep},
                {"tool_name": "Edit", "tool_input": {}, "cwd": sweep},
                {"tool_name": "Read", "tool_input": {"file_path": os.path.join(tmp, "train.py")}, "cwd": sweep},
            ):
                proc = subprocess.run(argv, input=json.dumps(payload), capture_output=True, text=True, timeout=30)
                self.assertEqual((0, ""), (proc.returncode, proc.stdout), payload)

    def test_runner_files_are_denied(self):
        """Inside the sweep folder the write tools may not touch the runner's own files: each name in
        RUNNER_FILES at the folder's top, and anything under `attention/`, however the path is spelled (relative,
        through `..`, through a symlink). The reason names the file and the `rx.py` verb that changes it. What a
        check-in writes stays allowed: a diagnosis, report.md, notes under `checkins/`, a new attempt's sbatch
        under `stage/sbatch/`, and a file that only shares a runner file's name one folder down."""
        module = load_guard_module()
        with tempfile.TemporaryDirectory(prefix="rx-guard-") as tmp:
            tmp = os.path.realpath(tmp)
            sweep = os.path.join(tmp, "sweep")
            os.makedirs(os.path.join(sweep, "attention", "resolved"))
            os.makedirs(os.path.join(sweep, "checkins"))
            os.symlink(os.path.join(sweep, "state.json"), os.path.join(sweep, "notes.md"))

            def write(tool, path, rules, cwd=sweep):
                field = "notebook_path" if tool == "NotebookEdit" else "file_path"
                payload = {"tool_name": tool, "tool_input": {field: path}, "cwd": cwd}
                argv = [sys.executable, RX_GUARD, "--rules", rules, "--allow-dir", sweep]
                proc = subprocess.run(argv, input=json.dumps(payload), capture_output=True, text=True, timeout=30)
                self.assertEqual(0, proc.returncode, "a hook must always exit 0")
                return proc.stdout

            tools = ("Edit", "Write", "MultiEdit", "NotebookEdit")
            # (the path as the tool names it, the path the reason names, the runner's name for it)
            denied = [(os.path.join(sweep, name), os.path.join(sweep, name), name) for name in sorted(module.RUNNER_FILES)]
            attention = os.path.join(sweep, "attention")
            denied += [
                (os.path.join(attention, "quota-b2.json"), os.path.join(attention, "quota-b2.json"), "attention"),
                (
                    os.path.join(attention, "resolved", "x.1.json"),
                    os.path.join(attention, "resolved", "x.1.json"),
                    "attention",
                ),
                (attention, attention, "attention"),
                ("state.json", os.path.join(sweep, "state.json"), "state.json"),  # relative to cwd
                ("checkins/../supervisor.stop", os.path.join(sweep, "supervisor.stop"), "supervisor.stop"),
                (os.path.join(sweep, "notes.md"), os.path.join(sweep, "state.json"), "state.json"),  # a symlink onto one
            ]
            for i, (path, resolved, name) in enumerate(denied):
                tool, rules = tools[i % len(tools)], ("local", "slurm")[i % 2]
                if name in module.RUNNER_DIRS:
                    what, verb = f"everything under `{name}/`", module.RUNNER_DIRS[name]
                else:
                    what, verb = f"`{name}`", module.RUNNER_FILES[name]
                self.assertEqual(
                    module.R_RUNNER_FILE.format(tool=tool, path=resolved, what=what, verb=verb),
                    self.reason(write(tool, path, rules)),
                    (tool, path, rules),
                )
            self.assertIn("belongs to the runner, and only `rx.py` changes it", module.R_RUNNER_FILE)
            self.assertIn("into your note", module.R_RUNNER_FILE)
            for verb in module.RUNNER_FILES.values():
                self.assertTrue(verb.strip(), "every runner file names what changes it")
            self.assertIn("`rx.py edit`", module.RUNNER_FILES["manifest.json"])
            self.assertIn("`rx.py resolve`", module.RUNNER_DIRS["attention"])
            for path in (
                "diagnosis_exp_001.md",
                "report.md",
                os.path.join("checkins", "20261110T120000.md"),
                os.path.join("stage", "sbatch", "exp_001__attempt2.sh"),
                os.path.join("checkins", "state.json"),
                "manifest.json.bak",
            ):
                for rules in ("local", "slurm"):
                    self.assertEqual("", write("Write", os.path.join(sweep, path), rules), (path, rules))
            # outside the folder the outside reason still wins, whatever the file is called
            outside = os.path.join(tmp, "state.json")
            self.assertEqual(
                module.R_WRITE_OUTSIDE.format(tool="Edit", path=outside, root=sweep),
                self.reason(write("Edit", outside, "local")),
            )

    def test_runner_file_table_covers_the_code(self):
        """RUNNER_FILES is written out in the guard, so this pins it against the runner code: rx.checkin's two
        name constants are in it, and every bare name the production modules pass to a path-building call
        (`os.path.join`, `Sweep.path`, `Sweep.lock`) or bind to a `*_NAME` constant is either in the guard's
        tables or listed below as not a runner file of the sweep folder. A new runner file fails here until it is
        classified."""
        module = load_guard_module()
        self.assertIn(checkin.SETTINGS_NAME, module.RUNNER_FILES)
        self.assertIn(checkin.LOCK_NAME, module.RUNNER_FILES)
        not_runner_files = {
            # what a check-in writes in the sweep folder (the skill's bounds)
            "report.md": "the report",
            "checkins": "notes; the wrapper's own logs sit beside them",
            "stage": "a mirror's staging folder: a check-in authors a new attempt's sbatch under it",
            "sbatch": "stage/sbatch/",
            # inside a runner folder already denied whole
            "resolved": "attention/resolved/",
            # cluster copies `rx.py fetch` writes on a mirror, read by people and check-ins, never by the runner
            "logs": "a mirror's fetched logs (and codesync's <project>/logs/*/manifest.json glob)",
            "fetched": "a mirror's fetched files",
            # not in a sweep folder at all
            "manifest.pushed.json": "stage/ on a mirror: the staged manifest after push",
            "survey.lock": "the survey's lock, in the machine state dir",
            "sweeps.json": "the machine registry",
            ".claude": "the home config dir",
            "state": "the machine state dir under ~/.claude",
            "sessions": "the harness's session registry under ~/.claude",
            "survey.log": "the cron line's log, in the machine state dir",
            "sweep_owner.py": "the ownership script beside rx.py",
            "detach.sh": "the detached-launch script beside rx.py",
            ".claude-plugin": "a plugin tree's manifest folder (rx.paths)",
            "plugin.json": "a plugin tree's manifest (rx.paths)",
            "check.sh": "a run-experiments script",
            "launch.sh": "a run-experiments script",
            "checkin_guard.py": "this hook",
            "rx.py": "the CLI",
            "run_all.sh": "the test gate",
            "tests": "the test folder",
            "clusters": "the cluster YAML folder",
            "resources": "a skill folder",
            "scripts": "a skill or repo folder",
            "skills": "the skills folder",
            "run-experiments": "a skill",
            "slurm-experiments": "a skill",
            "experiments": "codesync's sweep root",
            "slurm-sweeps": "codesync's sweep root",
            "up.txt": "transport-check's temp file",
            "down.txt": "transport-check's temp file",
        }
        protected = set(module.RUNNER_FILES) | set(module.RUNNER_DIRS)
        bare = re.compile(r"^[A-Za-z0-9_.-]+$")
        rx_dir = os.path.dirname(HERE)
        found: dict[str, str] = {}
        for path in sorted(os.listdir(rx_dir)) + sorted("backends/" + n for n in os.listdir(os.path.join(rx_dir, "backends"))):
            if not path.endswith(".py"):
                continue
            with open(os.path.join(rx_dir, path)) as f:
                tree = ast.parse(f.read())
            for node in ast.walk(tree):
                values = []
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr in ("join", "path", "lock")
                ):
                    values = node.args
                elif isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id.endswith("_NAME") for t in node.targets
                ):
                    values = [node.value]
                for value in values:
                    if isinstance(value, ast.Constant) and isinstance(value.value, str) and bare.match(value.value):
                        found.setdefault(value.value, f"{path}:{node.lineno}")
        unclassified = {name: where for name, where in found.items() if name not in protected and name not in not_runner_files}
        self.assertEqual({}, unclassified, "a new file name in the runner code: add it to RUNNER_FILES or to this list")
        self.assertEqual(set(), protected - set(found), "a guard entry no code uses")
        self.assertEqual(set(), set(not_runner_files) - set(found), "a stale entry in this list")


class SpawnDecisionTests(CheckinCase):
    def test_L13_done_final_spawn_blocks_on_lock(self):
        d = self.sweep(
            [support.entry("exp_001", "x.log", "t", "true", status="completed")],
            checkin=self.limits(timeout_secs=2),
            owner_session_name="owner-13",
        )
        self.set_result("report written\nDELIVERY mode=sendmessage target=owner-13 ok=yes")
        sup = supervisor.Supervisor(d, interval=1)
        quiet(sup.pass_once)
        self.assertEqual(("done", "R3"), (sup.state["sweep_status"], self.items(d)["done"]["kind"]))
        lock_path = os.path.join(d, "checkin.lock")
        released: list = []

        def hold_lock(seconds: float) -> None:
            with common.lock(lock_path, 0):
                time.sleep(seconds)
            released.append(time.time())

        with mock.patch.object(common, "HANDED_GRACE_SECS", 1):  # the final wait is timeout_secs + this: 3 s here
            # held past the deadline: no spawn, nothing handed, nothing run
            holder = threading.Thread(target=hold_lock, args=(4.5,))
            holder.start()
            time.sleep(0.3)
            result, _text = quiet(sup.maybe_spawn, True)
            holder.join()
            self.assertIsNone(result)
            self.assertIsNone(self.items(d)["done"]["handed_stamp"])
            self.assertEqual(([], None), (self.calls(), checkin.LAST_CHILD))
            # released inside the deadline: the final spawn waits, then goes through rx.checkin.spawn
            released.clear()
            holder = threading.Thread(target=hold_lock, args=(1.5,))
            holder.start()
            time.sleep(0.3)
            t0 = time.time()
            result, _text = quiet(sup.maybe_spawn, True)
            spawned_at = time.time()
            holder.join()
        self.assertIsNotNone(result, "spawned")
        self.assertGreaterEqual(spawned_at, released[0], "only after the holder let go")
        self.assertGreaterEqual(spawned_at - t0, 1.0, "it waited")
        self.assertIsNotNone(sup.state["last_spawn_at"])
        self.assertEqual(0, support.child_exit(checkin.LAST_CHILD, 30))
        rec = self.record_of(d, result)
        self.assertEqual(
            (["done"], ["R3"], "opus", "ok", True),
            (rec["items"], rec["kinds"], rec["model"], rec["outcome"], rec["delivery"]["ok"]),
        )
        self.assertEqual(result, self.items(d)["done"]["handed_stamp"])
        self.assertEqual([f"stamp={result} items=done final=True"], [ev["detail"] for ev in self.events(d, "checkin_spawn")])

    def test_L13b_done_resolves_only_after_the_report_is_written(self):
        """A headless run may not close `done` on an unwritten report: the first spawn's `rx.py resolve`
        is refused (rc 3) and the item stays open; the run that writes report.md first closes it."""
        d = self.sweep(
            [support.entry("exp_001", "x.log", "t", "true", status="completed")],
            checkin=self.limits(),
            owner_session_name="owner-13b",
        )
        self.set_result("report written\nDELIVERY mode=sendmessage target=owner-13b ok=yes")
        sup = supervisor.Supervisor(d, interval=1)
        quiet(sup.pass_once)
        self.assertEqual(("done", "R3"), (sup.state["sweep_status"], self.items(d)["done"]["kind"]))
        report = os.path.join(d, "report.md")
        self.assertEqual("slots", common.report_state(report), "the pass leaves the skeleton R3 stands for")
        self.write_ctl("claude_resolve", "")

        sw = local.load(d)
        self.spawn_and_wait(sw, [self.items(d)["done"]], final=True)
        self.assertEqual(1, len(self.lines("claude_resolves")), self.lines("claude_resolves"))
        refusal = self.lines("claude_resolves")[0]
        self.assertIn("done rc=3", refusal)
        self.assertIn("resolve refused", refusal)
        self.assertIn("SLOT", refusal)
        self.assertIn("done", self.items(d), "a refused item stays open")
        self.assertEqual([], self.events(d, "attention_resolved"))

        # the same item, handed again to a run that writes the report first: now it closes
        self.write_ctl("claude_report", "")
        self.spawn_and_wait(sw, [self.items(d)["done"]], final=True)
        self.assertEqual(2, len(self.lines("claude_resolves")), self.lines("claude_resolves"))
        self.assertEqual("done rc=0 resolved done by=model", self.lines("claude_resolves")[1])
        self.assertEqual("written", common.report_state(report))
        self.assertNotIn("done", self.items(d))
        details = [ev["detail"] for ev in self.events(d, "attention_resolved")]
        self.assertEqual(["done by=model report=written"], details)

    def test_end_to_end_one_spawn(self):
        """A real supervisor (`rx.py start`) spawns exactly one run through the stub, which resolves its item
        through `rx.py resolve` and ends its note with a DELIVERY line.

        The idle floor is 0 here: without nvidia-smi, check.sh can only corroborate a death by the log
        going idle for RX_IDLE_THRESHOLD_S, and every exit sits in a `contradictory` window that long —
        which the in-pass triage classifies R2, so it would draw runs of its own. A GPU box corroborates the
        death through `GPU=released` at once; the floor of 0 is that path. The second entry runs long, so
        the sweep's own `done` run cannot add a second spawn inside the case.
        """
        token_a, token_b = self.token(), self.token()
        # a real traceback head: that literal line is what the in-pass triage calls traceback-shaped (R1, not R4)
        crash = (
            'bash -c \'echo step 1; sleep 2; echo "Traceback (most recent call last):"; '
            f'echo "  File train.py, line 1"; echo "RuntimeError: boom"; exit 1\' {token_a}'
        )
        entries = [
            support.entry("exp_001", os.path.join(self.tmp.name, "a.log"), token_a, crash),
            support.entry("exp_002", os.path.join(self.tmp.name, "b.log"), token_b, support.loop_cmd(token_b)),
        ]
        d = self.sweep(
            entries, checkin={"enabled": True, "min_gap_secs": 0}, owner_session_name="owner-e2e", owner_session_id="s-e2e"
        )
        self.set_result(
            "Root cause: RuntimeError boom in the entry's own script.\nDELIVERY mode=sendmessage target=owner-e2e ok=yes"
        )
        self.write_ctl("claude_resolve", "")
        with mock.patch.dict(os.environ, {"RX_IDLE_THRESHOLD_S": "0"}):
            rc, proc, text = self.start_supervisor(d, interval=1)
        self.assertEqual(0, rc, text)

        def crashed_key():
            return next((k for k in self.items(d) if k.startswith("crashed-exp_001-")), None)

        def classified_or_closed():
            item = self.items(d).get(key)
            return "closed" if item is None else item.get("kind")

        self.assertTrue(support.wait_until(crashed_key, 40), "the crash lands as an item")
        key = crashed_key()
        marked_by_fixture = False
        if not support.wait_until(classified_or_closed, 3):
            item = self.items(d).get(key)
            if item is not None and not item.get("kind"):
                # `rx.triage` is not on disk: mark the item R1 the way triage would (the report says so)
                outbox.mark(local.load(d), item, kind="R1", guard="unpatterned traceback: root-cause it")
                marked_by_fixture = True
        self.assertTrue(support.wait_until(lambda: common.read_records(d), 40), "no record within 40 s")
        self.stop_supervisor(d, proc)
        records = common.read_records(d)
        self.assertEqual(1, len(records), records)
        rec = records[0]
        self.assertEqual(
            ("ok", 0, {"mode": "sendmessage", "target": "owner-e2e", "ok": True}), (rec["outcome"], rec["rc"], rec["delivery"])
        )
        self.assertEqual(([key], ["R1"], "opus"), (rec["items"], rec["kinds"], rec["model"]))
        calls = self.calls()
        self.assertEqual(1, len(calls), "exactly one model run")
        self.assertIn(f"{key} [R1]", calls[0]["argv"][1])
        self.assertEqual(os.path.realpath(d), calls[0]["env"].get("RX_LOCAL_CHECKIN"))
        self.assertEqual([f"{key} rc=0 resolved {key} by=model"], self.lines("claude_resolves"))
        resolved_dir = os.path.join(d, "attention", "resolved")
        resolved = [n for n in os.listdir(resolved_dir) if n.startswith(f"{key}.")]
        self.assertEqual(1, len(resolved), resolved)
        closed = support.read_json(os.path.join(resolved_dir, resolved[0]))
        self.assertEqual(("model", rec["stamp"], 1), (closed["resolved_by"], closed["handed_stamp"], closed["hands"]))
        self.assertEqual(1, len(self.events(d, "checkin_spawn")))
        self.assertIsNotNone(self.state_of(d)["last_spawn_at"])
        self.assertIn(self.entries(d)["exp_001"]["status"], ("escalated", "crashed"))
        E2E_NOTES.append(
            f"end_to_end_one_spawn: item {key} marked R1 by {'the fixture' if marked_by_fixture else 'the supervisor'} "
            f"(guard: {closed.get('guard')!r}; entry exp_001 ended {self.entries(d)['exp_001']['status']})"
        )


class VerbTests(CheckinCase):
    def test_C13_now_report_only(self):
        d, _sw = self.local_sweep(owner_session_name="owner-13")
        self.set_result("status: all quiet\nDELIVERY mode=sendmessage target=owner-13 ok=yes")
        self.hold()  # the run waits, so the request is read while it is still open
        rc, text = quiet(cli.main, ["checkin", "--sweep-dir", d, "--now", "--report-only"])
        self.assertEqual(0, rc, text)
        stamp = re.search(r"spawned stamp=(\S+)", text).group(1)
        manual = [i for i in self.items(d).values() if i["category"] == "manual"]
        self.assertEqual(1, len(manual))
        manual = manual[0]
        self.assertRegex(manual["id"], r"^manual-\d+$")
        self.assertEqual(
            ("R4", checkin.MANUAL_GUARD, True, "info", stamp, 1),
            (
                manual["kind"],
                manual["guard"],
                manual["report_only"],
                manual["severity"],
                manual["handed_stamp"],
                manual["hands"],
            ),
        )
        self.release()
        self.assertEqual(0, support.child_exit(checkin.LAST_CHILD, 30))
        # the note is the report: once it is on record the wrapper closes the request itself
        self.assertEqual({}, self.items(d))
        (closed,) = self.resolved(d).values()
        self.assertEqual((manual["id"], "supervisor"), (closed["id"], closed["resolved_by"]))
        argv = self.calls()[0]["argv"]
        prompt = argv[1]
        self.assertTrue(prompt.endswith(checkin.BACKENDS["local"]["report_only"]), prompt)
        self.assertIn("no supervisor restart, no reset, no relaunch, no fix, no report.", prompt)
        self.assertIn(f"{manual['id']} [R4] {checkin.MANUAL_GUARD}", prompt)
        self.assertEqual(["--model", "opus"], argv[2:4], "a status report runs on the sweep's model like every check-in")
        rec = self.record_of(d, stamp)
        self.assertEqual(([manual["id"]], ["R4"], "opus", "ok"), (rec["items"], rec["kinds"], rec["model"], rec["outcome"]))
        # every other due item rides along with the manual one
        d2, sw2 = self.local_sweep(name="with-items", owner_session_name="owner-13")
        item = self.parked(sw2, guard="root-cause it")
        rc, text = quiet(checkin.command, d2, now=True)
        self.assertEqual(0, rc, text)
        self.assertEqual(0, support.child_exit(checkin.LAST_CHILD, 30))
        argv = self.calls()[-1]["argv"]
        self.assertNotIn("Report only", argv[1])
        self.assertEqual(["--model", "opus"], argv[2:4])
        rec = common.read_records(d2)[-1]
        self.assertEqual({item["id"], "manual"}, {i.split("-")[0] if i.startswith("manual") else i for i in rec["items"]})
        # the slurm clause on a mirror dir
        d3, _sw3 = self.slurm_sweep(name="c13", owner_session_name="owner-13")
        rc, text = quiet(cli.main, ["checkin", "--sweep-dir", d3, "--now", "--report-only"])
        self.assertEqual(0, rc, text)
        self.assertEqual(0, support.child_exit(checkin.LAST_CHILD, 30))
        prompt = self.calls()[-1]["argv"][1]
        self.assertTrue(prompt.endswith(checkin.BACKENDS["slurm"]["report_only"]), prompt)
        self.assertIn("no resume, no `rx.py resolve`, no fix, no report.", prompt)
        self.assertNotIn("--resolve", prompt, "the flag is gone: the verb is `rx.py resolve --item KEY`")
        self.assertTrue(prompt.startswith(f"/{paths.SKILL_NS}slurm-experiments headless check-in — sweep c13"))
        # that clause forbids `rx.py resolve`, so only the wrapper can close the request: nothing stays open
        self.assertEqual({}, self.items(d3))
        self.assertEqual(["supervisor"], [item["resolved_by"] for item in self.resolved(d3).values()])
        # refusals: check-ins off (nothing written), a run in flight (nothing parked)
        d_off, _sw = self.local_sweep(name="off", checkin_block={"enabled": False})
        rc, text = quiet(cli.main, ["checkin", "--sweep-dir", d_off, "--now"])
        self.assertEqual((3, {}), (rc, self.items(d_off)), text)
        self.assertIn("skipped:disabled", text)
        with common.lock(os.path.join(d, "checkin.lock"), 0):
            rc, text = quiet(cli.main, ["checkin", "--sweep-dir", d, "--now"])
        self.assertEqual(3, rc)
        self.assertIn("refused: a check-in is running now", text)
        self.assertEqual({}, self.items(d), "nothing new parked")

    def test_a_status_request_left_open_does_not_make_a_crash_run_report_only(self):
        """A status request whose run failed stays open and is due again; handed with a crash item, the next
        run must be free to act on the crash, so only a hand-out of status requests alone is report-only."""
        d, sw = self.local_sweep()
        self.write_ctl("claude_rc", "1")
        rc, text = quiet(checkin.command, d, now=True, report_only=True)
        self.assertEqual(0, rc, text)
        self.assertEqual(5, support.child_exit(checkin.LAST_CHILD, 30))
        (manual,) = [i for i in self.items(d).values() if i["category"] == "manual"]
        self.assertTrue(manual["report_only"], "a failed run leaves the request open, as it was")
        os.remove(self.ctl_path("claude_rc"))
        crash = self.parked(sw, guard="root-cause it")
        due = outbox.due(sw, time.time())
        self.assertEqual({manual["id"], crash["id"]}, {i["id"] for i in due})
        self.set_result("done\nDELIVERY mode=sendmessage target=owner-1 ok=yes")
        self.spawn_and_wait(sw, due)
        self.assertNotIn("Report only", self.calls()[-1]["argv"][1], "the crash item gets a run that may act")

    def test_manual_item_shape(self):
        d, _sw = self.local_sweep()
        self.set_result("quiet\nDELIVERY mode=sendmessage target=owner-1 ok=yes")
        self.hold()  # the run waits, so the request is read while it is still open
        before = time.time()
        rc, text = quiet(checkin.command, d, now=True)
        self.assertEqual(0, rc, text)
        items = self.items(d)
        key = next(k for k in items if k.startswith("manual-"))
        item = items[key]
        self.assertEqual(set(outbox.ITEM_FIELDS) | {"report_only"}, set(item), "the whole schema plus the report-only flag")
        self.assertEqual(f"manual-{int(item['created_at'])}", key)
        self.assertGreaterEqual(item["created_at"], int(before))
        self.assertEqual(
            ("manual", "info", None, "manual", None, None, checkin.MANUAL_GUARD, 1, "R4", checkin.MANUAL_GUARD, None, False),
            (
                item["category"],
                item["severity"],
                item["experiment_id"],
                item["reason"],
                item["attempt"],
                item["log"],
                item["excerpt"],
                item["count"],
                item["kind"],
                item["guard"],
                item["hold_until"],
                item["report_only"],
            ),
        )
        self.assertEqual(1, item["hands"])
        self.assertEqual([f"info:manual key={key}"], [ev["detail"] for ev in self.events(d, "attention")])
        rc, text = quiet(cli.main, ["attention", "--sweep-dir", d])
        self.assertIn(f"{key:40} {'manual':16} R4    info", text)
        self.release()
        self.assertEqual(0, support.child_exit(checkin.LAST_CHILD, 30))
        self.assertIn(key, self.calls()[0]["argv"][1])
        self.assertEqual({}, self.items(d), "closed by the wrapper once the note is on record")

    def test_enable_disable_and_log(self):
        d, _sw = self.local_sweep()
        rc, text = quiet(cli.main, ["checkin", "--sweep-dir", d, "--disable"])
        self.assertEqual((0, "check-ins disabled for rxv2test\n"), (rc, text))
        block = self.manifest_of(d)["checkin"]
        self.assertEqual(
            (False, 0, 99), (block["enabled"], block["min_gap_secs"], block["max_per_day"]), "only `enabled` moved"
        )
        self.assertFalse(local.load(d).limits["enabled"])
        rc, text = quiet(cli.main, ["checkin", "--sweep-dir", d, "--enable"])
        self.assertEqual((0, "check-ins enabled for rxv2test\n"), (rc, text))
        self.assertTrue(local.load(d).limits["enabled"])
        m = self.manifest_of(d)
        m["checkin"] = "yes"  # garbled: replaced, not merged into
        support.write_json(os.path.join(d, "manifest.json"), m)
        rc, _text = quiet(cli.main, ["checkin", "--sweep-dir", d, "--enable"])
        self.assertEqual((0, {"enabled": True}), (rc, self.manifest_of(d)["checkin"]))
        with common.lock(os.path.join(d, "tick.lock"), 0), mock.patch.object(local, "EDIT_LOCK_SECS", 0.3):
            rc, text = quiet(cli.main, ["checkin", "--sweep-dir", d, "--disable"])
        self.assertEqual((5, True), (rc, "busy" in text))
        corrupt = os.path.join(self.tmp.name, "corrupt")
        os.makedirs(corrupt)
        with open(os.path.join(corrupt, "manifest.json"), "w") as f:
            f.write("{bad json")
        rc, text = quiet(cli.main, ["checkin", "--sweep-dir", corrupt, "--enable"])
        self.assertEqual((4, True), (rc, "manifest_unreadable" in text))
        # slurm: the pointer's limits.checkin block, everything else kept, the file format unchanged
        d2, _sw2 = self.slurm_sweep(name="m")
        rc, text = quiet(cli.main, ["checkin", "--sweep-dir", d2, "--disable"])
        self.assertEqual((0, "check-ins disabled for m\n"), (rc, text))
        pointer = support.read_json(os.path.join(d2, "pointer.json"))
        self.assertEqual(
            (False, 0, 300, "m"),
            (
                pointer["limits"]["checkin"]["enabled"],
                pointer["limits"]["checkin"]["min_gap_secs"],
                pointer["limits"]["poll_secs"],
                pointer["sweep_name"],
            ),
        )
        self.assertFalse(checkin._load_any(d2).limits["enabled"])
        rc, _text = quiet(cli.main, ["checkin", "--sweep-dir", d2, "--enable"])
        self.assertEqual((0, True), (rc, checkin._load_any(d2).limits["enabled"]))
        # --log
        rc, text = quiet(cli.main, ["checkin", "--sweep-dir", d, "--log"])
        self.assertEqual((0, "no check-in records\n"), (rc, text))
        with open(os.path.join(d, "checkins.jsonl"), "a") as f:
            for n in range(12):
                rec = {
                    "stamp": f"s{n:02d}",
                    "outcome": "ok",
                    "model": "opus",
                    "cost_usd": 0.5,
                    "delivery": {"mode": "push", "ok": False},
                    "note": f"note {n}",
                }
                f.write(json.dumps(rec) + "\n")
        rc, text = quiet(cli.main, ["checkin", "--sweep-dir", d, "--log"])
        lines = text.splitlines()
        self.assertEqual((0, 10), (rc, len(lines)))
        self.assertEqual("s02  ok  model=opus  cost=0.5  delivery=push/no  note 2", lines[0])
        self.assertEqual("s11  ok  model=opus  cost=0.5  delivery=push/no  note 11", lines[-1])
        # exactly one mode is required
        with self.assertRaises(SystemExit):
            quiet(cli.main, ["checkin", "--sweep-dir", d])
        with self.assertRaises(SystemExit):
            quiet(cli.main, ["checkin", "--sweep-dir", d, "--now", "--log"])


class HeadlessRefusalTests(support.SlurmCase):
    """What a user session decides is refused in the code of the verb itself under a check-in marker, not only by
    the guard: `edit … fail` on a mirror, `checkin --enable/--disable`, and `edit --set/--unset checkin`. Each
    refusal is one line and a non-zero exit; the same call from a user session goes through."""

    def test_edit_fail_on_a_mirror(self):
        d = self.mirror("hf")
        self.helper("RESULT=ok\nSTATUS=failed\n")
        with mock.patch.dict(os.environ, {"RX_SLURM_CHECKIN": "1"}):
            rc, text = quiet(cli.main, ["edit", "--sweep-dir", d, "fail", "--id", "e1"])
        self.assertEqual((2, cli.HEADLESS_FAIL_REFUSAL + "\n"), (rc, text))
        self.assertEqual([], self.helper_calls(), "refused before the burst")
        rc, text = quiet(cli.main, ["edit", "--sweep-dir", d, "fail", "--id", "e1"])
        self.assertEqual((0, True), (rc, text.startswith("EDIT fail id=e1 by=user applied")), text)
        self.assertEqual(1, len(self.helper_calls()))

    def test_checkin_switch(self):
        d = self.sweep([support.entry("exp_001", "/logs/e1.log", "t", "true")], checkin={"enabled": True})
        m = self.mirror("hc", checkin_block={"enabled": True})
        for sweep_dir, marker in ((d, "RX_LOCAL_CHECKIN"), (m, "RX_SLURM_CHECKIN")):
            for flag in ("--disable", "--enable"):
                with mock.patch.dict(os.environ, {marker: "1"}):
                    rc, text = quiet(cli.main, ["checkin", "--sweep-dir", sweep_dir, flag])
                self.assertEqual((2, cli.HEADLESS_CHECKIN_SWITCH_REFUSAL + "\n"), (rc, text), (sweep_dir, flag))
            self.assertTrue(checkin._load_any(sweep_dir).limits["enabled"], "nothing moved")
            rc, text = quiet(cli.main, ["checkin", "--sweep-dir", sweep_dir, "--disable"])
            self.assertEqual(0, rc, text)
            self.assertFalse(checkin._load_any(sweep_dir).limits["enabled"])
        for argv in (["--set", 'checkin={"enabled": false}'], ["--unset", "checkin"]):
            with mock.patch.dict(os.environ, {"RX_LOCAL_CHECKIN": "1"}):
                rc, text = quiet(cli.main, ["edit", "--sweep-dir", d, *argv])
            self.assertEqual((2, cli.HEADLESS_CHECKIN_SWITCH_REFUSAL + "\n"), (rc, text), argv)
        self.assertEqual({"enabled": False}, self.manifest_of(d)["checkin"], "untouched by the refused edits")
        rc, text = quiet(cli.main, ["edit", "--sweep-dir", d, "--set", 'checkin={"enabled": true}'])
        self.assertEqual(0, rc, text)
        self.assertEqual({"enabled": True}, self.manifest_of(d)["checkin"])

    def test_set_and_unset_together_is_a_usage_error(self):
        d = self.sweep([support.entry("exp_001", "/logs/e1.log", "t", "true")])
        before = self.manifest_of(d)
        with self.assertRaises(SystemExit) as caught:
            quiet(cli.main, ["edit", "--sweep-dir", d, "--set", "a=1", "--unset", "b"])
        self.assertEqual(2, caught.exception.code)
        self.assertEqual(before, self.manifest_of(d))


class LoadTests(CheckinCase):
    def test_C2_slurm_argv_deny_marker(self):
        project = os.path.join(self.tmp.name, "proj")
        os.makedirs(project)
        d, sw = self.slurm_sweep(name="c2", local_project_root=project, owner_session_name="owner-c2", owner_session_id="s-c2")
        self.assertEqual(
            ("slurm", "c2", True, 20, "opus"),
            (sw.backend, sw.name, sw.limits["enabled"], sw.limits["timeout_secs"], sw.limits["model"]),
        )
        self.assertEqual(("owner-c2", "s-c2"), (sw.owner["name"], sw.owner["session_id"]))
        item = self.parked(sw, key="crashed-exp_c2-a1", experiment_id="exp_c2", log="/fake/project/logs/run/exp_c2.out")
        self.set_result("note\nDELIVERY mode=sendmessage target=owner-c2 ok=yes")
        stamp, rc = self.spawn_and_wait(sw, [item])
        self.assertEqual(0, rc)
        call = self.calls()[0]
        argv = call["argv"]
        settings_path = os.path.join(d, "checkin.settings.json")
        self.assertEqual("-p", argv[0])
        self.assertTrue(
            argv[1].startswith(f"/{paths.SKILL_NS}slurm-experiments headless check-in — sweep c2, dir {d}."), argv[1]
        )
        self.assertIn("Invariant 14 in SKILL.md bounds you; never ask a question.", argv[1])
        self.assertIn("crashed-exp_c2-a1 [R1] exit (log tail: /fake/project/logs/run/exp_c2.out)", argv[1])
        self.assertEqual(
            [
                "--model",
                "opus",
                "--permission-mode",
                "dontAsk",
                "--max-turns",
                "40",
                "--output-format",
                "json",
            ],
            argv[2:10],
        )
        self.assertEqual(["--name", "c2-checkin", "--settings", settings_path, "--disallowedTools", TOOLS], argv[10:])
        with open(settings_path) as f:
            settings = json.load(f)
        # dontAsk runs only what an allow rule approves: the run gets reads in the sweep dir, the project and the two
        # skill folders, and the rx command, and nothing broader (no bare Read/Bash, never the stack's root, which in
        # a ~/.claude install is the whole config folder).
        allow = settings["permissions"]["allow"]
        reads = [f"Read(//{os.path.realpath(x).lstrip('/')}/**)" for x in (d, project, *checkin.CHECKIN_SKILL_DIRS)]
        self.assertEqual(
            [f"Edit(//{d.lstrip('/')}/**)", f"Write(//{d.lstrip('/')}/**)"]
            + list(dict.fromkeys(reads))
            + [f"Bash({paths.RX_CMD}:*)", f"Bash(python3 {paths.LAYOUT.rx_py}:*)"],
            allow,
        )
        self.assertNotIn(f"Read(//{os.path.realpath(paths.ROOT).lstrip('/')}/**)", allow)
        self.assertFalse([r for r in allow if r in ("Read", "Bash", "Bash(*)", "Read(**)")], allow)
        self.assertEqual(["Bash(scancel:*)", "Bash(scontrol:*)"], settings["permissions"]["deny"])
        self.assertEqual(GUARD_MATCHER, settings["hooks"]["PreToolUse"][0]["matcher"])
        self.assertEqual(f'python3 "{RX_GUARD}" --allow-dir {d}', settings["hooks"]["PreToolUse"][0]["hooks"][0]["command"])
        env = call["env"]
        self.assertEqual(os.path.realpath(d), env.get("RX_SLURM_CHECKIN"))
        self.assertNotIn("RX_LOCAL_CHECKIN", env)
        self.assertEqual([], [k for k in env if k.startswith(("CLAUDE_CODE_", "ANTHROPIC_")) or k in SESSION_MARKERS])
        self.assertEqual(project, call["cwd"])
        rec = self.record_of(d, stamp)
        self.assertEqual(
            ("ok", ["crashed-exp_c2-a1"], {"mode": "sendmessage", "target": "owner-c2", "ok": True}),
            (rec["outcome"], rec["items"], rec["delivery"]),
        )
        self.assertIn("crashed-exp_c2-a1", self.items(d), "the run left the item parked (the stub resolved nothing)")
        # pointer shapes: no checkin block reads as the default with the default knobs; a garbled one as off;
        # no sweep_name -> the basename
        legacy = os.path.join(self.tmp.name, "legacy")
        os.makedirs(legacy)
        support.write_json(os.path.join(legacy, "pointer.json"), {"sweep_name": "old", "limits": {"poll_secs": 60}})
        sw_legacy = checkin._load_any(legacy)
        self.assertEqual(
            (site_defaults.CHECKIN_ENABLED, "opus", 1800, "old"),
            (sw_legacy.limits["enabled"], sw_legacy.limits["model"], sw_legacy.limits["timeout_secs"], sw_legacy.name),
        )
        self.assertEqual(legacy, checkin._cwd(sw_legacy), "no local_project_root: the mirror is the cwd")
        garbled = os.path.join(self.tmp.name, "garbled")
        os.makedirs(garbled)
        support.write_json(os.path.join(garbled, "pointer.json"), {"limits": {"checkin": "yes"}})
        sw_garbled = checkin._load_any(garbled)
        self.assertEqual((False, "garbled"), (sw_garbled.limits["enabled"], sw_garbled.name))
        self.assertEqual("garbled-checkin", f"{checkin._run_name(sw_garbled)}-checkin")

    def test_unreadable_manifest_still_runs(self):
        """v1's rule kept: a broken manifest never aborts the run — the supervisor final-spawns on exactly that."""
        d, sw = self.local_sweep(owner_session_name="owner-x")
        item = self.parked(
            sw, key="manifest_corrupt", kind="R4", category="manifest_corrupt", reason="manifest_unreadable", log=None
        )
        with open(os.path.join(d, "manifest.json"), "w") as f:
            f.write("{bad json")
        self.set_result("the manifest is broken at byte 1\nDELIVERY mode=sendmessage target=owner-1 ok=yes")
        stamp, rc = self.spawn_and_wait(sw, [item])
        self.assertEqual(0, rc)
        call = self.calls()[0]
        self.assertEqual(d, call["cwd"], "the sweep dir is the cwd when the project root cannot be read")
        self.assertIn(f"— sweep {os.path.basename(d)}, dir {d}.", call["argv"][1])
        self.assertIn("no owner session name is recorded for this sweep", call["argv"][1], "an unreadable claim is no claim")
        self.assertEqual(["--model", "opus"], call["argv"][2:4], "an unreadable manifest: the default model")
        self.assertEqual(
            ("ok", ["manifest_corrupt"]), (self.record_of(d, stamp)["outcome"], self.record_of(d, stamp)["items"])
        )
        with open(os.path.join(d, "manifest.json")) as f:
            self.assertEqual("{bad json", f.read(), "never written")

    def test_unreadable_manifest_note_goes_to_the_owner_the_supervisor_remembered(self):
        """The claim lives in the manifest, so an unreadable one hides the note's address: the supervisor's copy
        in state.json supplies it (without it, that note once reached nobody)."""
        d, sw = self.local_sweep(owner_session_name="owner-x")
        item = self.parked(
            sw, key="manifest_corrupt", kind="R4", category="manifest_corrupt", reason="manifest_unreadable", log=None
        )
        support.write_json(os.path.join(d, "state.json"), {"owner": {"session_id": "sid-1", "name": "owner-x"}})
        with open(os.path.join(d, "manifest.json"), "w") as f:
            f.write("{bad json")
        self.assertEqual(("sid-1", "owner-x"), tuple(checkin._load_any(d).owner[k] for k in ("session_id", "name")))
        self.set_result("the manifest is broken at byte 1\nDELIVERY mode=sendmessage target=owner-x ok=yes")
        stamp, rc = self.spawn_and_wait(sw, [item])
        self.assertEqual(0, rc)
        prompt = self.calls()[0]["argv"][1]
        self.assertIn("named exactly `owner-x`", prompt)
        self.assertNotIn("no owner session name is recorded", prompt)
        self.assertEqual({"mode": "sendmessage", "target": "owner-x", "ok": True}, self.record_of(d, stamp)["delivery"])
        # a copy without a name is no address, and what the file still says wins over the copy
        support.write_json(os.path.join(d, "state.json"), {"owner": {"session_id": "sid-1", "name": None}})
        self.assertIsNone(checkin._load_any(d).owner.get("name"))

    def test_a_lost_lock_race_puts_the_hand_out_back(self):
        """A child that finds checkin.lock held writes no record, so the stamps its spawn wrote would read in
        flight for the whole window: it puts back what each item carried before, which for an item the
        lock-holder's run was given is that run's stamp."""
        d, sw = self.local_sweep()
        fresh = self.parked(sw)
        theirs = self.parked(sw, key="crashed-exp_002-a1", experiment_id="exp_002")
        then = time.time()
        outbox.hand(sw, [theirs], "holder-stamp", then)  # the lock holder's run has it, in flight
        with common.lock(os.path.join(d, "checkin.lock"), 0):
            stamp, rc = self.spawn_and_wait(sw, [self.items(d)[fresh["id"]], self.items(d)[theirs["id"]]])
        self.assertEqual(3, rc)
        self.assertEqual([], self.calls())
        self.assertEqual([], common.read_records(d), "a lost race writes no record")
        items = self.items(d)
        fields = ("handed_stamp", "handed_at", "hands")
        self.assertEqual({k: fresh[k] for k in fields}, {k: items[fresh["id"]][k] for k in fields}, "never handed, again")
        self.assertEqual(("holder-stamp", then, 1), tuple(items[theirs["id"]][k] for k in fields), "the holder's, intact")
        self.assertEqual([fresh["id"]], [i["id"] for i in outbox.due(sw, time.time())], "due again at once")
        self.assertIn(f"checkin.lock busy stamp={stamp}", self.events(d, "checkin_skipped")[-1]["detail"])

    def test_no_items_for_the_stamp_is_a_skip(self):
        d, sw = self.local_sweep()
        rc, text = quiet(checkin.run, d, "nobody-handed-this")
        self.assertEqual((3, True), (rc, "skipped:no-items" in text))
        self.assertEqual([], common.read_records(d), "no record for a skip")
        self.assertEqual(1, len(self.events(d, "checkin_skipped")))
        self.assertEqual([], self.calls())
        # a busy lock is the other skip, and it releases nothing it did not take
        item = self.parked(sw)
        outbox.hand(sw, [item], "s1", time.time())
        with common.lock(os.path.join(d, "checkin.lock"), 0):
            rc, text = quiet(checkin.run, d, "s1")
            self.assertEqual((3, True), (rc, "skipped:lock" in text))
            self.assertTrue(supervisor.lock_busy(os.path.join(d, "checkin.lock")))
        self.assertEqual([], common.read_records(d))
        self.assertEqual([], self.calls())


def tearDownModule():
    for note in E2E_NOTES:
        print(f"[test_checkin] {note}", file=sys.stderr)


if __name__ == "__main__":
    unittest.main()
