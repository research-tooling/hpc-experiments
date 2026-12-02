"""rx.registry: one registry and the host-gated facts every reader asks for.

Nothing here touches the real ~/.claude/state: RX_STATE_DIR and RX_REGISTRY point into a temp dir
for every case.
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from rx import common, outbox, registry, site_defaults  # noqa: E402

# The directory holding the v1 goldens; the one this module reads is documented at its use below.
GOLDEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden")


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f)


class RegistryCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="rx-registry-")
        self.addCleanup(self.tmp.cleanup)
        self.state = os.path.join(self.tmp.name, "state")
        self.sessions = os.path.join(self.tmp.name, "sessions")
        os.makedirs(self.state)
        os.makedirs(self.sessions)
        env = mock.patch.dict(
            os.environ,
            {
                "RX_STATE_DIR": self.state,
                "RX_REGISTRY": os.path.join(self.state, "sweeps.json"),
                # sweep_owner's own seams: no case may read the real session registry or walk /proc
                "CLAUDE_HOOKS_SESSIONS_DIR": self.sessions,
                "SWEEP_OWNER_NO_SCAN": "1",
            },
        )
        env.start()
        self.addCleanup(env.stop)

    # -- fixtures ---------------------------------------------------------

    def local_sweep(self, name="loc", statuses=("running", "completed"), checkin=None, owner=None):
        logdir = os.path.join(self.tmp.name, name)
        manifest = {"experiments": [{"id": f"e{n}", "status": s} for n, s in enumerate(statuses)]}
        if checkin is not None:
            manifest["checkin"] = checkin
        manifest.update(owner or {})
        write_json(os.path.join(logdir, "manifest.json"), manifest)
        return logdir

    def slurm_mirror(self, name="mir", status="running", limits=None, owner=None):
        mirror = os.path.join(self.tmp.name, name)
        write_json(os.path.join(mirror, "state.json"), {"sweep_status": status})
        pointer = {"limits": limits if limits is not None else {"poll_secs": 120}}
        pointer.update(owner or {})
        write_json(os.path.join(mirror, "pointer.json"), pointer)
        return mirror

    def beat(self, sweep_dir, age=0.0):
        write_json(os.path.join(sweep_dir, "heartbeat"), {"ts": time.time() - age, "pid": 1, "start_ticks": 1, "pass": 3})


class RegisterTests(RegistryCase):
    def test_register_writes_host_and_schema(self):
        logdir = self.local_sweep()
        entry = registry.register(logdir, "local", "loc")
        self.assertEqual({"backend", "name", "host", "registered_at"}, set(entry))
        with open(registry.registry_path()) as f:
            data = json.load(f)
        self.assertEqual([os.path.abspath(logdir)], list(data))
        self.assertEqual("local", data[logdir]["backend"])
        self.assertEqual(registry.LOCAL_HOST, data[logdir]["host"])
        self.assertLess(abs(data[logdir]["registered_at"] - time.time()), 10)

        registry.register(logdir, "local", "renamed")  # upsert: one row, never a second
        with open(registry.registry_path()) as f:
            data = json.load(f)
        self.assertEqual(1, len(data))
        self.assertEqual("renamed", data[logdir]["name"])
        self.assertEqual(["renamed"], [r["name"] for r in registry.rows()])

        self.assertTrue(registry.remove(logdir))
        self.assertFalse(registry.remove(logdir))
        self.assertEqual([], registry.rows())

    def test_host_gate_refuses_foreign_rows(self):
        """A row another machine registered, or a sweep another machine claims, is never returned."""
        mine = self.local_sweep(name="mine")
        theirs = self.local_sweep(name="theirs", owner={"owner_session_id": "s-other", "owner_host": "another-machine-id"})
        registry.register(mine, "local", "mine")
        registry.register(theirs, "local", "theirs")

        self.assertEqual(["mine"], [r["name"] for r in registry.rows()])
        self.assertEqual({"mine", "theirs"}, {r["name"] for r in registry.rows(include_foreign=True)})
        self.assertEqual([os.path.abspath(mine)], [s["logdir"] for s in registry.active_sweeps()])

        with mock.patch.object(registry, "LOCAL_HOST", "some-other-machine"):
            self.assertEqual([], registry.rows())
            self.assertEqual([], registry.active_sweeps())
            self.assertTrue(all(r["foreign"] for r in registry.rows(include_foreign=True)))

    def test_machine_daily_count_sums_this_host_only(self):
        one, two = self.local_sweep(name="one"), self.local_sweep(name="two")
        registry.register(one, "local", "one")
        registry.register(two, "local", "two")
        now = time.time()
        theirs = self.local_sweep(name="theirs")
        with open(registry.registry_path()) as f:
            data = json.load(f)
        data[os.path.abspath(theirs)] = {
            "backend": "local",
            "name": "theirs",
            "host": "another-machine-id",
            "registered_at": now,
        }
        write_json(registry.registry_path(), data)

        def spend(sweep_dir, n, outcome="ok"):
            with open(os.path.join(sweep_dir, "checkins.jsonl"), "w") as f:
                for i in range(n):
                    f.write(json.dumps({"stamp": str(i), "outcome": outcome, "finished_at": now - 60}) + "\n")

        spend(one, 2)
        spend(two, 1)
        spend(theirs, 5)
        self.assertEqual(3, registry.machine_daily_count(now))

    def test_survey_state_path_is_host_scoped(self):
        with mock.patch.object(registry, "LOCAL_HOST", "abc123"):
            self.assertEqual(os.path.join(self.state, "survey.abc123.json"), registry.survey_state_path())
        with mock.patch.object(registry, "LOCAL_HOST", ""):
            self.assertTrue(registry.survey_state_path().endswith("survey.unknown.json"))


# The v1 golden this case reads. `RowShapeTests.test_active_sweeps_keys_match_v1` used to import v1's state module
# and call it live; that file has since been deleted, so the key sets it returned for this case's own fixture
# are pinned here instead. Generated from the tag `v1-final` (= 5af7c5b), after
# v1-final:scripts/sweep_state.py matched HEAD's copy byte for byte:
#
#   golden/sweep_state_row_keys_v1.json  <- scripts/sweep_state.py@v1-final, _local_sweeps():274 and
#   _slurm_sweeps():319, run over the same two-sweep fixture RegistryCase builds:
#     python3 -c 'import importlib.util as u, json, os, subprocess, sys, tempfile;
#     d=os.path.expanduser("~/.claude"); src=subprocess.run(["git","-C",d,"show",
#     "v1-final:scripts/sweep_state.py"],capture_output=True,text=True,check=True).stdout;
#     t=os.path.join(tempfile.mkdtemp(),"v1_sweep_state.py"); open(t,"w").write(src);
#     sys.path.insert(0,os.path.join(d,"scripts")); os.environ["SWEEP_OWNER_NO_SCAN"]="1";
#     s=u.spec_from_file_location("v1_sweep_state",t); m=u.module_from_spec(s); s.loader.exec_module(m);
#     tmp=tempfile.mkdtemp(); st=os.path.join(tmp,"state");
#     os.makedirs(os.path.join(st,"slurm-experiments")); loc=os.path.join(tmp,"loc");
#     mir=os.path.join(tmp,"mir"); os.makedirs(loc); os.makedirs(mir);
#     json.dump({"experiments":[{"id":"e0","status":"running"},{"id":"e1","status":"completed"}]},
#     open(os.path.join(loc,"manifest.json"),"w"));
#     json.dump({"sweep_status":"running"},open(os.path.join(mir,"state.json"),"w"));
#     json.dump({"limits":{"poll_secs":120}},open(os.path.join(mir,"pointer.json"),"w"));
#     open(os.path.join(st,"local-sweeps.list"),"w").write(os.path.join(loc,"manifest.json")+"\n");
#     json.dump({"mir":{"mirror_dir":mir}},open(os.path.join(st,"slurm-experiments",
#     "active_sweeps.json"),"w")); L=m._local_sweeps(st); S=m._slurm_sweeps(st);
#     assert len(L)==1 and len(S)==1, (len(L),len(S));
#     json.dump({"local":sorted(L[0]),"slurm":sorted(S[0])},
#     open(os.path.join(d,"scripts/rx/tests/golden/sweep_state_row_keys_v1.json"),"w"),indent=1)'  # v1-final:scripts/sweep_state.py


class RowShapeTests(RegistryCase):
    def test_active_sweeps_keys_match_v1(self):
        """The hooks read these rows: v1's key set exactly, plus `open_items`."""
        local = self.local_sweep(name="loc", statuses=("running", "completed"))
        mirror = self.slurm_mirror(name="mir")
        with open(os.path.join(GOLDEN, "sweep_state_row_keys_v1.json")) as f:  # v1-final:scripts/sweep_state.py
            golden = json.load(f)
        v1_keys = {"local": set(golden["local"]), "slurm": set(golden["slurm"])}

        registry.register(local, "local", "loc")
        registry.register(mirror, "slurm", "mir")
        rows = {row["kind"]: row for row in registry.active_sweeps()}
        self.assertEqual({"local", "slurm"}, set(rows))
        for kind, row in rows.items():
            self.assertEqual(v1_keys[kind] | {"open_items"}, set(row), kind)

        self.assertEqual(
            (1, "running", None, site_defaults.CHECKIN_ENABLED),
            (
                rows["local"]["non_terminal"],
                rows["local"]["status"],
                rows["local"]["poll_secs"],
                rows["local"]["checkin_enabled"],
            ),
        )
        self.assertEqual(
            (1, "running", 120.0), (rows["slurm"]["non_terminal"], rows["slurm"]["status"], rows["slurm"]["poll_secs"])
        )
        self.assertEqual([], rows["local"]["open_items"])
        self.assertIsNone(rows["local"]["checkin_running"])

    def test_rows_carry_the_outbox_summary(self):
        local = self.local_sweep(name="loc")
        registry.register(local, "local", "loc")
        sweep = common.Sweep(dir=local, backend="local", name="loc")
        item, _ = outbox.park(sweep, outbox.Flag(category="crashed", key="crashed-e0-a1", experiment_id="e0"))
        outbox.mark(sweep, item, kind="R1")
        row = registry.active_sweeps()[0]
        self.assertEqual(
            [{"id": "crashed-e0-a1", "category": "crashed", "kind": "R1", "severity": "error"}], row["open_items"]
        )

    def test_beat_age_reads_the_json_heartbeat(self):
        v2 = self.local_sweep(name="v2")
        self.beat(v2, age=42)
        self.assertAlmostEqual(42, registry.beat_age(v2), delta=5)
        self.assertIsNone(registry.beat_age(self.local_sweep(name="silent")))

    def test_deliberate_stop_reads_state_json_and_the_stop_request(self):
        v2 = self.local_sweep(name="v2stop")
        self.assertFalse(registry.deliberate_stop(v2))
        write_json(os.path.join(v2, "state.json"), {"sweep_status": "stopped"})
        self.assertTrue(registry.deliberate_stop(v2))

        pending = self.local_sweep(name="pending")
        with open(os.path.join(pending, "supervisor.stop"), "w") as f:
            f.write("")
        self.assertTrue(registry.deliberate_stop(pending))

    def test_checkin_enabled_and_running(self):
        off = self.local_sweep(name="off", checkin={"enabled": False})
        knobs = self.local_sweep(name="knobs", checkin={"model": "opus"})
        garbled = self.local_sweep(name="garbled", checkin="yes")
        self.assertFalse(registry.checkin_block_enabled({"enabled": False}))
        # a knobs-only block (no `enabled`) reads as the default
        for logdir, expected in ((off, False), (knobs, site_defaults.CHECKIN_ENABLED), (garbled, False)):
            registry.register(logdir, "local", os.path.basename(logdir))
        rows = {r["name"]: r for r in registry.active_sweeps()}
        self.assertEqual(
            (False, site_defaults.CHECKIN_ENABLED, False),
            (rows["off"]["checkin_enabled"], rows["knobs"]["checkin_enabled"], rows["garbled"]["checkin_enabled"]),
        )
        self.assertIsNone(rows["off"]["last_checkin"])

        running = self.local_sweep(name="running")
        registry.register(running, "local", "running")
        with common.lock(os.path.join(running, "checkin.lock"), 1):
            self.assertTrue(registry.checkin_running(running))
        self.assertIsNone(registry.checkin_running(running))

    def test_corrupt_manifest_is_reported_not_dropped(self):
        broken = os.path.join(self.tmp.name, "broken")
        os.makedirs(broken)
        with open(os.path.join(broken, "manifest.json"), "w") as f:
            f.write("{not json")
        registry.register(broken, "local", "broken")
        row = registry.active_sweeps()[0]
        self.assertEqual(("corrupt", 1), (row["status"], row["non_terminal"]))


class OwnershipTests(RegistryCase):
    def test_sweep_ownership_own(self):
        logdir = self.local_sweep(
            name="own", owner={"owner_session_id": "s-me", "owner_host": registry.LOCAL_HOST, "owner_session_name": "steer-x"}
        )
        verdict, info = registry.sweep_ownership({"logdir": logdir}, me="s-me")
        self.assertEqual("own", verdict)
        self.assertEqual("s-me", info["owner"])
        self.assertEqual("steer-x", info["name"])

    def test_sweep_ownership_foreign(self):
        """An owner that cannot be confirmed dead reads foreign, never claim."""
        logdir = self.local_sweep(name="foreign", owner={"owner_session_id": "s-someone", "owner_host": registry.LOCAL_HOST})
        verdict, info = registry.sweep_ownership({"logdir": logdir}, me="s-me")
        self.assertEqual("foreign", verdict)
        self.assertIsNone(info["alive"])

    def test_sweep_ownership_claim(self):
        logdir = self.local_sweep(name="claim")
        verdict, info = registry.sweep_ownership({"logdir": logdir}, me="s-me")
        self.assertEqual("claim", verdict)
        self.assertIsNone(info["owner"])

    # ---- a claim older than this machine's last boot ------------------------------------------
    # `owner_recorded_at: 1` is 1970, older than any real `btime`; the fixtures' owner_host is this
    # machine's, since a claim from another machine that shares $HOME says nothing about when THIS machine booted.

    def test_a_pre_boot_claim_is_a_dead_owner(self):
        """The reboot case the sessions registry cannot settle: the owning process AND its registry entry
        went with the machine, so nothing proves death and the sweep reads `foreign` forever while a
        resident session waits for notes nobody will send. The claim's own timestamp is the proof —
        no process survives a reboot."""
        logdir = self.local_sweep(
            name="rebooted",
            owner={
                "owner_session_id": "s-rebooted",
                "owner_session_name": "steer-x",
                "owner_host": registry.LOCAL_HOST,
                "owner_recorded_at": 1,
            },
        )
        verdict, info = registry.sweep_ownership({"logdir": logdir}, me="s-me")
        self.assertEqual(("claim", False), (verdict, info["alive"]))
        so = registry.sweep_owner
        self.assertEqual(
            ("claim", "the owner session is gone and nothing is watching"),
            so.explain(so.with_liveness(so.read_owner(logdir)), {"session_id": "s-me"}),
        )
        # and the documented remedy goes through: a plain --claim, no --takeover to argue about.
        env = {"CLAUDE_CODE_SESSION_ID": "s-me", "RX_SLURM_STATE_DIR": self.state, "CLAUDE_CODE_SESSION_NAME": "me"}
        with mock.patch.dict(os.environ, env), contextlib.redirect_stdout(io.StringIO()) as out:
            rc = so.main(["--sweep-dir", logdir, "--claim"])
        self.assertEqual((0, True), (rc, "owner recorded in manifest.json: s-me" in out.getvalue()), out.getvalue())
        self.assertEqual("s-me", so.read_owner(logdir)["session_id"])

    def test_the_pre_boot_rung_fires_on_nothing_else(self):
        """Its three guards, each of which would otherwise turn an unknowable owner into a dead one:
        another host (machines that share $HOME do not share our boot time), a claim with no
        recorded timestamp at all (0/absent — an old sweep, not an old claim), and a claim stamped in
        the future (a clock that moved, not a fact about boot order)."""
        cases = {
            "foreign-host": {"owner_host": "not-this-machine", "owner_recorded_at": 1},
            "no-timestamp": {"owner_host": registry.LOCAL_HOST, "owner_recorded_at": 0},
            "absent-timestamp": {"owner_host": registry.LOCAL_HOST},
            "future": {"owner_host": registry.LOCAL_HOST, "owner_recorded_at": int(time.time()) + 86400},
        }
        for name, fields in cases.items():
            logdir = self.local_sweep(name=name, owner={"owner_session_id": "s-someone", **fields})
            verdict, info = registry.sweep_ownership({"logdir": logdir}, me="s-me")
            self.assertEqual(("foreign", None), (verdict, info["alive"]), name)
        self.assertIsNotNone(registry.sweep_owner.boot_time(), "/proc/stat carries btime on this machine")

    # ---- two session files for one id: a crashed process's file left beside the resumed session's ----

    def session_file(self, name, pid, proc_start, session_name, mtime, domain=None):
        so = registry.sweep_owner
        path = os.path.join(self.sessions, name)
        write_json(
            path,
            {
                "pid": pid,
                "sessionId": "s-two",
                "name": session_name,
                "procStart": str(proc_start),
                "pidDomain": f"linux:{so.LOCAL_MACHINE_ID}:pid:[1]" if domain is None else domain,
            },
        )
        os.utime(path, (mtime, mtime))

    def test_one_live_file_settles_an_id_with_a_stale_one_beside_it(self):
        so = registry.sweep_owner
        me = os.getpid()
        owner = {"session_id": "s-two", "host": registry.LOCAL_HOST}
        now = time.time()
        for stale_name, live_name in (("1.json", "2.json"), ("2.json", "1.json")):
            with self.subTest(stale_first=stale_name == "1.json"):
                for name in os.listdir(self.sessions):
                    os.remove(os.path.join(self.sessions, name))
                self.session_file(stale_name, 999999999, 1, "old-name", now - 100)  # no such pid: gone
                self.session_file(live_name, me, so.proc_start(me), "new-name", now)
                self.assertIs(True, so.owner_alive(owner))
                self.assertEqual("new-name", so.session_name("s-two"), "the newest file names the session")
                os.utime(os.path.join(self.sessions, stale_name), (now + 100, now + 100))
                self.assertEqual("old-name", so.session_name("s-two"), "newest by mtime, whatever the file name")
        # every file dead and on this host: provably gone
        self.session_file("1.json", 999999999, 1, "x", now)
        self.session_file("2.json", 999999998, 1, "x", now)
        self.assertIs(False, so.owner_alive(owner))
        # a dead local file beside one from another host that shares $HOME: the session may live there
        self.session_file("2.json", 999999998, 1, "x", now, domain="linux:another-machine:pid:[1]")
        self.assertIsNone(so.owner_alive(owner))
        # and one that names no host cannot be placed on this one
        self.session_file("2.json", 999999998, 1, "x", now, domain="")
        self.assertIsNone(so.owner_alive(owner))

    def test_active_sweeps_annotates_the_verdict_when_asked(self):
        logdir = self.local_sweep(name="own", owner={"owner_session_id": "s-me", "owner_host": registry.LOCAL_HOST})
        registry.register(logdir, "local", "own")
        self.assertNotIn("_verdict", registry.active_sweeps()[0])
        self.assertEqual("own", registry.active_sweeps(me="s-me")[0]["_verdict"])

    def test_under_cwd(self):
        logdir = self.local_sweep(name="deep")
        self.assertTrue(registry.under_cwd({"logdir": logdir}, self.tmp.name))
        self.assertTrue(registry.under_cwd({"logdir": logdir}, logdir))
        self.assertFalse(registry.under_cwd({"logdir": logdir}, os.path.join(self.tmp.name, "elsewhere")))
        self.assertFalse(registry.under_cwd({"logdir": logdir}, None))


if __name__ == "__main__":
    unittest.main()
