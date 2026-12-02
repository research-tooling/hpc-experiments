"""The SLURM remote protocol: a golden of what the backend consumes from the cluster-side bundle.

The bundle's FILES may change; the PROTOCOL they speak may not without this test moving with them.
Pinned here: the TICK stdout grammar + exit codes + ssh 255 + `flock -E 75`, the remote path layout,
manifest_helper's `KEY=VALUE … RESULT=` grammar + exit 5, the quota/inspect/submit key sets as
slurm_tick.py reads them, pointer.json's field names, and the manifest status vocabulary — each asserted
against the SOURCE on disk and against the backend's own readers of it.
"""

import ast
import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from rx import common, site_defaults, triage  # noqa: E402
from rx.backends import slurm  # noqa: E402
from rx.tests import support  # noqa: E402

SCRIPTS = slurm.SCRIPTS_DIR

# The KEY=VALUE sets slurm_tick.py READS from each bundled script (the grammar the tick consumes and the
# backend inherits through the TICK line), as the scripts' own header contracts document them.
KEYS_READ = {
    "submit.sh": {"VERDICT", "JOBID", "ARRAY_RANGE", "SUBMITTED_AT", "SUBMIT_ERROR"},
    "quota.sh": {"QUOTA_APPLICABLE", "VERDICT", "REMAINING_NODE_HOURS", "SUBMIT_CAP", "SUBMIT_LIVE", "SUBMIT_SLOTS"},
    "inspect.sh": {
        "JOBID",
        "STATE",
        "SQ_STATE",
        "SA_STATE",
        "REASON",
        "NODE",
        "START",
        "END",
        "ELAPSED_S",
        "ELAPSED_TOTAL_S",
        "EXIT_CODE",
        "RESTARTS",
        "VERDICT",
    },
    "cancel.sh": {"CANCELLED", "FAILED", "VERDICT"},
}


def source(name: str) -> str:
    with open(os.path.join(SCRIPTS, name)) as f:
        return f.read()


class BundleTests(unittest.TestCase):
    def test_bundle_files_is_what_push_ships(self):
        self.assertEqual(
            [
                "lib.sh",
                "slurm_tick.py",
                "submit.sh",
                "inspect.sh",
                "quota.sh",
                "dry_run.sh",
                "cancel.sh",
                "manifest_helper.py",
                "selftest.sh",
            ],
            slurm.BUNDLE_FILES,
        )
        for name in slurm.BUNDLE_FILES:
            self.assertTrue(os.path.isfile(os.path.join(SCRIPTS, name)), f"{name} is pushed but not on disk")


class LoginNodePythonTests(unittest.TestCase):
    """slurm_tick.py and manifest_helper.py run on cluster login nodes, some of which have Python 3.6 (Meluxina)."""

    def test_login_node_files_parse_as_python_36_and_avoid_37_subprocess_arguments(self):
        for name in ("slurm_tick.py", "manifest_helper.py"):
            tree = ast.parse(source(name), filename=name, feature_version=(3, 6))
            # subprocess.run(capture_output=, text=) are 3.7+; on 3.6 they reach Popen and raise TypeError
            keywords = {kw.arg for node in ast.walk(tree) if isinstance(node, ast.Call) for kw in node.keywords}
            self.assertFalse(keywords & {"capture_output", "text"}, f"{name}: 3.7+ keyword arguments")
            # on 3.6 in the C locale this decodes tool output as strict ASCII and raises on one other byte
            self.assertNotIn("universal_newlines", keywords, name)

    def test_cluster_yaml_and_quota_parsers_under_an_ascii_locale(self):
        # lib.sh's cluster_yaml_get exits 2 when `python3` on PATH cannot import yaml: that is the environment, not a bug
        if subprocess.run(["python3", "-c", "import yaml"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
            self.skipTest("PyYAML not installed for python3 on PATH")
        # Python 3.6 without a UTF-8 locale: open() and the pipes default to ASCII. These three
        # variables put a current Python into the same state.
        env = dict(os.environ, LC_ALL="C", PYTHONUTF8="0", PYTHONCOERCECLOCALE="0")
        lib = os.path.join(SCRIPTS, "lib.sh")

        def bash(script, *argv, stdin=b""):
            proc = subprocess.run(
                ["bash", "-c", f'source "{lib}"; {script}', "bash", *argv],
                input=stdin,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                timeout=60,
            )
            return proc.returncode, proc.stdout.decode(), proc.stderr.decode()

        clusters = sorted(f for f in os.listdir(slurm.CLUSTERS_DIR) if f.endswith(".yaml"))
        self.assertTrue(clusters)
        for name in clusters:  # every cluster file has non-ASCII characters in its comments
            rc, out, err = bash('cluster_yaml_get "$1" name', os.path.join(slurm.CLUSTERS_DIR, name))
            self.assertEqual((0, name[: -len(".yaml")] + "\n"), (rc, out), err)
        rc, out, err = bash('cluster_yaml_detect_rows "$@"', *(os.path.join(slurm.CLUSTERS_DIR, n) for n in clusters))
        self.assertEqual((0, len(clusters)), (rc, len(out.splitlines())), err)
        # a rich table: the box-drawing separators must not hide the account's row
        row = "\u2502 eehpc-x \u2502 12 \u2502 100 \u2502 12 \u2502\n".encode()
        rc, out, err = bash("deucalion_billing eehpc-x", stdin=row)
        self.assertIn("QUOTA_PARSE_OK=1\nQUOTA_USED_NODE_HOURS=12.0\nQUOTA_REMAINING_NODE_HOURS=88.0", out, err)


class ScriptArgumentTests(unittest.TestCase):
    """cancel.sh and quota.sh refuse an argument that would reach scancel as an option or leave the clusters folder."""

    def run_script(self, name, *argv):
        with tempfile.TemporaryDirectory() as stub:
            marker = os.path.join(stub, "scancel.called")
            with open(os.path.join(stub, "scancel"), "w") as f:
                f.write(f'#!/bin/sh\necho "$@" >> "{marker}"\n')
            os.chmod(os.path.join(stub, "scancel"), 0o755)
            env = dict(os.environ, PATH=stub + os.pathsep + os.environ["PATH"])
            proc = subprocess.run(
                ["bash", os.path.join(SCRIPTS, name), *argv], capture_output=True, text=True, env=env, timeout=60
            )
            called = []
            if os.path.exists(marker):
                with open(marker) as f:
                    called = f.read().split()
        return proc, called

    def test_cancel_refuses_a_job_id_that_is_an_option(self):
        for bad in ("--user=me", "-A", "12;x", "1 2", "12_", "_3", ""):
            proc, called = self.run_script("cancel.sh", "--jobid", "100", "--jobid", bad)
            self.assertEqual(([], 2), (called, proc.returncode), (bad, proc.stdout, proc.stderr))
            self.assertIn("VERDICT=unsupported", proc.stdout)
            self.assertIn("invalid --jobid", proc.stderr)
        proc, called = self.run_script("cancel.sh", "--jobid", "100", "--jobid", "200_3")
        self.assertEqual((["100", "200_3"], 0), (called, proc.returncode), proc.stdout + proc.stderr)

    def test_quota_refuses_a_cluster_name_that_is_a_path(self):
        for bad in ("../x", "a/b", "..", "a..b", "a b", "x;y"):
            proc, _ = self.run_script("quota.sh", "--cluster", bad)
            self.assertEqual(0, proc.returncode, proc.stderr)
            self.assertIn("NOTE=invalid --cluster name", proc.stdout, bad)
            self.assertIn("VERDICT=unsupported", proc.stdout)


class TickGrammarTests(unittest.TestCase):
    """The TICK stdout contract, from the frozen source and through the backend's readers of it."""

    def test_tick_stdout_grammar_and_exit_codes_in_source(self):
        src = source("slurm_tick.py")
        for literal in (
            'print(f"TICK attention {line}")',
            "print(f\"TICK {'done' if done else 'ok'} {line}\")",
            'print(f"TICK error manifest_unreadable {type(e).__name__}")',
            'print("TICK error missing_cluster_or_account")',
            'print("TICK error inspect_unsupported")',
            'print("TICK error submit_unsupported")',
            "print(f\"CRASHED={e['id']} attempt={n} reason={info['reason']} log={e.get('log') or ''}{extra}\")",
            'print(f\'CONTRADICTORY={e["id"]} jobid={info["jobid"]} check="{info["check"]}"\')',
            "\"check\": f\"STATE={b.get('STATE', '')} SQ={b.get('SQ_STATE', '')} SA={b.get('SA_STATE', '')}\"",
            'f\'QUOTA={info["batch"]} over={info["est"]}>rem={info["rem"]} note="{cluster} over budget; needs override-quota"\'',
            'f\'SUBMITCAP={info["batch"]} reason={info["reason"]} cap={info["cap"]} live={info["live"]} err="{info["err"]}"\'',
            'print(f"NOTE={n}")',
            'print(f"DRIFT={drift[0]} want={drift[1]}")',
            "sys.exit(10)",
            "sys.exit(4)",
            "sys.exit(2)",
            'extra = f\' submit_error="{info["submit_error"]}"\' if info.get("submit_error") else ""',
            "extra += f\" excerpt_b64={info['excerpt_b64']}\"",
        ):
            self.assertIn(literal, src, literal)
        self.assertIn("exit: 0 ok/done · 10 attention · 2 usage · 4 manifest unreadable / missing cluster|account", src)

    def test_status_vocabulary(self):
        src = source("slurm_tick.py")
        self.assertIn(
            'order = ["pending", "queued", "running", "crashed", "completed", "failed", "escalated", "cancelled"]', src
        )
        self.assertEqual(
            ["pending", "queued", "running", "crashed", "completed", "failed", "escalated", "cancelled"], slurm.STATUS_ORDER
        )
        self.assertEqual({"completed", "failed", "escalated", "cancelled"}, slurm.TERMINAL_SLURM)
        self.assertIn('done = counts["pending"] + counts["queued"] + counts["running"] + counts["crashed"] == 0', src)
        # manifest_helper's status transitions, the other writer
        helper = source("manifest_helper.py")
        for literal in (
            'if entry.get("status") != "crashed":',
            'if entry.get("status") not in ("crashed", "escalated"):',
            'entry["status"] = "pending"',
            'entry["status"] = "queued"',
            'entry["status"] = "escalated" if args.verb == "escalate" else "failed"',
        ):
            self.assertIn(literal, helper)

    def test_reason_vocabulary_matches_the_triage_table(self):
        src = source("slurm_tick.py")
        line = "reason in oom|host_oom|node_fail|preempted|timeout|tyro|submit_failed|submit_timeout|resume_mismatch|failed"
        self.assertIn(line, src)
        reasons = set(line.split("reason in ")[1].split("|"))
        # dead_gpu is a row only the mirror's _refine_reason produces; the tick never prints it
        self.assertEqual(reasons, {row["reason"] for row in triage.TRIAGE_SLURM} - {slurm.DEAD_GPU_REASON})
        self.assertEqual({"preempted", "node_fail"}, set(slurm.DEFAULT_LIMITS["auto_requeue"]))
        self.assertIn('VERBATIM_BUDGETS = {"preempted": 3, "node_fail": 1}', source("manifest_helper.py"))

    def test_backend_regexes_round_trip_the_grammar(self):
        b64 = base64.b64encode(b"NameError: boom").decode()
        cases = (
            ("TICK ok " + support.counts(q=4), slurm.TICK_RE, ("ok", " " + support.counts(q=4))),
            ("TICK attention " + support.counts(c=1), slurm.TICK_RE, ("attention", " " + support.counts(c=1))),
            ("TICK done " + support.counts(d=4), slurm.TICK_RE, ("done", " " + support.counts(d=4))),
            (
                "TICK error manifest_unreadable JSONDecodeError",
                slurm.TICK_RE,
                ("error", " manifest_unreadable JSONDecodeError"),
            ),
            (
                "CRASHED=exp_001 attempt=1 reason=failed log=/fake/x.log",
                slurm.CRASHED_RE,
                ("exp_001", "1", "failed", "/fake/x.log", None, None),
            ),
            (
                'CRASHED=exp_002 attempt=2 reason=submit_failed log= submit_error="Invalid account"',
                slurm.CRASHED_RE,
                ("exp_002", "2", "submit_failed", "", "Invalid account", None),
            ),
            (
                f"CRASHED=exp_003 attempt=1 reason=oom log=/fake/y.out excerpt_b64={b64}",
                slurm.CRASHED_RE,
                ("exp_003", "1", "oom", "/fake/y.out", None, b64),
            ),
            (
                f'CRASHED=exp_004 attempt=1 reason=submit_timeout log= submit_error="sbatch timed out" excerpt_b64={b64}',
                slurm.CRASHED_RE,
                ("exp_004", "1", "submit_timeout", "", "sbatch timed out", b64),
            ),
            (
                'CONTRADICTORY=exp_005 jobid=900001_3 check="STATE=COMPLETED SQ=PENDING SA=COMPLETED"',
                slurm.CONTRA_RE,
                ("exp_005", "900001_3", "STATE=COMPLETED SQ=PENDING SA=COMPLETED"),
            ),
            (
                'CONTRADICTORY=exp_006 jobid= check="submit verdict=None"',
                slurm.CONTRA_RE,
                ("exp_006", "", "submit verdict=None"),
            ),
            (
                'QUOTA=2 over=8.0>rem=3.0 note="meluxina over budget; needs override-quota"',
                slurm.QUOTA_RE,
                ("2", "8.0>rem=3.0", "meluxina over budget; needs override-quota"),
            ),
            (
                'SUBMITCAP=1 reason=submit_limit cap=8 live=8 err="QOSMaxSubmitJobPerUserLimit"',
                slurm.SUBMITCAP_RE,
                ("1", "submit_limit", "8", "8", "QOSMaxSubmitJobPerUserLimit"),
            ),
            ('SUBMITCAP=1 reason=slots_unknown cap=8 live= err=""', slurm.SUBMITCAP_RE, ("1", "slots_unknown", "8", "", "")),
            ("NOTE=inspect_timeout", slurm.NOTE_RE, ("inspect_timeout",)),
            ("NOTE=quota_timeout", slurm.NOTE_RE, ("quota_timeout",)),
            ("NOTE=quota_error", slurm.NOTE_RE, ("quota_error",)),
            ("NOTE=quota_unknown", slurm.NOTE_RE, ("quota_unknown",)),
            ("NOTE=time_unparsable", slurm.NOTE_RE, ("time_unparsable",)),
            ("DRIFT=0123abcd want=c0bfb2e", slurm.DRIFT_RE, ("0123abcd", "c0bfb2e")),
            ("DRIFT=unreadable want=unset", slurm.DRIFT_RE, ("unreadable", "unset")),
        )
        for line, regex, groups in cases:
            match = regex.match(line)
            self.assertIsNotNone(match, line)
            self.assertEqual(groups, match.groups(), line)
        self.assertEqual(
            {
                "pending": "0",
                "queued": "4",
                "running": "0",
                "crashed": "0",
                "completed": "0",
                "failed": "0",
                "escalated": "0",
                "cancelled": "0",
            },
            dict(slurm.COUNT_RE.findall(support.counts(q=4))),
        )
        self.assertIsNone(slurm.TICK_RE.match("TICKET ok"), "the word boundary")

    def test_tick_command_ssh_255_and_flock_e75(self):
        sw = slurm.SlurmSweep(
            dir=tempfile.gettempdir(),
            backend="slurm",
            name="x",
            pointer={"remote_project_root": "/fake/project/", "remote_log_dir": "/fake/project/logs/run/", "ssh_host": "h"},
            knobs=dict(slurm.DEFAULT_LIMITS),
        )
        self.assertEqual(
            "cd /fake/project && flock -w 30 -E 75 /fake/project/logs/run/tick.lock "
            "python3 /fake/project/logs/run/runner/scripts/slurm_tick.py --manifest /fake/project/logs/run/manifest.json",
            slurm.tick_command(sw),
        )
        self.assertTrue(slurm.tick_command(sw, ["--no-submit"]).endswith("manifest.json --no-submit"))
        self.assertTrue(slurm.tick_command(sw, ["--cancel-pending"]).endswith("manifest.json --cancel-pending"))
        # the ssh flags, verbatim (setup.md pins them); the override passes through untouched
        self.assertEqual(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=15",
                "-o",
                "ServerAliveInterval=30",
                "-o",
                "ServerAliveCountMax=2",
                "-o",
                "LogLevel=ERROR",
                "-o",
                "IdentityAgent=none",
                "-o",
                "ForwardAgent=no",
                "-o",
                "ClearAllForwardings=yes",
                "-o",
                "PermitLocalCommand=no",
                "--",
                "example",
            ],
            slurm.ssh_base({"ssh_host": "example", "ssh_port": 22}),
        )
        self.assertEqual(["-p", "2222", "--", "example"], slurm.ssh_base({"ssh_host": "example", "ssh_port": 2222})[-4:])
        # a host that ssh/rsync would read as an option is refused, and rsync's -e command ends before `--host`
        for bad in ("-oProxyCommand=x", "", "a b"):
            with self.assertRaises(slurm.RemoteRefused):
                slurm.ssh_base({"ssh_host": bad})
        self.assertNotIn("--", slurm.rsync_rsh({"ssh_host": "example"}).split())
        self.assertNotIn("example", slurm.rsync_rsh({"ssh_host": "example"}).split())
        self.assertNotIn("IdentityAgent=none", slurm.ssh_base({"ssh_host": "example", "ssh_use_agent": True}))
        self.assertEqual(["bash", "stub"], slurm.ssh_base({"ssh_base": ["bash", "stub"], "ssh_host": "example"}))
        # rc 255 is transport: a spawn that fails, a burst that times out, a pointer with no address
        self.assertEqual(255, slurm.run_remote({"ssh_base": ["/nonexistent/ssh"]}, "true", 5)[0])
        self.assertEqual(255, slurm.run_remote({"ssh_base": ["bash", "-c", "sleep 5; :"]}, "true", 0.2)[0])
        self.assertEqual(255, slurm.run_remote({}, "true", 5)[0])
        self.assertEqual(10, slurm.run_remote({"ssh_base": ["bash", "-c", "exit 10", "--"]}, "ignored", 5)[0])

    def test_honored_ssh_base_override_prints_one_notice(self):
        """A pointer's ssh_base honored because RX_TEST_SEAMS=1 says so on stderr, once per process."""
        import contextlib
        import io

        pointer = {"ssh_base": ["bash", "-c", "echo stub-ran"]}
        env = {k: v for k, v in os.environ.items() if k != "RX_TEST_SEAMS_QUIET"}
        env["RX_TEST_SEAMS"] = "1"
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(slurm, "_seam_notice_given", False):
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                slurm.ssh_base(pointer)
                slurm.ssh_base(pointer)
            self.assertEqual(1, err.getvalue().count("RX_TEST_SEAMS=1"), err.getvalue())
            self.assertEqual(1, len(err.getvalue().splitlines()))

    def test_ssh_base_is_a_test_seam(self):
        """A pointer's `ssh_base` replaces the whole ssh argv only under RX_TEST_SEAMS=1; otherwise it is refused,
        and it does not count as an address."""
        pointer = {"ssh_base": ["bash", "-c", "echo stub-ran"], "remote_project_root": "/p", "remote_log_dir": "/l"}
        with mock.patch.dict(os.environ, {"RX_TEST_SEAMS": "1"}):
            self.assertEqual(["bash", "-c", "echo stub-ran"], slurm.ssh_base(pointer))
            self.assertEqual((0, "stub-ran\n"), slurm.run_remote(pointer, "x", 5)[:2])
            self.assertEqual([], slurm._missing_address(pointer))
        for value in (None, "0", ""):
            env = {k: v for k, v in os.environ.items() if k != "RX_TEST_SEAMS"}
            if value is not None:
                env["RX_TEST_SEAMS"] = value
            with mock.patch.dict(os.environ, env, clear=True):
                with self.assertRaisesRegex(slurm.RemoteRefused, "test seam.*RX_TEST_SEAMS=1"):
                    slurm.ssh_base(pointer)
                with self.assertRaises(slurm.RemoteRefused):
                    slurm.rsync_rsh(pointer)
                self.assertEqual(["ssh_host"], slurm._missing_address(pointer))
                self.assertEqual([], slurm._missing_address({**pointer, "ssh_host": "example"}))

    def test_remote_path_layout(self):
        sw = slurm.SlurmSweep(
            dir=tempfile.gettempdir(),
            backend="slurm",
            name="x",
            pointer={"remote_project_root": "/p", "remote_log_dir": "/p/logs/run", "ssh_host": "h"},
            knobs=dict(slurm.DEFAULT_LIMITS),
        )
        self.assertEqual(
            ("/p/logs/run/manifest.json", "/p/logs/run/tick.lock", "/p/logs/run/runner/scripts"),
            (sw.remote_manifest, sw.remote_lock, sw.remote_runner),
        )
        self.assertEqual(
            "cd /p && python3 /p/logs/run/runner/scripts/manifest_helper.py reset --manifest /p/logs/run/manifest.json --id e1 --sbatch /p/logs/run/sbatch/e1__attempt2.sh",
            slurm.helper_command(sw, "reset", "--id", "e1", "--sbatch", "/p/logs/run/sbatch/e1__attempt2.sh"),
        )
        item = {"experiment_id": "e1", "attempt": 1, "remote_log_dir": "/p/logs/run"}
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "stage", "sbatch"))
            with open(os.path.join(tmp, "stage", "sbatch", "e1__attempt1.sh"), "w") as f:
                f.write("#!/bin/bash\n#SBATCH --mem=64G\n")
            local_path, remote_path, why = slurm.stage_new_attempt(tmp, item, triage.bump_mem)
        self.assertEqual(
            (os.path.join(tmp, "stage", "sbatch", "e1__attempt2.sh"), "/p/logs/run/sbatch/e1__attempt2.sh", ""),
            (local_path, remote_path, why),
        )
        src = source("slurm_tick.py")
        for literal in (
            'os.environ.get("RX_SLURM_SCRIPTS_DIR")',
            "flock -w 30 -E 75 <log_dir>/tick.lock",
            "--manifest <path>",
        ):
            self.assertIn(literal, src)
        self.assertIn("fix_log.json", source("manifest_helper.py"))


class HelperGrammarTests(unittest.TestCase):
    """manifest_helper's `KEY=VALUE … RESULT=` + exit codes, from the frozen source and one live run."""

    def test_helper_grammar_in_source(self):
        src = source("manifest_helper.py")
        self.assertIn("stdout: KEY=VALUE lines ending in RESULT=requeued|reset|adopted|ok|refused|error.", src)
        self.assertIn("5 lock timeout (transient — caller retries; do NOT park)", src)
        self.assertIn('verdict("error", reason="lock_timeout")\n                sys.exit(5)', src)
        self.assertIn("sys.exit(4)", src)
        self.assertIn('print(f"RESULT={result}")', src)
        self.assertIn('print(f"{key.upper()}={value}")', src)
        self.assertEqual({"reset", "adopted", "ok", "ok", "requeued"}, set(slurm.HELPER_LANDED.values()))
        self.assertLessEqual(set(slurm.HELPER_LANDED.values()), {"requeued", "reset", "adopted", "ok"})

    def test_helper_live_verdicts_and_exit_codes(self):
        helper = os.path.join(SCRIPTS, "manifest_helper.py")
        with tempfile.TemporaryDirectory() as work:
            manifest = os.path.join(work, "manifest.json")
            sbatch = os.path.join(work, "e1__attempt2.sh")
            with open(sbatch, "w") as f:
                f.write("#!/bin/bash\n")

            def write(status, attempts):
                common.atomic_write_json(
                    manifest,
                    {"experiments": [{"id": "e1", "status": status, "submission_script_path": sbatch, "attempts": attempts}]},
                )

            def run(*argv):
                proc = subprocess.run([sys.executable, helper, *argv], capture_output=True, text=True, timeout=30)
                return proc.returncode, dict(line.split("=", 1) for line in proc.stdout.splitlines() if "=" in line)

            write("crashed", [{"status": "crashed", "error_type": "preempted"}])
            rc, kv = run("requeue-verbatim", "--manifest", manifest, "--id", "e1", "--reason", "preempted")
            self.assertEqual((0, "requeued"), (rc, kv["RESULT"]))
            self.assertEqual({"ATTEMPT", "PRIOR", "CAP", "RESULT"}, set(kv))
            rc, kv = run(
                "reset", "--manifest", manifest, "--id", "nope", "--sbatch", sbatch, "--error-type", "x", "--fix", "y"
            )
            self.assertEqual((0, "error"), (rc, kv["RESULT"]), "a refusal/error is exit 0 with RESULT=error")
            rc, _kv = run("reset", "--manifest", manifest, "--id", "e1")
            self.assertEqual(2, rc, "usage")
            with open(manifest, "w") as f:
                f.write("{bad")
            rc, kv = run("escalate", "--manifest", manifest, "--id", "e1")
            self.assertEqual((4, "error"), (rc, kv["RESULT"]))
            self.assertTrue(kv["REASON"].startswith("manifest_unreadable"))


class KeySetTests(unittest.TestCase):
    """The quota/inspect/submit(/cancel) key sets: what the frozen tick reads is what the frozen scripts document."""

    def test_keys_the_tick_reads_are_documented_by_the_scripts(self):
        tick = source("slurm_tick.py")
        for script, keys in KEYS_READ.items():
            header = "\n".join(line for line in source(script).splitlines() if line.startswith("#"))
            documented = set(re.findall(r"#\s+([A-Z_]+)(?:_<jobid>)?=", header))
            self.assertLessEqual(keys, documented, f"{script}: keys the tick reads that its header no longer documents")
        # and each read is literally in the tick (VERDICT_<jobid> is an f-string, cancel.sh is the CLI's verb)
        for key in KEYS_READ["submit.sh"] | KEYS_READ["quota.sh"]:
            self.assertIn(f'.get("{key}"', tick, key)
        for key in KEYS_READ["inspect.sh"] - {"JOBID", "VERDICT"}:
            self.assertTrue(f'.get("{key}"' in tick or f"'{key}'" in tick, key)
        self.assertIn('block.get(f"VERDICT_{jid}", "unknown")', tick)
        self.assertIn('if summary == "unsupported":', tick)


class PointerSchemaTests(unittest.TestCase):
    """pointer.json's field names, as `register` writes them and `load` reads them."""

    def setUp(self):
        # `register` refuses a cluster without a YAML: read the invented ones, never the real cluster files
        clusters = mock.patch.object(slurm, "CLUSTERS_DIR", support.FIXTURE_CLUSTERS)
        clusters.start()
        self.addCleanup(clusters.stop)

    def test_register_writes_the_pointer_field_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            mirror = os.path.join(tmp, "m")
            pointer = slurm.register(mirror, "m", "caldera", "/p/", "/p/logs/run/", ssh_host="stub", owner_session="none")
            self.assertEqual(
                {
                    "schema_version",
                    "sweep_name",
                    "cluster",
                    "ssh_host",
                    "ssh_port",
                    "remote_project_root",
                    "remote_log_dir",
                    "local_project_root",
                    "created_at",
                    "owner_session_id",
                    "owner_session_name",
                    "owner_pid",
                    "owner_proc_start",
                    "owner_host",
                    "owner_recorded_at",
                    "limits",
                },
                set(pointer),
            )
            self.assertEqual(
                ("/p", "/p/logs/run", {"checkin": {"enabled": site_defaults.CHECKIN_ENABLED}}),
                (pointer["remote_project_root"], pointer["remote_log_dir"], pointer["limits"]),
            )
            with open(os.path.join(mirror, "pointer.json")) as f:
                self.assertEqual(pointer, json.load(f))
            self.assertTrue(os.path.isdir(os.path.join(mirror, "attention", "resolved")))
            self.assertTrue(os.path.isdir(os.path.join(mirror, "stage", "sbatch")))
            with self.assertRaises(slurm.RemoteRefused):
                slurm.register(os.path.join(tmp, "n"), "n", "no-such-cluster", "/p", "/p/logs", ssh_host="stub")

    def test_load_reads_the_knobs_and_the_checkin_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            mirror = os.path.join(tmp, "m")
            slurm.register(mirror, "m", "caldera", "/p", "/p/logs/run", ssh_host="stub", owner_session="none", poll_secs=42)
            sw = slurm.load(mirror)
            self.assertEqual(
                ("slurm", "m", 42.0, 6, site_defaults.CHECKIN_ENABLED, 800),
                (sw.backend, sw.name, sw.poll_secs, sw.transport_park_at, sw.limits["enabled"], sw.limits["excerpt_chars"]),
            )
            self.assertEqual(slurm.DEFAULT_LIMITS["tick_timeout_secs"], sw.knobs["tick_timeout_secs"])
            self.assertEqual(mirror, slurm.project_root(sw), "no local_project_root: the mirror")
            self.assertIsNone(sw.owner.get("session_id"))
            # a garbled block reads as off; no sweep_name -> the basename; an unreadable pointer raises
            slurm.write_pointer(mirror, {"limits": {"checkin": "yes"}})
            sw = slurm.load(mirror)
            self.assertEqual((False, "m", 300.0), (sw.limits["enabled"], sw.name, sw.poll_secs))
            with open(os.path.join(mirror, "pointer.json"), "w") as f:
                f.write("{bad")
            with self.assertRaises(slurm.ManifestUnreadable) as caught:
                slurm.load(mirror)
            self.assertEqual("pointer_unreadable JSONDecodeError", caught.exception.detail)


if __name__ == "__main__":
    unittest.main()
