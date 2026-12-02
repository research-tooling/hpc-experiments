"""slurm_tick.py's code freeze (every sweep) and the code each attempt ran, against the real tick.

The tick runs as a subprocess with stub submit.sh/inspect.sh/quota.sh (RX_SLURM_SCRIPTS_DIR, the seam the
hermetic selftest uses) and a real temp git repo as project_root. GIT_CEILING_DIRECTORIES keeps git from
finding a repo above the temp dir. No case reaches a cluster.
"""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from rx.backends import slurm  # noqa: E402

TICK = os.path.join(slurm.SCRIPTS_DIR, "slurm_tick.py")
SUBMIT_STUB = """#!/usr/bin/env bash
echo "$@" >> "$(dirname "$0")/submit_calls"
printf 'JOBID=900001\\nARRAY_RANGE=0-1\\nSUBMITTED_AT=2026-10-20T10:00:00+02:00\\nVERDICT=submitted\\nSUBMIT_ERROR=\\n'
"""
QUOTA_STUB = """#!/usr/bin/env bash
printf 'CLUSTER=caldera\\nQUOTA_APPLICABLE=0\\nOVER_BUDGET=0\\nVERDICT=ok\\n'
"""
INSPECT_STUB = """#!/usr/bin/env bash
printf 'VERDICT=ok\\n'
"""


class TickCodeStateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="rx-tick-")
        self.addCleanup(self.tmp.cleanup)
        root = self.tmp.name
        gitconfig = os.path.join(root, "gitconfig")
        with open(gitconfig, "w") as f:
            f.write("[user]\n\tname = rx test\n\temail = rx@example.org\n[init]\n\tdefaultBranch = main\n")
        self.env = {
            **os.environ,
            "GIT_CONFIG_GLOBAL": gitconfig,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CEILING_DIRECTORIES": root,
            "RX_SLURM_SCRIPTS_DIR": os.path.join(root, "stub"),
        }
        self.env.pop("RX_SLURM_GIT_TIMEOUT_S", None)
        self.stub = os.path.join(root, "stub")
        os.makedirs(self.stub)
        for name, body in (("submit.sh", SUBMIT_STUB), ("quota.sh", QUOTA_STUB), ("inspect.sh", INSPECT_STUB)):
            with open(os.path.join(self.stub, name), "w") as f:
                f.write(body)
        self.proj = os.path.join(root, "proj")
        os.makedirs(self.proj)
        self.git("init", "-q")
        self.write("train.py", "print(1)\n")
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "seed")
        self.head = self.git("rev-parse", "HEAD")
        self.log_dir = os.path.join(self.proj, "logs", "run")
        os.makedirs(self.log_dir)
        self.sbatch = os.path.join(self.log_dir, "batch1__attempt1.sh")
        with open(self.sbatch, "w") as f:
            f.write(
                f"#!/bin/bash\n#SBATCH --job-name=jt\n#SBATCH --array=0-1%2\n#SBATCH --output={self.log_dir}/%x_%A_%a.out\n"
            )
        self.manifest = os.path.join(self.log_dir, "manifest.json")

    # -- helpers ---------------------------------------------------------------

    def git(self, *args: str) -> str:
        proc = subprocess.run(["git", "-C", self.proj, *args], capture_output=True, text=True, env=self.env)
        self.assertEqual(0, proc.returncode, f"git {args}: {proc.stderr}")
        return proc.stdout.strip()

    def write(self, name: str, text: str) -> None:
        path = os.path.join(self.proj, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)

    def make_manifest(self, git_hash, project_root=None, preemptible=False, statuses=("pending", "pending")) -> None:
        m = {
            "schema_version": 2,
            "project_root": project_root or self.proj,
            "cluster": "caldera",
            "account": "acct",
            "sbatch_template_summary": {"time": "01:00:00"},
            "experiments": [
                {
                    "id": f"exp_{i:03d}",
                    "batch": 1,
                    "command": "x",
                    "log": None,
                    "err": None,
                    "slurm_jobid": None,
                    "slurm_array_jobid": None,
                    "slurm_array_taskid": i,
                    "submission_script_path": self.sbatch,
                    "status": status,
                    "attempts": [],
                }
                for i, status in enumerate(statuses)
            ],
        }
        if git_hash is not None:
            m["git_hash"] = git_hash
        if preemptible:
            m["preemptible"] = True
        with open(self.manifest, "w") as f:
            json.dump(m, f, indent=2)

    def tick(self, **env):
        proc = subprocess.run(
            [sys.executable, TICK, "--manifest", self.manifest],
            capture_output=True,
            text=True,
            env={**self.env, **env},
            cwd=self.proj,
            timeout=120,
        )
        with open(self.manifest) as f:
            return proc.returncode, proc.stdout, json.load(f)

    def submit_calls(self) -> int:
        path = os.path.join(self.stub, "submit_calls")
        if not os.path.isfile(path):
            return 0
        with open(path) as f:
            return len(f.read().splitlines())

    # -- the freeze stays preemptible-only ---------------------------------------

    def test_a_non_preemptible_sweep_is_not_frozen(self):
        self.make_manifest(git_hash="c0bfb2e")
        rc, out, m = self.tick()
        self.assertEqual((0, 1), (rc, self.submit_calls()), out)
        self.assertNotIn("DRIFT=", out)
        self.assertEqual(self.head, m["experiments"][0]["attempts"][-1]["git_head"])

    # -- the code each attempt ran -----------------------------------------------

    def test_clean_checkout_records_head_and_not_dirty(self):
        self.write("logs/run/wandb/x.txt", "runner output\n")  # untracked logs/ is never dirt
        self.make_manifest(git_hash=self.head[:7])
        rc, out, m = self.tick()
        self.assertEqual(0, rc, out)
        for e in m["experiments"]:
            at = e["attempts"][-1]
            self.assertEqual((self.head, False, False), (at["git_head"], at["git_dirty"], "git_patch" in at), at)
        self.assertFalse(os.path.isdir(os.path.join(self.log_dir, "code_state")))

    def test_dirty_checkout_writes_one_patch_per_state(self):
        self.write("train.py", "print(2)\n")
        self.write("new_module.py", "x = 1\n")
        self.make_manifest(git_hash=self.head[:7])
        rc, out, m = self.tick()
        self.assertEqual(0, rc, out)
        patches = {e["attempts"][-1]["git_patch"] for e in m["experiments"]}
        self.assertEqual(1, len(patches), "one pass, one patch for every attempt it created")
        rel = patches.pop()
        at = m["experiments"][0]["attempts"][-1]
        self.assertEqual((self.head, True), (at["git_head"], at["git_dirty"]))
        self.assertTrue(rel.startswith(f"code_state/{self.head[:12]}_") and rel.endswith(".patch"), rel)
        with open(os.path.join(self.log_dir, rel), "rb") as f:
            data = f.read()
        self.assertEqual(rel[len(f"code_state/{self.head[:12]}_") : -len(".patch")], hashlib.sha256(data).hexdigest()[:12])
        text = data.decode()
        status, _, diff = text.partition("\n\n")
        self.assertIn(" M train.py", status)
        self.assertIn("?? new_module.py", status)
        self.assertNotIn("?? logs/", text, "the sweep's own log dir is dropped")
        self.assertIn("+print(2)", diff)
        # the next pass with the same state finds the patch already there and names the same file
        before = os.stat(os.path.join(self.log_dir, rel)).st_mtime_ns
        self.make_manifest(git_hash=self.head[:7], statuses=("pending",))
        rc, out, m = self.tick()
        self.assertEqual((0, rel), (rc, m["experiments"][0]["attempts"][-1]["git_patch"]), out)
        self.assertEqual(before, os.stat(os.path.join(self.log_dir, rel)).st_mtime_ns, "not rewritten")
        self.assertEqual([os.path.basename(rel)], os.listdir(os.path.join(self.log_dir, "code_state")))

    def test_a_git_failure_never_blocks_submission(self):
        fake = os.path.join(self.tmp.name, "fake")
        os.makedirs(os.path.join(fake, ".git"))
        with open(os.path.join(fake, ".git", "HEAD"), "w") as f:
            f.write(self.head + "\n")  # readable by file reads, but no repository for `git status`
        self.make_manifest(git_hash=self.head, project_root=fake)
        rc, out, m = self.tick()
        self.assertEqual((0, 1), (rc, self.submit_calls()), out)
        at = m["experiments"][0]["attempts"][-1]
        self.assertEqual((self.head, None, False), (at["git_head"], at["git_dirty"], "git_patch" in at), at)
        # a timed-out git (a zero budget) is the same null, and the submission still happens
        self.write("train.py", "print(2)\n")
        self.make_manifest(git_hash=self.head)
        rc, out, m = self.tick(RX_SLURM_GIT_TIMEOUT_S="0")
        at = m["experiments"][0]["attempts"][-1]
        self.assertEqual(
            (0, 2, "queued", None), (rc, self.submit_calls(), m["experiments"][0]["status"], at["git_dirty"]), out
        )


if __name__ == "__main__":
    unittest.main()
