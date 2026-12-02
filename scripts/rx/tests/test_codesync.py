"""rx.codesync and `rx.py code-sync`: the drift gate, one case per verdict and reason.

The fixture is real git: a bare "origin" and two clones of it, L (the local checkout) and R (the "cluster"
checkout). R is reached through `pointer["ssh_base"]` = a stub that runs the remote command string locally
with bash, so `cd R && git ...` really runs and R really moves. The stub puts a fake `squeue` first on PATH
that prints `squeue_out` from the stub dir. No case reaches a host or the network.
"""

import contextlib
import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from rx import cli, codesync  # noqa: E402
from rx.tests import support  # noqa: E402

STUB_REMOTE = """#!/usr/bin/env bash
CTL="$(dirname "$0")"
cmd="${@: -1}"
printf '%s\\n' "$cmd" >> "$CTL/ssh_calls"
PATH="$CTL/bin:$PATH" exec bash -c "$cmd"
"""
FAKE_SQUEUE = """#!/usr/bin/env bash
CTL="$(dirname "$0")/.."
cat "$CTL/squeue_out" 2>/dev/null
exit "$(cat "$CTL/squeue_rc" 2>/dev/null || echo 0)"
"""
KEYS_LOCAL = [
    "LOCAL_HEAD",
    "LOCAL_BRANCH",
    "LOCAL_DIRTY",
    "LOCAL_DIRTY_FILES",
    "FETCH",
    "UPSTREAM",
    "IN_USE_LOCAL",
    "PUSHED",
    "PULLED_LOCAL",
]
KEYS_REMOTE = ["REMOTE_HEAD", "REMOTE_BRANCH", "REMOTE_DIRTY", "REMOTE_DIRTY_FILES", "IN_USE", "PULLED_REMOTE", "ENV_CHANGED"]


def quiet(fn, *args, **kw):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        result = fn(*args, **kw)
    return result, out.getvalue()


def kv(lines) -> dict:
    return dict(line.split("=", 1) for line in lines)


class CodeSyncCase(support.SweepCase):
    def setUp(self):
        super().setUp()
        root = self.tmp.name
        gitconfig = os.path.join(root, "gitconfig")
        with open(gitconfig, "w") as f:
            f.write("[user]\n\tname = rx test\n\temail = rx@example.org\n[init]\n\tdefaultBranch = main\n")
        env = mock.patch.dict(os.environ, {"GIT_CONFIG_GLOBAL": gitconfig, "GIT_CONFIG_NOSYSTEM": "1"})
        env.start()
        self.addCleanup(env.stop)
        self.origin = os.path.join(root, "origin.git")
        self.L = os.path.join(root, "L")
        self.R = os.path.join(root, "R")
        self.git(root, "init", "-q", "--bare", "-b", "main", self.origin)
        self.git(root, "clone", "-q", self.origin, self.L)
        self.write(self.L, ".gitignore", ".venv/\nlogs/\n")
        self.write(self.L, "uv.lock", "lock v1\n")
        self.write(self.L, "train.py", "print(1)\n")
        self.write(self.L, "README.md", "readme\n")
        self.commit(self.L, "seed")
        self.git(self.L, "push", "-q", "-u", "origin", "main")
        self.git(root, "clone", "-q", self.origin, self.R)
        os.makedirs(os.path.join(self.R, ".venv"))
        self.ctl = os.path.join(root, "stub")
        os.makedirs(os.path.join(self.ctl, "bin"))
        self.stub = os.path.join(self.ctl, "stub_remote.sh")
        for path, body in ((self.stub, STUB_REMOTE), (os.path.join(self.ctl, "bin", "squeue"), FAKE_SQUEUE)):
            with open(path, "w") as f:
                f.write(body)
            os.chmod(path, 0o755)
        self.pointer = {"ssh_base": ["bash", self.stub]}
        self.stderr = ""

    # -- git helpers -----------------------------------------------------------

    def git(self, root: str, *args: str) -> str:
        proc = subprocess.run(["git", "-C", root, *args], capture_output=True, text=True)
        self.assertEqual(0, proc.returncode, f"git {args}: {proc.stderr}")
        return proc.stdout.strip()

    def write(self, root: str, name: str, text: str) -> None:
        path = os.path.join(root, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)

    def commit(self, root: str, message: str) -> str:
        self.git(root, "add", "-A")
        self.git(root, "commit", "-q", "-m", message)
        return self.head(root)

    def head(self, root: str) -> str:
        return self.git(root, "rev-parse", "HEAD")

    def origin_head(self) -> str:
        return self.git(self.origin, "rev-parse", "main")

    def other_clone_pushes(self, name: str = "other.txt") -> str:
        """Somebody else's commit lands on origin (L is then behind its upstream)."""
        other = os.path.join(self.tmp.name, "other")
        if not os.path.isdir(other):
            self.git(self.tmp.name, "clone", "-q", self.origin, other)
        self.git(other, "pull", "-q", "--ff-only")
        self.write(other, name, "x\n")
        sha = self.commit(other, f"add {name}")
        self.git(other, "push", "-q")
        return sha

    def fix(self) -> str:
        """A committed code change in L (L is then ahead of its upstream and of R)."""
        self.write(self.L, "train.py", "print(2)\n")
        return self.commit(self.L, "fix")

    def live_manifest(self, root: str, sweep: str, status: str = "running", top=None, **entry) -> str:
        path = os.path.join(root, "logs", sweep, "manifest.json")
        support.write_json(path, {**(top or {}), "experiments": [{"id": "e1", "status": status, **entry}]})
        return path

    def jobs(self, *lines: str) -> None:
        """The user's squeue rows (`<jobid> <workdir>`) the fake squeue prints."""
        self.write(self.ctl, "squeue_out", "".join(f"{line}\n" for line in lines))

    def squeue_exits(self, rc: int) -> None:
        """The fake squeue's exit status (0 unless set): nonzero stands for a slurmctld timeout."""
        self.write(self.ctl, "squeue_rc", f"{rc}\n")

    def probe_output(self, allow_sweep=None) -> str:
        """What the user would paste in Courier Mode: the probe run in R by bash, the stub squeue first on PATH."""
        env = {**os.environ, "PATH": f"{self.ctl}/bin:{os.environ['PATH']}"}
        cmd = codesync.probe_command(self.R, allow_sweep)
        return subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, env=env).stdout

    def ssh_calls(self) -> list:
        return support.lines_of(os.path.join(self.ctl, "ssh_calls"))

    # -- runs ------------------------------------------------------------------

    def sync(
        self,
        remote: bool = True,
        check_only: bool = False,
        allow_sweep=None,
        want=None,
        probe_text=None,
    ):
        pointer = self.pointer if remote and probe_text is None else None
        remote = remote or probe_text is not None
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc, lines = codesync.code_sync(
                self.L,
                pointer,
                self.R if remote else None,
                check_only,
                allow_sweep,
                want=want,
                probe_text=probe_text,
            )
        self.stderr = err.getvalue()
        keys = [line.split("=", 1)[0] for line in lines]
        expected = KEYS_LOCAL + (KEYS_REMOTE if remote else []) + (["WANT"] if want else []) + ["VERDICT"]
        self.assertEqual(expected, keys[: len(expected)], lines)
        self.assertEqual(keys[len(expected) :], ["REASON"] if rc else [], lines)
        return rc, kv(lines)


class VerdictTests(CodeSyncCase):
    def test_pass_when_everything_matches(self):
        rc, out = self.sync()
        self.assertEqual((0, "pass"), (rc, out["VERDICT"]), out)
        self.assertEqual(self.head(self.L), out["LOCAL_HEAD"])
        self.assertEqual(out["LOCAL_HEAD"], out["REMOTE_HEAD"])
        for key in ("LOCAL_DIRTY", "PUSHED", "PULLED_LOCAL", "REMOTE_DIRTY", "PULLED_REMOTE", "ENV_CHANGED"):
            self.assertEqual("0", out[key], key)
        self.assertEqual(
            ("main", "main", "equal", "ok", "", "", ""),
            (
                out["LOCAL_BRANCH"],
                out["REMOTE_BRANCH"],
                out["UPSTREAM"],
                out["FETCH"],
                out["IN_USE"],
                out["LOCAL_DIRTY_FILES"],
                out["REMOTE_DIRTY_FILES"],
            ),
        )
        self.assertEqual(1, len(self.ssh_calls()), "a pass is ONE probe burst")
        rc, out = self.sync(remote=False)
        self.assertEqual((0, "pass"), (rc, out["VERDICT"]))

    def test_synced_pushes_then_pulls_the_remote(self):
        sha = self.fix()
        rc, out = self.sync()
        self.assertEqual((0, "synced"), (rc, out["VERDICT"]), out)
        self.assertEqual(("ahead", "1", "1", "0"), (out["UPSTREAM"], out["PUSHED"], out["PULLED_REMOTE"], out["ENV_CHANGED"]))
        self.assertEqual((sha, sha, sha), (self.origin_head(), self.head(self.R), out["REMOTE_HEAD"]))
        self.assertEqual(2, len(self.ssh_calls()), "one probe burst + one pull burst")
        self.assertIn("git pull --ff-only", self.ssh_calls()[1])

    def test_local_behind_upstream_pulls_local(self):
        sha = self.other_clone_pushes()
        rc, out = self.sync(remote=False)
        self.assertEqual((0, "synced", "behind", "1"), (rc, out["VERDICT"], out["UPSTREAM"], out["PULLED_LOCAL"]), out)
        self.assertEqual(sha, self.head(self.L))

    def test_local_behind_with_a_live_local_sweep_is_in_use_local(self):
        old = self.head(self.L)
        self.other_clone_pushes()
        self.live_manifest(self.L, "run1", status="pending")
        rc, out = self.sync(remote=False)
        self.assertEqual((1, "in_use_local", "0"), (rc, out["REASON"], out["PULLED_LOCAL"]), out)
        self.assertEqual("logs/run1/manifest.json", out["IN_USE_LOCAL"])
        self.assertEqual(old, self.head(self.L), "a live sweep's checkout is never pulled")
        # A terminal local sweep does not hold the checkout.
        self.live_manifest(self.L, "run1", status="completed")
        rc, out = self.sync(remote=False)
        self.assertEqual((0, "synced", ""), (rc, out["VERDICT"], out["IN_USE_LOCAL"]), out)

    def test_a_completed_and_cancelled_local_sweep_is_not_live(self):
        """The older local runner wrote `cancelled`: a manifest of only completed/cancelled rows is finished."""
        path = os.path.join(self.L, "logs", "july", "manifest.json")
        support.write_json(path, {"experiments": [{"id": "e1", "status": "completed"}, {"id": "e2", "status": "cancelled"}]})
        self.other_clone_pushes()
        rc, out = self.sync(remote=False)
        self.assertEqual((0, "synced", "", "1"), (rc, out["VERDICT"], out["IN_USE_LOCAL"], out["PULLED_LOCAL"]), out)

    def test_remote_pull_that_would_pass_local_head_is_in_use_local(self):
        """L is behind its upstream and a live local sweep keeps L's pull from running: R's pull would land on
        the upstream tip, past the code L has, so R is left alone."""
        old = self.head(self.R)
        self.fix()
        self.git(self.L, "push", "-q")
        self.other_clone_pushes()
        self.live_manifest(self.L, "run1")
        rc, out = self.sync()
        self.assertEqual((1, "in_use_local", "behind", "0"), (rc, out["REASON"], out["UPSTREAM"], out["PULLED_LOCAL"]), out)
        self.assertEqual(("", "logs/run1/manifest.json"), (out["IN_USE"], out["IN_USE_LOCAL"]))
        self.assertEqual(old, self.head(self.R))

    def test_a_dirty_local_tree_still_pushes_and_never_blocks(self):
        sha = self.fix()
        self.write(self.L, "untracked.py", "x\n")
        self.write(self.L, "my file.py", "x\n")  # a space: -z keeps the path whole
        self.write(self.L, "README.md", "edited\n")
        self.write(self.L, "newdir/a.py", "x\n")
        rc, out = self.sync()
        self.assertEqual((0, "synced", "1", "1"), (rc, out["VERDICT"], out["LOCAL_DIRTY"], out["PUSHED"]), out)
        self.assertEqual("README.md,my file.py,newdir/,untracked.py", out["LOCAL_DIRTY_FILES"])
        self.assertEqual((sha, sha), (self.origin_head(), self.head(self.R)))
        rc, out = self.sync(remote=False)
        self.assertEqual((0, "pass", "1"), (rc, out["VERDICT"], out["LOCAL_DIRTY"]), out)
        # behind its upstream, a dirty L still pulls; git refuses a pull that would overwrite its dirt
        sha = self.other_clone_pushes("other.py")
        rc, out = self.sync(remote=False)
        self.assertEqual((0, "synced", "1"), (rc, out["VERDICT"], out["PULLED_LOCAL"]), out)
        self.assertEqual(sha, self.head(self.L))
        self.other_clone_pushes("untracked.py")
        rc, out = self.sync(remote=False)
        self.assertEqual((1, "local_pull_failed", "0"), (rc, out["REASON"], out["PULLED_LOCAL"]), out)

    def test_dirty_files_are_capped(self):
        for i in range(23):
            self.write(self.L, f"m{i:02d}.py", "x\n")
        rc, out = self.sync(remote=False)
        files = out["LOCAL_DIRTY_FILES"].split(",")
        self.assertEqual((0, 21, "+3", "m00.py"), (rc, len(files), files[-1], files[0]), out)
        self.assertEqual(("", "a,b"), (codesync.files_value([]), codesync.files_value(["a", "b"])))

    def test_a_dirty_remote_still_gets_its_pull(self):
        self.write(self.R, "stray.py", "x\n")
        self.write(self.R, "README.md", "hand edit\n")
        sha = self.fix()
        rc, out = self.sync()
        self.assertEqual((0, "synced", "1", sha), (rc, out["VERDICT"], out["REMOTE_DIRTY"], self.head(self.R)), out)
        self.assertEqual("README.md,stray.py", out["REMOTE_DIRTY_FILES"])
        # a dirty R already at L's HEAD is at target: pass, nothing to do
        self.jobs(f"5 {self.R}")
        rc, out = self.sync()
        self.assertEqual((0, "pass", "5", "1"), (rc, out["VERDICT"], out["IN_USE"], out["REMOTE_DIRTY"]), out)
        self.jobs()
        # git refuses a pull that would overwrite R's modified file: pull_failed
        self.write(self.R, "train.py", "print('hand edit')\n")
        self.write(self.L, "train.py", "print(3)\n")
        self.commit(self.L, "fix 2")
        rc, out = self.sync()
        self.assertEqual((1, "pull_failed", "0"), (rc, out["REASON"], out["PULLED_REMOTE"]), out)
        self.assertEqual(sha, self.head(self.R))

    def test_remote_status_paths(self):
        lines = ["R  old.py -> new.md", '?? "caf\\303\\251.py"', "?? logs/x/", ' M "logs/keep.cfg"', "M  x"]
        self.assertEqual(["café.py", "logs/keep.cfg", "new.md", "x"], codesync.remote_dirty_files(lines))
        self.assertEqual("a\tb", codesync._unquote('"a\\tb"'))

    def test_branch_mismatch(self):
        self.git(self.R, "switch", "-q", "-c", "elsewhere")
        self.fix()
        rc, out = self.sync()
        self.assertEqual((1, "branch_mismatch", "elsewhere"), (rc, out["REASON"], out["REMOTE_BRANCH"]), out)

    def test_remote_ahead(self):
        self.write(self.R, "cluster_only.py", "x\n")
        rsha = self.commit(self.R, "made on the cluster, never pushed")
        rc, out = self.sync()
        self.assertEqual((1, "remote_ahead", rsha), (rc, out["REASON"], out["REMOTE_HEAD"]), out)
        self.assertEqual(rsha, self.head(self.R))

    def test_diverged(self):
        self.other_clone_pushes()
        mine = self.fix()
        rc, out = self.sync()
        self.assertEqual((1, "diverged", "diverged", "0"), (rc, out["REASON"], out["UPSTREAM"], out["PUSHED"]), out)
        self.assertEqual(mine, self.head(self.L))

    def test_env_changed_when_uv_lock_changes_or_venv_is_missing(self):
        self.write(self.L, "uv.lock", "lock v2\n")
        self.commit(self.L, "bump deps")
        rc, out = self.sync()
        self.assertEqual((0, "synced", "1"), (rc, out["VERDICT"], out["ENV_CHANGED"]), out)
        os.rmdir(os.path.join(self.R, ".venv"))
        rc, out = self.sync()
        self.assertEqual((0, "pass", "1"), (rc, out["VERDICT"], out["ENV_CHANGED"]), out)

    def test_env_changed_matches_both_pin_files_at_any_depth(self):
        """Real git: the `**/` glob pathspec also matches the top-level files, and matches only these two names."""
        cases = {
            "uv.lock": True,
            ".python-version": True,
            "sub/uv.lock": True,
            "sub/deeper/.python-version": True,
            "sub/notuv.lock": False,
            "uv.lock.bak": False,
            "sub/train.py": False,
        }
        for path, expected in cases.items():
            old = self.head(self.L)
            self.write(self.L, path, f"{path} changed\n")
            new = self.commit(self.L, f"touch {path}")
            self.assertEqual([path], self.git(self.L, "diff", "--name-only", old, new).splitlines())
            self.assertEqual(expected, codesync._env_changed(self.L, old, new), path)
        # anchored at the work tree top: a top-level uv.lock change counts from a subdirectory of L too
        old = self.head(self.L)
        self.write(self.L, "uv.lock", "lock v3\n")
        new = self.commit(self.L, "bump deps")
        self.assertTrue(codesync._env_changed(os.path.join(self.L, "sub"), old, new))

    def test_a_nested_uv_lock_change_sets_env_changed(self):
        """A nested uv project (its own sub/uv.lock) bumps its pins while the top-level uv.lock stays put."""
        self.write(self.L, "sub/uv.lock", "sub lock v1\n")
        self.commit(self.L, "nested project")
        rc, out = self.sync()
        self.assertEqual((0, "synced", "1"), (rc, out["VERDICT"], out["ENV_CHANGED"]), out)
        self.write(self.L, "sub/uv.lock", "sub lock v2\n")
        sha = self.commit(self.L, "bump the nested project's deps")
        self.assertEqual(["sub/uv.lock"], self.git(self.L, "diff", "--name-only", "HEAD~1", "HEAD").splitlines())
        rc, out = self.sync()
        self.assertEqual((0, "synced", "1", sha), (rc, out["VERDICT"], out["ENV_CHANGED"], self.head(self.R)), out)
        # the pull that does not run (check-only) diffs the same way
        self.write(self.L, "sub/.python-version", "3.12\n")
        self.commit(self.L, "the nested project pins its python")
        self.git(self.L, "push", "-q")
        rc, out = self.sync(check_only=True)
        self.assertEqual((1, "remote_behind", "1"), (rc, out["REASON"], out["ENV_CHANGED"]), out)

    def test_check_only_mutates_nothing(self):
        sha = self.fix()
        before = (self.origin_head(), self.head(self.R))
        rc, out = self.sync(check_only=True)
        self.assertEqual((1, "local_ahead", "0"), (rc, out["REASON"], out["PUSHED"]), out)
        self.assertEqual(before, (self.origin_head(), self.head(self.R)))
        self.git(self.L, "push", "-q")
        rc, out = self.sync(check_only=True)
        self.assertEqual((1, "remote_behind", "0"), (rc, out["REASON"], out["PULLED_REMOTE"]), out)
        self.assertNotEqual(sha, self.head(self.R))
        self.assertTrue(all("git pull" not in call for call in self.ssh_calls()), self.ssh_calls())
        self.other_clone_pushes()
        rc, out = self.sync(remote=False, check_only=True)
        self.assertEqual((1, "local_behind", "0"), (rc, out["REASON"], out["PULLED_LOCAL"]), out)
        self.assertEqual(sha, self.head(self.L))


class InUseTests(CodeSyncCase):
    """In use = the user's squeue jobs whose workdir is in R. Manifests are never read (the tick freezes code)."""

    def test_a_squeue_job_in_r_blocks_the_pull(self):
        old = self.head(self.R)
        self.live_manifest(self.R, "x", status="queued")  # read by nothing: only the job counts
        self.jobs(f"4242_3 {self.R}", "999 /somewhere/else", f"31 {self.R}/logs/run")
        self.fix()
        rc, out = self.sync()
        self.assertEqual((1, "in_use", "4242_3,31"), (rc, out["REASON"], out["IN_USE"]), out)
        self.assertEqual((old, "0"), (self.head(self.R), out["PULLED_REMOTE"]), "NO pull happened")
        self.assertEqual(1, len(self.ssh_calls()))
        self.assertNotIn("git pull", self.ssh_calls()[0])
        self.assertNotIn("manifest.json", self.ssh_calls()[0], "the probe reads no sweep manifest")

    def test_an_escalated_only_manifest_without_a_job_does_not_block(self):
        """The case that blocked five finished Meluxina sweeps: escalated, crashed and pending rows hold no job."""
        path = os.path.join(self.R, "logs", "old", "manifest.json")
        rows = [{"id": "e1", "status": "escalated"}, {"id": "e2", "status": "completed"}, {"id": "e3", "status": "crashed"}]
        support.write_json(path, {"experiments": rows})
        self.live_manifest(self.R, "never_submitted", status="pending")
        self.write(self.R, "logs/cut/manifest.json", '{"experiments": [{"id": "e1", "status": "running"')
        sha = self.fix()
        rc, out = self.sync()
        self.assertEqual((0, "synced", ""), (rc, out["VERDICT"], out["IN_USE"]), out)
        self.assertEqual(sha, self.head(self.R))

    def test_a_job_outside_r_does_not_block(self):
        self.jobs("999 /somewhere/else", f"77 {self.R}-sibling")
        sha = self.fix()
        rc, out = self.sync()
        self.assertEqual((0, "synced", ""), (rc, out["VERDICT"], out["IN_USE"]), out)
        self.assertEqual(sha, self.head(self.R))

    def test_a_job_wins_over_dirty_remote(self):
        old = self.head(self.R)
        self.jobs(f"5 {self.R}")
        self.write(self.R, "stray.py", "x\n")
        self.fix()
        rc, out = self.sync()
        self.assertEqual((1, "in_use", "1"), (rc, out["REASON"], out["REMOTE_DIRTY"]), out)
        self.assertEqual(old, self.head(self.R))

    def test_a_job_wins_over_dirty_local(self):
        # a dirty L still pushes; the job then blocks R's pull
        self.jobs(f"5 {self.R}")
        self.fix()
        self.write(self.L, "untracked.py", "x\n")
        rc, out = self.sync()
        self.assertEqual((1, "in_use", "1", "1"), (rc, out["REASON"], out["LOCAL_DIRTY"], out["PUSHED"]), out)

    def test_a_job_with_r_already_at_the_target_passes(self):
        self.jobs(f"5 {self.R}")
        rc, out = self.sync()
        self.assertEqual((0, "pass", "5"), (rc, out["VERDICT"], out["IN_USE"]), out)


def without_sqrc(probe_text: str) -> str:
    """A paste from the older probe, which printed no SQRC section."""
    return "\n".join(line for line in probe_text.splitlines() if not line.strip().startswith(codesync.MARK + "SQRC"))


class SqueueFailedTests(CodeSyncCase):
    """A squeue that failed (slurmctld timeout) or is missing leaves R's jobs unknown: never read as "no jobs"."""

    def test_a_failed_squeue_blocks_the_pull(self):
        old = self.head(self.R)
        self.squeue_exits(1)
        self.fix()
        rc, out = self.sync()
        self.assertEqual((1, "squeue_failed", "", "0"), (rc, out["REASON"], out["IN_USE"], out["PULLED_REMOTE"]), out)
        self.assertEqual((old, "1"), (self.head(self.R), out["PUSHED"]), "L is pushed, R is NOT pulled")
        self.assertEqual(1, len(self.ssh_calls()), "no pull burst")
        self.assertIn("squeue rc=1", self.stderr)
        # it wins over the later reasons: check-only would otherwise say remote_behind
        rc, out = self.sync(check_only=True)
        self.assertEqual((1, "squeue_failed"), (rc, out["REASON"]), out)
        # and over want_mismatch: R is not at the pinned hash
        rc, out = self.sync(want=self.head(self.L))
        self.assertEqual((1, "squeue_failed"), (rc, out["REASON"]), out)
        self.assertEqual(old, self.head(self.R))

    def test_a_missing_squeue_blocks(self):
        if shutil.which("squeue"):
            self.skipTest("a real squeue is on PATH")
        os.remove(os.path.join(self.ctl, "bin", "squeue"))
        self.fix()
        rc, out = self.sync()
        self.assertEqual((1, "squeue_failed", "0"), (rc, out["REASON"], out["PULLED_REMOTE"]), out)
        self.assertIn("squeue rc=127", self.stderr)

    def test_a_failed_squeue_with_r_already_at_the_target_does_not_block(self):
        self.squeue_exits(1)
        rc, out = self.sync()
        self.assertEqual((0, "pass"), (rc, out["VERDICT"]), out)
        rc, out = self.sync(want=self.head(self.R)[:7])
        self.assertEqual((0, "pass"), (rc, out["VERDICT"]), out)
        # at target, nothing is mutated in R, so the later reasons decide
        self.other_clone_pushes()
        rc, out = self.sync(check_only=True)
        self.assertEqual((1, "local_behind"), (rc, out["REASON"]), out)

    def test_a_paste_without_sqrc_or_with_a_nonzero_rc_is_squeue_failed(self):
        self.fix()
        self.git(self.L, "push", "-q")
        paste = self.probe_output()
        self.assertIn(codesync.MARK + "SQRC 0", paste)
        rc, out = self.sync(probe_text=paste)
        self.assertEqual((1, "remote_behind"), (rc, out["REASON"]), out)
        rc, out = self.sync(probe_text=without_sqrc(paste))
        self.assertEqual((1, "squeue_failed"), (rc, out["REASON"]), out)
        self.assertIn("no SQRC section", self.stderr)
        self.squeue_exits(2)
        rc, out = self.sync(probe_text=self.probe_output())
        self.assertEqual((1, "squeue_failed"), (rc, out["REASON"]), out)
        # an older paste of an R already at L's HEAD passes
        self.git(self.R, "pull", "-q", "--ff-only")
        rc, out = self.sync(probe_text=without_sqrc(self.probe_output()))
        self.assertEqual((0, "pass"), (rc, out["VERDICT"]), out)
        self.assertEqual([], self.ssh_calls(), "a paste reaches no host")


class AllowSweepTests(CodeSyncCase):
    def test_own_jobs_are_allowed(self):
        self.live_manifest(self.R, "own", slurm_jobid="777", slurm_array_jobid="777", slurm_array_taskid=0)
        self.jobs(f"777_0 {self.R}", f"777_1 {self.R}")
        sha = self.fix()
        rc, out = self.sync(allow_sweep=os.path.join(self.R, "logs", "own"))
        self.assertEqual((0, "synced", ""), (rc, out["VERDICT"], out["IN_USE"]), out)
        self.assertEqual(sha, self.head(self.R))

    def test_another_sweeps_job_still_blocks(self):
        old = self.head(self.R)
        self.live_manifest(self.R, "own", slurm_jobid=777)
        self.live_manifest(self.R, "other", slurm_jobid="888")
        self.jobs(f"777 {self.R}", f"888 {self.R}/sub")
        self.fix()
        rc, out = self.sync(allow_sweep="logs/own")
        self.assertEqual((1, "in_use", "888"), (rc, out["REASON"], out["IN_USE"]), out)
        self.assertEqual(old, self.head(self.R))


class AllowSweepGuardTests(CodeSyncCase):
    def test_preemptible_own_sweep_is_refused(self):
        old = self.head(self.R)
        self.live_manifest(self.R, "own", top={"preemptible": True}, slurm_jobid="777")
        self.jobs(f"777_0 {self.R}")
        self.fix()
        rc, out = self.sync(allow_sweep="logs/own")
        self.assertEqual((1, "allow_preemptible", "0"), (rc, out["REASON"], out["PULLED_REMOTE"]), out)
        self.assertEqual("777_0", out["IN_USE"], "the refused exception drops nothing")
        self.assertEqual(old, self.head(self.R))
        self.assertEqual(1, len(self.ssh_calls()), "no pull burst")

    def test_env_change_under_the_allowed_sweep_blocks(self):
        old = self.head(self.R)
        self.live_manifest(self.R, "own", slurm_jobid="777")
        self.write(self.L, "uv.lock", "lock v2\n")
        self.commit(self.L, "tier-2 fix that bumps deps")
        rc, out = self.sync(allow_sweep="logs/own")
        self.assertEqual((1, "env_under_sweep", "1", ""), (rc, out["REASON"], out["ENV_CHANGED"], out["IN_USE"]), out)
        self.assertEqual(old, self.head(self.R))
        self.assertEqual(1, len(self.ssh_calls()), "no pull burst")

    def test_a_nested_env_change_under_the_allowed_sweep_blocks(self):
        old = self.head(self.R)
        self.live_manifest(self.R, "own", slurm_jobid="777")
        self.write(self.L, "sub/.python-version", "3.12\n")
        self.commit(self.L, "tier-2 fix that pins the nested project's python")
        rc, out = self.sync(allow_sweep="logs/own")
        self.assertEqual((1, "env_under_sweep", "1"), (rc, out["REASON"], out["ENV_CHANGED"]), out)
        self.assertEqual(old, self.head(self.R))


class AllowOutsideRootTests(CodeSyncCase):
    def test_sweep_dir_outside_r_is_refused_and_nothing_is_pulled(self):
        old = self.head(self.R)
        other = tempfile.TemporaryDirectory()
        self.addCleanup(other.cleanup)
        self.live_manifest(other.name, "own", slurm_jobid="777")
        self.fix()
        outside = os.path.join(other.name, "logs", "own")
        rc, out = self.sync(allow_sweep=outside)
        self.assertEqual((1, "allow_outside_root", "0"), (rc, out["REASON"], out["PULLED_REMOTE"]), out)
        self.assertEqual(old, self.head(self.R))
        self.assertEqual(1, len(self.ssh_calls()), "no pull burst")
        # the same refusal through the pasted probe, which shares the probe text
        rc, out = self.sync(probe_text=self.probe_output(allow_sweep=outside), allow_sweep=outside)
        self.assertEqual((1, "allow_outside_root"), (rc, out["REASON"]), out)

    def test_sweep_dir_under_r_keeps_the_exception(self):
        self.live_manifest(self.R, "own", slurm_jobid="777")
        sha = self.fix()
        rc, out = self.sync(allow_sweep=os.path.join(self.R, "logs", "own"))
        self.assertEqual((0, "synced", sha), (rc, out["VERDICT"], self.head(self.R)), out)


class DirtyRemoteLogsTests(CodeSyncCase):
    def test_untracked_logs_paths_are_not_dirty_but_tracked_changes_are(self):
        # logs/ is not gitignored here, so R's untracked logs/x/ shows in porcelain as `?? logs/x/`
        self.write(self.L, ".gitignore", ".venv/\n")
        self.commit(self.L, "stop ignoring logs")
        self.git(self.L, "push", "-q")
        self.git(self.R, "pull", "-q", "--ff-only")
        self.write(self.R, "logs/x/run.log", "x\n")
        self.assertIn("?? logs/", self.git(self.R, "status", "--porcelain"))
        sha = self.fix()
        rc, out = self.sync()
        self.assertEqual((0, "synced", "0", sha), (rc, out["VERDICT"], out["REMOTE_DIRTY"], self.head(self.R)), out)
        # a tracked file under logs/ that changed still counts as dirt (reported, not a block)
        self.write(self.L, "logs/keep.txt", "a\n")
        self.commit(self.L, "track a log file")
        self.git(self.L, "push", "-q")
        self.git(self.R, "pull", "-q", "--ff-only")
        self.write(self.R, "logs/keep.txt", "edited\n")
        rc, out = self.sync()
        self.assertEqual(
            (0, "pass", "1", "logs/keep.txt"), (rc, out["VERDICT"], out["REMOTE_DIRTY"], out["REMOTE_DIRTY_FILES"]), out
        )


class WantTests(CodeSyncCase):
    def test_remote_equal_passes_and_mutates_nothing(self):
        old = self.head(self.R)
        self.write(self.L, "train.py", "print(2)\n")
        self.commit(self.L, "newer work, unpushed")
        before = self.origin_head()
        rc, out = self.sync(want=old[:10].upper())
        self.assertEqual((0, "pass", old[:10], "0"), (rc, out["VERDICT"], out["WANT"], out["PUSHED"]), out)
        self.assertEqual((before, old), (self.origin_head(), self.head(self.R)))
        self.assertTrue(all("git pull" not in call for call in self.ssh_calls()))

    def test_remote_mismatch_dirty_and_in_use(self):
        old = self.head(self.R)
        new = self.fix()
        rc, out = self.sync(want=new)
        self.assertEqual((1, "want_mismatch", old), (rc, out["REASON"], out["REMOTE_HEAD"]), out)
        self.assertEqual(old, self.head(self.R))
        self.write(self.R, "stray.py", "x\n")
        rc, out = self.sync(want=old)
        self.assertEqual((0, "pass", "1"), (rc, out["VERDICT"], out["REMOTE_DIRTY"]), "dirt is reported, never a block")
        self.jobs(f"5 {self.R}")
        rc, out = self.sync(want=new[:7])
        self.assertEqual((1, "in_use"), (rc, out["REASON"]), out)
        rc, out = self.sync(want=old[:7])
        self.assertEqual((0, "pass"), (rc, out["VERDICT"]), "R at the pinned hash: a live job changes nothing")

    def test_local_only(self):
        old = self.head(self.L)
        rc, out = self.sync(remote=False, want=old[:7])
        self.assertEqual((0, "pass", old[:7]), (rc, out["VERDICT"], out["WANT"]), out)
        self.fix()
        rc, out = self.sync(remote=False, want=old)
        self.assertEqual((1, "want_mismatch", "0"), (rc, out["REASON"], out["PUSHED"]), out)
        self.write(self.L, "untracked.py", "x\n")
        rc, out = self.sync(remote=False, want=self.head(self.L))
        self.assertEqual((0, "pass", "untracked.py"), (rc, out["VERDICT"], out["LOCAL_DIRTY_FILES"]), out)
        with self.assertRaises(SystemExit):
            quiet(codesync.code_sync, self.L, None, None, False, want="abc")


class MirrorExcludeTests(CodeSyncCase):
    def exclude_lines(self) -> list:
        return support.lines_of(os.path.join(self.L, ".git", "info", "exclude"))

    def test_code_sync_excludes_the_sweep_mirrors(self):
        self.write(self.L, "experiments/slurm-sweeps/s1/pointer.json", "{}\n")
        out = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(out):
            rc, lines = codesync.code_sync(self.L, None, None, False)
        self.assertEqual((0, "0", "VERDICT=pass"), (rc, kv(lines)["LOCAL_DIRTY"], lines[-1]), lines)
        self.assertIn(f"EXCLUDED={os.path.join(self.L, 'experiments', 'slurm-sweeps')}", out.getvalue())
        rc, _ = self.sync(remote=False)
        self.assertEqual(1, self.exclude_lines().count("/experiments/slurm-sweeps/"), "idempotent")
        # Anything else untracked still reads as dirt (reported).
        self.write(self.L, "experiments/new_config.yaml", "x\n")
        rc, out = self.sync(remote=False)
        self.assertEqual((0, "1", "experiments/"), (rc, out["LOCAL_DIRTY"], out["LOCAL_DIRTY_FILES"]), out)

    def test_register_excludes_its_mirror(self):
        from rx.backends import slurm  # noqa: PLC0415

        def register(path):
            with mock.patch.object(slurm, "CLUSTERS_DIR", support.FIXTURE_CLUSTERS):
                quiet(
                    slurm.register,
                    path,
                    os.path.basename(path),
                    "caldera",
                    "/p",
                    "/p/logs/run",
                    ssh_host="stub",
                    owner_session="none",
                )

        register(os.path.join(self.L, "experiments", "slurm-sweeps", "s1"))
        register(os.path.join(self.L, "experiments", "slurm-sweeps", "s2"))
        self.assertEqual("", self.git(self.L, "status", "--porcelain"))
        self.assertEqual(1, self.exclude_lines().count("/experiments/slurm-sweeps/"), "idempotent")
        # A parent that is the work tree top, or that holds tracked files, is never excluded: the mirror is.
        register(os.path.join(self.L, "mirror"))
        self.write(self.L, "configs/base.yaml", "x\n")
        self.commit(self.L, "configs")
        register(os.path.join(self.L, "configs", "sweep"))
        self.assertEqual("", self.git(self.L, "status", "--porcelain"))
        self.assertEqual(
            {"/mirror/", "/configs/sweep/"}, set(self.exclude_lines()) & {"/mirror/", "/configs/sweep/", "/configs/", "/"}
        )


class CourierTests(CodeSyncCase):
    def print_probe(self, *extra):
        rc, text = quiet(cli.main, ["code-sync", *extra, "--print-probe"])
        return rc, text

    def test_print_probe_round_trips_in_bash_and_fish(self):
        rc, text = self.print_probe("--remote-root", "/srv/x")
        self.assertEqual((0, 1), (rc, len(text.splitlines())), text)
        self.assertTrue(text.startswith("ssh <host> '"), text)
        shells = [["bash", "-c"]] + ([["fish", "--no-config", "-c"]] if shutil.which("fish") else [])
        for root, extra in (("/srv/x", []), ("/srv/it's x", ["--allow-sweep", "logs/o'wn"]), ("~/proj", [])):
            rc, text = self.print_probe("--remote-root", root, *extra)
            word = text.strip()[len("ssh <host> ") :]
            want = codesync.probe_command(root, extra[1] if extra else None)
            self.assertNotIn("\\", want)
            for shell in shells:
                got = subprocess.run([*shell, f"printf %s {word}"], capture_output=True, text=True)
                self.assertEqual(want, got.stdout, f"{shell[0]} reads the line differently: {got.stderr}")
        rc, text = self.print_probe("--remote-root", "/srv/x", "--ssh-host", "caldera", "--ssh-port", "2222")
        self.assertTrue(text.startswith("ssh -p 2222 caldera '"), text)
        rc, _ = self.print_probe("--remote-root", "/srv/back\\slash")
        self.assertEqual(2, rc, "a backslash cannot be quoted for bash and fish alike")
        rc, _ = self.print_probe()
        self.assertEqual(2, rc, "--print-probe needs --remote-root")

    def test_print_probe_reports_squeue_rc_without_a_backslash(self):
        for extra in ([], ["--allow-sweep", "logs/own"]):
            rc, text = self.print_probe("--remote-root", "/srv/x", *extra)
            self.assertEqual(0, rc, text)
            self.assertNotIn("\\", text)
            self.assertIn('squeue -u "$USER" -h -o "%i %Z" 2>/dev/null; echo "@@RXCS SQRC" $?', text)
            self.assertNotIn("|| true", text, "squeue's failure is reported, not swallowed")

    def test_parse_probe_gives_the_live_verdicts(self):
        rc, out = self.sync(probe_text=self.probe_output())
        self.assertEqual((0, "pass"), (rc, out["VERDICT"]), out)
        self.write(self.L, "uv.lock", "lock v2\n")
        sha = self.commit(self.L, "bump deps")
        self.git(self.L, "push", "-q")
        rc, out = self.sync(probe_text=self.probe_output())
        self.assertEqual((1, "remote_behind", "1", "0"), (rc, out["REASON"], out["ENV_CHANGED"], out["PULLED_REMOTE"]), out)
        self.assertNotEqual(sha, self.head(self.R))
        self.jobs(f"555 {self.R}")
        rc, out = self.sync(probe_text=self.probe_output())
        self.assertEqual((1, "in_use", "555"), (rc, out["REASON"], out["IN_USE"]), out)
        cut = self.probe_output().split(codesync.MARK + "SQUEUE")[0]
        rc, out = self.sync(probe_text=cut)
        self.assertEqual((1, "remote_unreadable"), (rc, out["REASON"]), out)
        self.assertEqual([], self.ssh_calls(), "a paste reaches no host")

    def test_parse_probe_via_the_cli(self):
        self.fix()
        paste = os.path.join(self.tmp.name, "paste.txt")
        self.write(self.tmp.name, "paste.txt", self.probe_output().replace("\n", "\r\n"))
        before = self.origin_head()
        rc, text = quiet(cli.main, ["code-sync", "--local-root", self.L, "--remote-root", self.R, "--parse-probe", paste])
        out = kv(text.splitlines())
        self.assertEqual((1, "local_ahead", "0"), (rc, out["REASON"], out["PUSHED"]), text)
        self.assertEqual(before, self.origin_head(), "a paste never pushes")
        rc, _ = quiet(
            cli.main, ["code-sync", "--local-root", self.L, "--ssh-host", "h", "--remote-root", self.R, "--parse-probe", paste]
        )
        self.assertEqual(2, rc, "--parse-probe reads R from the paste, never from a host")
        self.write(self.L, "scratch.py", "x\n")
        rc, text = quiet(cli.main, ["code-sync", "--local-root", self.L, "--remote-root", self.R, "--parse-probe", paste])
        out = kv(text.splitlines())
        self.assertEqual((1, "local_ahead", "1"), (rc, out["REASON"], out["LOCAL_DIRTY"]), text)


class CliTests(CodeSyncCase):
    def test_ssh_use_agent_reaches_the_pointer(self):
        seen = []

        def base(pointer):
            seen.append(pointer)
            return ["bash", self.stub]

        with mock.patch("rx.backends.slurm.ssh_base", side_effect=base):
            argv = ["code-sync", "--local-root", self.L, "--ssh-host", "h", "--remote-root", self.R, "--ssh-use-agent"]
            rc, text = quiet(cli.main, argv)
        self.assertEqual((0, True), (rc, seen[0].get("ssh_use_agent")), text)
        with mock.patch("rx.backends.slurm.transport_check", return_value=(0, [])) as check:
            quiet(cli.main, ["transport-check", "--ssh-host", "h", "--ssh-use-agent"])
            quiet(cli.main, ["transport-check", "--ssh-host", "h"])
        self.assertEqual([True, None], [call.args[0].get("ssh_use_agent") for call in check.call_args_list])

    def test_transport_is_rc_255(self):
        down = support.stub_ssh(self.ctl, down=True)
        with mock.patch("rx.backends.slurm.ssh_base", return_value=["bash", down]):
            rc, text = quiet(cli.main, ["code-sync", "--local-root", self.L, "--ssh-host", "h", "--remote-root", self.R])
        out = kv(text.splitlines())
        self.assertEqual((255, "blocked", "transport"), (rc, out["VERDICT"], out["REASON"]), text)
        self.assertEqual(("", "0", ""), (out["REMOTE_HEAD"], out["PULLED_REMOTE"], out["REMOTE_DIRTY_FILES"]))

    def test_headless_refusal(self):
        self.fix()
        before = self.origin_head()
        for marker in ("RX_SLURM_CHECKIN", "RX_LOCAL_CHECKIN"):
            with mock.patch.dict(os.environ, {marker: "1"}):
                out = io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                    rc = cli.main(["code-sync", "--local-root", self.L, "--check-only"])
            self.assertEqual((2, True), (rc, "Invariant 14" in out.getvalue()), out.getvalue())
        self.assertEqual(before, self.origin_head(), "nothing pushed")

    def test_local_only_via_the_cli(self):
        rc, text = quiet(cli.main, ["code-sync", "--local-root", self.L])
        self.assertEqual((0, True, False), (rc, "VERDICT=pass" in text, "REMOTE_HEAD=" in text), text)
        rc, text = quiet(cli.main, ["code-sync", "--local-root", self.L, "--remote-root", self.R])
        self.assertEqual(2, rc, "--remote-root without --ssh-host is a usage error")


if __name__ == "__main__":
    unittest.main()
