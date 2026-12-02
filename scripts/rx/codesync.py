"""`rx.py code-sync` — the drift gate as one deterministic verb: "the code that runs is the code you tested".

    rx.py code-sync --local-root L [--ssh-host H [--ssh-port N] [--ssh-use-agent] --remote-root R
                    [--allow-sweep D]] [--check-only] [--want HASH]
    rx.py code-sync --remote-root R [--allow-sweep D] [--ssh-host H [--ssh-port N]] --print-probe
    rx.py code-sync --local-root L --remote-root R [--allow-sweep D] [--want HASH] --parse-probe FILE

Local half (always): fetch L's tracked upstream, then push an L that is only ahead, or `pull --ff-only` an L
that is only behind (never while a local sweep from L is live). Remote half (with --ssh-host): one probe
burst reads R's HEAD, branch, porcelain status, whether R/.venv exists, the user's squeue jobs whose
workdir is in R and squeue's exit status; when everything allows it, one more burst runs `git pull --ff-only`
in R and re-reads its HEAD. run-experiments uses the local half; slurm-experiments uses both.

The local half runs BEFORE the remote probe: a blocked verdict can still carry PUSHED=1 or PULLED_LOCAL=1
when L was pushed or pulled and only the remote half then blocked. Those keys report what happened to L,
whatever the verdict says about R.

Never stashes, resets, checks out, cleans, rebases or force-pushes — local or remote. Every remote command
goes through `slurm.run_remote`, so `pointer["ssh_base"]` is the test seam (honored only under `RX_TEST_SEAMS=1`) and the transport flags keep
one owner. rc 255 from a burst is transport: nothing is known, which is never a failure verdict
(Invariant 5). `--ssh-use-agent` sets `pointer["ssh_use_agent"]` for a host that authenticates only through
an agent key (`slurm.ssh_base` otherwise disables the agent).

Output, KEY=VALUE, in this order (the seven remote keys only in remote mode — --ssh-host or --parse-probe;
WANT only with --want; REASON only when blocked):
    LOCAL_HEAD= LOCAL_BRANCH= LOCAL_DIRTY=0|1 LOCAL_DIRTY_FILES=<comma list> FETCH=ok|failed|skipped
    UPSTREAM=ahead|behind|equal|diverged|none IN_USE_LOCAL=<comma list> PUSHED=0|1 PULLED_LOCAL=0|1
    REMOTE_HEAD= REMOTE_BRANCH= REMOTE_DIRTY=0|1 REMOTE_DIRTY_FILES=<comma list> IN_USE=<comma list>
    PULLED_REMOTE=0|1 ENV_CHANGED=0|1
    WANT=<hash as given>
    VERDICT=pass|synced|blocked REASON=<reason>
`pass` = everything already matched and nothing was done; `synced` = a push or pull happened and everything
now matches. Exit 0 pass/synced, 1 blocked, 255 transport (VERDICT=blocked REASON=transport).

Dirt is reported, never a block, on either side: the session judges it. LOCAL_DIRTY=1 when L has any
uncommitted change or untracked file; REMOTE_DIRTY=1 likewise for R, except that an untracked `logs/...` path
in R is never dirt (the runner writes its sweep log dirs and WANDB_DIR there; a tracked change under logs/
counts). LOCAL_DIRTY_FILES / REMOTE_DIRTY_FILES list those paths (sorted, at most DIRTY_FILES_MAX, then one
`+N` item; an untracked directory is one `dir/` entry, a rename its new path). A dirty L is still pushed when
ahead and pulled when behind, and a dirty R still gets its pull: git itself refuses a pull that would
overwrite a modified file (local_pull_failed / pull_failed). The session reads the lists to judge whether
the code that runs is the code it tested.

REASON values, in the order they are checked. transport and remote_unreadable end the run at once. Then
allow_preemptible, allow_outside_root, in_use and squeue_failed win over every later reason, unless R is
already exactly at the target with nothing to do (R's HEAD equals L's, or matches --want; same branch as L;
dirt does not matter): then nothing would be mutated and the later reasons decide. After them the local
reasons win over the remote ones:
    transport          a remote burst did not connect (rc 255): nothing is known about R
    remote_unreadable  the probe connected but R is not a readable git checkout (cd or rev-parse failed), or
                       a --parse-probe paste is incomplete
    allow_preemptible  --allow-sweep D names a sweep whose manifest has top-level "preemptible": true: the
                       exception is refused (a moved HEAD under a preemptible sweep withholds every submission
                       and resumed cells exit 78), so D's jobs stay in IN_USE
    allow_outside_root --allow-sweep D resolves (`pwd -P`) outside R's resolved root: D's sweep is not this
                       checkout's, so the exception is refused, D's jobs stay in IN_USE, no pull
    in_use             R's checkout is in use: a squeue job of the user's has its workdir in R
    squeue_failed      the probe's squeue exited nonzero or did not run (missing, slurmctld timeout), or the
                       output has no SQRC section (also a --parse-probe paste from an older probe): R's jobs
                       are unknown, which never reads as "no jobs"
    diverged           L and its upstream both have commits the other lacks, or L and R do
    push_failed        L was ahead, and `git push` failed
    local_pull_failed  L was behind, and `git pull --ff-only` failed (e.g. it would overwrite L's dirt)
    local_ahead        check-only: L has commits its upstream lacks (a push is needed)
    local_behind       check-only: L is behind its upstream and no local sweep blocks the pull
    in_use_local       a live local sweep from L blocks L's pull: L is behind its upstream in local-only mode,
                       or (with a remote) R's pull would land on the upstream tip, past L's HEAD
    remote_ahead       R has commits L lacks (or R's HEAD is unknown to L)
    branch_mismatch    R is on a different branch (or detached) from L
    no_upstream        R needs a pull but L has no upstream, so L's HEAD cannot reach R through it
    not_pushed         R needs a pull but L's HEAD is not on its upstream
    env_under_sweep    --allow-sweep: R's pull would change any uv.lock or .python-version in the repo, and
                       rebuilding the venv under that sweep's running cells breaks them
    remote_behind      check-only: R is behind L and a pull would be safe
    pull_failed        R's `git pull --ff-only` failed (e.g. it would overwrite R's dirt) or left R's HEAD
                       different from L's
    want_mismatch      --want: the code that would run (R's HEAD in remote mode, else L's) is not HASH
With --want, only allow_preemptible, allow_outside_root, in_use, squeue_failed and want_mismatch apply: L's
relation to its upstream and to R does not matter.
Diagnostics (a transport error, a failed command's stderr, an EXCLUDED= note) go to stderr, never into the
KEY=VALUE lines.

ENV_CHANGED=1 when R's pull changed any uv.lock or .python-version in the repo (at any depth, so a nested uv
project's pins count; diffed locally: both hashes are in L), when R is behind L and the pull that did not run
(check-only, a paste, or a block) would change them, or when R/.venv is missing; the caller re-syncs the
environment after the pull, before submitting. With --want it reports only a missing R/.venv.

`--want HASH` (7-40 hex digits, prefix-compared) pins the code for a rerun: a relaunch of a partly
completed sweep or a seed extension runs at the original sweep's git_hash. It implies --check-only.

`--print-probe` prints the probe burst as one line, `ssh <host> '<probe>'` (`<host>` is a placeholder
unless --ssh-host is given), and exits 0. The probe holds no backslash and is single-quoted, so the line
reads the same in bash and fish. `--parse-probe FILE` (`-` = stdin) takes that command's pasted output
and runs the verdict in check-only mode, L read locally and R from the paste: Courier Mode's gate.

`--allow-sweep D` (a remote log dir, absolute or relative to R) is Invariant 15's exception: a
non-preemptible sweep's own Tier-2 fix may sync into its own checkout. squeue jobs whose jobid (the part
before `_`) is a `slurm_jobid` / `slurm_array_jobid` in D's manifest are dropped from IN_USE. Every other
job still blocks. An unreadable D manifest voids the exception. D must lie inside R: the probe resolves both
with `pwd -P`, and a D outside R's resolved root is refused (allow_outside_root).

In use (remote): only real jobs. No sweep manifest is read except --allow-sweep D's (its job ids): a sweep's crashed, escalated or pending rows
hold no job, so they never hold the checkout. Whether a pull may move code under such a sweep's later
resubmissions is the session's judgment (a preemptible sweep's tick still withholds them on DRIFT).
The jobs come from squeue alone, so a squeue that failed or did not run blocks as squeue_failed: an empty
job list counts as "no jobs" only when squeue exited 0.
Live local sweep: any L/logs/*/manifest.json with an entry whose status is outside `common.TERMINAL_LOCAL`
(an unreadable manifest counts as live) — the rule `registry._local_row` counts `non_terminal` by.

Sweep mirrors inside L: when L/experiments/slurm-sweeps/ holds a mirror (`*/pointer.json`) that git does not
ignore, `/experiments/slurm-sweeps/` is appended to L's `info/exclude` before LOCAL_DIRTY is read, so the
mirror never reads as dirt. `rx.py register` does the same for the mirror it creates.
"""

from __future__ import annotations

import glob
import json
import os
import posixpath
import re
import shlex
import subprocess
import sys

from rx import common

GIT_TIMEOUT_SECS = 120
BURST_SECS = 120
# Bytes of --allow-sweep D's manifest the probe prints (`head -c`); a cut manifest does not parse, which
# voids the exception.
ALLOW_MANIFEST_CAP_BYTES = 4_000_000
# A sweep manifest's job ids (slurm_tick.py / manifest_helper.py write both keys, as string or int).
JOBID_RE = re.compile(r'"slurm_(?:array_)?jobid":\s*"?([0-9]+)')
WANT_RE = re.compile(r"^[0-9a-f]{7,40}$")
MARK = "@@RXCS "
SWEEPS_SUBDIR = os.path.join("experiments", "slurm-sweeps")
# How many dirty paths a *_DIRTY_FILES key lists before one `+N` item stands for the rest.
DIRTY_FILES_MAX = 20


def _git(root: str, *args: str, timeout: float = GIT_TIMEOUT_SECS) -> tuple[int, str, str]:
    """One local git command. Never prompts: no terminal prompt, and an ssh remote in batch mode."""
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    env.setdefault("GIT_SSH_COMMAND", "ssh -o BatchMode=yes")
    try:
        proc = subprocess.run(["git", "-C", root, *args], capture_output=True, text=True, timeout=timeout, env=env)
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        return 124, "", f"git {' '.join(args)}: timed out after {timeout}s"
    except OSError as exc:
        return 127, "", f"git spawn failed: {exc}"


def _note(text: str) -> None:
    print(text, file=sys.stderr)


def _remote_path(path: str) -> str:
    """A shell word for a remote path: shlex-quoted, with a leading `~` kept expandable as "$HOME"."""
    if path == "~":
        return '"$HOME"'
    if path.startswith("~/"):
        return '"$HOME"/' + shlex.quote(path[2:])
    return shlex.quote(path)


# ---------------------------------------------------------------- sweep mirrors inside a work tree


def exclude_untracked(dir_path: str, probes: list[str]) -> str | None:
    """Append `/<dir_path relative to the work tree top>/` to the repo's `info/exclude` when dir_path lies
    strictly inside a git work tree and git ignores none of `probes` (files inside dir_path) — at least one
    must read "not ignored". Idempotent; creates the file if missing. Returns dir_path when it added a line."""
    if not os.path.isdir(dir_path) or not probes:
        return None
    rc, top, _ = _git(dir_path, "rev-parse", "--show-toplevel")
    if rc != 0 or not top.strip():
        return None
    top = os.path.realpath(top.strip())
    rel = os.path.relpath(os.path.realpath(dir_path), top)
    if rel == "." or rel.startswith(".."):
        return None
    # check-ignore: rc 0 ignored, 1 not ignored, 128 error. Only a clear "not ignored" acts.
    if not any(_git(top, "check-ignore", "-q", "--", os.path.realpath(p))[0] == 1 for p in probes):
        return None
    rc, git_path, _ = _git(top, "rev-parse", "--git-path", "info/exclude")
    if rc != 0 or not git_path.strip():
        return None
    exclude = git_path.strip()
    if not os.path.isabs(exclude):
        exclude = os.path.join(top, exclude)
    line = "/" + rel.replace(os.sep, "/") + "/"
    try:
        with open(exclude) as f:
            text = f.read()
    except FileNotFoundError:
        text = ""
    if line in text.splitlines():
        return None
    os.makedirs(os.path.dirname(exclude), exist_ok=True)
    with open(exclude, "a") as f:
        f.write(("\n" if text and not text.endswith("\n") else "") + line + "\n")
    return dir_path


def exclude_mirror(mirror_dir: str) -> str | None:
    """`rx.py register`'s half: keep a new mirror out of its work tree's status. Excludes the mirror's parent
    (the root that holds every mirror, e.g. experiments/slurm-sweeps/) unless the parent is the work tree top
    or holds tracked files — hiding new untracked files there would hide real code — else the mirror itself."""
    mirror_dir = os.path.abspath(mirror_dir)
    probes = [os.path.join(mirror_dir, "pointer.json")]
    rc, top, _ = _git(mirror_dir, "rev-parse", "--show-toplevel")
    if rc != 0 or not top.strip():
        return None
    parent = os.path.dirname(mirror_dir)
    if os.path.realpath(parent) != os.path.realpath(top.strip()) and not _git(parent, "ls-files", "--", ".")[1].strip():
        return exclude_untracked(parent, probes)
    return exclude_untracked(mirror_dir, probes)


def exclude_sweep_mirrors(local_root: str) -> str | None:
    """code-sync's half: L/experiments/slurm-sweeps/ holding a mirror git does not ignore is excluded."""
    sweeps = os.path.join(local_root, SWEEPS_SUBDIR)
    return exclude_untracked(sweeps, sorted(glob.glob(os.path.join(sweeps, "*", "pointer.json"))))


# ---------------------------------------------------------------- live sweeps


def live_local_manifests(local_root: str) -> list[str]:
    """L/logs/*/manifest.json files (relative to L) holding a non-terminal entry; unreadable counts as live."""
    live = []
    for path in sorted(glob.glob(os.path.join(local_root, "logs", "*", "manifest.json"))):
        doc = common.read_json(path)
        entries = doc.get("experiments") if isinstance(doc, dict) else None
        if not isinstance(entries, list) or any(
            (e or {}).get("status", "pending") not in common.TERMINAL_LOCAL for e in entries
        ):
            live.append(os.path.relpath(path, local_root))
    return live


# ---------------------------------------------------------------- dirt (reported, never a block)


def _unquote(path: str) -> str:
    """git's C-style quoting of a porcelain path (`"a\\tb"`, octal `\\303\\244` for UTF-8 bytes) undone."""
    if len(path) < 2 or path[0] != '"' or path[-1] != '"':
        return path
    escapes = {"a": 7, "b": 8, "t": 9, "n": 10, "v": 11, "f": 12, "r": 13, '"': 34, "\\": 92}
    body, out, i = path[1:-1], bytearray(), 0
    while i < len(body):
        if body[i] == "\\" and i + 1 < len(body):
            octal = body[i + 1 : i + 4]
            if len(octal) == 3 and all(c in "01234567" for c in octal):
                out.append(int(octal, 8) & 0xFF)
                i += 4
                continue
            if body[i + 1] in escapes:
                out.append(escapes[body[i + 1]])
                i += 2
                continue
        out.extend(body[i].encode("utf-8"))
        i += 1
    return out.decode("utf-8", "replace")


def local_dirty_files(root: str) -> list[str]:
    """L's dirty paths, sorted, from `git status --porcelain -z`: -z leaves paths unquoted (spaces and quotes
    are safe); a rename/copy record is `XY new\\0orig\\0` and is listed by its new path. A failed `git status`
    reads clean, as it always has, with a stderr note."""
    rc, out, err = _git(root, "status", "--porcelain", "-z")
    if rc != 0:
        _note(f"code-sync: git status rc={rc}: {err.strip()[-300:]}")
        return []
    fields = out.split("\0")
    paths = set()
    i = 0
    while i < len(fields):
        field = fields[i]
        i += 1
        if len(field) < 4:
            continue
        paths.add(field[3:])
        if "R" in field[:2] or "C" in field[:2]:
            i += 1  # the original path
    return sorted(paths)


def remote_dirty_files(lines: list[str]) -> list[str]:
    """R's dirty paths, sorted, from the probe's line-based `git status --porcelain`: `XY path`, or
    `XY orig -> new` for a rename/copy (listed by its new path), C-unquoted. An untracked `logs/...` path is
    the runner's own output (sweep log dirs, WANDB_DIR), never dirt; a tracked change under logs/ counts."""
    paths = set()
    for line in lines:
        line = line.rstrip("\r")
        if len(line) < 4:
            continue
        xy, rest = line[:2], line[3:]
        if ("R" in xy or "C" in xy) and " -> " in rest:
            rest = rest.partition(" -> ")[2]
        path = _unquote(rest)
        if xy == "??" and path.startswith("logs/"):
            continue
        paths.add(path)
    return sorted(paths)


def files_value(paths: list[str]) -> str:
    """A *_DIRTY_FILES value: the first DIRTY_FILES_MAX paths, then `+N` for the rest."""
    shown = paths[:DIRTY_FILES_MAX]
    if len(paths) > DIRTY_FILES_MAX:
        shown.append(f"+{len(paths) - DIRTY_FILES_MAX}")
    return ",".join(shown)


# ---------------------------------------------------------------- the remote bursts


def _mark(name: str) -> str:
    """A marker echo, double-quoted: no single quote and no backslash enters the probe."""
    return f'echo "{MARK}{name}"'


def probe_command(remote_root: str, allow_sweep: str | None) -> str:
    """The ONE probe burst, read-only. Every section is printed after a marker line so a failing piece leaves
    the others readable. squeue's exit status follows its rows as `@@RXCS SQRC <rc>` (127 when squeue is
    missing), so a failed squeue is told apart from one that found no jobs. No sweep manifest is read except
    --allow-sweep D's (its job ids). The burst's own rc is the last echo's (0) unless `cd` fails (3) or ssh
    does (255)."""
    parts = [
        f"cd {_remote_path(remote_root)} || exit 3",
        f"{_mark('HEAD')}; git rev-parse HEAD",
        f"{_mark('BRANCH')}; git rev-parse --abbrev-ref HEAD",
        f"{_mark('STATUS')}; git status --porcelain",
        f"{_mark('VENV')}; if test -d .venv; then echo yes; else echo no; fi",
        f"{_mark('ROOT')}; pwd -P",
        f'{_mark("SQUEUE")}; squeue -u "$USER" -h -o "%i %Z" 2>/dev/null; {_mark("SQRC")} $?',
    ]
    if allow_sweep:
        allow = _remote_path(allow_sweep)
        parts.append(f"{_mark('ALLOW')}; (cd {allow} 2>/dev/null && pwd -P)")
        parts.append(f"{_mark('ALLOWMANIFEST')}; head -c {ALLOW_MANIFEST_CAP_BYTES} {allow}/manifest.json 2>/dev/null; echo")
    parts.append(_mark("END"))
    return "; ".join(parts)


def probe_line(remote_root: str, allow_sweep: str | None, ssh_host: str | None = None, ssh_port=None) -> str:
    """--print-probe: the probe as one `ssh <host> '<probe>'` line for the user to run (Courier Mode). The
    probe holds no backslash, so a single-quoted word means the same to bash and fish (fish treats only \\'
    and \\\\ inside single quotes specially); shlex.quote spells any single quote as '"'"', which both read
    alike."""
    cmd = probe_command(remote_root, allow_sweep)
    if "\\" in cmd or "\n" in cmd:
        raise SystemExit(
            "rx.py code-sync: --print-probe: a backslash or newline in a path cannot be quoted for bash and fish alike"
        )
    port = f"-p {int(ssh_port)} " if ssh_port and int(ssh_port) != 22 else ""
    host = shlex.quote(ssh_host) if ssh_host else "<host>"
    return f"ssh {port}{host} {shlex.quote(cmd)}"


def pull_command(remote_root: str) -> str:
    """The ONE pull burst: `git pull --ff-only` in R, its rc, then R's HEAD re-read."""
    return (
        f"cd {_remote_path(remote_root)} || exit 3; git pull --ff-only; {_mark('PULLRC')} $?; "
        f"{_mark('HEAD')}; git rev-parse HEAD; {_mark('END')}"
    )


def blocks(out: str) -> list[tuple[str, str, list[str]]]:
    """Marker-split burst output -> [(section, inline value, non-empty lines)], in order. Marker lines are
    matched after stripping, so a pasted probe output with CRs or indentation still splits."""
    found: list[tuple[str, str, list[str]]] = []
    for line in out.splitlines():
        stripped = line.strip()
        if stripped.startswith(MARK):
            name, _, inline = stripped[len(MARK) :].partition(" ")
            found.append((name, inline.strip(), []))
        elif found and line.strip():
            found[-1][2].append(line.rstrip())
    return found


def sections(out: str) -> dict[str, list[str]]:
    """{section: lines} (the last of a repeated section wins). A marker's inline value is its first line."""
    return {name: ([inline] if inline else []) + body for name, inline, body in blocks(out)}


def parse_probe(out: str, remote_root: str, allow_sweep: str | None) -> dict:
    """The probe's facts: head, branch, dirty and dirty_files, in_use (squeue jobids in R, minus D's own),
    squeue_rc (squeue's exit status as printed, "" when the SQRC section is missing), venv,
    allow_preemptible, allow_outside_root."""
    sec = sections(out)
    head = (sec.get("HEAD") or [""])[0].strip()
    branch = (sec.get("BRANCH") or [""])[0].strip()
    root_real = (sec.get("ROOT") or [""])[0].strip()
    roots = {posixpath.normpath(r) for r in (remote_root, root_real) if r and not r.startswith("~")}
    allowed_jobs: set[str] = set()
    allow_preemptible = False
    allow_outside_root = False
    if allow_sweep:
        text = "\n".join(sec.get("ALLOWMANIFEST") or [])
        try:
            doc = json.loads(text)
        except ValueError:
            doc = None
        if not isinstance(doc, dict):
            _note(
                f"code-sync: --allow-sweep {allow_sweep}: its manifest is missing or unreadable, so the exception does not apply"
            )
        elif doc.get("preemptible"):
            allow_preemptible = True  # refused: D's jobs stay in IN_USE
        else:
            allow_real = posixpath.normpath((sec.get("ALLOW") or ["/"])[0].strip() or "/")
            root_norm = posixpath.normpath(root_real) if root_real else ""
            if (
                not root_norm
                or allow_real == "/"
                and root_norm != "/"
                or not (allow_real == root_norm or allow_real.startswith(root_norm.rstrip("/") + "/"))
            ):
                # D (as `pwd -P` resolves it) is not R's resolved root or below it: D's sweep does not
                # belong to this checkout, so the exception is refused and D's jobs stay in IN_USE.
                allow_outside_root = True
            else:
                allowed_jobs = set(JOBID_RE.findall(text))
    jobs = []
    for line in sec.get("SQUEUE") or []:
        jobid, _, workdir = line.strip().partition(" ")
        workdir = posixpath.normpath(workdir.strip()) if workdir.strip() else ""
        if not workdir or not any(workdir == r or workdir.startswith(r.rstrip("/") + "/") for r in roots):
            continue
        if jobid.split("_", 1)[0] in allowed_jobs:
            continue
        jobs.append(jobid)
    dirty_files = remote_dirty_files(sec.get("STATUS") or [])
    return {
        "head": head,
        "branch": branch,
        "dirty": bool(dirty_files),
        "dirty_files": dirty_files,
        "in_use": jobs,
        "squeue_rc": (sec.get("SQRC") or [""])[0].strip(),
        "venv": (sec.get("VENV") or ["no"])[0].strip() == "yes",
        "allow_preemptible": allow_preemptible,
        "allow_outside_root": allow_outside_root,
        "complete": "END" in sec,
    }


# ---------------------------------------------------------------- local git relations


def _ancestor(root: str, older: str, newer: str) -> int:
    """`merge-base --is-ancestor`: 0 yes, 1 no, anything else = an object L does not have."""
    return _git(root, "merge-base", "--is-ancestor", older, newer)[0]


# Any uv.lock or .python-version in the repo: `top` anchors at the work tree top whatever L's subdirectory,
# and in `glob` magic a leading `**/` matches zero or more directories, so the top-level files match too.
ENV_PATHSPECS = (":(top,glob)**/uv.lock", ":(top,glob)**/.python-version")


def _env_changed(root: str, old: str, new: str) -> bool:
    """Any uv.lock or .python-version in the repo (a nested uv project's too) differs between two commits L has."""
    return bool(_git(root, "diff", "--name-only", old, new, "--", *ENV_PATHSPECS)[1].strip())


def _upstream_state(root: str) -> tuple[str, int, int]:
    """(UPSTREAM, ahead, behind) against the tracked upstream as it is now."""
    rc, out, _ = _git(root, "rev-list", "--left-right", "--count", "HEAD...@{u}")
    if rc != 0:
        return "none", 0, 0
    ahead, behind = (int(n) for n in out.split())
    if ahead and behind:
        return "diverged", ahead, behind
    return ("ahead" if ahead else "behind" if behind else "equal"), ahead, behind


def code_sync(
    local_root: str,
    pointer: dict | None,
    remote_root: str | None,
    check_only: bool,
    allow_sweep: str | None = None,
    want: str | None = None,
    probe_text: str | None = None,
):
    """Run the gate. Returns (rc, lines). `pointer` is None in local-only mode, else the transport pointer
    (`ssh_host`/`ssh_port`/`ssh_use_agent`, or the `ssh_base` stub) handed to `slurm.run_remote`.
    `probe_text` (--parse-probe) stands in for the probe burst: remote mode with no connection. `want` and
    `probe_text` both imply check-only."""
    lines: list[str] = []
    local_root = os.path.abspath(local_root)
    want = want.lower() if want else None
    if want and not WANT_RE.match(want):
        raise SystemExit(f"rx.py code-sync: --want {want}: need 7-40 hex digits of a commit hash")
    check_only = check_only or bool(want) or probe_text is not None
    remote_mode = pointer is not None or probe_text is not None
    rc, out, err = _git(local_root, "rev-parse", "--is-inside-work-tree")
    if rc != 0 or out.strip() != "true":
        raise SystemExit(f"rx.py code-sync: {local_root} is not a git checkout ({err.strip()[:200]})")

    # ---- 1. local vs upstream
    _, upstream_ref, _ = _git(local_root, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}")
    has_upstream = bool(upstream_ref.strip())
    fetch = "skipped"
    if has_upstream:
        frc, _, ferr = _git(local_root, "fetch", "--quiet")
        fetch = "ok" if frc == 0 else "failed"
        if frc != 0:  # reported, never blocking on its own: the last known upstream stands
            _note(f"code-sync: git fetch rc={frc}: {ferr.strip()[-300:]}")
    excluded = exclude_sweep_mirrors(local_root)
    if excluded:
        _note(f"EXCLUDED={excluded}")
    dirty_files = local_dirty_files(local_root)  # reported, never a block (module docstring)
    dirty = bool(dirty_files)
    upstream, _ahead, _behind = _upstream_state(local_root) if has_upstream else ("none", 0, 0)
    in_use_local = live_local_manifests(local_root)
    pushed = pulled_local = False
    local_block = None
    if upstream == "diverged":
        local_block = "diverged"
    elif upstream == "ahead":
        if check_only:
            local_block = "local_ahead"
        else:
            prc, _, perr = _git(local_root, "push")
            pushed = prc == 0
            if not pushed:
                local_block = "push_failed"
                _note(f"code-sync: git push rc={prc}: {perr.strip()[-300:]}")
    elif upstream == "behind":
        if in_use_local:
            local_block = None if remote_mode else "in_use_local"  # with a remote, L only reports it
        elif check_only:
            local_block = "local_behind"
        else:
            lrc, _, lerr = _git(local_root, "pull", "--ff-only")
            pulled_local = lrc == 0
            if not pulled_local:
                local_block = "local_pull_failed"
                _note(f"code-sync: git pull --ff-only rc={lrc}: {lerr.strip()[-300:]}")
    head = _git(local_root, "rev-parse", "HEAD")[1].strip()
    branch = _git(local_root, "rev-parse", "--abbrev-ref", "HEAD")[1].strip()
    lines += [
        f"LOCAL_HEAD={head}",
        f"LOCAL_BRANCH={branch}",
        f"LOCAL_DIRTY={int(dirty)}",
        f"LOCAL_DIRTY_FILES={files_value(dirty_files)}",
        f"FETCH={fetch}",
        f"UPSTREAM={upstream}",
        f"IN_USE_LOCAL={','.join(in_use_local)}",
        f"PUSHED={int(pushed)}",
        f"PULLED_LOCAL={int(pulled_local)}",
    ]

    def finish(reason: str | None, code: int | None = None) -> tuple[int, list[str]]:
        if want:
            lines.append(f"WANT={want}")
        if reason:
            lines.extend(["VERDICT=blocked", f"REASON={reason}"])
            return (code if code is not None else 1), lines
        acted = pushed or pulled_local or remote.get("pulled", False)
        lines.append(f"VERDICT={'synced' if acted else 'pass'}")
        return 0, lines

    remote: dict = {}
    if not remote_mode:
        if want:  # the code that runs is L's working tree; its dirt is reported, never a block
            return finish(None if head.startswith(want) else "want_mismatch")
        return finish(local_block)

    # ---- 2. remote probe (one burst, or the pasted output of one)
    def remote_lines(probe: dict, pulled: bool, env_changed: bool) -> None:
        lines.extend(
            [
                f"REMOTE_HEAD={probe.get('head', '')}",
                f"REMOTE_BRANCH={probe.get('branch', '')}",
                f"REMOTE_DIRTY={int(bool(probe.get('dirty')))}",
                f"REMOTE_DIRTY_FILES={files_value(probe.get('dirty_files') or [])}",
                f"IN_USE={','.join(probe.get('in_use') or [])}",
                f"PULLED_REMOTE={int(pulled)}",
                f"ENV_CHANGED={int(env_changed)}",
            ]
        )

    if probe_text is None:
        from rx.backends import (
            slurm,  # noqa: PLC0415 — the transport's one owner, imported where it is used
        )

        prc, pout, perr = slurm.run_remote(pointer, probe_command(remote_root, allow_sweep), BURST_SECS)
        if prc == 255:
            remote_lines({}, False, False)
            _note(f"code-sync: transport: {perr.strip()[:300]}")
            return finish("transport", 255)
    else:
        prc, pout, perr = 0, probe_text, "(the pasted probe output is incomplete)"
    probe = parse_probe(pout, remote_root, allow_sweep)
    if prc != 0 or not probe["head"] or not probe["complete"]:
        remote_lines(probe, False, not probe["venv"])
        _note(f"code-sync: remote probe rc={prc}: {perr.strip()[:300]}")
        return finish("remote_unreadable")
    squeue_ok = probe["squeue_rc"] == "0"
    if not squeue_ok:
        _note(f"code-sync: the probe's squeue rc={probe['squeue_rc'] or 'missing (no SQRC section)'}: R's jobs are unknown")

    # ---- 3. relation between L and R, and whether R's pull is needed and allowed
    rhead = probe["head"]
    pull_needed = False
    relation_block = None
    if rhead != head and not want:
        if _ancestor(local_root, rhead, head) == 0:
            pull_needed = True
        elif _ancestor(local_root, head, rhead) == 0 or _git(local_root, "cat-file", "-e", f"{rhead}^{{commit}}")[0] != 0:
            relation_block = "remote_ahead"
        else:
            relation_block = "diverged"
    env_would_change = pull_needed and _env_changed(local_root, rhead, head)
    # At target = nothing would be mutated in R. R's dirt does not count: it is reported, never a block.
    if want:
        at_target = rhead.startswith(want)
    else:
        at_target = rhead == head and probe["branch"] == branch
    if not at_target and probe["allow_preemptible"]:
        reason = "allow_preemptible"
    elif not at_target and probe["allow_outside_root"]:
        reason = "allow_outside_root"
    elif not at_target and probe["in_use"]:
        reason = "in_use"
    elif not at_target and not squeue_ok:  # an empty IN_USE from a failed squeue is not "no jobs"
        reason = "squeue_failed"
    elif want:  # the code that runs is R's committed HEAD; L's state does not matter
        reason = None if rhead.startswith(want) else "want_mismatch"
    else:
        reason = local_block or relation_block
        if not reason and probe["branch"] != branch:
            reason = "branch_mismatch"
        if not reason and pull_needed:
            if not has_upstream:
                reason = "no_upstream"
            elif _ancestor(local_root, "HEAD", "@{u}") != 0:
                reason = "not_pushed"
            elif _git(local_root, "rev-parse", "@{u}")[1].strip() != head:
                # L is behind its upstream and a live local sweep kept L's pull from running: R's pull would
                # land on the upstream tip, past the code L has.
                reason = "in_use_local"
            elif allow_sweep and env_would_change:
                reason = "env_under_sweep"
            elif check_only:
                reason = "remote_behind"
    if reason or not pull_needed or check_only:
        remote_lines(probe, False, env_would_change or not probe["venv"])
        return finish(reason)

    # ---- 4. R's pull (one burst); R's HEAD must then equal L's
    from rx.backends import slurm  # noqa: PLC0415

    urc, uout, uerr = slurm.run_remote(pointer, pull_command(remote_root), BURST_SECS)
    if urc == 255:
        remote_lines(probe, False, env_would_change or not probe["venv"])
        _note(f"code-sync: transport during the remote pull: {uerr.strip()[:300]}")
        return finish("transport", 255)
    after = sections(uout)
    new_head = (after.get("HEAD") or [""])[0].strip()
    moved = bool(new_head) and new_head != rhead
    changed = moved and _env_changed(local_root, rhead, new_head)
    remote["pulled"] = moved
    remote_lines({**probe, "head": new_head or rhead}, moved, changed or not probe["venv"])
    if new_head != head:
        pull_rc = (after.get("PULLRC") or ["?"])[0]
        _note(f"code-sync: remote pull rc={pull_rc}, HEAD {new_head or '?'} != {head}: {uerr.strip()[-300:]}")
        return finish("pull_failed")
    return finish(None)
