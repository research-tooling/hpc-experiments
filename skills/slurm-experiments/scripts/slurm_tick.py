#!/usr/bin/env python3
"""ONE deterministic advance pass over a SLURM experiment manifest.

Two callers, never concurrently (both wrap this in `flock -w 30 -E 75 <log_dir>/tick.lock`): the
laptop-side supervisor (`rx.py start`) runs
    cd <project> && flock -w 30 -E 75 <log_dir>/tick.lock python3 .../slurm_tick.py --manifest <path>
over ssh on a fixed interval (steady state), and `rx.py tick` runs the same burst manually
(tick #1 at approval, post-fix resubmits). It is a pure OPERATOR: submit pending sbatch files
(quota- and submit-cap-gated), inspect queued/running
jobs via inspect.sh, finalize terminal ones from sacct's verdict, and FLAG anything that
needs a decision (crashes, contradictions, quota, submit cap) for the main agent. It never classifies a
crash beyond a coarse reason hint, applies a fix, or interprets metrics — crash triage is the
LLM's job (resources/crash.md), and metric analysis happens after the sweep, outside the runner.

args: --manifest <path> [--no-submit | --cancel-pending]
    --no-submit       run pass 1 only — inspect and finalize, submit nothing: supervision.md's post-halt
                      casualty pull, which a capped sweep's pending>0 would otherwise block
                      (`rx.py status --refresh` is the read-only look, not this).
    --cancel-pending  pass 2 closes every still-pending entry as cancelled/cancelled_before_submit
                      instead of submitting (`rx.py stop --cancel`'s finalizing tick, which
                      must not spend the slots the scancel just freed on the next wave).

stdout — one summary line, plus one flag line per anomaly:
    TICK ok|attention|done pending=N queued=N running=N crashed=N completed=N failed=N escalated=N cancelled=N
    CRASHED=<id> attempt=<n> reason=<...> log=<path> [submit_error="..."] [excerpt_b64=<b64 of the log tail>]
        reason in oom|host_oom|node_fail|preempted|timeout|tyro|submit_failed|submit_timeout|resume_mismatch|failed
    DRIFT=<head> want=<git_hash>
        preemptible sweeps only: <project_root>'s HEAD (read from .git files; `unreadable` if it
        can't be) is not the manifest's git_hash. Pass 2 is withheld until they match again.
    CONTRADICTORY=<id> jobid=<jid> check="STATE=.. SQ=.. SA=.."
    QUOTA=<batch> over=<est>>rem=<remaining> note="Meluxina over budget; needs override-quota"
        est and rem are in the cluster's quota unit; when a second, GPU-hour counter is the one
        exceeded (Discoverer) they are GPU-hours and rem ends in `GPU-h`.
    SUBMITCAP=<batch> reason=<submit_limit|slots_unknown> cap=<n> live=<n|> err="<first stderr line>"
        the cluster's per-user submit cap (YAML max_submit_jobs) blocked a group: SLURM rejected
        the sbatch although slots were computed (submit_limit), or the live count failed
        (slots_unknown). Entries stay pending and get NO attempt record. A full cap with slots=0
        is the normal steady state and is SILENT — it shows only as pending=N.
    NOTE=<inspect_timeout|quota_timeout>  (script wedged past timeout; nothing finalized/submitted, re-check soon)
    NOTE=<quota_error|quota_unknown>  a group was held, entries stay pending: quota.sh exited non-zero or printed
        no VERDICT= (quota_error), or its VERDICT was neither ok nor over (quota_unknown). quota_override
        submits through both.
    NOTE=time_unparsable  every pending group was held, entries stay pending: the manifest's summary --time,
        estimated_duration_min or billing rate is present but unparsable (a job is never priced at zero).
exit: 0 ok/done · 10 attention · 2 usage · 4 manifest unreadable / missing cluster|account (NOT overwritten).

This owns all JSON + arithmetic; the brittle primitives (squeue+sacct reconciliation, sbatch
submission, quota parsing) stay in submit.sh/inspect.sh/quota.sh, driven as subprocesses and
TRUSTED — never second-guessed with a raw squeue -j / sacct -j. Sole steady-state writer; it owns
last_iteration_at. Every other manifest/fix_log.json mutation goes through manifest_helper.py
(which takes tick.lock itself) — a tick pass is a read-modify-write, so an unlocked edit landing
mid-pass is silently clobbered by the atomic rewrite.

Login-node discipline: this runs ONLY the bundled bash scripts (sbatch/squeue/sacct/myquota via
them), file I/O, and, in a pass that submits, a read-only `git status --porcelain` / `git diff HEAD`
of project_root (GIT_OPTIONAL_LOCKS=0, so status writes no index; bounded by GIT_TIMEOUT_S). It never
invokes python/uv/a trainer (those run inside srun on compute nodes). It runs itself under python3
on the login node — stdlib-only orchestration, which is allowed.

The code each attempt ran: every attempt record a submission creates carries `git_head` (project_root's
full HEAD, or "unreadable"), `git_dirty` (true/false; null when git failed or timed out) and, when dirty,
`git_patch`: a path relative to the log dir, `code_state/<head12>_<sha12>.patch`, holding the porcelain
status block (untracked `logs/...` lines dropped, as they are for git_dirty) then `git diff HEAD`;
sha12 = the first 12 hex digits of the patch's sha256, and an existing file is not rewritten. git runs
once per pass, just before that pass's first sbatch; a git failure never blocks a submission.
"""

import base64
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone

argv = sys.argv[1:]
# The two submit-mode flags are opposites (skip pass 2 vs. cancel what pass 2 would submit), so
# never both. The residue must still be exactly `--manifest <path>`, and the length check rejects
# a repeated flag — a typo must fail loud, not silently pick a mode.
no_submit = "--no-submit" in argv
cancel_pending = "--cancel-pending" in argv
rest = [a for a in argv if a not in ("--no-submit", "--cancel-pending")]
if (
    len(rest) != 2
    or rest[0] != "--manifest"
    or (no_submit and cancel_pending)
    or len(argv) != len(rest) + int(no_submit) + int(cancel_pending)
):
    print("usage: slurm_tick.py --manifest <path> [--no-submit | --cancel-pending]", file=sys.stderr)
    sys.exit(2)
manifest = rest[1]
# Env override lets selftest.sh inject stub submit.sh/inspect.sh/quota.sh; else resolve next to us.
scripts_dir = os.environ.get("RX_SLURM_SCRIPTS_DIR") or os.path.dirname(os.path.abspath(__file__))
SUBMIT = os.path.join(scripts_dir, "submit.sh")
INSPECT = os.path.join(scripts_dir, "inspect.sh")
QUOTA = os.path.join(scripts_dir, "quota.sh")


def iso_now():
    return datetime.now().astimezone().replace(microsecond=0).isoformat()


# Stamp shapes iso_local accepts: sacct's naive "2026-09-08T17:19:52" (also a space separator, a
# fractional second, or a bare date) and already-aware "...+02:00" / "...Z" values.
_ISO_STAMP = re.compile(r"^(\d{4}-\d{2}-\d{2})(?:[T ](\d{2}:\d{2}:\d{2})(?:\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?$")


def stamp_dt(ts):
    # One of the _ISO_STAMP shapes -> offset-aware local datetime; anything else -> None. A naive
    # value is taken as local (see iso_local).
    # Parsed by hand: datetime.fromisoformat is 3.7+ and this file runs on 3.6 login nodes (see run()).
    match = _ISO_STAMP.match(str(ts).strip())
    if not match:
        return None
    date, clock, off = match.groups()
    try:
        dt = datetime.strptime(date + "T" + (clock or "00:00:00"), "%Y-%m-%dT%H:%M:%S")
    except ValueError:  # matched the shape but not the calendar (month 13)
        return None
    if off:
        sign = -1 if off[0] == "-" else 1
        hours, minutes = (0, 0) if off == "Z" else (int(off[1:3]), int(off[-2:]))
        dt = dt.replace(tzinfo=timezone(sign * timedelta(hours=hours, minutes=minutes)))
    return dt.astimezone().replace(microsecond=0)


def iso_local(ts):
    # sacct emits NAIVE cluster-local stamps; everything else this tick writes is offset-aware.
    # The tick runs cluster-side, so a naive value is local: attach the local offset rather than
    # reinterpret it. Aware input round-trips unchanged; junk ("Unknown", "", None) comes back
    # as-is so the `or iso_now()` fallbacks still fire.
    dt = stamp_dt(ts)
    return ts if dt is None else dt.isoformat()


# load manifest (corrupt -> exit 4, do NOT overwrite)
try:
    m = json.load(open(manifest))
except Exception as e:
    print(f"TICK error manifest_unreadable {type(e).__name__}")
    sys.exit(4)

exps = m.get("experiments", [])
cluster = m.get("cluster")
account = m.get("account")
# cluster+account are required: quota.sh needs the cluster, and both are submission provenance.
# A silent default could spend node-hours on the wrong account. Fail loud BEFORE any write
# (the SLURM analog of the local backend's no-gpus guard).
if not cluster or not account:
    print("TICK error missing_cluster_or_account")
    sys.exit(4)
quota_override = bool(m.get("quota_override", False))
preemptible = bool(m.get("preemptible"))
# The trainer's resume refusal (config/rev/diff/venv fingerprint changed): exit 78 + a RESUME_REFUSED line.
RESUME_REFUSED_EXIT = "78"
RESUME_RX = re.compile(r"^RESUME_REFUSED\b", re.M)
REQUEUE_RX = re.compile(r"(?:^|\s)--requeue\b")
# The trainer's checkpoint cadence (tyro takes either spelling); manifest_helper.py holds the same regex.
RESUME_FLAG_RX = re.compile(r"(?:^|\s)--resume[-_]checkpoint[-_]minutes(?:=|\s+)(\S+)")


def has_resume_flag(command):
    # True when the command carries --resume[-_]checkpoint[-_]minutes with a value >= 0 (0 = every eval).
    mm = RESUME_FLAG_RX.search(str(command or ""))
    if not mm:
        return False
    try:
        return float(mm.group(1).strip("'\"")) >= 0
    except ValueError:
        return False


def git_head(root):
    # HEAD by FILE READS ONLY (no git subprocess on the login node): HEAD -> loose ref -> packed-refs.
    # A `.git` FILE (linked worktree) is followed via its `gitdir:` line; refs then live in its commondir.
    # None = unreadable.
    if not root:
        return None
    try:
        gitdir = os.path.join(root, ".git")
        if os.path.isfile(gitdir):
            line = open(gitdir).read().strip()
            if not line.startswith("gitdir:"):
                return None
            gitdir = os.path.normpath(os.path.join(root, line[len("gitdir:") :].strip()))
        head = open(os.path.join(gitdir, "HEAD")).read().strip()
        if not head.startswith("ref:"):
            return head or None  # detached HEAD holds the hash itself
        ref = head[len("ref:") :].strip()
        dirs = [gitdir]
        commondir = os.path.join(gitdir, "commondir")
        if os.path.isfile(commondir):
            dirs.append(os.path.normpath(os.path.join(gitdir, open(commondir).read().strip())))
        for d in dirs:
            if os.path.isfile(os.path.join(d, ref)):
                return open(os.path.join(d, ref)).read().strip() or None
        for d in dirs:
            if os.path.isfile(os.path.join(d, "packed-refs")):
                for l in open(os.path.join(d, "packed-refs")):
                    parts = l.split()
                    if len(parts) == 2 and parts[1] == ref and not l.startswith(("#", "^")):
                        return parts[0]
    except OSError:
        return None
    return None


# Code freeze (preemptible only): every requeue restarts cells from project_root, so a moved checkout
# would resume them on other code. HEAD must still be git_hash (prefix compare: git_hash may be short);
# on drift or an unreadable HEAD, flag it and submit nothing new. The trainer's exit 78 is the hard stop.
drift = None
if preemptible:
    _want = str(m.get("git_hash") or "").strip().lower()
    _head = git_head(str(m.get("project_root") or ""))
    if not _want or not _head or not _head.lower().startswith(_want):
        drift = (_head or "unreadable", _want or "unset")
        no_submit = True

# OOM disambiguation, used only to refine the reason hint (sacct decides terminal-ness, not this).
# XLA writes "RESOURCE_EXHAUSTED" (underscore) / "Out of memory while trying to allocate", so match
# both those and the CUDA/space forms. host-RAM OOM (sacct OUT_OF_MEMORY) leaves no such log marker;
# GPU-VRAM OOM (sacct FAILED) does — that split is how reason_for() tells host_oom from oom.
OOM_RX = re.compile(r"CUDA out of memory|OutOfMemoryError|RESOURCE_EXHAUSTED|Out of memory|Resource exhausted", re.I)

# tyro/argparse CLI-typo marker -> refine a FAILED job's reason hint to "tyro", so the LLM applies a
# mechanical Tier-1 fix (rewrite the flag) instead of escalating a typo as a code bug. (tyro prints
# "Unrecognized options"; argparse "unrecognized arguments".)
CONFIG_RX = re.compile(r"unrecognized argument|unrecognized option|invalid choice|the following arguments are required", re.I)

flags = []  # (kind, experiment, info-dict)
notes = []  # soft markers (a timeout, a group held for an unanswered quota check) — no flag line


# Bound every bundled-script call so a wedged squeue/sacct/sbatch on the login node (slurmctld
# overload, NFS/Lustre stall) can't hang the whole tick pass. 180s clears a legitimately slow
# sacct under load; only a true wedge trips it.
TICK_TIMEOUT_S = int(os.environ.get("RX_SLURM_TICK_TIMEOUT_S") or 180)


def run(cmd):  # run a bundled script -> (exit code, raw stdout), or None if it wedged past the timeout
    # None (not "") so a caller can tell a hung probe from a script that legitimately printed nothing,
    # and degrade safely per call (see each call site).
    try:
        # capture_output=/text= are 3.7+, but HPC login nodes can ship python 3.6 (Meluxina: 3.6.8).
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=TICK_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return None
    # Bytes, decoded here: on 3.6 in the C locale universal_newlines=True decodes as strict ASCII and one
    # non-ASCII byte from sbatch or squeue ends the pass. Escaped, so the text can also be printed there.
    return proc.returncode, proc.stdout.decode("ascii", "backslashreplace")


# Both read-only git calls of one pass together (status, then diff) get this long; past it, git_dirty is
# null (or the patch notes the missing diff). The env override is the selftest's seam.
GIT_TIMEOUT_S = int(os.environ.get("RX_SLURM_GIT_TIMEOUT_S") or 60)
_code_state = []  # the one pass's attempt fields, computed at its first submission (code_state())


def _git_read(root, args, deadline):
    # One read-only git call -> (rc, stdout BYTES), or None when it could not run or passed the deadline.
    # Bytes, not universal_newlines: a 3.6 login node in the C locale would decode a UTF-8 diff as ASCII
    # and raise. GIT_OPTIONAL_LOCKS=0 keeps `git status` from refreshing (writing) the index.
    left = deadline - time.time()
    if left <= 0:
        return None
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0", GIT_TERMINAL_PROMPT="0")
    try:
        proc = subprocess.run(
            ["git", "-C", root] + args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=left, env=env
        )
    except (subprocess.TimeoutExpired, OSError, ValueError):
        return None
    return proc.returncode, proc.stdout


def code_state():
    # The attempt fields of this pass (module docstring): git_head, git_dirty, and git_patch when dirty.
    # Runs git at most once per pass; never raises, so a git failure never blocks a submission.
    if _code_state:
        return _code_state[0]
    root = str(m.get("project_root") or "")
    state = {"git_head": git_head(root) or "unreadable", "git_dirty": None}
    _code_state.append(state)
    try:
        deadline = time.time() + GIT_TIMEOUT_S
        st = _git_read(root, ["status", "--porcelain"], deadline) if root else None
        if st is None or st[0] != 0:
            return state
        status = b"".join(l for l in st[1].splitlines(True) if not l.startswith(b"?? logs/"))
        if not status.strip():
            state["git_dirty"] = False
            return state
        state["git_dirty"] = True
        df = _git_read(root, ["diff", "--no-color", "--no-ext-diff", "HEAD"], deadline)
        diff = df[1] if df is not None and df[0] == 0 else b"# git diff HEAD failed or timed out\n"
        data = status + (b"" if status.endswith(b"\n") else b"\n") + b"\n" + diff
        rel = os.path.join("code_state", "{}_{}.patch".format(state["git_head"][:12], hashlib.sha256(data).hexdigest()[:12]))
        path = os.path.join(os.path.dirname(os.path.abspath(manifest)), rel)
        if not os.path.isfile(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path + ".tmp", "wb") as f:
                f.write(data)
            os.replace(path + ".tmp", path)
        state["git_patch"] = rel
    except Exception:  # a failed write leaves git_dirty true and no git_patch
        pass
    return state


def kv(text):  # flat KEY=VALUE parse — for SINGLE-block scripts (submit.sh, quota.sh)
    return dict(l.split("=", 1) for l in text.splitlines() if "=" in l)


def parse_blocks(text):
    # inspect.sh emits one '----'-separated block per jobid (with REPEATED keys: STATE, NODE, ...)
    # then a bare trailing VERDICT=. A flat kv() would collapse the repeats to the last block, so
    # we key each block by its JOBID and capture the trailing summary separately.
    blocks, summary, cur = {}, "", {}
    for line in text.splitlines():
        if line == "----":
            if "JOBID" in cur:
                blocks[cur["JOBID"]] = cur
            cur = {}
            continue
        if "=" in line:
            k, v = line.split("=", 1)
            cur[k] = v
    if "VERDICT" in cur:  # the trailing chunk after the last ---- has the summary, no JOBID
        summary = cur["VERDICT"]
    return blocks, summary


def tail(path, n=30, max_bytes=65536):
    # Bounded read: training .out files reach GBs, and login nodes cap process memory (~1 GB,
    # offenders killed) — seek to the last max_bytes instead of slurping the file for 30 lines.
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            data = f.read().decode("utf-8", errors="replace")
        return data.splitlines()[-n:]
    except (OSError, ValueError):
        return []


def open_attempt(e):
    return next(
        (at for at in reversed(e.get("attempts", [])) if not at.get("ended") and at.get("status") in ("queued", "running")),
        None,
    )


def jobid_of(e):  # the squeue/sacct tracking handle — always the NEWEST submission's ids
    # Read the latest attempt record: both writers (the submit path below, helper adopt) append it
    # with the ids of exactly the submission they made, so it can never carry a prior attempt's
    # array linkage. The entry-level ids are load-bearing, not a display cache — resolve_io()
    # below and rx.py's cancel read them straight off the entry; fall back to them here only
    # when the newest attempt carries no ids (hand-authored manifests).
    at = (e.get("attempts") or [{}])[-1]
    src = at if (at.get("slurm_jobid") or at.get("slurm_array_jobid")) else e
    if src.get("slurm_array_jobid") and src.get("slurm_array_taskid") is not None:
        return f"{src['slurm_array_jobid']}_{src['slurm_array_taskid']}"
    return str(src.get("slurm_jobid") or "")


def to_min(elapsed_s):  # runtime from sacct ELAPSED_S only — never an inferred clock
    try:
        return round(int(elapsed_s) / 60, 2)
    except (TypeError, ValueError):
        return None


def reason_for(verdict, log_text, exit_code=""):
    # Coarse reason hint for the LLM. sacct's verdict already decided the job terminal; the exit code
    # and log tail only refine a FAILED job's hint: the trainer's resume refusal (exit 78) vs host-RAM
    # OOM (no marker) vs GPU/XLA OOM (marker) vs a mechanical tyro/argparse CLI typo. (Caller reads the
    # tail once and shares it with the excerpt.)
    if verdict == "oom":  # sacct OUT_OF_MEMORY -> cgroup killed it for exceeding --mem
        return "host_oom"
    if verdict == "timeout":
        return "timeout"
    if verdict == "node_failed":
        return "node_fail"
    if verdict == "preempted":
        return "preempted"
    if exit_code.split(":")[0] == RESUME_REFUSED_EXIT or RESUME_RX.search(log_text):
        return "resume_mismatch"  # never retry: the code or the command moved under a checkpoint
    if OOM_RX.search(log_text):  # verdict == failed, but a VRAM/XLA OOM marker
        return "oom"
    if CONFIG_RX.search(log_text):  # verdict == failed via a tyro/argparse CLI typo (mechanical, Tier-1)
        return "tyro"
    return "failed"


# ---- sbatch --output/--error resolution (single source of truth: the submitted sbatch file) ----
def _sbatch_lines(path):
    # The #SBATCH directives sbatch itself reads: only the header, which ends at the first line that is
    # neither blank nor a comment (a `#SBATCH` in the job body, say in a heredoc, is not one), each
    # without an inline ` # ...` comment.
    try:
        text = open(path, errors="replace").read()
    except OSError:
        return []
    lines = []
    for l in text.splitlines():
        l = l.strip()
        if l and not l.startswith("#"):
            break
        if l.startswith("#SBATCH"):
            lines.append(re.sub(r"\s+#.*", "", l))
    return lines


def _directive(lines, *names):  # value after `--name=` or `--name ` on the first matching #SBATCH line
    for l in lines:
        for n in names:
            mm = re.search(rf"(?:^|\s){re.escape(n)}[=\s]+(\S+)", l)
            if mm:
                return mm.group(1)
    return None


def _apply_codes(pat, sub):  # substitute SLURM filename codes; %% -> % first so a literal % survives
    out = pat.replace("%%", "\0")
    for code, val in sub.items():
        out = out.replace(code, val)
    return out.replace("\0", "%")


def resolve_io(e, jobname):
    lines = _sbatch_lines(e.get("submission_script_path") or "")
    out_pat = _directive(lines, "--output", "-o") or "slurm-%j.out"
    err_pat = _directive(lines, "--error", "-e") or out_pat  # no --error -> SLURM merges into --output
    sub = {
        "%x": jobname or "",
        "%A": str(e.get("slurm_array_jobid") or e.get("slurm_jobid") or ""),
        "%a": "" if e.get("slurm_array_taskid") is None else str(e.get("slurm_array_taskid")),
        "%j": str(e.get("slurm_jobid") or ""),
    }
    return _apply_codes(out_pat, sub), _apply_codes(err_pat, sub)


def sbatch_jobname(path):
    return _directive(_sbatch_lines(path), "--job-name", "-J") or ""


def hms_to_hours(t):  # SLURM --time: M | MM:SS | HH:MM:SS, each optionally D- prefixed
    # SLURM reads a 2-part time as MINUTES:SECONDS (and a bare integer as minutes); only with a
    # day prefix or 3 parts is the leading field hours. Padding at the tail would read "30:00"
    # as 30 h and inflate the quota estimate 60x (jt21).
    if not t:
        return 0.0
    t = str(t).strip()
    days = 0
    if "-" in t:
        d, t = t.split("-", 1)
        days = int(d)
    nums = [int(x) for x in t.split(":") if x != ""]
    if days or len(nums) == 3:  # D-H | D-H:M | D-H:M:S | H:M:S — leading field is hours
        h, mi, se = (nums + [0, 0, 0])[:3]
    elif len(nums) == 2:  # MM:SS
        h, mi, se = 0, nums[0], nums[1]
    else:  # bare minutes
        h, mi, se = 0, (nums[0] if nums else 0), 0
    return days * 24 + h + mi / 60 + se / 3600


def _fill_started(e, at, b):
    # Backfill the START time onto the entry and its OPEN attempt. Idempotent (START is stable on
    # sacct, and a set field is never overwritten) and needed in the TERMINAL branches too: a job
    # that goes queued -> terminal between two ticks never passes through the running branch, and
    # its start time would otherwise be lost. Call BEFORE the attempt is closed, while
    # open_attempt() can still find it.
    raw = str(b.get("START") or "").strip()
    if not _ISO_STAMP.match(raw):  # absent, or sacct's "Unknown" for a job that never started
        return
    start = iso_local(raw)
    if not e.get("started"):
        e["started"] = start
    if at is not None and not at.get("started"):
        at["started"] = start


def _note_restarts(e, at, b):
    # inspect.sh's RESTARTS (sacct -D rows - 1): how often SLURM requeued this job under its own id.
    # Per attempt (one job id each); the entry's `restarts` is the SUM over its attempts, since a reset
    # onto a new attempt starts a new job id whose count starts at 0. Only ever raised, so a
    # --no-requeue sweep (always 0) never gains the field.
    try:
        n = int(b.get("RESTARTS") or 0)
    except ValueError:
        return
    if at is not None and n > int(at.get("restarts") or 0):
        at["restarts"] = n
    total = sum(int(a.get("restarts") or 0) for a in e.get("attempts", []))
    if at is None:
        total = max(total, n)
    if total > int(e.get("restarts") or 0):
        e["restarts"] = total


def _runtime_total(e, b):
    # inspect.sh's ELAPSED_TOTAL_S: Elapsed summed over every sacct -D row of the job, so a requeued
    # job's earlier segments count too (runtime_min is the newest segment only). Node-hours read it.
    total = to_min(b.get("ELAPSED_TOTAL_S"))
    if total is not None:
        e["runtime_total_min"] = total


def apply_verdict(e, v, b):
    # Map one per-jobid inspect.sh verdict to a manifest transition. The structural guarantee:
    # only completed/cancelled/failed-family WRITE a terminal status, and only off sacct's verdict.
    # unknown / missing block / any unmapped string fall through to "leave UNTOUCHED" (never
    # false-finalize a live job during sacct's ~30s lag — the critical invariant).
    if v == "queued":
        e["queue_reason"] = b.get("REASON", "")
        at = open_attempt(e)
        if e.get("status") == "running":
            # running -> queued = SLURM requeued the job under the same id (preemptible sweeps).
            # The attempt stays open and nothing is flagged: SLURM owns this retry.
            e["status"] = "queued"
            if at:
                at["status"] = "queued"
                at["last_requeued"] = iso_now()
        _note_restarts(e, at, b)
        return
    if v == "running":
        if b.get("NODE"):
            e["node"] = b["NODE"]
        e["status"] = "running"
        at = open_attempt(e)
        _fill_started(e, at, b)
        _note_restarts(e, at, b)
        if at:
            at["status"] = "running"
        return
    if v == "completed":
        end = iso_local(b.get("END")) or iso_now()
        e.update(status="completed", finished=end, runtime_min=to_min(b.get("ELAPSED_S")))
        _runtime_total(e, b)
        at = open_attempt(e)
        _fill_started(e, at, b)
        _note_restarts(e, at, b)
        if at:
            at.update(ended=end, status="completed", exit_code=b.get("EXIT_CODE") or "0:0", state_at_close="COMPLETED")
        return
    if v == "cancelled":
        end = iso_local(b.get("END")) or iso_now()
        e.update(status="cancelled", finished=end, runtime_min=to_min(b.get("ELAPSED_S")))
        _runtime_total(e, b)
        at = open_attempt(e)
        _fill_started(e, at, b)
        _note_restarts(e, at, b)
        if at:
            at.update(ended=end, status="cancelled", exit_code=b.get("EXIT_CODE", ""), state_at_close="CANCELLED")
        return
    if v == "contradictory":  # sacct terminal but squeue still PENDING — reconcile, never finalize
        flags.append(
            (
                "CONTRADICTORY",
                e,
                {
                    "jobid": jobid_of(e),
                    "check": f"STATE={b.get('STATE', '')} SQ={b.get('SQ_STATE', '')} SA={b.get('SA_STATE', '')}",
                },
            )
        )
        return
    if v in ("failed", "oom", "timeout", "node_failed", "preempted"):
        log_text = "\n".join(tail(e.get("log") or ""))
        reason = reason_for(v, log_text, b.get("EXIT_CODE", ""))
        end = iso_local(b.get("END")) or iso_now()
        e.update(
            status="crashed",
            finished=end,
            runtime_min=to_min(b.get("ELAPSED_S")),
            error_type=reason,
        )
        _runtime_total(e, b)
        if b.get("NODE") and not b["NODE"].startswith(("None", "(null)")):
            # The node the job died on (sacct NodeList), so a NODE_FAIL exclude targets it — not the
            # node an earlier running tick saw before a requeue moved the job. A never-started job's
            # NodeList reads "None assigned".
            e["node"] = b["NODE"]
        at = open_attempt(e)
        _fill_started(e, at, b)
        _note_restarts(e, at, b)
        if at:
            at.update(
                ended=end,
                status="crashed",
                error_type=reason,
                exit_code=b.get("EXIT_CODE", ""),
                state_at_close=b.get("STATE", ""),
            )
        info = {"reason": reason}
        if log_text.strip():
            # Ride the excerpt on the flag line: the supervisor parks it directly instead of paying
            # one extra ssh round-trip per crash (a mass-failure tick would cost 1+K bursts).
            info["excerpt_b64"] = base64.b64encode(log_text[-800:].encode("utf-8", "replace")).decode("ascii")
        flags.append(("CRASHED", e, info))
        return
    # v in ("unknown", anything unmapped) or block missing -> UNTOUCHED, next wake re-inspects.
    return


# ---- pass 1: re-surface un-triaged crashed, then inspect queued/running ----
for e in exps:
    if e.get("status") == "crashed":  # re-surface (e.g. after a resumed loop) so the LLM still triages
        att = e.get("attempts", [])
        last = att[-1] if att else {}
        info = {"reason": last.get("error_type") or "failed"}
        if last.get("submit_error"):  # a submit crash keeps sbatch's own words on every re-surfacing
            info["submit_error"] = last["submit_error"]
        flags.append(("CRASHED", e, info))

cmd = ["bash", INSPECT]
by_jid = {}
for e in [e for e in exps if e.get("status") in ("queued", "running")]:
    jid = jobid_of(e)
    if not jid:
        # Nothing to ask SLURM about (a hand edit, `adopt --jobid ""`): flag it like the submit path's
        # missing id, or the entry would sit queued forever and its empty id would garble the id list.
        flags.append(("CONTRADICTORY", e, {"jobid": "", "check": "queued/running entry has no slurm job id"}))
        continue
    cmd += ["--jobid", jid]
    by_jid.setdefault(jid, []).append(e)
if by_jid:
    res = run(cmd)
    if res is None:
        # inspect.sh wedged (squeue/sacct hung). Leave active jobs untouched (same as the unknown
        # verdict — no false finalize) and note it so the caller re-checks soon.
        notes.append("inspect_timeout")
    else:
        blocks, summary = parse_blocks(res[1])
        if summary == "unsupported":  # squeue/sacct missing on the login node — tooling broken
            print("TICK error inspect_unsupported")
            sys.exit(4)
        for jid, entries in by_jid.items():
            block = blocks.get(jid)
            verdict = "unknown" if block is None else block.get(f"VERDICT_{jid}", "unknown")
            for e in entries:
                apply_verdict(e, verdict, block or {})

# ---- pass 2: submit pending (dedupe by sbatch file, quota- and submit-cap-gated) ----
pending = [e for e in exps if e.get("status") == "pending"]

if cancel_pending:
    # These entries were never submitted, so no sacct row will ever finalize them: this tick is
    # the only place they can be closed. Terminal here, not "crashed" — the operator asked.
    _cancel_now = iso_now()
    for e in pending:
        e.update(status="cancelled", finished=_cancel_now)
        e.setdefault("attempts", []).append(
            {
                "status": "cancelled",
                "error_type": "cancelled_before_submit",
                "submitted": _cancel_now,
                "ended": _cancel_now,
            }
        )

if no_submit or cancel_pending:
    # Nothing is grouped, so the submission loop below is a no-op for both flags (with
    # --cancel-pending the entries above are no longer pending anyway).
    pending = []

groups = {}  # submission_script_path -> [entries sharing it]
for e in pending:
    p = e.get("submission_script_path")
    if not p:  # can never be submitted -> crash it so the LLM fixes the manifest
        now = iso_now()
        e.update(status="crashed", error_type="submit_failed")
        e.setdefault("attempts", []).append(
            {
                "status": "crashed",
                "error_type": "submit_failed",
                "submit_error": "no submission_script_path in manifest",
                "submitted": now,
                "ended": now,
            }
        )
        flags.append(("CRASHED", e, {"reason": "submit_failed", "submit_error": "no submission_script_path in manifest"}))
        continue
    groups.setdefault(p, []).append(e)


def per_task_hours(path):
    # Wallclock of ONE task: the --time of the sbatch this group will submit. A new attempt may carry
    # a different --time than the launch (crash.md `timeout` row), and the manifest summary is never
    # rewritten. No positive parseable --time in the file (absent, malformed, UNLIMITED, 0) -> the
    # launch-time summary, so a bad line never prices the job at zero. A summary time or duration that
    # is present but unparsable raises ValueError, and the tick holds the groups (time_unparsable).
    hours = 0.0
    try:
        hours = hms_to_hours(_directive(_sbatch_lines(path), "--time", "-t"))
    except ValueError:
        pass
    if hours <= 0:
        t = (m.get("sbatch_template_summary") or {}).get("time")
        if t:
            hours = hms_to_hours(t)
        else:
            edm = m.get("estimated_duration_min")
            hours = float(edm) / 60.0 if edm else 0.0
    return hours


def per_task_cost_units(path):
    # Cost of ONE task in the cluster's quota unit. On node-hour clusters that is just its
    # wallclock. On TRES-billed clusters (Discoverer) one task-hour costs B quota units, so
    # staging writes B into sbatch_template_summary.billing_units_per_task_hour; without it
    # the factor is 1.0 and node-hour clusters are unchanged.
    rate = (m.get("sbatch_template_summary") or {}).get("billing_units_per_task_hour")
    return per_task_hours(path) * float(rate or 1.0)


def per_task_gpu_hours(path):
    # GPU-hours of ONE task, for clusters that also cap GPU-hours (Discoverer; quota.sh ignores the
    # estimate elsewhere): wallclock x the GPUs its sbatch requests through --gres (gpu[:type][:N],
    # a bare `gpu` is 1) or --gpus ([type:]N, a bare type is 1). No GPU request -> 0. Counts one node's
    # request as written: --gpus-per-task / --gpus-per-node and a --nodes multiplier are not read (the
    # skill's templates use --gres on one node).
    lines = _sbatch_lines(path)
    gpus = 0
    for item in (_directive(lines, "--gres") or "").split(","):
        if item == "gpu" or item.startswith("gpu:"):
            n = item.rsplit(":", 1)[-1]
            gpus += int(n) if n.isdigit() else 1
    if not gpus:
        val = _directive(lines, "--gpus", "-G") or ""
        n = val.rsplit(":", 1)[-1]
        gpus = int(n) if n.isdigit() else (1 if val else 0)
    return per_task_hours(path) * gpus


def unbilled_fraction(e, hours):
    # Share of one task's walltime that entry `e` can still spend and the quota command's "used"
    # figure does not hold yet; None = `e` is not in SLURM as far as the manifest knows.
    # - queued: 1. Never started, or requeued by SLURM, which restarts it with the full --time.
    # - running: 1 - elapsed since the open attempt's `started` / --time, within [0, 1]. That stamp
    #   is the job's FIRST start (_fill_started never overwrites), so after a requeue (`last_requeued`
    #   or `restarts` on the attempt) the current run's start is not recorded -> 1. Also 1 when the
    #   stamp is missing or unparseable: overestimating is the safe direction.
    # - crashed with submit_timeout: 1. sbatch wedged, so the job may be queued in SLURM; it stays
    #   held back until the reconcile (crash.md's submit_timeout row) adopts or re-pends the entry.
    status = e.get("status")
    if status == "queued":
        return 1.0
    if status == "crashed":
        att = e.get("attempts") or []
        return 1.0 if "submit_timeout" in (e.get("error_type"), att[-1].get("error_type") if att else None) else None
    if status != "running":
        return None
    at = open_attempt(e) or {}
    start = stamp_dt(at.get("started"))
    if start is None or hours <= 0 or at.get("last_requeued") or int(at.get("restarts") or 0) > 0:
        return 1.0
    elapsed_h = (datetime.now().astimezone() - start).total_seconds() / 3600.0
    return min(1.0, max(0.0, 1.0 - elapsed_h / hours))


def unbilled_submitted_cost():
    # Cost this sweep has already handed to SLURM that is not inside the quota command's "used"
    # figure: that command bills only the walltime a job has consumed, so a queued job counts for
    # nothing there and a running one only for its elapsed part. Without this term a pending group
    # is checked against budget that earlier passes already committed. Each entry is priced at the
    # --time of its own sbatch (submission_script_path is the file it was submitted with) times
    # unbilled_fraction().
    # Read after pass 1, before the loop below: an entry this pass submits is never in this sum.
    # Returns (quota units, GPU-hours): the same hold-back for the GPU-hour counter.
    by_path, total, total_gpu = {}, 0.0, 0.0
    for e in exps:
        p = e.get("submission_script_path") or ""
        if p not in by_path:
            by_path[p] = (per_task_hours(p), per_task_cost_units(p), per_task_gpu_hours(p))
        hours, cost, gpu_h = by_path[p]
        frac = unbilled_fraction(e, hours) or 0.0
        total += cost * frac
        total_gpu += gpu_h * frac
    return total, total_gpu


# Quota units (and GPU-hours) the gate must hold back besides the group it is checking: the unbilled
# part of what earlier passes submitted, plus (added below) every group this pass submits.
# It prices every entry's sbatch, the pending groups' included, so a ValueError here (a summary --time,
# duration or billing rate that is present but unparsable; all three are sweep-wide) means no group can
# be priced: hold them all rather than price a job at zero. The per-group calls below then cannot raise.
try:
    committed, committed_gpu = unbilled_submitted_cost() if groups else (0.0, 0.0)
except ValueError:
    notes.append("time_unparsable")
    groups = {}

for path, entries in groups.items():
    # Quota gate (generic). No-quota clusters (quota_command: null) -> QUOTA_APPLICABLE=0 -> the guard is false -> always proceed.
    # Estimate = this whole group × per-task cost + `committed`, so groups that each fit alone cannot
    # together overspend. A group judged `over` adds nothing; a later, cheaper group may still fit.
    # Overestimate (whole group even when the submit cap slices it) is the safe direction.
    task_cost = per_task_cost_units(path)
    est = round(len(entries) * task_cost + committed, 4)
    # Second counter: the group's GPU-hours + the same hold-back. Passed only for a GPU request, so
    # the call for a CPU-only sbatch is unchanged; quota.sh gates on it where the cluster caps
    # GPU-hours (Discoverer) and ignores it elsewhere.
    task_gpu_h = per_task_gpu_hours(path)
    est_gpu = round(len(entries) * task_gpu_h + committed_gpu, 4)
    quota_cmd = ["bash", QUOTA, "--cluster", cluster, "--account", account, "--estimate-node-hours", str(est)]
    if task_gpu_h > 0:
        quota_cmd += ["--estimate-gpu-hours", str(est_gpu)]
    res = run(quota_cmd)
    if res is None:
        # quota.sh wedged (myquota hung). Never submit without a fresh quota check — skip this group;
        # entries stay pending and the next wake retries (sbatch never ran, so no double-submit).
        notes.append("quota_timeout")
        continue
    qrc, qout = res
    qd = kv(qout)
    # A quota check that did not answer holds the group like a wedged one: quota.sh crashed or printed
    # no verdict (quota_error), or could not tell (unknown, unsupported: quota_unknown). Only `ok` and
    # `over` are answers; a cluster with no quota command prints `ok`. quota_override submits through.
    if not quota_override:
        if qrc != 0 or "VERDICT" not in qd:
            notes.append("quota_error")
            continue
        if qd.get("VERDICT") not in ("ok", "over"):
            notes.append("quota_unknown")
            continue
    if qd.get("QUOTA_APPLICABLE") == "1" and qd.get("VERDICT") == "over" and not quota_override:
        over_est, over_rem = est, qd.get("REMAINING_NODE_HOURS", "")
        try:
            # `over` with the quota-unit estimate inside its remaining -> the GPU-hour counter is the
            # one exceeded: the flag shows that pair, marked with its unit.
            if qd.get("ESTIMATED_GPU_HOURS") and est <= float(over_rem):
                over_est, over_rem = est_gpu, qd.get("REMAINING_GPU_HOURS", "") + "GPU-h"
        except ValueError:
            pass
        flags.append(("QUOTA", entries[0], {"batch": entries[0].get("batch"), "est": over_est, "rem": over_rem}))
        continue  # bash never decides to spend node-hours; only the LLM, via quota_override

    # Submit-cap gate. quota.sh recounts per group, so a second group in this same pass already
    # sees the first group's submission. Uncapped clusters leave SUBMIT_CAP blank -> slots stays
    # None -> every path below is exactly as it was before the cap existed.
    cap = (qd.get("SUBMIT_CAP") or "").strip()
    slots = None
    if cap:
        live = (qd.get("SUBMIT_LIVE") or "").strip()
        if not live:
            # A declared cap we cannot measure against. Submitting blind would risk SLURM
            # rejecting the whole group, so park it instead; entries stay pending.
            flags.append(
                (
                    "SUBMITCAP",
                    entries[0],
                    {
                        "batch": entries[0].get("batch"),
                        "reason": "slots_unknown",
                        "cap": cap,
                        "live": "",
                        "err": "squeue live count failed on the login node",
                    },
                )
            )
            continue
        try:
            slots = max(0, int((qd.get("SUBMIT_SLOTS") or "0").strip()))
        except ValueError:
            slots = 0
        if slots == 0:
            continue  # cap full — the normal capped steady state for hours. Silent: only pending=N.

    now = iso_now()
    # The requeue directive must agree with the manifest ({REQUEUE_LINE} is rendered by hand at
    # setup.md Step 3.3, so this is its machine check): a --requeue file in a non-preemptible sweep would restart cells from scratch untracked,
    # and a --no-requeue file in a preemptible one would lose the run on every preemption.
    if any(REQUEUE_RX.search(l) for l in _sbatch_lines(path)) != preemptible:
        err = "requeue directive disagrees with manifest preemptible"
        for e in entries:
            e.update(status="crashed", error_type="submit_failed")
            e.setdefault("attempts", []).append(
                {
                    "status": "crashed",
                    "error_type": "submit_failed",
                    "submit_error": err,
                    "submitted": now,
                    "ended": now,
                }
            )
            flags.append(("CRASHED", e, {"reason": "submit_failed", "submit_error": err}))
        continue
    # A preemptible entry must checkpoint: without the flag every preemption restarts the run from
    # scratch under --requeue. Per entry (the command is per entry); the rest of the group submits.
    if preemptible:
        err = "preemptible entry's command lacks --resume_checkpoint_minutes with a value >= 0"
        for e in [e for e in entries if not has_resume_flag(e.get("command"))]:
            e.update(status="crashed", error_type="submit_failed")
            e.setdefault("attempts", []).append(
                {
                    "status": "crashed",
                    "error_type": "submit_failed",
                    "submit_error": err,
                    "submitted": now,
                    "ended": now,
                }
            )
            flags.append(("CRASHED", e, {"reason": "submit_failed", "submit_error": err}))
        entries = [e for e in entries if e.get("status") == "pending"]
        if not entries:
            continue
    # The submission unit is the FILE (its #SBATCH --array covers the whole range); the
    # retry/requeue unit is the ENTRY. Submitting the file verbatim for a partial group would
    # re-run every non-pending task in the range untracked — so always override --array with
    # exactly the pending taskids (sbatch CLI options beat in-file directives), keeping the
    # file's %throttle. Single-task retry files carry no --array: no override.
    submit_cmd = ["bash", SUBMIT, "--sbatch-file", path]
    file_array = _directive(_sbatch_lines(path), "--array", "-a")
    taskids = [e.get("slurm_array_taskid") for e in entries]
    if file_array and not all(t is not None for t in taskids):
        # An entry with no taskid under an array file would end up holding the bare array jobid,
        # which inspect.sh can never match (sacct lists only <id>_<task> rows) — it would sit queued
        # forever, so crash the group here instead of submitting.
        err = "array sbatch for a single-task entry (slurm_array_taskid null): one entry per task; split work is a new sweep"
        for e in entries:
            e.update(status="crashed", error_type="submit_failed")
            e.setdefault("attempts", []).append(
                {
                    "status": "crashed",
                    "error_type": "submit_failed",
                    "submit_error": err,
                    "submitted": now,
                    "ended": now,
                }
            )
            flags.append(("CRASHED", e, {"reason": "submit_failed", "submit_error": err}))
        continue
    if file_array and all(t is not None for t in taskids):
        if slots is not None and slots < len(entries):
            # Slice this wave to what the cap allows. This lives INSIDE the all-taskids-known
            # guard on purpose: sorting a None taskid raises, and a tick that exits 1 halts the
            # sweep. The remainder is simply left `pending` for a later tick — no extra state.
            entries = sorted(entries, key=lambda x: x["slurm_array_taskid"])[:slots]
            taskids = [e.get("slurm_array_taskid") for e in entries]
        throttle = f"%{file_array.split('%', 1)[1]}" if "%" in file_array else ""
        submit_cmd += ["--array-spec", ",".join(str(t) for t in sorted(taskids)) + throttle]
    # A single-task retry file (no --array) is all-or-nothing; it needed slots >= 1, which the
    # `slots == 0 -> continue` above already guaranteed.
    # The code this submission runs, read once per pass BEFORE the first sbatch, so the window between
    # an sbatch and the manifest write below does not grow.
    cs = code_state()
    res = run(submit_cmd)
    sout = None if res is None else res[1]
    if sout is None or kv(sout).get("VERDICT") == "submitted":
        # `entries` is exactly what sbatch was handed (after the cap slice). A wedged sbatch may
        # have queued the job, so it is held back for the rest of this pass too.
        committed += len(entries) * task_cost
        committed_gpu += len(entries) * task_gpu_h
    if sout is None:
        # sbatch wedged: we can't tell if the controller queued the job before the hang, so a blind
        # resubmit risks a double-submission. Crash it (submit_timeout) so it won't auto-resubmit; the
        # LLM reconciles via squeue (-> crash.md's submit_timeout row).
        for e in entries:
            e.update(status="crashed", error_type="submit_timeout")
            at = {
                "status": "crashed",
                "error_type": "submit_timeout",
                "submit_error": "sbatch timed out; submission state unknown",
                "submitted": now,
                "ended": now,
            }
            at.update(cs)  # the job may be queued after all, so it carries the code it would run
            e.setdefault("attempts", []).append(at)
            flags.append(
                ("CRASHED", e, {"reason": "submit_timeout", "submit_error": "sbatch timed out; verify squeue before resubmit"})
            )
        continue
    sd = kv(sout)
    v = sd.get("VERDICT")
    if v == "unsupported":  # sbatch missing on the login node
        print("TICK error submit_unsupported")
        sys.exit(4)
    if v == "submitted":
        jobid = sd.get("JOBID")
        arr = sd.get("ARRAY_RANGE", "")  # non-empty => the sbatch was an --array
        sub_at = sd.get("SUBMITTED_AT") or now
        if not m.get("launched_at"):  # the sweep's first submission
            m["launched_at"] = sub_at
        jobname = sbatch_jobname(path)
        for e in entries:  # ONE sbatch == N array tasks: distribute the array jobid to all of them
            e["slurm_jobid"] = jobid
            if arr:
                e["slurm_array_jobid"] = jobid  # keep each entry's pre-assigned slurm_array_taskid
            else:
                # Single-task resubmit: sever any stale array linkage from a prior attempt, else
                # jobid_of() keeps tracking the dead <array>_<taskid> sacct row and finalizes
                # this entry from the wrong job.
                e["slurm_array_jobid"] = None
            e["log"], e["err"] = resolve_io(e, jobname)
            e.update(status="queued", submitted=sub_at)
            at = {
                "slurm_jobid": jobid,
                "slurm_array_jobid": jobid if arr else None,
                "slurm_array_taskid": e.get("slurm_array_taskid"),
                "submitted": sub_at,
                "status": "queued",
                "started": None,
                "ended": None,
            }
            at.update(cs)  # git_head, git_dirty (+ git_patch): the code this attempt runs
            e.setdefault("attempts", []).append(at)
    elif v == "submit_failed":
        err = sd.get("SUBMIT_ERROR", "")  # the whole group shared the one failed submission
        # submit.sh keeps the FIRST matching stderr line, which for a cap rejection is
        # QOSMaxSubmitJobPerUserLimit / AssocMaxSubmitJobLimit, not the policy sentence — but
        # match that sentence too, since sbatch's wording varies by SLURM version.
        if re.search(r"maxsubmitjob|job submit limit", err, re.I):
            # SLURM's own cap fired although slots said otherwise (YAML max_submit_jobs higher
            # than the real limit, or a race). Entries stay pending and get NO attempt record:
            # one would inflate attempt=<n> and the verbatim retry budgets for a submission
            # SLURM never accepted. The durable trace is the flag + the supervisor's park.
            flags.append(
                (
                    "SUBMITCAP",
                    entries[0],
                    {
                        "batch": entries[0].get("batch"),
                        "reason": "submit_limit",
                        "cap": cap,
                        "live": (qd.get("SUBMIT_LIVE") or "").strip(),
                        "err": err,
                    },
                )
            )
            continue
        for e in entries:
            e.update(status="crashed", error_type="submit_failed")
            e.setdefault("attempts", []).append(
                {
                    "status": "crashed",
                    "error_type": "submit_failed",
                    "submit_error": err,
                    "submitted": sd.get("SUBMITTED_AT") or now,
                    "ended": now,
                }
            )
            flags.append(("CRASHED", e, {"reason": "submit_failed", "submit_error": err}))
    else:  # unrecognized verdict (deployment skew between tick and submit.sh?) — flag rather than guess
        for e in entries:
            flags.append(("CONTRADICTORY", e, {"jobid": "", "check": f"submit verdict={v}"}))

# ---- persist atomically (sole writer; owns last_iteration_at) ----
m["last_iteration_at"] = iso_now()
with open(manifest + ".tmp", "w") as f:
    json.dump(m, f, indent=2)
    f.flush()
    os.fsync(f.fileno())  # same durability as manifest_helper.atomic_write — both writers, one guarantee
os.replace(manifest + ".tmp", manifest)

# ---- summary ----
order = ["pending", "queued", "running", "crashed", "completed", "failed", "escalated", "cancelled"]
counts = {k: 0 for k in order}
for e in exps:
    s = e.get("status", "pending")
    counts[s] = counts.get(s, 0) + 1
line = " ".join(f"{k}={counts[k]}" for k in order)

if flags or drift:
    print(f"TICK attention {line}")
    for n in notes:
        print(f"NOTE={n}")
    if drift:
        print(f"DRIFT={drift[0]} want={drift[1]}")
    for kind, e, info in flags:
        if kind == "CRASHED":
            n = len(e.get("attempts", []))
            extra = f' submit_error="{info["submit_error"]}"' if info.get("submit_error") else ""
            if info.get("excerpt_b64"):
                extra += f" excerpt_b64={info['excerpt_b64']}"
            print(f"CRASHED={e['id']} attempt={n} reason={info['reason']} log={e.get('log') or ''}{extra}")
        elif kind == "CONTRADICTORY":
            print(f'CONTRADICTORY={e["id"]} jobid={info["jobid"]} check="{info["check"]}"')
        elif kind == "QUOTA":
            print(
                f'QUOTA={info["batch"]} over={info["est"]}>rem={info["rem"]} note="{cluster} over budget; needs override-quota"'
            )
        elif kind == "SUBMITCAP":
            print(
                f'SUBMITCAP={info["batch"]} reason={info["reason"]} cap={info["cap"]} live={info["live"]} err="{info["err"]}"'
            )
    sys.exit(10)

# done iff nothing non-terminal remains; a lingering crashed keeps the sweep alive (re-flagged above).
# A NOTE (transient inspect/quota timeout) only co-occurs with a non-terminal entry, so it never
# rides a `done` line — it always pairs with `ok`, telling the caller to re-check soon.
done = counts["pending"] + counts["queued"] + counts["running"] + counts["crashed"] == 0
print(f"TICK {'done' if done else 'ok'} {line}")
for n in notes:
    print(f"NOTE={n}")
