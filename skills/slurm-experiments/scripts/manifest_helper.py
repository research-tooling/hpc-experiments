#!/usr/bin/env python3
"""Bounded, lock-safe manifest edits for the slurm-experiments skill (cluster-side).

Ships in the per-sweep runner bundle next to slurm_tick.py. The laptop supervisor and
the agent invoke it over ssh instead of heredoc-ing ad-hoc python — every remote
manifest mutation outside slurm_tick.py goes through these six verbs:

    requeue-verbatim --manifest M --id E --reason node_fail|preempted
        Resubmit-as-is for the two crash classes whose Tier-1 rule is "resubmit
        unchanged" (resources/crash.md): status crashed -> pending, same sbatch.
        Budgets enforced HERE (preempted <= 3, node_fail <= 1). The 2nd node_fail is
        refused (class_budget_exhausted_needs_exclude); the supervisor then stages the
        --exclude attempt itself (rx/triage.py action slurm_exclude_node) and lands it
        via `reset`. Appends fix_log.json.
        Refuses both classes in a `preemptible: true` sweep (slurm_owns_requeue):
        SLURM requeues there itself.
    reset    --manifest M --id E --sbatch PATH --error-type T --fix "DESC"
        Agent Tier-1 fix landing: point the entry at a freshly pushed
        __attempt<N+1>.sh, status -> pending, append fix_log.json. Refuses an
        --array sbatch for an entry with no slurm_array_taskid, and an sbatch whose
        requeue directive disagrees with manifest `preemptible`. In a preemptible sweep
        also refuses an entry whose `command` lacks --resume_checkpoint_minutes with a
        value >= 0 (resume_flag_missing).
    adopt    --manifest M --id E --jobid J [--array-jobid A] [--taskid T]
        submit_timeout reconciliation: the job DID reach the queue (agent verified
        via squeue) — record the ids, status -> queued, open a new attempt.
    cancel   --manifest M --jobid J
        Close a still-PENDING array element that cancel.sh just scancel'd, keyed by
        jobid (`<array>_<task>`, or a plain jobid for a non-array entry) rather than
        by id. A pending element never gets a sacct row, so this is the only place it
        can be finalized: status -> cancelled, open attempt closed with
        error_type=cancelled_before_start. Refuses anything not `queued` (a RUNNING
        job is finalized by sacct's CANCELLED). No fix_log entry — a cancel is not a fix.
    escalate --manifest M --id E [--note "..."] [--expect-status S]
    fail     --manifest M --id E [--note "..."] [--expect-status S]
        Operator status edit: status -> escalated|failed, the note kept on the entry.
        Appends a fix_log.json line (tier "edit", error_type fail|escalate) — a status
        edit is a decision worth a trace, but not a retry. With --expect-status the
        edit lands only while the entry's status is still S, checked under the lock
        (refused `status is X, not S` otherwise): `rx.py stop --close-out` decides
        from one read and must not overwrite a status that moved since.

In a preemptible sweep, escalate/fail/reset refuse a queued/running entry whose open
attempt has `started` or `restarts` > 0 (live_slurm_job): SLURM may still hold its job,
and only the tick closes that attempt, from sacct. A never-started entry (a
cancelled-before-start element) stays editable.

In every sweep, escalate/fail ask squeue before they edit a queued/running entry, and
refuse while squeue lists its job (live_slurm_job, with JOBID=): edited, the entry turns
terminal while SLURM keeps the job, and a later reset submits a second one. The job is
cancelled first (cancel.sh --jobid). No answer from squeue refuses too (squeue_failed:
transient, the caller runs the edit again). An entry whose job squeue no longer lists
(a cancelled-before-start element) stays editable.

Locking: takes <dirname(manifest)>/tick.lock itself via fcntl (bounded wait), so a
mid-flight tick pass can't clobber the edit. Callers must NOT also wrap this script
in `flock` — a second flock on the same lock file would deadlock against our own.
(The tick invocation keeps its external `flock -w 30 -E 75` wrapper; slurm_tick.py
does not lock internally.)

Run with cwd = the project root when the manifest may hold project-relative paths
(same rule as slurm_tick.py).

stdout: KEY=VALUE lines ending in RESULT=requeued|reset|adopted|ok|refused|error.
exit:   0 verdict printed (incl. refused/error) · 2 usage · 4 manifest unreadable ·
        5 lock timeout (transient — caller retries; do NOT park).
"""

import argparse
import fcntl
import json
import os
import pwd
import re
import subprocess
import sys
import time
from datetime import datetime

VERBATIM_BUDGETS = {"preempted": 3, "node_fail": 1}
LOCK_WAIT_SECS = 30
SQUEUE_SECS = 20  # the one squeue read escalate/fail make under the lock


def iso_now():
    return datetime.now().astimezone().replace(microsecond=0).isoformat()


def verdict(result, **kv):
    for key, value in kv.items():
        print(f"{key.upper()}={value}")
    print(f"RESULT={result}")


def take_lock(lock_path):
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR)
    deadline = time.time() + LOCK_WAIT_SECS
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except BlockingIOError:
            if time.time() >= deadline:
                verdict("error", reason="lock_timeout")
                sys.exit(5)
            time.sleep(0.5)


def atomic_write(path, obj):
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def sbatch_directives(path):
    """The #SBATCH lines sbatch reads (slurm_tick.py's `_sbatch_lines`): only the header, which ends at the
    first line that is neither blank nor a comment, each without an inline ` # ...` comment. Unreadable -> []."""
    try:
        with open(path, errors="replace") as f:
            text = f.read()
    except OSError:
        return []
    lines = []
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            break
        if line.startswith("#SBATCH"):
            lines.append(re.sub(r"\s+#.*", "", line))
    return lines


def sbatch_has_array(path):
    """True when the file carries an `#SBATCH --array`/`-a <spec>` directive; unreadable -> False."""
    return any(re.search(r"(?:^|\s)(?:--array|-a)[=\s]+\S", line) for line in sbatch_directives(path))


def sbatch_has_requeue(path):
    """True when the file carries `#SBATCH --requeue` (never matches `--no-requeue`); unreadable -> False."""
    return any(re.search(r"(?:^|\s)--requeue\b", line) for line in sbatch_directives(path))


# The trainer's checkpoint cadence flag (tyro takes either spelling); slurm_tick.py holds the same regex.
RESUME_FLAG_RX = re.compile(r"(?:^|\s)--resume[-_]checkpoint[-_]minutes(?:=|\s+)(\S+)")


def has_resume_flag(command):
    """True when `command` carries --resume[-_]checkpoint[-_]minutes with a value >= 0 (0 = every eval)."""
    mm = RESUME_FLAG_RX.search(str(command or ""))
    if not mm:
        return False
    try:
        return float(mm.group(1).strip("'\"")) >= 0
    except ValueError:
        return False


def live_slurm_job(entry, attempts):
    """True for a queued/running entry whose open attempt started or was requeued: in a preemptible
    sweep SLURM may still hold that job, so a status edit would stop the tick watching it and a later
    reset would submit a second job onto the same resume/ dir."""
    if entry.get("status") not in ("queued", "running"):
        return False
    at = open_attempt(attempts)
    if at is None:
        return False
    try:
        restarts = int(at.get("restarts") or 0)
    except (TypeError, ValueError):
        restarts = 0
    return bool(at.get("started")) or restarts > 0


def job_handles(entry, attempts):
    """The jobids an entry is tracked by: the newest attempt's ids (slurm_tick.py's `jobid_of`) and the
    entry-level ids `cancel` reads. They agree on any manifest the tick wrote; both count, so a
    disagreement reads as listed rather than gone."""
    out = set()
    newest = attempts[-1] if attempts and isinstance(attempts[-1], dict) else {}
    for src in (newest, entry):
        if src.get("slurm_array_jobid") and src.get("slurm_array_taskid") is not None:
            out.add(f"{src['slurm_array_jobid']}_{src['slurm_array_taskid']}")
        elif src.get("slurm_jobid"):
            out.add(str(src["slurm_jobid"]))
    return out


def squeue_jobids():
    """The ids of this user's jobs that squeue lists, one per array element (`-r` unfolds an array's
    pending range); None when squeue gave no answer (absent, failed, timed out). `-u`, not `-j`: a
    `-j` list errors on a purged id, so it cannot tell "gone" from "controller down" (inspect.sh)."""
    try:
        user = pwd.getpwuid(os.getuid()).pw_name
        proc = subprocess.run(  # PIPE and bytes: capture_output=/text= are 3.7+ (Meluxina runs 3.6)
            ["squeue", "-u", user, "-h", "-r", "-o", "%i"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=SQUEUE_SECS,
        )
    except (OSError, KeyError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    lines = proc.stdout.decode("ascii", "backslashreplace").splitlines()  # as slurm_tick.run()
    return {line.strip() for line in lines if line.strip()}


def match_by_jobid(experiments, jobid):
    """The entry holding `jobid` — `<array>_<task>` matches array jobid + taskid, a plain
    jobid matches slurm_jobid on an entry with no array jobid. None when nothing matches.
    An entry reset onto a single-task sbatch keeps its pre-assigned slurm_array_taskid while
    slurm_tick.py clears slurm_array_jobid, and is tracked as the plain jobid — so the absent
    array jobid, not the taskid, is what makes the plain form match."""
    array_jobid, _, taskid = jobid.partition("_")
    if taskid and not taskid.isdigit():  # e.g. an unexpanded "900_[3-5]" — matches no single entry
        return None
    for e in experiments:
        if taskid:
            if str(e.get("slurm_array_jobid")) == array_jobid and e.get("slurm_array_taskid") == int(taskid):
                return e
        elif str(e.get("slurm_jobid")) == jobid and not e.get("slurm_array_jobid"):
            return e
    return None


def open_attempt(attempts):
    """The last attempt still open (no `ended`), or None."""
    for at in reversed(attempts):
        if not at.get("ended"):
            return at
    return None


def append_fix_log(log_dir, entry):
    path = os.path.join(log_dir, "fix_log.json")
    try:
        with open(path) as f:
            log = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        log = []
    log.append(entry)
    atomic_write(path, log)


def main():
    parser = argparse.ArgumentParser(description="lock-safe slurm-experiments manifest edits")
    sub = parser.add_subparsers(dest="verb")
    sub.required = True  # 3.6-compat: add_subparsers(required=) kwarg is 3.7+ (Meluxina login python 3.6.8)

    def add(name):
        p = sub.add_parser(name)
        p.add_argument("--manifest", required=True)
        p.add_argument("--id", required=True)
        return p

    p = add("requeue-verbatim")
    p.add_argument("--reason", required=True, choices=sorted(VERBATIM_BUDGETS))
    p = add("reset")
    p.add_argument("--sbatch", required=True)
    p.add_argument("--error-type", required=True)
    p.add_argument("--fix", required=True)
    p = add("adopt")
    p.add_argument("--jobid", required=True)
    p.add_argument("--array-jobid", default=None)
    p.add_argument("--taskid", default=None)
    # --fix is an alias: courier paste lines translate `rx.py edit escalate|fail --fix` one to one
    p = add("escalate")
    p.add_argument("--note", "--fix", dest="note", default="")
    p.add_argument("--expect-status", default=None)
    p = add("fail")
    p.add_argument("--note", "--fix", dest="note", default="")
    p.add_argument("--expect-status", default=None)
    p = sub.add_parser("cancel")
    p.add_argument("--manifest", required=True)
    p.add_argument("--jobid", required=True)
    args = parser.parse_args()

    manifest_path = args.manifest
    log_dir = os.path.dirname(os.path.abspath(manifest_path))
    lock_fd = take_lock(os.path.join(log_dir, "tick.lock"))
    _ = lock_fd  # held until process exit

    try:
        manifest = json.load(open(manifest_path))
    except Exception as exc:
        verdict("error", reason=f"manifest_unreadable: {type(exc).__name__}")
        sys.exit(4)

    experiments = manifest.get("experiments", [])
    if args.verb == "cancel":
        entry = match_by_jobid(experiments, args.jobid)
        if entry is None:
            verdict("error", reason=f"no experiment with jobid {args.jobid}")
            return
    else:
        entry = next((e for e in experiments if e.get("id") == args.id), None)
        if entry is None:
            verdict("error", reason=f"no experiment with id {args.id}")
            return
    attempts = entry.get("attempts", [])

    expect = getattr(args, "expect_status", None)
    if expect and entry.get("status") != expect:
        verdict("refused", reason=f"status is {entry.get('status')}, not {expect}")
        return

    preemptible = bool(manifest.get("preemptible"))
    if preemptible and args.verb in ("escalate", "fail", "reset") and live_slurm_job(entry, attempts):
        verdict(
            "refused",
            reason="live_slurm_job",
            detail="SLURM may still hold this job (started or requeued); only the tick closes the attempt, from sacct",
        )
        return

    if args.verb in ("escalate", "fail") and entry.get("status") in ("queued", "running"):
        handles = job_handles(entry, attempts)
        listed = squeue_jobids() if handles else set()
        if listed is None:
            verdict(
                "refused",
                reason="squeue_failed",
                detail="squeue gave no answer, so SLURM may still hold this entry's job; run the edit again",
            )
            return
        live = sorted(handles & listed)
        if live:
            verdict(
                "refused",
                reason="live_slurm_job",
                jobid=",".join(live),
                detail="squeue still lists this job: cancel it first (Cancel Mode, Single job: cancel.sh --jobid); "
                "edited now, a later reset would submit a second job",
            )
            return

    if args.verb == "requeue-verbatim":
        if entry.get("status") != "crashed":
            verdict("refused", reason=f"status is {entry.get('status')}, not crashed")
            return
        if manifest.get("preemptible"):
            # SLURM requeues these itself; a parked one means it did NOT, and a resubmit while the
            # job may still be listed would run a duplicate on the same resume dir — user session.
            verdict("refused", reason="slurm_owns_requeue")
            return
        prior = sum(1 for at in attempts if at.get("error_type") == args.reason)
        cap = VERBATIM_BUDGETS[args.reason]
        if prior > cap:
            reason = "class_budget_exhausted" + ("_needs_exclude" if args.reason == "node_fail" else "")
            verdict("refused", reason=reason, prior=prior, cap=cap)
            return
        entry["status"] = "pending"  # next tick resubmits the SAME sbatch file
        append_fix_log(
            log_dir,
            {
                "experiment_id": args.id,
                "tier": 1,
                "error_type": args.reason,
                "fix": "verbatim resubmit (supervisor auto-requeue)",
                "attempt": len(attempts) + 1,
                "timestamp": iso_now(),
            },
        )
        atomic_write(manifest_path, manifest)
        verdict("requeued", attempt=len(attempts) + 1, prior=prior, cap=cap)

    elif args.verb == "reset":
        if entry.get("status") not in ("crashed", "escalated"):
            verdict("refused", reason=f"status is {entry.get('status')}, not crashed/escalated")
            return
        if not os.path.isfile(args.sbatch):
            verdict("error", reason=f"sbatch file not found from cwd {os.getcwd()}: {args.sbatch}")
            return
        if sbatch_has_array(args.sbatch) and entry.get("slurm_array_taskid") is None:
            # An entry with no taskid would come back from an array submit holding the bare array
            # jobid, which inspect.sh can never match (sacct lists only <id>_<task> rows).
            verdict(
                "refused", reason="array_sbatch_for_single_task_entry", detail="one entry per task; split work is a new sweep"
            )
            return
        if sbatch_has_requeue(args.sbatch) != bool(manifest.get("preemptible")):
            verdict(
                "refused",
                reason="requeue_directive_mismatch",
                detail="the sbatch's --requeue/--no-requeue must match manifest preemptible",
            )
            return
        if preemptible and not has_resume_flag(entry.get("command")):
            verdict(
                "refused",
                reason="resume_flag_missing",
                detail="a preemptible entry's command must carry --resume_checkpoint_minutes with a value >= 0",
            )
            return
        entry["submission_script_path"] = args.sbatch
        entry["status"] = "pending"
        append_fix_log(
            log_dir,
            {
                "experiment_id": args.id,
                "tier": 1,
                "error_type": args.error_type,
                "fix": args.fix,
                "attempt": len(attempts) + 1,
                "timestamp": iso_now(),
            },
        )
        atomic_write(manifest_path, manifest)
        verdict("reset", sbatch=args.sbatch, attempt=len(attempts) + 1)

    elif args.verb == "adopt":
        if entry.get("status") != "crashed":
            verdict("refused", reason=f"status is {entry.get('status')}, not crashed")
            return
        now = iso_now()
        entry["slurm_jobid"] = args.jobid
        # ALWAYS assign (None when --array-jobid absent): adopting by plain jobid must sever a
        # stale array linkage from the prior attempt, else jobid_of() keeps tracking the dead
        # <array>_<taskid> sacct row and finalizes this entry from the wrong job.
        entry["slurm_array_jobid"] = args.array_jobid
        if args.taskid is not None:
            entry["slurm_array_taskid"] = int(args.taskid)
        entry["status"] = "queued"
        attempts.append(
            {
                "slurm_jobid": args.jobid,
                "slurm_array_jobid": args.array_jobid,
                "slurm_array_taskid": entry.get("slurm_array_taskid"),
                "submitted": now,
                "status": "queued",
                "started": None,
                "ended": None,
                "adopted": True,
            }
        )
        entry["attempts"] = attempts
        atomic_write(manifest_path, manifest)
        verdict("adopted", jobid=args.jobid)

    elif args.verb == "cancel":
        if entry.get("status") != "queued":
            verdict("refused", reason=f"status is {entry.get('status')}, not queued")
            return
        now = iso_now()
        entry.update(status="cancelled", finished=now)
        at = open_attempt(attempts)
        if at:
            at.update(
                ended=now,
                status="cancelled",
                error_type="cancelled_before_start",
                exit_code="",
                state_at_close="CANCELLED",
            )
        atomic_write(manifest_path, manifest)
        verdict("ok", status="cancelled", id=entry.get("id"))

    elif args.verb in ("escalate", "fail"):
        entry["status"] = "escalated" if args.verb == "escalate" else "failed"
        if args.note:
            entry["note"] = args.note[:300]
        # A status edit is a durable operator decision, so it leaves a fix_log line like the requeue
        # verbs do (resources/report.md lists these as status edits, error_type fail|escalate, the
        # note as the fix). tier is the string "edit", not a Tier-1 number: no consumer reads tier,
        # and this is not a retry. The retry COUNT comes from attempts[] (triage.retry_verdict), which
        # this line does not touch.
        append_fix_log(
            log_dir,
            {
                "experiment_id": args.id,
                "tier": "edit",
                "error_type": args.verb,
                "fix": args.note or f"{args.verb} via manifest_helper",
                "attempt": len(attempts),
                "timestamp": iso_now(),
            },
        )
        atomic_write(manifest_path, manifest)
        verdict("ok", status=entry["status"])


if __name__ == "__main__":
    main()
