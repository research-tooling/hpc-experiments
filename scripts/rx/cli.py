#!/usr/bin/env python3
"""`rx.py` — the runner stack's one CLI. One flat table of verbs; each verb is one
function that returns the exit code. Nothing here reasons about a sweep — that is the supervisor's and
the backends' job; a verb that reaches a cluster does so through `rx.backends.slurm`, never with a
hand-assembled `ssh` line, so the transport flags have one owner.

Verbs (both backends unless said; `--sweep-dir` defaults to the cwd when it holds a manifest.json or a
pointer.json):
    start [--interval N]                     validate foreground, detach `_run`, wait for its first beat
                                             (headless: only a sweep whose status is `running`)
    _run --sweep-dir D [--interval N]        the detached child (never typed by hand)
    stop [--cancel | --close-out [--no-wait]]
                                             touch supervisor.stop, wait (no supervisor alive: a `running` sweep is
                                             recorded `stopped` here, any other status kept); --cancel (SLURM) also
                                             scancels the active jobs and runs ONE finalizing tick (confirm with the
                                             user FIRST), its last line the CANCEL verdict; --close-out (SLURM, after
                                             --cancel, no supervisor stop) closes the leftover entries and prints one
                                             CLOSEOUT verdict line; refused headless
    resume [--acknowledge-halt] [--interval N]
                                             (headless: only a sweep whose status is `running`)
    status [--json] [--refresh]              --refresh: one observe-only poll (local) / a read-only remote look (SLURM)
    tick [--no-submit] [--force]             (SLURM) ONE remote slurm_tick.py pass, the TICK contract printed verbatim
                                             (refused while a supervisor owns the clock; --force overrides; a
                                             headless check-in may only run --no-submit); --once is accepted and
                                             ignored. A local sweep is refused: only its supervisor advances it
                                             (`start`), and `status --refresh` is one look that launches nothing
    attention                                the open items
    resolve --item KEY                       close one item; `by` comes from the headless marker, never a flag
    owner [--session ID]                     ONE line: ownership, the claim, its name, the responder
    edit … (local)   reset|escalate|fail|drop-gpu|set-command|clear-hold --id E [--fix T] [--gpu N] [--command C]
                     | --set KEY=VALUE | --unset KEY            one manifest edit under tick.lock (replaces v1's flock wrapper);
                                                                 clear-hold and --set/--unset launch_hold or checkin
                                                                 refused headless
                     | wait-memory --id E [--free F] --fix T    hand a crashed entry's wait for GPU memory to the supervisor:
                                                                 it resets the entry once the card has max(20 %, F) free
    edit … (SLURM)   reset --sbatch P [--error-type T] | escalate | fail | adopt --jobid J [--array-jobid A --taskid T]
                     --id E [--fix T]                            the manifest_helper.py verb over ONE burst; fail
                                                                 refused headless
    register …                             (SLURM) create the local mirror dir + pointer.json (records the owner);
                                             a mirror inside a git work tree goes into its info/exclude
    push [--with-manifest]                   (SLURM) rsync the runner bundle + staged sbatch files up
                                             (headless: no --with-manifest; only stage/sbatch/ goes up)
    fetch --what manifest|fixlog|logs|path [--path P]   (SLURM) pull cluster files into the mirror
    report [--closing-quota | --quota-file F] [--save]
                                             (SLURM) the `done` report rendered from a fresh fetch, every number
                                             in, narrative as SLOT lines; --closing-quota runs the one closing
                                             quota.sh read (refused headless), --quota-file F reads a pasted one
                                             ('-' = stdin; courier); --save writes report.md when absent, else
                                             fills only its `not read (…)` budget lines
    remote tail --path P [-n N] | remote squeue | remote throttle [--cap N]
                                             (SLURM) the read-only remote reads a check-in may run; throttle
                                             prints the cap, REPOINT_MAX (the %MAX for a corrected sbatch) and
                                             the ArrayTaskThrottle per array with pending elements (runs no scontrol)
    where [--cluster C] [--gpu-hours N] [--min-vram GB] [--hours H] [--days D] [--tasks N] [--json]
                                             (SLURM) the facts for choosing a cluster, one row per cluster and
                                             grant: GPU, time limit, budget left, grant end, free GPUs, other
                                             users; decides nothing. Budget and live columns need `hpc` on PATH
    transport-check [--sweep-dir D | --cluster C | --ssh-host H [--ssh-port N]] [--ssh-use-agent]
                                             (SLURM) ssh/rsync/tooling probe
    code-sync --local-root L [--ssh-host H [--ssh-port N] [--ssh-use-agent] --remote-root R [--allow-sweep D]]
              [--check-only] [--want HASH]
              | --remote-root R [--allow-sweep D] (--print-probe [--ssh-host H [--ssh-port N]]
                                                   | --local-root L [--want HASH] --parse-probe FILE)
                                             the drift gate: L vs its upstream (push/pull when safe), then R vs L
                                             (one probe burst, `pull --ff-only` when safe); dirt is reported,
                                             never a block; --want pins the hash for a rerun; --print-probe /
                                             --parse-probe = Courier Mode's probe line and its pasted output;
                                             refused headless
    checkin (--now [--report-only] | --enable | --disable | --log)   headless check-ins; --enable/--disable
                                             refused headless
    _checkin --sweep-dir D --stamp S [--before JSON]
                                             the detached check-in child (never typed by hand)
    registry [--prune] [--forget DIR]        this host's rows; --prune drops gone dirs and terminal sweeps;
                                             --forget retires one sweep that will not be resumed
    survey [--json] [--state-dir D]          the cron entry: this host's rows, $0 restarts, alerts
    watchdog-install [--print]               the */15 cron line, installed idempotently
    triage-table [--backend local|slurm]     the Tier-1 table as documentation
    selftest                                 run every gated suite (scripts/rx/tests/run_all.sh), its rc passed through
    measure [--rev REV] [--json]             the stack's mechanism table (scripts/rx/measure.py)
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import time

from rx import (
    backends,
    common,
    outbox,
    paths,
    registry,
    site_defaults,
    supervisor,
    triage,
)
from rx.backends import ManifestUnreadable, local

TICK_USAGE = "usage: rx.py tick --sweep-dir <mirror> [--no-submit] [--force]"
# `rx.py tick` on a local sweep, refused whoever asks (a user session or a headless check-in) and with or
# without --once: a local sweep is advanced only by its supervisor.
LOCAL_TICK_REFUSAL = (
    "rx.py tick: {sweep_dir} is a local sweep, and a local sweep is advanced only by its supervisor. "
    "To run it under a supervisor: `rx.py start --sweep-dir {sweep_dir}`. For one look that launches nothing: "
    "`rx.py status --refresh --sweep-dir {sweep_dir}`. `rx.py tick` is for a SLURM mirror (a folder with pointer.json)."
)

# v1's headless refusals, verbatim: Invariant 14 leaves a check-in neither a submitting
# tick nor the naming of a sweep's owner.
HEADLESS_TICK_REFUSAL = (
    "a headless check-in may only run `tick --no-submit` (never a submitting tick, never "
    "--force) — Invariant 14. Leave submission to the supervisor's next tick and say so in your note."
)
HEADLESS_CODE_SYNC_REFUSAL = (
    "a headless check-in may not run `code-sync` — it pushes commits and pulls into checkouts, and a "
    "check-in never publishes commits or mutates a checkout (Invariant 14). Say in your note what is out of sync."
)
HEADLESS_REGISTER_REFUSAL = (
    "a headless check-in may not set --owner-session — which session owns a sweep is the "
    "user session's to record (Invariant 14). Say in your note what needed registering."
)
HEADLESS_STOP_REFUSAL = (
    "a headless check-in may not stop or cancel a sweep (`stop`, with or without --cancel or --close-out) — stopping the "
    "supervisor and cancelling jobs are user-session decisions (Invariant 14). Say in your note what should be "
    "stopped or cancelled and why; a user session does it."
)
HEADLESS_CLOSING_QUOTA_REFUSAL = (
    "a headless check-in may not run the closing quota read (`report --closing-quota`) — it is an ssh burst outside "
    "Invariant 14's list, and the report's budget lines read \"not read (headless check-in)\" until a user session "
    "fills them. Run `rx.py report` without it and say so in your note."
)
HEADLESS_PUSH_MANIFEST_REFUSAL = (
    "a headless check-in may not push the manifest (`push --with-manifest`) — the approved remote manifest is the "
    "user's to replace. `push` without it sends the runner bundle from the repo and your staged sbatch files only."
)
HEADLESS_REGISTER_VERB_REFUSAL = (
    "a headless check-in may not run `register` — it creates folders and edits git excludes outside the sweep "
    "folder. Say in your note what needed registering."
)
HEADLESS_WATCHDOG_REFUSAL = (
    "a headless check-in may not run `watchdog-install` (only `--print`) — it edits the user's crontab."
)
HEADLESS_OTHER_SWEEP_REFUSAL = "a headless check-in works on its own sweep only: --sweep-dir {given} is not {bound}."
HEADLESS_FAIL_REFUSAL = (
    "a headless check-in may not mark a run failed (`edit fail`) on a SLURM sweep — a user session decides this "
    "(Invariant 14). Escalate it instead and say in your note why it should be failed."
)
HEADLESS_CHECKIN_SWITCH_REFUSAL = (
    "a headless check-in may not switch check-ins on or off (`checkin --enable`/`--disable`, or `edit --set`/`--unset "
    "checkin`) — a user session decides this. Say in your note what should change and why."
)
HEADLESS_FIELD_REFUSAL = (
    "a headless check-in may not `edit --set`/`--unset` {key} — it decides what the supervisor runs, where and on "
    "which GPUs (or whether a stalled run is killed). Say in your note what should change and why."
)
HEADLESS_CLEAR_HOLD_REFUSAL = (
    "a headless check-in may not clear the `launch_hold` latch (`edit clear-hold`, or `--set`/`--unset launch_hold`) "
    "— clearing it is a user-session action (check-in bounds). Leave the item open and say in your note what the "
    "hold is and what clearing it needs."
)


def sweep_dir_of(args) -> str | None:
    """`--sweep-dir`, else the cwd when it is a sweep dir, else None (the verb prints the usage)."""
    if getattr(args, "sweep_dir", None):
        return os.path.abspath(args.sweep_dir)
    cwd = os.getcwd()
    if os.path.isfile(os.path.join(cwd, "manifest.json")) or os.path.isfile(os.path.join(cwd, "pointer.json")):
        return cwd
    return None


def need_sweep_dir(args) -> str:
    sweep_dir = sweep_dir_of(args)
    if sweep_dir is None:
        raise SystemExit("rx.py: --sweep-dir is required (the cwd holds no manifest.json / pointer.json)")
    return sweep_dir


def _slurm():
    """The SLURM backend module — imported at call time so this file's import graph stays flat."""
    from rx.backends import slurm  # noqa: PLC0415 — see docstring

    return slurm


def _load_slurm_sweep(sweep_dir: str):
    """(backend, sw) for a verb that only makes sense on a mirror; a local dir is a usage error."""
    backend = backends.for_dir(sweep_dir)
    if backend.name != "local":
        return backend, backend.load(sweep_dir)
    raise SystemExit(f"rx.py: {sweep_dir} is a local sweep (manifest.json) — this verb is for a SLURM mirror (pointer.json)")


# ---------------------------------------------------------------- verbs


def cmd_start(args) -> int:
    sweep_dir = need_sweep_dir(args)
    rc = supervisor.start(sweep_dir, args.interval)
    if rc == 0:
        try:  # one warning when no survey line is installed; never a reason for a started sweep to fail
            _survey_module().warn_if_no_cron(sweep_dir)
        except (Exception, SystemExit):  # noqa: BLE001 — `_survey_module` REFUSES with SystemExit without rx.survey
            pass
    return rc


def cmd_run(args) -> int:
    return supervisor.run(need_sweep_dir(args), args.interval)


def cmd_stop(args) -> int:
    """Stop the supervisor. `--cancel` (SLURM): the AGENT must have collected explicit user confirmation
    BEFORE this call (cancel.sh convention: scripts never prompt) — scancel the active jobids, then ONE
    finalizing tick with --cancel-pending so the freed slots are not spent on the next wave. Once the scancel burst
    ran it records a `cancel` event (CANCEL_RAN, the close-out's license) and ends in one line: `CANCEL
    finalizing_tick=landed next=…--close-out…` (`slurm.tick_landed`: a TICK ok|attention|done line, exit 0 or 10), else `CANCEL
    finalizing_tick=missing rc=N next=…--cancel… again` and exit 1. `--close-out` is `_close_out`.

    Refused outright under a headless marker, with or without --cancel: a check-in never stops a sweep, and
    on a mirror the scancel runs inside cancel.sh on the cluster, where the check-in guard cannot see it."""
    if supervisor.checkin_caller():
        raise SystemExit(HEADLESS_STOP_REFUSAL)
    sweep_dir = need_sweep_dir(args)
    backend = backends.for_dir(sweep_dir)
    if args.cancel and backend.name == "local":
        raise SystemExit(
            "rx.py stop --cancel is a SLURM verb (scancel); a local sweep's runs are stopped per alternate-modes.md"
        )
    if args.close_out or args.no_wait:
        if args.cancel or not args.close_out:
            raise SystemExit("rx.py stop: --close-out runs on its own, after `stop --cancel`; --no-wait belongs to it")
        if backend.name == "local":
            raise SystemExit("rx.py stop --close-out closes a SLURM cancel; a local sweep has none")
        return _close_out(sweep_dir, backend, args.no_wait)
    rc = supervisor.stop(sweep_dir)
    if not args.cancel:
        if backend.name != "local":
            print("SLURM jobs untouched. `resume` restarts the clock; `stop --cancel` scancels active jobs.")
        return rc
    try:
        sw = backend.load(sweep_dir)
        lines, tick_rc = backend.cancel(sw)
    except ManifestUnreadable as exc:
        print(f"stop: {exc.detail}", file=sys.stderr)
        return 4
    except _slurm().RemoteRefused as exc:
        print(f"stop --cancel: {exc}", file=sys.stderr)
        return 1
    for line in lines:
        print(line)
    landed = _slurm().tick_landed(tick_rc, "\n".join(lines))
    common.event(sweep_dir, "cancel", f"{CANCEL_RAN} finalizing_tick={'landed' if landed else f'missing rc={tick_rc}'}")
    if landed:
        print(f"CANCEL finalizing_tick=landed next=`rx.py stop --sweep-dir {sweep_dir} --close-out` in ~60 s (sacct lag)")
        return rc
    print(
        f"CANCEL finalizing_tick=missing rc={tick_rc} next=`rx.py stop --sweep-dir {sweep_dir} --cancel` again "
        "(idempotent), then the close-out"
    )
    return rc or 1


# The `cancel` event `stop --cancel` records once its scancel burst ran; `stop --close-out` runs only after one,
# and only while no supervisor has started since (a restarted sweep's crashed runs are not a cancel's leftovers).
CANCEL_RAN = "confirmed cancel ran:"
CLOSEOUT_WAIT_SECS = 60  # sacct's lag: a job scancelled less than this long ago may not have its CANCELLED row yet
CLOSEOUT_EXIT = {"clean": 0, "rerun-cancel": 1, "stray-jobs": 1, "wait": 3, "retry": 3}
CLOSEOUT_HINT = {
    "clean": "squeue holds no job of this sweep and every entry is terminal; the rows closed here read "
    "escalated/failed, not cancelled",
    "rerun-cancel": "a job of this sweep is still listed or an entry is still pending: re-run `rx.py stop --cancel` "
    "(the same confirmed cancel; idempotent), then this close-out again",
    "stray-jobs": "the jobs under stray= are listed but belong to no queued/running entry, so `stop --cancel` does not "
    "reach them: cancel them by jobid, then this close-out again",
    "retry": "nothing needs cancelling, but the entries under open= are not terminal yet (a running one waits for "
    "sacct; a refused edit is in its EDIT line): run this close-out again in a minute",
}
STATUS_MOVED_RE = re.compile(r"^status is (\S+), not ")


def _last_cancel(sweep_dir: str) -> tuple[float | None, bool]:
    """(when the last confirmed cancel ran, whether a supervisor started after it) from events.jsonl."""
    at, restarted = None, False
    try:
        with open(os.path.join(sweep_dir, "events.jsonl")) as f:
            for raw in f:
                try:
                    ev = json.loads(raw)
                except ValueError:
                    continue
                if not isinstance(ev, dict):
                    continue
                detail = str(ev.get("detail") or "")
                if ev.get("kind") == "cancel" and detail.startswith(CANCEL_RAN):
                    at, restarted = common._epoch(ev.get("ts")), False
                elif ev.get("kind") == "supervisor" and detail.startswith("started ") and at is not None:
                    restarted = True
    except OSError:
        pass
    return at, restarted


def _ids(ids: list[str], cap: int = 12) -> str:
    return ",".join(ids[:cap]) + (f",+{len(ids) - cap} more" if len(ids) > cap else "")


def _closeout_end(sweep_dir: str, verdict: str, fields: str, hint: str) -> int:
    """Print the CLOSEOUT line (always the last line), record it as a `cancel` event, return its exit code."""
    line = f"CLOSEOUT verdict={verdict}{fields} — {hint}"
    common.event(sweep_dir, "cancel", f"close-out {line[len('CLOSEOUT ') :]}")
    print(line)
    return CLOSEOUT_EXIT[verdict]


def _close_out(sweep_dir: str, backend, no_wait: bool) -> int:
    """`stop --close-out`: Cancel Mode's close-out (alternate-modes.md, Whole sweep step 6) as one command.

    Refused (rc 2, before anything is read remotely) headless (cmd_stop), while a supervisor is alive, and
    unless `stop --cancel` recorded a confirmed cancel with no supervisor started since. Under 60 s after that
    cancel it changes nothing and says how long to wait (`--no-wait` skips the wait). Otherwise ONE no-submit tick
    (its lines printed verbatim), ONE manifest fetch (the mirror's remote_manifest.json), ONE squeue read, in that
    order: a job the fetched manifest names was submitted before squeue was read, so its absence means it is gone.
    From that one picture (`slurm.closeout_plan`): an entry whose job is listed is never edited; a `pending` one
    means the cancel must run again; a `queued` one whose job is gone is escalated "cancelled by user", a `crashed`
    one failed "sweep cancelled", each only while its status is still what was read (`guarded_status_edit`).
    Never scancels. A transport failure (or a busy lock, a failed tick, an unreadable manifest, a failed squeue)
    before the edits changes nothing; one during the edits stops them. Safe to run again: a closed entry is terminal.

    Output: the tick's lines; FETCHED=<path>; LISTED=<squeue line> per job of this sweep; one EDIT line per edit
    (`EDIT escalate|fail id=E by=user applied|skipped|refused jobid=J fix="T" — <helper output>`); last, the
    CLOSEOUT line (CLOSEOUT_HINT). Exit: 0 clean · 1 rerun-cancel / stray-jobs · 3 wait / retry · 2 refused."""
    slurm = _slurm()
    try:
        sw = backend.load(sweep_dir)
    except ManifestUnreadable as exc:
        print(f"stop --close-out: {exc.detail}", file=sys.stderr)
        return 4
    alive, beat = supervisor.supervisor_alive(sweep_dir)
    if alive:
        raise SystemExit(
            f"rx.py stop --close-out: the supervisor (pid {beat['pid']}) is alive and would tick between the reads and "
            "the edits — `rx.py stop --cancel` stops it; run that first"
        )
    at, restarted = _last_cancel(sweep_dir)
    if at is None:
        raise SystemExit(
            "rx.py stop --close-out: no confirmed cancel is recorded for this sweep (`rx.py stop --cancel` records one). "
            "On a sweep that was only stopped it would mark the crashed runs failed — nothing done"
        )
    if restarted:
        raise SystemExit(
            "rx.py stop --close-out: a supervisor started after this sweep's last cancel, so its crashed and queued "
            "entries are no longer that cancel's leftovers — nothing done"
        )
    why = backend.refusal(sw, "stop --close-out")
    if why and not backend.is_courier(sw):  # a courier sweep is closed out by hand like it is ticked by hand
        raise SystemExit(why)
    age = time.time() - at
    if age < CLOSEOUT_WAIT_SECS and not no_wait:
        left = math.ceil(CLOSEOUT_WAIT_SECS - age)
        return _closeout_end(
            sweep_dir,
            "wait",
            f" seconds={left}",
            f"the cancel ran {int(age)}s ago and sacct lags ~{CLOSEOUT_WAIT_SECS}s: nothing done; run this again in "
            f"{left}s (--no-wait skips the wait)",
        )
    print(f"# close-out of the cancel recorded {int(age)}s ago: one no-submit tick, one manifest fetch, one squeue read")

    def retry(reason: str, detail: str) -> int:
        return _closeout_end(sweep_dir, "retry", f" reason={reason}", f"{detail}: nothing was edited; run this again")

    rc, out, err = backend.tick(sw, ["--no-submit"])
    sys.stdout.write(out)
    if rc == 255:
        print(f"TRANSPORT_ERROR={err.strip()[:300]}")
        return retry("transport", "the tick did not reach the cluster")
    if rc == 75:
        print("LOCK_BUSY=another tick holds tick.lock")
        return retry("lock_busy", "another tick held tick.lock")
    if not slurm.tick_landed(rc, out):
        if err.strip():
            sys.stderr.write(err)
        return retry("tick_failed", f"the no-submit tick did not land (rc={rc})")
    try:
        fetched = backend.fetch(sw, "manifest")
    except slurm.RemoteRefused as exc:
        print(f"FETCH_ERROR={str(exc)[:300]}")
        return retry("transport" if exc.transport else "fetch_failed", "the manifest fetch failed")
    print(fetched)
    manifest = common.read_json(os.path.join(sw.dir, "remote_manifest.json"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("experiments"), list):
        return retry("manifest_unreadable", "the fetched manifest is not a sweep manifest")
    rc, out, err = backend.remote(sw, "squeue")
    if rc != 0:
        print(f"{'TRANSPORT_ERROR' if rc == 255 else 'SQUEUE_ERROR'}={err.strip()[:300]}")
        return retry("transport" if rc == 255 else "squeue_failed", f"the squeue read failed (rc={rc})")
    plan = slurm.closeout_plan(manifest, out)
    for line in plan.listed:
        print(f"LISTED={line}")
    status = {str(e.get("id")): e.get("status") for e in manifest["experiments"] if isinstance(e, dict)}
    pending, done, transport = list(plan.pending), {"escalate": [], "fail": []}, False
    for eid, verb, expect, note, jobids in plan.edits:
        if transport:  # the link went down mid-run: the rest wait for the next close-out
            continue
        rc, out, err, result = slurm.guarded_status_edit(sw, verb, eid, note, expect)
        detail = " ".join(out.split()) or err.strip()[-300:] or f"rc={rc}"
        moved = STATUS_MOVED_RE.match(str(result.get("REASON") or ""))
        if rc == 0 and result.get("RESULT") == backend.HELPER_LANDED[verb]:
            word, status[eid] = "applied", "escalated" if verb == "escalate" else "failed"
            done[verb].append(eid)
            notes = _resolve_crashed(sw, eid, "user")
            if notes:
                detail += f" ({'; '.join(notes)})"
        elif rc == 0 and result.get("RESULT") == "refused" and moved:
            word, status[eid] = "skipped", moved.group(1)
            detail = f"status is now {moved.group(1)}, not {expect}: it changed after the read and is left as it is"
            if status[eid] == "pending":
                pending.append(eid)
        else:
            word = "refused"
            if rc == 255:
                transport = True
                detail = f"transport: nothing landed ({err.strip()[:200]})"
            elif rc == 2 and "expect-status" in err:
                detail = (
                    "the cluster's manifest_helper.py predates --expect-status and edited nothing: "
                    f"`rx.py push --sweep-dir {sweep_dir}` brings the current one, then this close-out again"
                )
        line = f'EDIT {verb} id={eid} by=user {word} jobid={jobids} fix="{note}" — {detail}'
        sw.event("edit", line[len("EDIT ") :])
        print(line)
    held = set(plan.held)
    open_ids = [eid for eid, s in status.items() if s not in slurm.TERMINAL_SLURM and eid not in held and eid not in pending]
    if len(plan.listed) > len(plan.stray) or pending:
        verdict = "rerun-cancel"
    elif plan.stray:
        verdict = "stray-jobs"
    elif open_ids:
        verdict = "retry"
    else:
        verdict = "clean"
    fields = (
        (" reason=transport" if transport and verdict == "retry" else "")
        + f" listed={len(plan.listed)} pending={len(pending)} open={_ids(open_ids)} escalated={_ids(done['escalate'])} "
        f"failed={_ids(done['fail'])} stray={_ids(plan.stray)}"
    )
    return _closeout_end(sweep_dir, verdict, fields, CLOSEOUT_HINT[verdict])


def cmd_resume(args) -> int:
    rc = supervisor.resume(need_sweep_dir(args), acknowledge_halt=args.acknowledge_halt, interval=args.interval)
    if rc == 0:
        try:
            _survey_module().warn_if_no_cron(need_sweep_dir(args))
        except (Exception, SystemExit):  # noqa: BLE001 — advisory, as in cmd_start
            pass
    return rc


def cmd_status(args) -> int:
    if args.sweep_dir and not os.path.isdir(args.sweep_dir):  # a mistyped path, not an unreadable manifest
        raise SystemExit(f"rx.py status: no such sweep folder: {args.sweep_dir} (`rx.py registry` lists this host's sweeps)")
    return supervisor.status(need_sweep_dir(args), as_json=args.json, refresh=args.refresh)


def cmd_tick(args) -> int:
    """On a SLURM mirror: v1's remote tick, verbatim (`_tick_slurm`). A local sweep is refused (rc 2,
    LOCAL_TICK_REFUSAL) before its manifest is read or anything is locked, with or without --once and
    headless or not: only its supervisor advances a local sweep. No sweep dir at all: the usage line, rc 2."""
    sweep_dir = sweep_dir_of(args)
    if sweep_dir is None:
        print(TICK_USAGE, file=sys.stderr)
        return 2
    if backends.for_dir(sweep_dir).name == "local":
        raise SystemExit(LOCAL_TICK_REFUSAL.format(sweep_dir=sweep_dir))
    return _tick_slurm(sweep_dir, args)


def _tick_slurm(sweep_dir: str, args) -> int:
    """The remote tick: ONE remote slurm_tick.py pass, the TICK contract printed verbatim, its exit code
    propagated. A headless check-in's only tick is `--no-submit` (supervision.md's post-halt casualty
    pull): a submitting tick spends slots/node-hours on a sweep the breaker halted or the user stopped,
    and `--force` races a live supervisor over the remote manifest (Invariant 14)."""
    if supervisor.checkin_caller() and (not args.no_submit or args.force):
        raise SystemExit(HEADLESS_TICK_REFUSAL)
    backend, sw = _load_slurm_sweep(sweep_dir)
    alive, beat = supervisor.supervisor_alive(sweep_dir)
    if alive and not args.force:
        raise SystemExit(
            f"supervisor (pid {beat['pid']}) owns the clock — a manual tick races its poll loop over the same "
            "remote manifest. `status --refresh` is the read-only look; `tick --force` overrides."
        )
    why = backend.refusal(sw, "tick")
    if why and not backend.is_courier(sw):  # a courier sweep IS ticked by hand; a pointer with no address is not
        raise SystemExit(why)
    extra = ["--no-submit"] if args.no_submit else []
    rc, out, err = backend.tick(sw, extra)
    sys.stdout.write(out)
    if rc == 255:
        print(f"TRANSPORT_ERROR={err.strip()[:300]}")
    elif rc == 75:
        print("LOCK_BUSY=another tick holds tick.lock (supervisor mid-pass?)")
    elif err.strip():
        sys.stderr.write(err)
    return rc


def cmd_attention(args) -> int:
    sweep_dir = need_sweep_dir(args)
    try:
        sw = backends.for_dir(sweep_dir).load(sweep_dir)
    except ManifestUnreadable as exc:
        print(f"attention: {exc.detail}", file=sys.stderr)
        return 4
    items = outbox.open_items(sw)
    if not items:
        print("no open items")
        return 0
    now = time.time()
    print(f"{'id':40} {'category':16} {'kind':5} {'severity':8} {'hands':5} age")
    for item in items:
        created = common._epoch(item.get("created_at"))
        age = "?" if created is None else common.age_text(now - created)
        print(
            f"{str(item.get('id')):40} {str(item.get('category')):16} {str(item.get('kind')):5} "
            f"{str(item.get('severity')):8} {str(item.get('hands')):5} {age}"
        )
        # what the item asks, and where its evidence is: the reader needs no second lookup per item
        print(f"    do: {outbox.item_question(item)}")
        files = [f"item={outbox.item_file(sw, item)}"]
        if item.get("log"):
            files.append(f"log={item['log']}")
        if item.get("err"):
            files.append(f"stderr={item['err']}")
        print(f"    files: {' '.join(files)}")
    return 0


def cmd_resolve(args) -> int:
    """Close one item by hand (`by=user`) or from a run (`by=model` through the marker). An item of a
    TRANSIENT category (transport, submit_cap, contradictory, stalled, launch_hold, code_drift, quota) is refused while it
    is open: the supervisor resolves it itself on the first pass without the condition, and a hand
    resolve while it persists re-parks it as NEW — a fresh alert and a fresh check-in every pass until
    the daily cap is spent (v1's `--resolve` rule, extended to every transient category).

    A `by=model` resolve of the `done` item is refused the same way (rc 3) while `report.md` is absent or
    still carries SLOT lines: the report is written first, then the item is closed. A `by=model` resolve of a
    DESCRIBE_ONLY category (`cancelled`) is refused outright (rc 3): the run describes it, the human closes it.
    So is a `by=model` resolve of an item that names why the sweep stands still (`common.cause_item`: a halt,
    a failing tick, a pass that raised, an unreadable manifest), and of a `crashed` item whose entry still reads
    `crashed`: an edit verb closes such an item with its entry, and a memory wait keeps it open for the pass."""
    sweep_dir = need_sweep_dir(args)
    by = "model" if supervisor.checkin_caller() else "user"  # never a flag: the marker IS the identity
    try:
        sw = backends.for_dir(sweep_dir).load(sweep_dir)
    except ManifestUnreadable as exc:
        print(f"resolve: {exc.detail}", file=sys.stderr)
        return 4
    current = next((i for i in outbox.open_items(sw) if i.get("id") == args.item), None)
    if current is not None and current.get("category") in common.TRANSIENT_CATEGORIES:
        print(
            f"resolve refused: {args.item} is a `{current.get('category')}` item: the supervisor resolves it on the "
            "first clean pass. Resolving it by hand while the condition persists re-parks it as new and re-triggers "
            "a check-in — leave it open.",
            file=sys.stderr,
        )
        return 3
    if by == "model" and current is not None and current.get("category") in common.DESCRIBE_ONLY_CATEGORIES:
        print(
            f"resolve refused: {args.item} is a `{current.get('category')}` item: a check-in describes it, a user "
            "session resolves it — report the count, the delta and the tick line in your note and leave it open.",
            file=sys.stderr,
        )
        return 3
    if by == "model" and current is not None and common.cause_item(current.get("category")):
        print(
            f"resolve refused: {args.item} is a `{current.get('category')}` item: it names why the sweep stands still, "
            "and stays open until a user session has fixed that cause and restarted the sweep — describe it in "
            "your note and leave it open.",
            file=sys.stderr,
        )
        return 3
    if by == "model" and current is not None and current.get("category") == "crashed":
        entry = triage.manifest_entry(sw, current.get("experiment_id"))
        if entry.get("status") == "crashed":
            print(
                f"resolve refused: {args.item} is a `crashed` item and its entry still reads `crashed`: the next pass "
                "would park it again, and a memory wait on it would be lost. `rx.py edit reset|escalate|fail` closes "
                "the item with the entry; after `rx.py edit wait-memory` it stays open and the pass closes it — "
                "leave it open.",
                file=sys.stderr,
            )
            return 3
    try:
        closed = outbox.resolve(sw, args.item, by=by)
    except (outbox.StaleItem, outbox.ReportMissing) as exc:
        print(f"resolve refused: {exc}", file=sys.stderr)
        return 3
    if not closed:
        print(f"resolve: no open item {args.item}", file=sys.stderr)
        return 1
    print(f"resolved {args.item} by={by}")
    return 0


def _terminal_row(row: dict) -> bool:
    """What `registry --prune` drops, the same set the cron rung's `classify` calls terminal: the dir is gone,
    `state.json` says done/stopped, or (local) the manifest is readable and every entry is terminal."""
    if not os.path.isdir(row["dir"]):
        return True
    if supervisor.read_state(row["dir"]).get("sweep_status") in supervisor.TERMINAL_SWEEP:
        return True
    if row.get("backend") == "local":
        manifest = common.read_json(os.path.join(row["dir"], "manifest.json"))
        entries = manifest.get("experiments") if isinstance(manifest, dict) else None
        return isinstance(entries, list) and all((e or {}).get("status", "pending") in common.TERMINAL_LOCAL for e in entries)
    return False


def _forget(sweep_dir: str) -> int:
    """`registry --forget DIR`: retire one sweep that will not be resumed (a halt whose cause cannot be fixed,
    a sweep the user gave up). Only the registry row goes: the survey and the hooks stop reporting the sweep,
    its folder and `sweep_status` stay as the record, and a later `rx.py start` or `resume` registers it again.
    Refused from a headless check-in, for a row another host registered, and while its supervisor is alive."""
    sweep_dir = os.path.abspath(sweep_dir)
    if supervisor.checkin_caller():
        print("refused: a headless check-in may not retire a sweep (`registry --forget`)", file=sys.stderr)
        return 1
    row = next((r for r in registry.rows(include_foreign=True) if r["dir"] == sweep_dir), None)
    if row is None:
        print(f"not registered: {sweep_dir}")
        return 0
    if registry.foreign(sweep_dir, row.get("host")):
        print(f"refused: another host registered this sweep (host={row.get('host')}); run it there", file=sys.stderr)
        return 1
    alive, beat = supervisor.supervisor_alive(sweep_dir)
    if alive:
        print(f"refused: its supervisor is alive (pid={(beat or {}).get('pid')}); `rx.py stop` first", file=sys.stderr)
        return 1
    status = supervisor.read_state(sweep_dir).get("sweep_status")
    registry.remove(sweep_dir)
    if os.path.isdir(sweep_dir):
        common.event(sweep_dir, "registry", f"forgotten by a user session (sweep_status={status} kept)")
    print(
        f"forgot {sweep_dir} (sweep_status={status} kept): the survey and the hooks no longer report it; "
        "`rx.py start` or `resume` registers it again"
    )
    return 0


def cmd_registry(args) -> int:
    if args.forget:
        return _forget(args.forget)
    rows = registry.rows()
    pruned = []
    if args.prune:
        for row in rows:
            if _terminal_row(row):
                registry.remove(row["dir"])
                pruned.append(row["dir"])
        rows = registry.rows()
    if not rows:
        print("no registered sweeps on this host")
    for row in rows:
        print(f"{row['dir']}  backend={row['backend']}  name={row['name']}  registered_at={row['registered_at']}")
    for sweep_dir in pruned:
        print(f"pruned {sweep_dir}")
    return 0


def cmd_owner(args) -> int:
    """ONE line — v1's state-module `--owner` line + `sweep_owner --show` + the check-in state:

        ownership own|foreign|claim claim=<id|none> claim_alive=<yes|no|unknown> name=<name|none>
                  me=<id|none> responder=here|notes|none — <reason>; check-ins on|off

    `responder` is where this sweep's events end up, read in this order: `none` first — nobody, because
    check-ins are off or the cluster is courier-mode and no clock ever runs, and no clock means no note
    to deliver whoever owns the sweep; then `here` — a session gets the notes by name (this one when the
    verdict is `own` and a name is recorded, else the recorded owner, whose name is on the line AND whose
    liveness is a confirmed `yes`); else `notes` — check-ins are on but there is no session to reach, so
    each note is only written to `checkins/` (`rx.py checkin --log` lists them): no name recorded — an
    owning session started without `--name` included — or the owner is not confirmed live, `claim_alive=no`
    and `claim_alive=unknown` alike, since a check-in that cannot find the named session sends nothing.
    The trailing reason is sweep_owner's, verbatim; the run-experiments status check cites the line as printed.
    """
    sweep_dir = need_sweep_dir(args)
    so = registry.sweep_owner
    if so is None:
        print(
            "ownership foreign claim=none claim_alive=unknown name=none me=none responder=none — ownership module unavailable"
        )
        return 1
    owner = so.with_liveness(so.read_owner(sweep_dir))
    me = args.session or so.current_session().get("session_id")
    verdict, reason = so.explain(owner, {"session_id": me})
    alive = {True: "yes", False: "no", None: "unknown"}[owner.get("alive")]
    backend = backends.for_dir(sweep_dir)
    try:
        sw = backend.load(sweep_dir)
        enabled = bool(sw.limits.get("enabled"))
        is_courier = getattr(backend, "is_courier", None)  # local has none: a local sweep is never courier
        courier = bool(callable(is_courier) and is_courier(sw))
    except ManifestUnreadable:
        enabled, courier = False, False
    if not enabled or courier:
        responder = "none"
    elif owner.get("name") and (verdict == "own" or owner.get("alive") is True):
        # A name is what a check-in delivers by (`checkin.DELIVERY["sendmessage" if owner else "none"]`),
        # so `own` without one is `notes` too: an owning session started without --name has no address.
        responder = "here"
    else:
        responder = "notes"
    tail = "courier cluster, no clock" if courier else f"check-ins {'on' if enabled else 'off'}"
    print(
        f"ownership {verdict} claim={owner.get('session_id') or 'none'} claim_alive={alive} "
        f"name={owner.get('name') or 'none'} me={me or 'none'} responder={responder} — {reason}; {tail}"
    )
    return 0


# ------------------------------------------------------------- the SLURM-only verbs (v1's CLI, ported)


def cmd_register(args) -> int:
    """register, v1's verb: the local mirror dir + pointer.json, the registering session recorded as owner."""
    if args.owner_session and supervisor.checkin_caller():
        # Registering names the sweep's owner, and a headless check-in is never anyone's owner: refused
        # loudly rather than silently recording a wrong owner.
        raise SystemExit(HEADLESS_REGISTER_REFUSAL)
    if supervisor.checkin_caller():
        raise SystemExit(HEADLESS_REGISTER_VERB_REFUSAL)
    slurm = _slurm()
    try:
        pointer = slurm.register(
            os.path.abspath(args.sweep_dir),
            args.name,
            args.cluster,
            args.remote_project_root,
            args.remote_log_dir,
            ssh_host=args.ssh_host,
            ssh_port=args.ssh_port,
            local_project_root=args.local_project_root,
            poll_secs=args.poll_secs,
            owner_session=args.owner_session,
            no_checkin=args.no_checkin,
        )
    except slurm.RemoteRefused as exc:
        raise SystemExit(str(exc)) from None
    print(json.dumps({"sweep_dir": os.path.abspath(args.sweep_dir), "pointer": pointer}))
    return 0


def cmd_push(args) -> int:
    backend, sw = _load_slurm_sweep(need_sweep_dir(args))
    headless = supervisor.checkin_caller()
    if headless and args.with_manifest:
        raise SystemExit(HEADLESS_PUSH_MANIFEST_REFUSAL)
    try:
        # A check-in's push sends only stage/sbatch/ (never stage/runner/** or the manifest).
        lines = backend.push(sw, with_manifest=args.with_manifest, **({"sbatch_only": True} if headless else {}))
    except backend.RemoteRefused as exc:
        print(f"push: {exc}", file=sys.stderr)
        return 1
    for line in lines:
        print(line)
    return 0


def cmd_fetch(args) -> int:
    backend, sw = _load_slurm_sweep(need_sweep_dir(args))
    if args.what == "path" and args.path:
        why = backend.remote_path_refusal(sw, args.path, supervisor.checkin_caller(), for_rsync=True)
        if why:
            print(f"fetch: {why}", file=sys.stderr)
            return 1
    try:
        print(backend.fetch(sw, args.what, args.path))
    except backend.RemoteRefused as exc:
        print(f"fetch: {exc}", file=sys.stderr)
        return 1
    return 0


def cmd_report(args) -> int:
    """`rx.py report` (SLURM): the `done` report rendered by `rx/slurm_report.py` from a fresh `fetch` of the
    manifest and the fix log (a courier sweep: the down-synced copies in the mirror), printed to stdout.

    The budget lines need one closing quota.sh read: `--closing-quota` runs it over one burst (a user session's
    act — refused headless; a courier sweep pastes it instead), `--quota-file F` parses a pasted quota.sh output.
    Without either they read "not read (…)". `--save` keeps the one-writer rule: report.md absent -> the whole
    report is written there (`SAVED=`); present -> only its budget lines that still read "not read (…)" are
    replaced, every other line kept byte for byte (`FILLED`), since that file may already carry narrative.

    Exit: 0 printed/saved · 1 a fetch or the quota read failed (its error printed verbatim; nothing written) ·
    3 an entry is still pending/queued/running/crashed · 2 usage or a refusal."""
    if args.closing_quota and args.quota_file:
        raise SystemExit("rx.py report: --closing-quota and --quota-file are two sources for one read; pass one")
    if args.closing_quota and supervisor.checkin_caller():
        raise SystemExit(HEADLESS_CLOSING_QUOTA_REFUSAL)
    from rx import slurm_report  # noqa: PLC0415 — only this verb renders the report

    backend, sw = _load_slurm_sweep(need_sweep_dir(args))
    if args.closing_quota and backend.is_courier(sw):
        raise SystemExit(
            "rx.py report: a courier sweep has no transport for the closing read — hand the user Courier step 5's "
            "quota.sh line and pass its pasted output with --quota-file"
        )
    try:
        manifest, fix_log = backend.report_sources(sw)
    except backend.RemoteRefused as exc:
        print(f"report: {exc}", file=sys.stderr)
        return 1
    waiting = slurm_report.unfinished(manifest)
    if waiting:
        shown = ", ".join(waiting[:10]) + (" …" if len(waiting) > 10 else "")
        print(f"report: not finished — {len(waiting)} entries still pending/queued/running/crashed: {shown}", file=sys.stderr)
        return 3
    if args.closing_quota:
        try:
            closing = backend.closing_quota(sw, manifest)
        except backend.RemoteRefused as exc:
            print(f"report: {exc}", file=sys.stderr)
            return 1
    elif args.quota_file:
        try:
            if args.quota_file == "-":
                text = sys.stdin.read()
            else:
                with open(args.quota_file) as f:
                    text = f.read()
            closing = slurm_report.parse_quota(text, read_at=slurm_report.now())
        except (OSError, ValueError) as exc:
            raise SystemExit(f"rx.py report --quota-file: {exc}") from None
    elif supervisor.checkin_caller():
        closing = slurm_report.HEADLESS_REASON
    else:
        closing = "no closing quota read: `rx.py report --closing-quota`"
    text = slurm_report.render(manifest, fix_log, backend.report_facts(sw, manifest), closing)
    path = sw.path("report.md")
    if not args.save:
        sys.stdout.write(text)
        return 0
    if not os.path.exists(path):
        with open(path + ".tmp", "w") as f:
            f.write(text)
        os.replace(path + ".tmp", path)
        sys.stdout.write(text)
        print(f"SAVED={path}")
        return 0
    with open(path) as f:
        existing = f.read()
    updated, replaced = slurm_report.fill_budget(existing, text)
    if not replaced:
        print(f"UNCHANGED={path} (report.md exists; no `not read (…)` budget line in it that this read fills)")
        return 0
    with open(path + ".tmp", "w") as f:
        f.write(updated)
    os.replace(path + ".tmp", path)
    for _old, new in replaced:
        print(f"FILLED {new}")
    print(f"FILLED={path} lines={len(replaced)}")
    return 0


def cmd_remote(args) -> int:
    """The read-only remote reads a headless check-in may run (Invariant 14); none is refused under the marker.
    `throttle` prints computed lines (`slurm.throttle_lines`): rc 0; 1 refused (courier sweep, a failed remote
    read, squeue failed); 4 the remote manifest is not JSON; 255 TRANSPORT_ERROR= and no numbers; 2 usage."""
    if args.cap is not None and args.what != "throttle":
        print("remote: --cap applies to `remote throttle` only", file=sys.stderr)
        return 2
    if args.cap is not None and args.cap < 1:
        print("remote: --cap must be at least 1 (a %0 throttle means unlimited)", file=sys.stderr)
        return 2
    backend, sw = _load_slurm_sweep(need_sweep_dir(args))
    if args.what == "throttle":
        try:
            rc, lines, err = backend.throttle(sw, args.cap)
        except backend.RemoteRefused as exc:
            print(f"remote throttle: {exc}", file=sys.stderr)
            return 1
        except ManifestUnreadable as exc:
            print(f"remote throttle: {exc.detail}", file=sys.stderr)
            return 4
        if rc == 255:
            print(f"TRANSPORT_ERROR={err.strip()[:300]}")
            return rc
        for line in lines:
            print(line)
        return 0
    if args.what == "tail" and args.path:
        why = backend.remote_path_refusal(sw, args.path, supervisor.checkin_caller())
        if why:
            print(f"remote: {why}", file=sys.stderr)
            return 1
    try:
        rc, out, err = backend.remote(sw, args.what, args.path, args.n)
    except backend.RemoteRefused as exc:
        print(f"remote: {exc}", file=sys.stderr)
        return 1
    sys.stdout.write(out)
    if rc == 255:
        print(f"TRANSPORT_ERROR={err.strip()[:300]}")
    elif err.strip():
        sys.stderr.write(err)
    return rc


def cmd_transport_check(args) -> int:
    slurm = _slurm()
    if args.sweep_dir:
        _backend, sw = _load_slurm_sweep(os.path.abspath(args.sweep_dir))
        pointer = sw.pointer
    else:
        yaml_path = os.path.join(slurm.CLUSTERS_DIR, f"{args.cluster}.yaml") if args.cluster else None
        pointer = {
            "ssh_host": args.ssh_host or (slurm.yaml_scalar(yaml_path, "ssh_host") if yaml_path else ""),
            "ssh_port": args.ssh_port or int((slurm.yaml_scalar(yaml_path, "ssh_port") if yaml_path else "") or 22),
        }
        if not pointer["ssh_host"]:
            raise SystemExit("need --sweep-dir, --cluster (with ssh_host in YAML), or --ssh-host")
    if args.ssh_use_agent:  # an agent-only host: the flag stands in for pointer.json's ssh_use_agent
        pointer = {**pointer, "ssh_use_agent": True}
    rc, lines = slurm.transport_check(pointer, args.cluster)
    for line in lines:
        print(line)
    return rc


def cmd_where(args) -> int:
    """The table for choosing a cluster (scripts/rx/where.py). Reads the cluster files and, when `hpc` is on
    PATH, its stored snapshot; sends no ssh of its own. Exit 0, or 2 for a `--cluster` nobody knows."""
    from rx import where  # noqa: PLC0415 — it imports the SLURM backend, like `_slurm()`

    rc, text = where.run(args)
    print(text, file=sys.stderr if rc else sys.stdout)
    return rc


def cmd_code_sync(args) -> int:
    """The drift gate (scripts/rx/codesync.py): KEY=VALUE lines, exit 0 pass/synced · 1 blocked · 255 transport.
    Refused outright under a headless marker, `--check-only` included (Invariant 14)."""
    if supervisor.checkin_caller():
        raise SystemExit(HEADLESS_CODE_SYNC_REFUSAL)
    from rx import codesync  # noqa: PLC0415 — only this verb needs it

    if args.ssh_port and not args.ssh_host and not args.print_probe:
        raise SystemExit("rx.py code-sync: --ssh-port needs --ssh-host")
    if args.ssh_use_agent and not args.ssh_host:
        raise SystemExit("rx.py code-sync: --ssh-use-agent needs --ssh-host")
    if args.print_probe:
        if not args.remote_root:
            raise SystemExit("rx.py code-sync: --print-probe needs --remote-root")
        if args.parse_probe or args.want or args.check_only:
            raise SystemExit(
                "rx.py code-sync: --print-probe only prints the probe line (no --parse-probe/--want/--check-only)"
            )
        print(codesync.probe_line(args.remote_root, args.allow_sweep, args.ssh_host, args.ssh_port))
        return 0
    if not args.local_root:
        raise SystemExit("rx.py code-sync: --local-root is required (except with --print-probe)")
    pointer = None
    probe_text = None
    if args.parse_probe:
        if not args.remote_root:
            raise SystemExit("rx.py code-sync: --parse-probe needs --remote-root (the R the probe ran in)")
        if args.ssh_host:
            raise SystemExit("rx.py code-sync: --parse-probe reads R from the pasted output, so no --ssh-host")
        try:
            if args.parse_probe == "-":
                probe_text = sys.stdin.read()
            else:
                with open(args.parse_probe, encoding="utf-8", errors="replace") as f:
                    probe_text = f.read()
        except OSError as exc:
            raise SystemExit(f"rx.py code-sync: --parse-probe: {exc}") from None
    elif args.ssh_host:
        if not args.remote_root:
            raise SystemExit("rx.py code-sync: --ssh-host needs --remote-root")
        pointer = {"ssh_host": args.ssh_host, "ssh_port": args.ssh_port or 22}
        if args.ssh_use_agent:
            pointer["ssh_use_agent"] = True
    elif args.remote_root or args.allow_sweep:
        raise SystemExit("rx.py code-sync: --remote-root/--allow-sweep need --ssh-host (or --print-probe/--parse-probe)")
    rc, lines = codesync.code_sync(
        args.local_root,
        pointer,
        args.remote_root,
        args.check_only,
        args.allow_sweep,
        want=args.want,
        probe_text=probe_text,
    )
    for line in lines:
        print(line)
    return rc


# ---------------------------------------------------------------- check-ins, the cron rung


def _checkin_module():
    """`rx.checkin`, imported at call time: the verbs were registered before the module existed so the CLI
    contract was fixed for the wave that wrote it."""
    try:
        from rx import checkin  # noqa: PLC0415 — see docstring
    except ImportError:
        raise SystemExit("rx.py checkin: scripts/rx/checkin.py is not on disk") from None
    return checkin


def cmd_checkin(args) -> int:
    if (args.enable or args.disable) and supervisor.checkin_caller():
        raise SystemExit(HEADLESS_CHECKIN_SWITCH_REFUSAL)
    return _checkin_module().command(
        need_sweep_dir(args),
        now=args.now,
        report_only=args.report_only,
        enable=args.enable,
        disable=args.disable,
        log=args.log,
    )


def cmd_checkin_run(args) -> int:
    return _checkin_module().run(need_sweep_dir(args), args.stamp, json.loads(args.before) if args.before else None)


def _survey_module():
    """`rx.survey`, imported at call time (the same seam as `_checkin_module`)."""
    try:
        from rx import survey  # noqa: PLC0415 — see docstring
    except ImportError:
        raise SystemExit("rx.py survey: scripts/rx/survey.py is not on disk") from None
    return survey


def cmd_survey(args) -> int:
    return _survey_module().command(args)


def cmd_watchdog_install(args) -> int:
    if supervisor.checkin_caller() and not args.print:
        raise SystemExit(HEADLESS_WATCHDOG_REFUSAL)
    return _survey_module().install(print_only=args.print)


# ---------------------------------------------------------------- edit

# `rx.py edit`'s verbs -> the backend's closed action list (local.ACTIONS). `fail` and `clear-hold` are
# user-session verbs: `_edit_slurm` refuses `edit … fail` headless on a mirror, and the check-in guard
# denies it too (the local skill lets a local check-in mark a run failed), and `cmd_edit` refuses
# `clear-hold` headless on a local sweep.
# `wait-memory` is no `apply` action: it writes no manifest, it hands the crash item to the pass
# (`local.request_memory_wait`), and it is allowed headless.
EDIT_ACTIONS = {
    "reset": "reset",
    "escalate": "escalate",
    "fail": "fail",
    "drop-gpu": "drop_gpu",
    "set-command": "set_command",
    "clear-hold": "clear_hold",
    "wait-memory": "wait_memory",
}
LOCAL_EDIT_VERBS = "reset|escalate|fail|drop-gpu|set-command|clear-hold|wait-memory"
# On a mirror the verbs are manifest_helper.py's (the remote manifest's only editor outside the tick).
SLURM_EDIT_ACTIONS = ("reset", "escalate", "fail", "adopt")
# Top-level keys `--set/--unset` may not touch: the entries have their own verbs, and the claim has
# its sole writer (`sweep_owner.py --claim`; every `owner_*` key).
EDIT_PROTECTED = ("experiments",)
# The local manifest's launch-hold latch (`local._hold`); a headless `--set`/`--unset` of it is refused.
HOLD_KEY = "launch_hold"
# The manifest's check-in block; a headless `--set`/`--unset` of it is refused like `checkin --enable/--disable`.
CHECKIN_KEY = "checkin"
# Top-level manifest fields a headless `--set`/`--unset` is refused for: they steer the supervisor's launches.
HEADLESS_PROTECTED_FIELDS = ("stall_autokill", "env", "project_root", "gpus", "max_per_gpu")


def _resolve_crashed(sw, experiment_id, by: str) -> list[str]:
    """An explicit edit on entry E IS the resolution of every open `crashed-E-*` item, `by` the same
    marker the edit carries. A run closing an item it was never handed is refused by the outbox
    (StaleItem); the refusal is reported beside the edit, which stands."""
    notes = []
    for item in outbox.open_items(sw):
        if item.get("category") != "crashed" or str(item.get("experiment_id")) != str(experiment_id):
            continue
        try:
            if outbox.resolve(sw, item["id"], by=by):
                notes.append(f"resolved {item['id']} by={by}")
        except outbox.StaleItem as exc:
            notes.append(f"{item['id']} not resolved: {exc}")
    return notes


def _edit_field(sw, by: str, set_expr, unset_key) -> int:
    """`--set KEY=VALUE` (a value that parses as JSON is stored parsed, else as the string) or `--unset
    KEY` on the manifest's top level, under tick.lock. No fix_log line: a fix is recorded by the entry
    verb that relaunches the entry (`reset --fix …`), and a top-level knob is not an entry's fix."""
    if set_expr:
        key, sep, raw = set_expr.partition("=")
        if not sep or not key:
            raise SystemExit("rx.py edit --set: KEY=VALUE")
        try:
            value = json.loads(raw)
        except ValueError:
            value = raw
        verb, shown = "set", f"{key}={json.dumps(value)}"
    else:
        key, value, verb, shown = unset_key, None, "unset", unset_key
    if key in EDIT_PROTECTED or key.startswith("owner_"):
        print(
            f"EDIT {verb} id=- by={by} refused {key} is not editable here (entries have their own verbs; the claim is sweep_owner.py's)"
        )
        return 3

    def landed(m) -> bool:
        return (key in m and m[key] == value) if set_expr else key not in m

    def mutate(m):
        if landed(m):
            raise local.EditLanded("already so")
        if set_expr:
            m[key] = value
        else:
            m.pop(key, None)

    try:
        local.edit_manifest(sw, mutate)
        word = "applied"
    except local.EditLanded:
        word = "landed"
    except common.LockBusy:
        if landed(local.read_manifest(sw.manifest)):
            word = "landed"
        else:
            print(
                f"EDIT {verb} id=- by={by} refused tick.lock held for more than {local.edit_deadline()}s and the "
                "manifest did not move — a pass is running, try again",
                file=sys.stderr,
            )
            return 5
    line = f"EDIT {verb} id=- by={by} {word} {shown}"
    sw.event("edit", line[len("EDIT ") :])
    print(line)
    return 0


def _edit_slurm(backend, sw, args, by: str, resolver: str) -> int:
    """`rx.py edit` on a mirror: the manifest_helper.py verb over ONE burst (Invariant 4 — never a
    hand-written remote manifest), the same EDIT line and exit codes as the local verb. `landed` is the
    helper's own grammar: `RESULT=refused` naming the target status means the state is already in.
    The helper appends the remote fix_log.json itself, so no local fix line is written."""
    if args.set or args.unset:
        raise SystemExit(
            "rx.py edit: --set/--unset edit a local manifest's top level; a SLURM sweep's manifest lives on the cluster"
        )
    if not args.action:
        raise SystemExit("rx.py edit: an action (reset|escalate|fail|adopt) is required on a SLURM sweep")
    if args.action not in SLURM_EDIT_ACTIONS:
        raise SystemExit(f"rx.py edit {args.action}: a local-only edit; a SLURM sweep takes reset|escalate|fail|adopt")
    if args.action == "fail" and supervisor.checkin_caller():
        raise SystemExit(HEADLESS_FAIL_REFUSAL)
    if not args.id:
        raise SystemExit(f"rx.py edit {args.action}: --id is required")
    action = args.action
    if action == "reset":
        if not args.sbatch:
            raise SystemExit(
                "rx.py edit reset: --sbatch <remote sbatch path> is required on a SLURM sweep (manifest_helper.py reset)"
            )
        if supervisor.checkin_caller():
            why = backend.sbatch_reset_refusal(sw, args.id, args.sbatch)
            if why:
                raise SystemExit(f"rx.py edit reset: {why}")
        helper_args = (
            "--id",
            args.id,
            "--sbatch",
            args.sbatch,
            "--error-type",
            args.error_type or "manual",
            "--fix",
            args.fix or "reset via rx.py edit",
        )
        target = "pending"
    elif action == "adopt":
        if not args.jobid:
            raise SystemExit("rx.py edit adopt: --jobid is required")
        helper_args = ("--id", args.id, "--jobid", args.jobid)
        if args.array_jobid:
            helper_args += ("--array-jobid", args.array_jobid)
        if args.taskid is not None:
            helper_args += ("--taskid", str(args.taskid))
        target = "queued"
    else:
        helper_args = ("--id", args.id, "--note", args.fix or f"{action} via rx.py edit")
        target = "escalated" if action == "escalate" else "failed"
    rc, out, err, result = backend.helper_run(sw, action, *helper_args)
    detail = " ".join(out.split()) or (err.strip()[-300:] if err.strip() else f"rc={rc}")
    if rc == 255:
        print(
            f"EDIT {action} id={args.id} by={by} refused transport: nothing landed ({err.strip()[:200]}) — try again",
            file=sys.stderr,
        )
        return 5
    if rc == 5:
        print(
            f"EDIT {action} id={args.id} by={by} refused the remote tick.lock is held past the helper's wait — a tick is running, try again",
            file=sys.stderr,
        )
        return 5
    if rc == 4:
        print(f"edit: the remote manifest is unreadable ({detail})", file=sys.stderr)
        return 4
    if rc == 2:
        raise SystemExit(f"rx.py edit {action}: the helper rejected the arguments ({detail})")
    verdict = result.get("RESULT")
    if rc == 0 and verdict == backend.HELPER_LANDED[action]:
        ok, word = True, "applied"
    elif rc == 0 and verdict == "refused" and f"status is {target}" in str(result.get("REASON") or ""):
        ok, word = True, "landed"
    else:
        ok, word = False, "refused"
    if ok:
        notes = _resolve_crashed(sw, args.id, resolver)
        if notes:
            detail += f" ({'; '.join(notes)})"
    line = f"EDIT {action} id={args.id} by={by} {word} {detail}"
    sw.event("edit", line[len("EDIT ") :])
    print(line)
    return 0 if ok else 3


def _edit_wait_memory(sw, args, by: str) -> int:
    """`rx.py edit wait-memory` (local): hand a crashed entry's wait for GPU memory to the supervisor
    (`local.request_memory_wait`), which resets the entry once the card has room. Allowed headless: it kills
    nothing and launches nothing itself, and the reset it ends in is the pass's, gated on the card. The item
    stays open — the pass closes it with that reset — so nothing is resolved here. Same EDIT line and exit
    codes as the manifest verbs: 0 applied or landed · 3 refused · 5 tick.lock busy and no such wait recorded ·
    2 usage (no --id, no --fix, a --free outside (0, 1])."""
    if not args.id:
        raise SystemExit("rx.py edit wait-memory: --id is required")
    if not args.fix:
        raise SystemExit('rx.py edit wait-memory: --fix "<why>" is required: it is the request\'s fix_log.json line')
    if args.free is not None and not 0 < args.free <= 1:
        raise SystemExit(f"rx.py edit wait-memory: --free is a fraction of the card in (0, 1], got {args.free}")
    try:
        ok, detail = local.request_memory_wait(sw, args.id, args.free, args.fix, by)
        word = "landed" if ok and detail.startswith("already ") else "applied" if ok else "refused"
    except common.LockBusy:
        mine = [i for i in outbox.open_items(sw) if i.get("category") == "crashed" and str(i.get("experiment_id")) == args.id]
        if not any(local.memory_wait_landed(i, args.free) for i in mine):
            print(
                f"EDIT wait_memory id={args.id} by={by} refused tick.lock held for more than {local.edit_deadline()}s "
                "and no such memory wait is recorded — a pass is running, try again",
                file=sys.stderr,
            )
            return 5
        ok, word = True, "landed"
        detail = f"tick.lock held past {local.edit_deadline()}s, but the item already carries this memory wait"
    line = f"EDIT wait_memory id={args.id} by={by} {word} {detail}"
    sw.event("edit", line[len("EDIT ") :])
    print(line)
    return 0 if ok else 3


def cmd_edit(args) -> int:
    """One manifest edit under `tick.lock`, replacing v1's flock heredocs. `by` is the
    marker's, never a flag: `checkin` under RX_LOCAL_CHECKIN/RX_SLURM_CHECKIN, else `user`; the items it
    resolves carry `model`/`user` the same way. Exit: 0 applied or landed · 3 refused · 5 tick.lock held
    past the deadline and the manifest did not move (P17 re-reads first; on a mirror: the burst did not
    connect or the remote lock was busy) · 4 unreadable manifest · 2 usage. `wait-memory` writes no manifest
    (`_edit_wait_memory`) and keeps the same line and exit codes."""
    sweep_dir = need_sweep_dir(args)
    if args.free is not None and args.action != "wait-memory":
        raise SystemExit("rx.py edit: --free belongs to wait-memory")
    by, resolver = ("checkin", "model") if supervisor.checkin_caller() else ("user", "user")
    backend = backends.for_dir(sweep_dir)
    try:
        sw = backend.load(sweep_dir)
    except ManifestUnreadable as exc:
        print(f"edit: {exc.detail}", file=sys.stderr)
        return 4
    if backend.name != "local":
        return _edit_slurm(backend, sw, args, by, resolver)
    # Clearing the launch_hold latch is a user-session action (run-experiments crash.md). A falsy value
    # clears it as well as a missing key (`local._hold`), so any --set/--unset of the key is the same act.
    clears_hold = args.action == "clear-hold" or HOLD_KEY in (args.unset, (args.set or "").partition("=")[0])
    if clears_hold and supervisor.checkin_caller():
        raise SystemExit(HEADLESS_CLEAR_HOLD_REFUSAL)
    if CHECKIN_KEY in (args.unset, (args.set or "").partition("=")[0]) and supervisor.checkin_caller():
        raise SystemExit(HEADLESS_CHECKIN_SWITCH_REFUSAL)
    field_key = args.unset or (args.set or "").partition("=")[0]
    if field_key in HEADLESS_PROTECTED_FIELDS and supervisor.checkin_caller():
        raise SystemExit(HEADLESS_FIELD_REFUSAL.format(key=f"`{field_key}`"))
    if args.set or args.unset:
        if args.action or args.id:
            raise SystemExit("rx.py edit: --set/--unset edit a top-level field and take no action verb or --id")
        return _edit_field(sw, by, args.set, args.unset)
    if not args.action:
        raise SystemExit(f"rx.py edit: an action ({LOCAL_EDIT_VERBS}) or --set/--unset is required")
    if args.action not in EDIT_ACTIONS:
        raise SystemExit(f"rx.py edit {args.action}: a SLURM-only edit; a local sweep takes {LOCAL_EDIT_VERBS}")
    action = EDIT_ACTIONS[args.action]
    if action == "wait_memory":
        return _edit_wait_memory(sw, args, by)
    if action != "clear_hold" and not args.id:
        raise SystemExit(f"rx.py edit {args.action}: --id is required")
    if action == "drop_gpu" and args.gpu is None:
        raise SystemExit("rx.py edit drop-gpu: --gpu is required")
    if action == "set_command" and not args.command:
        raise SystemExit("rx.py edit set-command: --command is required")
    given = (("experiment_id", args.id), ("fix", args.fix), ("gpu", args.gpu), ("command", args.command))
    plan = triage.Plan(decision="act", action=action, params={k: v for k, v in given if v is not None}, cost="free")
    shown_id = args.id or "-"
    try:
        ok, detail = local.apply(sw, plan, by=by)
        word = "landed" if ok and detail.startswith("already ") else "applied" if ok else "refused"
    except common.LockBusy:
        if local.plan_landed(local.read_manifest(sw.manifest), plan):
            ok, word = True, "landed"
            detail = f"tick.lock held past {local.edit_deadline()}s, but the edit is in the manifest"
        else:
            print(
                f"EDIT {action} id={shown_id} by={by} refused tick.lock held for more than {local.edit_deadline()}s "
                "and the manifest did not move — a pass is running, try again",
                file=sys.stderr,
            )
            return 5
    if ok and args.id:
        notes = _resolve_crashed(sw, args.id, resolver)
        if notes:
            detail += f" ({'; '.join(notes)})"
    line = f"EDIT {action} id={shown_id} by={by} {word} {detail}"
    sw.event("edit", line[len("EDIT ") :])
    print(line)
    return 0 if ok else 3


def cmd_triage_table(args) -> int:
    names = [args.backend] if args.backend else ["local", "slurm"]
    print("\n\n".join(triage.table(name) for name in names))
    return 0


# ---------------------------------------------------------------- the two developer verbs

# `scripts/rx/tests/run_all.sh` — the gate every wave runs, reached by path so the verb works from any cwd.
RUN_ALL_SH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests", "run_all.sh")


def cmd_selftest(args) -> int:
    """Run the whole gate and hand back its exit code — six suite lines, rc 0 only when all six pass.

    A subprocess rather than `os.exec*`: the output streams to the terminal either way, and this way a
    caller inside a live process (a test, a session that wants the rc) is not replaced by the suite.
    """
    return subprocess.run(["bash", RUN_ALL_SH]).returncode


def cmd_measure(args) -> int:
    """The static mechanism table. Imported, not shelled out: `measure.main(argv)` is the same entry the
    script's `__main__` uses, so the verb and `python3 scripts/rx/measure.py` cannot drift apart."""
    # Imported on use: it walks the whole tree, and no other verb needs it. A distribution may ship
    # without the file; only the module's own absence is reported that way, never a failing import
    # inside it.
    try:
        measure = importlib.import_module("rx.measure")
    except ModuleNotFoundError as exc:
        if exc.name != "rx.measure":
            raise
        print("rx measure: the measure verb is not included in this distribution", file=sys.stderr)
        return 2

    argv = []
    if args.rev:
        argv += ["--rev", args.rev]
    if args.json:
        argv.append("--json")
    return measure.main(argv)


VERBS = {
    "start": cmd_start,
    "_run": cmd_run,
    "stop": cmd_stop,
    "resume": cmd_resume,
    "status": cmd_status,
    "tick": cmd_tick,
    "attention": cmd_attention,
    "resolve": cmd_resolve,
    "owner": cmd_owner,
    "registry": cmd_registry,
    "checkin": cmd_checkin,
    "_checkin": cmd_checkin_run,
    "edit": cmd_edit,
    "register": cmd_register,
    "push": cmd_push,
    "fetch": cmd_fetch,
    "report": cmd_report,
    "remote": cmd_remote,
    "where": cmd_where,
    "transport-check": cmd_transport_check,
    "code-sync": cmd_code_sync,
    "triage-table": cmd_triage_table,
    "survey": cmd_survey,
    "watchdog-install": cmd_watchdog_install,
    "selftest": cmd_selftest,
    "measure": cmd_measure,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rx.py", description="runner stack v2: one supervisor, two backends, durable residue"
    )
    sub = parser.add_subparsers(dest="verb", metavar="verb")

    def with_dir(name: str, **kw):
        p = sub.add_parser(name, **kw)
        p.add_argument("--sweep-dir", help="sweep dir (default: the cwd when it holds a manifest.json / pointer.json)")
        return p

    interval_help = "seconds between passes (default: 60 locally, the pointer's poll_secs on a SLURM mirror)"
    p = with_dir("start", help="start the supervisor (detached)")
    p.add_argument("--interval", type=float, default=None, help=interval_help)
    p = with_dir("_run")  # no help entry: hidden from the verb list, never typed by hand
    p.add_argument("--interval", type=float, default=None)
    p = with_dir("stop", help="stop the supervisor (running experiments / SLURM jobs untouched)")
    p.add_argument(
        "--cancel",
        action="store_true",
        help="SLURM: also scancel active jobids (confirm with the user FIRST) + one finalizing tick",
    )
    p.add_argument(
        "--close-out",
        action="store_true",
        help="SLURM, after `stop --cancel`: one no-submit tick, manifest fetch and squeue read, then escalate the "
        "queued and fail the crashed entries whose job is gone; ends in one CLOSEOUT verdict line (no supervisor stop)",
    )
    p.add_argument("--no-wait", action="store_true", help="--close-out: skip the 60 s wait for sacct after the cancel")
    p = with_dir("resume", help="restart a stopped/crashed/done supervisor; a halted one needs --acknowledge-halt")
    p.add_argument("--acknowledge-halt", action="store_true")
    p.add_argument("--interval", type=float, default=None, help=interval_help)
    p = with_dir("status", help="state, heartbeat, last tick line, open items, last check-in")
    p.add_argument("--json", action="store_true")
    p.add_argument(
        "--refresh", action="store_true", help="one observe-only poll first (SLURM: a read-only remote manifest look)"
    )
    p = with_dir(
        "tick",
        help="SLURM: one remote slurm_tick.py pass, printed verbatim (a local sweep is refused: its supervisor advances it)",
    )
    p.add_argument("--once", action="store_true", help="accepted and ignored: one pass is the only mode")
    p.add_argument(
        "--no-submit", action="store_true", help="SLURM: inspect/finalize only — submit nothing (still writes the manifest)"
    )
    p.add_argument("--force", action="store_true", help="SLURM: tick even while a supervisor owns the clock")
    with_dir("attention", help="the open items")
    p = with_dir("resolve", help="close one open item")
    p.add_argument("--item", required=True, help="the item key")
    p = with_dir("owner", help="one line: ownership own|foreign|claim, the claim, its name, the responder")
    p.add_argument("--session", default=None, help="ask as this session id (default: this session's)")
    p = sub.add_parser("registry", help="this host's registered sweeps")
    p.add_argument("--prune", action="store_true", help="drop rows whose dir is gone or whose sweep is terminal")
    p.add_argument("--forget", metavar="DIR", help="retire one sweep that will not be resumed: drop its row, keep its folder")
    p = with_dir("checkin", help="headless check-ins: run one now, switch them on/off, or show the log")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--now", action="store_true", help="spawn a run for the open items plus a manual status item")
    mode.add_argument("--enable", action="store_true")
    mode.add_argument("--disable", action="store_true")
    mode.add_argument("--log", action="store_true", help="the last check-in records")
    p.add_argument("--report-only", action="store_true", help="with --now: describe, change nothing")
    p = with_dir("_checkin")  # hidden like _run
    p.add_argument("--stamp", required=True)
    p.add_argument("--before", default=None, help=argparse.SUPPRESS)  # spawn's JSON of the items' prior hand-out
    p = with_dir(
        "edit",
        help="one manifest edit under tick.lock (replaces v1's flock wrapper): an entry verb with --id, or --set/--unset a top-level field; "
        "on a SLURM mirror the manifest_helper.py verb over one burst",
    )
    p.add_argument(
        "action",
        nargs="?",
        choices=sorted(set(EDIT_ACTIONS) | set(SLURM_EDIT_ACTIONS)),
        help="reset (-> pending; with --command sets it too) | escalate | fail | drop-gpu --gpu N | set-command --command C | "
        "clear-hold | wait-memory --fix T [--free F] (the supervisor resets the crashed entry once its GPU has room); "
        "SLURM: reset --sbatch P | escalate | fail | adopt --jobid J",
    )
    p.add_argument("--id", help="the entry (experiment id); every verb but clear-hold needs it")
    p.add_argument("--fix", help="the fix_log.json line's text (SLURM escalate/fail: the --note; wait-memory: why, required)")
    p.add_argument(
        "--free",
        type=float,
        metavar="F",
        help="wait-memory: the fraction of the GPU's memory that must be free before the reset, in (0, 1]; "
        f"the supervisor never waits for less than {triage.MEM_GATE_FREE_FRACTION:g}",
    )
    p.add_argument("--gpu", help="drop-gpu: the GPU to drop from the manifest's `gpus`")
    p.add_argument("--command", help="set-command / reset: the entry's new command")
    field = p.add_mutually_exclusive_group()
    field.add_argument("--set", metavar="KEY=VALUE", help="top-level field; a JSON value is stored parsed, else as a string")
    field.add_argument("--unset", metavar="KEY", help="delete a top-level field")
    p.add_argument(
        "--sbatch", help="SLURM reset: the REMOTE sbatch path the entry is pointed at (manifest_helper.py reset --sbatch)"
    )
    p.add_argument("--error-type", help="SLURM reset: the error class the fix answers (default: manual)")
    p.add_argument("--jobid", help="SLURM adopt: the job that reached the queue (manifest_helper.py adopt --jobid)")
    p.add_argument("--array-jobid", help="SLURM adopt: the array job id, when the job is an array task")
    p.add_argument("--taskid", type=int, default=None, help="SLURM adopt: the array task id")
    p = sub.add_parser(
        "register", help="SLURM: create the local mirror dir + pointer.json, recording this session as the owner"
    )
    p.add_argument("--sweep-dir", required=True, help="the local mirror dir to create")
    p.add_argument("--name", required=True)
    p.add_argument("--cluster", required=True)
    p.add_argument("--ssh-host", default=None, help="default: ssh_host from the cluster YAML")
    p.add_argument("--ssh-port", type=int, default=None)
    p.add_argument("--remote-project-root", required=True)
    p.add_argument("--remote-log-dir", required=True)
    p.add_argument("--local-project-root", default=None)
    p.add_argument("--poll-secs", type=int, default=None)
    p.add_argument(
        "--owner-session",
        default=None,
        help="session id to record as this sweep's owner (default: $CLAUDE_CODE_SESSION_ID; 'none' registers unowned)",
    )
    p.add_argument(
        "--no-checkin",
        action="store_true",
        help=(
            "register with headless check-ins OFF — a deliberate opt-out; they are on by default"
            if site_defaults.CHECKIN_ENABLED
            else "register with headless check-ins OFF, which is already the default here"
        ),
    )
    p = with_dir("push", help="SLURM: rsync the runner bundle + staged sbatch files up")
    p.add_argument(
        "--with-manifest", action="store_true", help="push stage/manifest.json ONCE (renamed .pushed.json afterward)"
    )
    p = with_dir("fetch", help="SLURM: pull manifest / fix_log / *.out logs / an arbitrary path into the mirror")
    p.add_argument("--what", required=True, choices=["manifest", "fixlog", "logs", "path"])
    p.add_argument("--path", default=None, help="remote path for --what path")
    p = with_dir("report", help="SLURM: the done report from a fresh fetch, every number in, narrative as SLOT lines")
    p.add_argument(
        "--closing-quota", action="store_true", help="run the one closing quota.sh read (a user session; refused headless)"
    )
    p.add_argument("--quota-file", metavar="F", help="a pasted quota.sh output instead ('-' = stdin; courier sweeps)")
    p.add_argument(
        "--save",
        action="store_true",
        help="report.md absent: write it; present: fill only its `not read (…)` budget lines, nothing else",
    )
    p = with_dir("remote", help="SLURM: the read-only remote reads a check-in may run")
    p.add_argument(
        "what",
        choices=["tail", "squeue", "throttle"],
        help="tail one remote file, the squeue read `adopt` needs, or the concurrency numbers after a repair "
        "(the cap, the %%MAX for a corrected sbatch, each array's ArrayTaskThrottle)",
    )
    p.add_argument("--path", default=None, help="remote path (required for tail)")
    p.add_argument("-n", type=int, default=80, metavar="N", help="tail: how many lines (default 80)")
    p.add_argument(
        "--cap", type=int, default=None, metavar="N", help="throttle: the approved cap, instead of the sbatch files' %%MAX"
    )
    p = sub.add_parser(
        "where",
        help="SLURM: the facts for choosing a cluster, one row per cluster and grant (budget and live columns need `hpc`)",
    )
    p.add_argument("--cluster", default=None, help="only this cluster's rows (its name here or in `hpc`)")
    p.add_argument("--gpu-hours", type=float, default=None, metavar="N", help="the sweep's worst-case total, for SWEEP")
    p.add_argument("--min-vram", type=float, default=None, metavar="GB", help="mark clusters with no GPU this large")
    p.add_argument("--hours", type=float, default=None, metavar="H", help="mark clusters whose time limit is below one task")
    p.add_argument("--days", type=float, default=None, metavar="D", help="mark grants that end before the sweep may finish")
    p.add_argument(
        "--tasks", type=float, default=None, metavar="N", help="mark clusters whose submit cap is below the task count"
    )
    p.add_argument("--json", action="store_true", help="the rows as JSON")
    p = sub.add_parser("transport-check", help="SLURM: non-interactive ssh + exit-code propagation + rsync + remote tooling")
    p.add_argument("--sweep-dir", default=None)
    p.add_argument("--cluster", default=None)
    p.add_argument("--ssh-host", default=None)
    p.add_argument("--ssh-port", type=int, default=None)
    p.add_argument(
        "--ssh-use-agent",
        action="store_true",
        help="the host authenticates only through an ssh-agent key (as pointer.json's ssh_use_agent: true)",
    )
    p = sub.add_parser(
        "code-sync",
        help="the drift gate: L vs its upstream, then the cluster checkout R vs L; pushes and `pull --ff-only`s when safe",
    )
    p.add_argument("--local-root", default=None, help="the local checkout L (required except with --print-probe)")
    p.add_argument("--ssh-host", default=None, help="the cluster's ssh alias (omit for the local half only)")
    p.add_argument("--ssh-port", type=int, default=None)
    p.add_argument(
        "--ssh-use-agent",
        action="store_true",
        help="the host authenticates only through an ssh-agent key (pointer ssh_use_agent: keep the agent enabled)",
    )
    p.add_argument(
        "--remote-root", default=None, help="the cluster checkout R (with --ssh-host, --print-probe or --parse-probe)"
    )
    p.add_argument(
        "--allow-sweep",
        default=None,
        metavar="REMOTE_LOG_DIR",
        help="a non-preemptible sweep's own log dir (Invariant 15's exception): its squeue jobs do not count as in use",
    )
    p.add_argument("--check-only", action="store_true", help="report only: no push, no pull, anywhere")
    p.add_argument(
        "--want",
        default=None,
        metavar="HASH",
        help="rerun pin: pass only when the code that runs (R's HEAD, else L's) is this commit (prefix); implies --check-only",
    )
    p.add_argument(
        "--print-probe",
        action="store_true",
        help="print the read-only probe as one `ssh <host> '...'` line (bash and fish alike) and exit",
    )
    p.add_argument(
        "--parse-probe",
        default=None,
        metavar="FILE",
        help="the pasted output of --print-probe's line ('-' = stdin): the verdict in check-only mode, R read from it",
    )
    p = sub.add_parser(
        "survey", help="the cron entry: walk this host's rows, restart dead supervisors without a model run, alert on the rest"
    )
    p.add_argument("--json", action="store_true")
    p.add_argument("--state-dir", help="the state dir (default: RX_STATE_DIR, else " + paths.display(paths.STATE_DIR) + ")")
    p = sub.add_parser("watchdog-install", help="install the */15 survey cron line idempotently")
    p.add_argument("--print", action="store_true", help="print the line instead of installing it")
    p = sub.add_parser("triage-table", help="the Tier-1 triage table as documentation (reason, detection, fix)")
    p.add_argument("--backend", choices=["local", "slurm"], help="one table (default: both)")
    sub.add_parser("selftest", help="run every gated suite (scripts/rx/tests/run_all.sh) and pass its exit code back")
    # A distribution may ship without measure.py: the verb then stays parseable (it prints why) but is not listed.
    try:
        has_measure = importlib.util.find_spec("rx.measure") is not None
    except (ImportError, ValueError):
        has_measure = False
    p = sub.add_parser("measure", help="the stack's static mechanism table (scripts/rx/measure.py)")
    if not has_measure:  # parseable, but absent from `--help`'s verb list
        sub._choices_actions = [a for a in sub._choices_actions if a.dest != "measure"]
    p.add_argument("--rev", help="git revision to read through `git show` (default: the working tree)")
    p.add_argument("--json", action="store_true", help="emit the raw result as JSON")
    return parser


def main(argv) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.verb:
        parser.print_help()
        return 2
    try:
        bound = supervisor.caller_binding()
        if bound:
            given = getattr(args, "sweep_dir", None) or sweep_dir_of(args)
            if given and os.path.realpath(given) != bound:
                raise SystemExit(HEADLESS_OTHER_SWEEP_REFUSAL.format(given=given, bound=bound))
        return VERBS[args.verb](args)
    except SystemExit as exc:  # a verb's own refusal text, printed once, as an exit code
        if isinstance(exc.code, str):
            print(exc.code, file=sys.stderr)
            return 2
        return int(exc.code or 0)
