#!/usr/bin/env python3
"""The triage table and the planner: v1's script rung, ported verbatim, over outbox items.

WHY this file exists: in v1 the triage ran in a second process (the probe)
a minute after the tick that already knew the facts, re-deriving them from `tick_daemon.last` and
a hold ledger of its own (`hold.json`). Here the SAME table and the SAME planner run inside the
supervisor's pass, over the item that pass just parked, so a scriptable crash is fixed and
relaunched in the pass that saw it and every judgment call is parked as an item with its guard
question spelled out. The hold ledger is gone: the item's own `triage` record dates a hold.

Nothing here writes. `plan` reads the log tail, the manifest entry, the fix log and (for a
memory-gated reset) the card, and returns a `Plan`. The backend's `apply` is the only writer and
the supervisor the only caller of both. The tables are DATA — crash.md's Tier-1 Detection columns,
literal — and `table()` prints them as the documentation crash.md used to carry.

Ported with v1's names and bodies (its probe at `v1-final`): RESIDUE_KINDS (minus R5 — delivery
belongs to the wrapper), MEM_GATE_FREE_FRACTION, DETERMINISTIC_CLASSES, MAX_TIER1_RETRIES,
TRIAGE_LOCAL, TRIAGE_SLURM, ACTIONS_LOCAL, ACTIONS_SLURM, classify, log_tail,
read_fix_log, entry_attempts, retry_verdict, free_vram_fraction, tyro_bool_fix, MEM_RE, bump_mem,
failing_node, submitted_sbatch, exclude_node, plan_item, _escalate_plan, _scriptable_plan. A line
whose body differs from v1 carries a `v2:` comment saying why.
"""

from __future__ import annotations

import dataclasses
import os
import re
import shlex
import subprocess
import time

from rx import common, paths, slurm_report

# The residue kinds — the whole of what a model rung is asked to do. The wrapper's prompt names
# these letters and nothing else. (v1's R5, delivery, is the wrapper's own step in v2.)
RESIDUE_KINDS = {
    "R1": "unpatterned traceback: root-cause it yourself (at most one per run, no agent), write diagnosis_<id>.md, leave it escalated",
    "R2": "guarded branch: evaluate the guard this row names, then apply the fix or escalate",
    "R3": "done report: fill the skeleton's named narrative slots, or write the report the item names",
    "R4": "novel failure: describe what happened — never invent a fix",
}

# A card with less than this free is "saturated" for the memory-gated reset — the same fraction
# crash.md's memory gate now names, since nothing records a run's peak to compare against. It errs
# toward HOLDING, which costs a delay, where relaunching into a full card costs a retry. A card
# nothing can READ (no nvidia-smi, or it failed) reads as saturated for the same reason.
MEM_GATE_FREE_FRACTION = 0.2

# Deterministic failure classes: a recurrence AFTER a recorded fix means the fix was wrong, so the
# next step is escalation, not a fourth spelling (crash.md, Safety rails).
DETERMINISTIC_CLASSES = ("tyro", "filenotfound", "submit_failed")
MAX_TIER1_RETRIES = 3

# ---------------------------------------------------------------- the triage table, as data
#
# `patterns` are crash.md's Detection column, LITERAL — the same strings a person greps for. `hint`
# matches the tick's `reason=` token (or a SLURM item's `reason`) when the log itself says nothing.
# `act` names a row the planner can script; `guard` is the question a script may not answer, and
# its presence on a row WITHOUT an act is what makes the row residue.

TRIAGE_LOCAL = (
    {
        "reason": "oom",
        "hint": ("oom",),
        "patterns": (
            "CUDA out of memory",
            "OutOfMemoryError",
            "Resource exhausted",
            "RESOURCE_EXHAUSTED",
            "Out of memory while trying to allocate",
        ),
        "act": None,
        "guard": "is this a transient co-tenant OOM that only needs a memory-gated reset? Otherwise never touch "
        "--batch-size without the user's approval (it changes the experiment's numbers; never headless). JAX, "
        "k = max_per_gpu: k > 1 -> XLA_PYTHON_CLIENT_MEM_FRACTION down to 0.9/k, or, already there, a lower k' "
        "with 0.9/k' set together; k = 1 -> raise it to ~0.9. No JAX: lower max_per_gpu. Nothing left -> hold "
        "and say so.",
    },
    {
        "reason": "cuda",
        "hint": ("cuda",),
        "patterns": ("CUDA error", "CUDNN_STATUS_", "device-side assert"),
        "act": "cuda_reset",
        "guard": None,
    },
    {
        "reason": "filenotfound",
        "hint": ("filenotfound",),
        "patterns": ("FileNotFoundError", "No such file or directory"),
        "act": None,
        "guard": "is there an OBVIOUS near-match for the path (compare against `ls`)? no -> escalate",
    },
    {
        "reason": "tyro",
        "hint": ("tyro",),
        "patterns": ("Unrecognized options:", "unrecognized arguments", "invalid choice"),
        "act": "tyro_bool",  # only the boolean form is scriptable; see _scriptable_plan()
        "guard": "which spelling does the entry point's own parser accept? never guess one",
    },
    {
        "reason": "killed",
        "hint": ("killed",),
        "patterns": (),
        "act": "memory_gated_reset",
        "guard": None,
    },
    {
        "reason": "log_unreadable",
        "hint": ("log_unreadable",),
        "patterns": (),
        "act": "log_unreadable",
        "guard": None,
    },
    {
        "reason": "stall",
        "hint": ("stall",),
        "patterns": (),
        "act": "escalate",  # the kill a hang needs is a user-session action; escalating is the rest
        "guard": None,
    },
    {
        "reason": "launch_failed",
        "hint": ("launch_failed",),
        "patterns": (),
        "act": None,
        "guard": "mechanical (bad env, wrong interpreter, malformed command) or a code error in the tail?",
    },
)

TRIAGE_SLURM = (
    {"reason": "host_oom", "hint": ("host_oom",), "patterns": (), "act": "slurm_mem_bump", "guard": None},
    {
        # crash.md's *Dead GPU node* shapes. Placed before every patterned row, so `classify` (and the
        # mirror's `_refine_reason`) reads a dead card first even when a traceback or an OOM line follows
        # it. No act on purpose: a wrong jaxlib or a venv caught mid-sync prints the same lines on EVERY
        # node, and an automatic exclude would then walk through the cluster excluding healthy nodes.
        # The mirror's `.err` read greps the whole file for these (`fetch_excerpt`), since `Falling back
        # to cpu` is printed at JAX start, far above a walltime-length run's tail.
        "reason": "dead_gpu",
        "hint": ("dead_gpu",),
        "patterns": ("Falling back to cpu", "CUDA_ERROR_UNKNOWN", "Unable to initialize backend 'cuda'"),
        "act": None,
        "guard": "do casualties keep coming from one NodeList while tasks elsewhere complete? yes -> a dead GPU node: "
        "crash.md *Clustered failures* -> *Dead GPU node* (exclude the entry's `node`; no --time change); every node "
        "failing alike, or casualties across nodes all from one short start window -> a broken or mid-sync venv/CUDA "
        "install, not the node: escalate, exclude nothing",
    },
    {
        "reason": "oom",
        "hint": ("oom",),
        "patterns": (
            "CUDA out of memory",
            "OutOfMemoryError",
            "RESOURCE_EXHAUSTED",
            "Out of memory while trying to allocate",
        ),
        "act": None,
        "guard": "k>1 runs per GPU with one run OOMing: co-location VRAM cap in effect (JAX: "
        "XLA_PYTHON_CLIENT_MEM_FRACTION ~= 0.9/k or XLA_PYTHON_CLIENT_PREALLOCATE=false in ENV_LINES; PyTorch "
        "(CUDA out of memory) never preallocates: capped)? no -> the cap goes on the unstarted cells' bulk "
        "re-point, the cut-down retry of the one failed run takes none (user session); yes -> k x peak exceeds "
        "the card: k=1 is the user's call, as a new sweep for the unstarted cells, not a re-point. A packed "
        "whole-node wave OOMing together is a "
        "GPU-BINDING failure, not memory (check the sub-steps for --overlap); and batch size needs explicit "
        "user approval (Invariant 12)",
    },
    {"reason": "node_fail", "hint": ("node_fail",), "patterns": (), "act": "slurm_exclude_node", "guard": None},
    {"reason": "submit_timeout", "hint": ("submit_timeout",), "patterns": (), "act": "slurm_reconcile", "guard": None},
    {"reason": "preempted", "hint": ("preempted",), "patterns": (), "act": "slurm_surface", "guard": None},
    {
        "reason": "tyro",
        "hint": ("tyro",),
        "patterns": ("Unrecognized options", "unrecognized arguments", "invalid choice"),
        "act": None,
        "guard": "correct the flag against the entry point's OWN parser; no parser at hand -> escalate, never guess",
    },
    {
        "reason": "submit_failed",
        "hint": ("submit_failed",),
        "patterns": ("Invalid account", "Invalid partition", "Invalid time limit", "Unrecognized"),
        "act": None,
        "guard": "account / partition / --time changes need a user session (Invariant 14)",
    },
    {
        # The trainer refused to resume (exit 78): the code (check `code_drift`) or the command moved
        # under a checkpoint. The pattern recovers the reason in _refine_reason if the exit code is lost.
        "reason": "resume_mismatch",
        "hint": ("resume_mismatch",),
        "patterns": ("RESUME_REFUSED",),
        "act": None,
        "guard": "resume refused (code, diff/venv or command moved under the checkpoint): a user session restores "
        "the code, then resets each entry onto its unchanged sbatch; a new --exp_name only when the command moved — "
        "never headless",
    },
    {
        "reason": "timeout",
        "hint": ("timeout",),
        "patterns": (),
        "act": None,
        "guard": "a TIMEOUT whose .err shows JAX `Falling back to cpu` is a DEAD GPU, not a short walltime "
        "(--exclude that node); otherwise crash.md's `timeout` row: a resumable cell resets onto its unchanged "
        "sbatch, a no-resume cell gets one --time increase sized from the fewest steps a timed-out cell logged (the tick's quota "
        "gate prices the new --time) — escalate where that row says to",
    },
    {
        "reason": "failed",
        "hint": ("failed",),
        "patterns": (),
        "act": None,
        "guard": "dead credential / dead GPU (a clustered cause) or a source bug? one verbatim retry at most",
    },
)

# ---------------------------------------------------------------- the closed action lists
#
# Every write the script rung is allowed to make, by name. `_scriptable_plan` builds a plan naming
# one of these keys and the backend's `apply` refuses anything else (P12b). The lists are a STRICT
# SUBSET of what a headless check-in may do — no process is ever killed, no source file edited, no
# job cancelled, no work launched. `hold` is deliberately NOT here: a memory-gated hold changes
# nothing on disk, so it is a DECISION (`Plan.decision == "hold"`) rather than a write.
ACTIONS_LOCAL = ("reset", "escalate", "drop_gpu", "tyro_bool")
ACTIONS_SLURM = ("slurm_mem_bump", "slurm_exclude_node", "slurm_reconcile", "slurm_surface", "slurm_escalate")

# Items the table cannot classify by a crash reason: their residue is fixed per category — the
# judgment the tick deliberately refused to make (util/step disambiguation, one shared
# cause for a storm, a check.sh the signals contradict). The SLURM sweep adds categories of its own
# here (`cancelled`) and in CATEGORY_RESIDUE_SLURM below; one the table does not know goes up as R4
# rather than being classified as a crash (v2 — v1 mapped every non-crash line to the storm's guard).
CATEGORY_RESIDUE = {
    "stalled": (
        "R2",
        "STALLED: util>0 or a step advanced = still working; util~0 AND a frozen step across 2+ passes "
        "= a hang (the kill is a user-session action). LAUNCH_STORM/HOLD: one shared cause, never per-entry.",
    ),
    "launch_hold": ("R2", "the storm's entries share ONE cause — read the FIRST failed log, fix once, reset together"),
    # The lost-note guard: a check-in that closed items and then died (error/timeout/SIGTERM) took its
    # note with it. Nothing is re-diagnosed here — the work already landed; the item exists so one cheap
    # describe-only run tells the human what happened.
    "checkin_lost": (
        "R4",
        "CHECK-IN LOST: a check-in run closed the items its excerpt names and then ended without a note "
        "(the outcome is in the excerpt; the run's own note file is the path beside it). Report what it "
        "closed and the outcome — the fixes already landed, so never re-apply or re-diagnose them.",
    ),
    # The SLURM sweep's cancelled rise: a whole-sweep Cancel Mode stops the supervisor first, so a rise a LIVE
    # supervisor saw is a partial or external cancellation — described, never undone.
    "cancelled": (
        "R4",
        "CANCELLED OUTSIDE CANCEL MODE: N entries went to `cancelled` while the supervisor was live. "
        "Describe only — report the count, the delta and the tick line; never cancel, resubmit, reset, or "
        "resolve. The owning session resolves it if the cancel was deliberate; otherwise a user session "
        "checks `sacct -j <arrayjob> -X -P` for who/what cancelled.",
    ),
    "contradictory": (
        "R2",
        "CONTRADICTORY: check.sh could not reconcile the signals (PROC/GPU/LOG disagree) — state reconciliation, "
        "not a code bug: re-run check.sh by hand; alive/dead -> set the status or let the next pass finalize "
        "it; still contradictory -> free the GPU / re-resolve the worker by match_token before any relaunch",
    ),
    # The clock's own items. The supervisor and the survey park them R4 themselves (no triage pass sees
    # them), and read the instruction from here (`residue`), so the check-in prompt prints it beside the
    # item. No skill row tells a headless run more about these: the instruction is all it is told.
    "supervisor_dead": (
        "R4",
        "SUPERVISOR DEAD: the survey found no live supervisor; the excerpt ends in what its restart did. Read "
        "`" + paths.RX_CMD + " status --sweep-dir <dir>` first. alive=yes with a fresh heartbeat -> the "
        "restart worked: resolve this item and say the sweep is watched again. alive=yes with an old heartbeat -> "
        "the supervisor hangs: leave the item open and name its pid (ending it is a kill, a user session's). "
        "alive=no with sweep_status=running -> restart it once (`" + paths.RX_CMD + " <restart> "
        "--sweep-dir <dir>`). Any other sweep_status -> report it and restart nothing.",
    ),
    "supervisor_error": (
        "R4",
        "SUPERVISOR ERROR: the supervisor's own code raised — in a whole pass (key ending -pass), while starting a "
        "check-in (-spawn), or while handling one item (the key ends in that item's key; this is no crash of that "
        "run). The last line of the excerpt is the cause. Read `" + paths.RX_CMD + " status --sweep-dir "
        "<dir>`. sweep_status=crashed -> the supervisor stopped after three failed passes: runs that are running "
        "keep training, but nothing is finalized or relaunched and pending runs do not start. Say that and name "
        "the cause. Never restart the supervisor (it crashes again on the same cause) and never resolve this item: "
        "a user session fixes the cause and runs `rx.py resume`, which closes it. alive=yes -> the supervisor goes on: "
        "describe the error and leave the item open for a user session, which resolves it once the cause is known.",
    ),
    "manifest_corrupt": (
        "R4",
        "MANIFEST UNREADABLE: the supervisor stopped because it cannot read the sweep's manifest (a cluster "
        "mirror: its pointer.json); the excerpt says what failed. Runs that are running keep training, but "
        "nothing is finalized or relaunched and pending runs do not start. Never edit or replace the file, never "
        "restart the supervisor and never resolve this item: a user session repairs the file and runs `rx.py "
        "resume`, which closes it.",
    ),
}
# The SLURM sweep's own categories, consulted OVER the table above when the runner is slurm:
# a `contradictory` there is sacct lag, not check.sh; `quota`, `submit_cap` and `code_drift` are the tick
# withholding a submission, R2. These texts are the only copy: supervision.md points at them (all three
# transient: they close on the first pass without their line); `tick_notes` is a
# WARNING — kind None means mechanical, never handed (v1: warning items never wake a check-in).
CATEGORY_RESIDUE_SLURM = {
    "contradictory": (
        "R2",
        "CONTRADICTORY: sacct terminal but squeue still shows the job, on two consecutive ticks — "
        "reconciliation, not a bug: `rx.py status --refresh` reads the remote manifest; the next tick reconciles "
        "it (headless: note it and move on). Persisting -> surface it to the user; while squeue lists it, never "
        "escalate or reset. No diagnosis.",
    ),
    "quota": (
        "R2",
        "QUOTA: the pending batch plus this sweep's submitted, not-yet-billed walltime (queued jobs in full, running "
        "ones for their unspent part) exceeds the remaining budget, so the tick withholds the submission and re-checks "
        "every pass. Report the withheld GPU-h (those entries' `--time` x GPUs held) and the estimate as a percentage "
        "of what remains; the `over=`/`rem=` figures are quota units and stay out of the note (Invariant 16). Options: "
        "wait (the tick submits by itself once the batch fits: jobs that end under their `--time` release their "
        "hold-back, or quota frees); "
        'shrink (user session: `rx.py edit fail --sweep-dir <mirror> --id <E> --fix "quota"` on enough pending '
        "entries that the group estimate drops); or relaunch (user session: the same `fail` on every withheld entry, "
        "so this sweep cannot submit them later, then a fresh sweep of them whose plan gate takes the literal "
        "override-quota; `quota_override` is launch-time only; no mid-sweep override exists by design — never "
        "hand-edit the live manifest). The item closes itself on the first tick that submits the batch or finds "
        "it no longer pending: leave it open, never resolve it by hand. Headless: report those two figures and "
        "the options, change no entry.",
    ),
    "submit_cap": (
        "R2",
        "SUBMIT CAP: max_submit_jobs could not be honored — reason=slots_unknown (squeue wedged, live count unknown) "
        "or reason=submit_limit (SLURM refused a submit sized to the free slots). Entries stay pending (nothing to "
        "reset); the item auto-resolves on the first tick without the flag and never re-pages — say so in the note "
        "(on a halted/stopped sweep nothing ticks until the user resumes: say that too). Decide from its fields: "
        "`cap` blank -> the pushed YAML declares no cap: add max_submit_jobs to the local YAML (sacctmgr show qos / "
        "show assoc), then `rx.py push` — user session. `cap` set and refused -> a race (one clean tick clears it) "
        "or the YAML cap exceeds the real one: recurs next tick -> user session lowers max_submit_jobs, `rx.py "
        "push`. Headless: report the fields verbatim, name no replacement number.",
    ),
    "tick_notes": (
        None,
        "TICK NOTES (warning, never handed): repeated NOTE=inspect_timeout|quota_timeout — the login node's "
        "squeue/sacct/myquota wedging; the tick degraded safely (nothing finalized; a wedged quota probe withholds "
        "that group's submission). Usually self-heals under controller load; persistent -> one manual `rx.py tick "
        '--sweep-dir <mirror>`; still noted -> surface "login node unhealthy". NOTE=quota_error|quota_unknown: the '
        "quota could not be read, and the affected groups stay held until quota.sh answers again (no mid-sweep override "
        "exists: a user session fails the held entries and relaunches them with override-quota). "
        "NOTE=time_unparsable: a group's --time could not be parsed, and that group is held.",
    ),
    # The failing remote tick halts the sweep (`Supervisor.halt("tick_error", parked=True)`): this item is
    # the halt's only item, so it carries the halt's instruction in the form that fits a tick that cannot run.
    "tick_error": (
        "R4",
        "TICK ERROR: the cluster-side tick exits with an error, so the supervisor halted: it submits and requeues "
        "nothing, and jobs already in SLURM keep running unwatched. Run `" + paths.RX_CMD + " fetch "
        "--sweep-dir <dir> --what manifest` once: what it prints (the manifest, or its error) is the diagnosis. "
        "Report it with the excerpt and change nothing, on the cluster or in this folder. Never resolve this item "
        "and never resume the sweep: the session that owns the sweep fixes the cause and runs `rx.py resume "
        "--acknowledge-halt`, which closes this item.",
    ),
    "code_drift": (
        "R2",
        "CODE DRIFT (preemptible sweep): <remote_project_root>'s HEAD is not the manifest's git_hash, so the tick "
        "submits nothing and every requeued cell would restart on other code (the trainer refuses with exit 78). "
        "A user session restores git_hash in that checkout while no job from that checkout is in squeue, else "
        "relaunches the remainder from a separate clone with `--want <git_hash>` (Invariant 15); the item "
        "auto-resolves on the first tick without a DRIFT line and never re-pages — never resolve it by hand (on a "
        "halted/stopped sweep nothing ticks until the user resumes: say that too). Headless: note only, change nothing.",
    ),
}
# A breaker's `<breaker>_halt` item (first_wave, crash_storm, attention_overflow — `common.is_forced`
# reads the suffix the same way). Only a cluster sweep halts.
HALT_GUARD = (
    "HALTED BY A BREAKER: the supervisor submits and requeues nothing until a session resumes it. SLURM did not "
    "stop: queued array tasks keep starting, so more runs may have crashed than items are parked. Run `"
    + paths.RX_CMD
    + " tick --sweep-dir <dir> --no-submit` once (it submits nothing and pulls those "
    "results into the manifest), then `" + paths.RX_CMD + " fetch --sweep-dir <dir> --what manifest`, "
    "and report the entries by status and node from that manifest, with the cause they share if the excerpts "
    "show one. Never resolve this item and never resume the sweep: the session that owns the sweep fixes the "
    "cause and resumes it, which closes this item."
)
NOVEL_GUARD = "novel failure: describe what happened; never invent a fix"


def residue(runner: str, category) -> tuple:
    """(kind, instruction) of an item that no crash row classifies: its category's row (a cluster sweep's own
    table first), the halt instruction for any `*_halt`, else R4 with NOVEL_GUARD."""
    table = {**CATEGORY_RESIDUE, **(CATEGORY_RESIDUE_SLURM if runner == "slurm" else {})}
    if category in table:
        kind, guard = table[category]
        # the one verb that differs by runner: a dead supervisor on a running sweep (SKILL.md, Check-in step 1)
        return (kind, guard.replace("<restart>", "resume" if runner == "slurm" else "start"))
    if isinstance(category, str) and category.endswith("_halt"):
        return ("R4", HALT_GUARD)
    return ("R4", NOVEL_GUARD)


def clock_guard(sw, category) -> str:
    """The instruction for one of the clock's own items, as it is stored on the item: `residue`'s text with
    the sweep's dir written into its commands, so a check-in can run them as printed."""
    return residue(sw.backend, category)[1].replace("<dir>", sw.dir)


# v1's item kinds, which `plan_item` branches on: a crash is classified, a stall is residue, and
# everything else is "systemic" (residue by category).
V1_KINDS = {"crashed": "crashed", "stalled": "stalled"}


@dataclasses.dataclass
class Plan:
    """What the planner decided for one item, and what `apply` needs to land it.

    decision       act | residue | hold | transport
    action/params  the closed-list action and its arguments (act); `params["since"]` dates a hold
    kind/guard     the residue's kind and guard question (residue), or the residue an act leaves
                   behind (act with `residue_after`)
    residue_after  the kind an ok act still parks (escalate: R1/R4) — None when the fix closes the item
    cost           free (every local action) | burst (every slurm action: one remote write per pass)
    row            the table row that decided it, or None
    """

    decision: str
    action: str | None = None
    params: dict = dataclasses.field(default_factory=dict)
    kind: str | None = None
    guard: str | None = None
    why: str = ""
    residue_after: str | None = None
    cost: str = "free"
    row: str | None = None


# ---------------------------------------------------------------- the SLURM backend seams
#
# The two remote primitives `_scriptable_plan`'s SLURM rows need live in the SLURM backend
# (`rx.backends.slurm.stage_new_attempt` / `remote_burst`, v1-final:scripts/checkin_probe.py:1133-1251). They are
# resolved at CALL time so this module never imports a backend, and while the module is absent a
# staging row is residue and a burst is transport (nothing is known; the next pass asks again).


def _slurm_backend():
    try:
        from rx.backends import (
            slurm,  # noqa: PLC0415 — optional module; a partial install may not have it
        )
    except ImportError:
        return None
    return slurm


def stage_new_attempt(mirror: str, item: dict, rewrite) -> tuple:
    """(local_path, remote_path, why): the SLURM backend's staging of a rewritten sbatch, or (None, None, why)."""
    slurm = _slurm_backend()
    if slurm is None:
        return None, None, "the SLURM backend (rx.backends.slurm) is not on disk yet"
    return slurm.stage_new_attempt(mirror, item, rewrite)


def remote_burst(pointer: dict, command: str) -> tuple:
    """(rc, stdout, stderr) of one bounded ssh burst — the SLURM backend's; rc 255 (transport) while it is absent."""
    slurm = _slurm_backend()
    if slurm is None:
        return 255, "", "the SLURM backend (rx.backends.slurm) is not on disk yet"
    return slurm.remote_burst(pointer, command)


# ---------------------------------------------------------------- classification


def classify(runner: str, hint: str, text: str) -> dict | None:
    """The triage row for one failure: its `reason` hint first, then crash.md's literal patterns."""
    table_ = TRIAGE_SLURM if runner == "slurm" else TRIAGE_LOCAL
    hint = (hint or "").strip().lower()
    for row in table_:
        if hint and hint in row["hint"]:
            return row
    for row in table_:
        if any(p in text for p in row["patterns"]):
            return row
    return None


# ---------------------------------------------------------------- facts about one sweep


def log_tail(path: str, lines: int = 20, cap: int = 8000) -> str:
    """crash.md's `tail -n 20` with its `grep -a`: bytes decoded permissively, never the whole log."""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            f.seek(max(0, size - cap))
            text = f.read().decode("utf-8", "replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


def read_fix_log(sweep_dir: str) -> list:
    """The sweep's recorded fixes — WHAT was tried on each entry, never how many times.

    A local sweep's copy is the live one. A SLURM sweep's authoritative copy is on the cluster and
    this is the mirror's, written only by a `fetch fixlog` — which nothing on the daemon path runs,
    so unattended it is usually absent or far behind. That is why the retry COUNT below comes from
    `attempts[]` instead: a missing copy under-counts, and an under-counted rail never fires.
    """
    entries = common.read_json(os.path.join(sweep_dir, "fix_log.json"), [])
    return [e for e in entries if isinstance(e, dict)] if isinstance(entries, list) else []


def manifest_entry(sw, experiment_id) -> dict:
    """The manifest entry an item points at, or {}: local reads the sweep's own manifest (by the
    path the handle carries — several manifests can share one dir), slurm the mirror's fetched
    `remote_manifest.json`, the same source `entry_attempts` and `failing_node` read."""
    if sw.backend == "local":
        path = getattr(sw, "manifest", None) or sw.path("manifest.json")
    else:
        path = sw.path("remote_manifest.json")
    doc = common.read_json(path, {}) or {}
    entries = doc.get("experiments") if isinstance(doc, dict) else None
    for entry in entries or []:
        if isinstance(entry, dict) and str(entry.get("id")) == str(experiment_id):
            return entry
    return {}


def entry_attempts(facts: dict, item: dict) -> list:
    """The entry's recorded `attempts[]` — crash.md's canonical retry record, for THIS runner.

    local: the manifest entry the flag came from, which the planner already read.
    slurm: the manifest of record lives on the cluster; the mirror's fetched copy carries attempts[]
           when a `fetch manifest` has run. When it has not (or is behind the cluster), the parked
           item's own `attempt` index is what the daemon path always has — expanded here into that
           many attempts of the parked reason. Coarse, and coarse in the safe direction: it can only
           make the rail fire EARLIER, which costs a human look, never a wrong auto-fix.
    """
    if facts["runner"] == "local":
        return [a for a in (item.get("entry") or {}).get("attempts") or [] if isinstance(a, dict)]
    mirror = common.read_json(os.path.join(facts["sweep_dir"], "remote_manifest.json"), {}) or {}
    entry = next(
        (
            e
            for e in mirror.get("experiments") or []
            if isinstance(e, dict) and str(e.get("id")) == str(item.get("experiment_id"))
        ),
        None,
    )
    recorded = [a for a in (entry or {}).get("attempts") or [] if isinstance(a, dict)]
    try:
        index = int(item.get("attempt"))
    except (TypeError, ValueError):
        index = 0
    if len(recorded) >= index:
        return recorded
    return [{"error_type": str(item.get("reason") or "")} for _ in range(index)]


def retry_verdict(attempts: list, fixes: list, exp_id: str, error_type: str) -> tuple[str, str]:
    """crash.md's Safety rails, as arithmetic: ("act"|"escalate", why).

    Counted from the entry's recorded `attempts[]`, never from memory and never from the fix log:
    at most MAX_TIER1_RETRIES attempts of the SAME class in a row (a different class always resets
    the run). The fix log answers the other half — a DETERMINISTIC class that recurs after a fix was
    already recorded for it escalates on sight, because that fix was wrong and a fourth spelling is
    a guess — and it is consulted only when a copy is at hand.
    """
    trailing = 0
    for attempt in reversed(attempts):
        if str((attempt or {}).get("error_type") or "") != error_type:
            break
        trailing += 1
    if trailing >= MAX_TIER1_RETRIES:
        return "escalate", f"{trailing} recorded {error_type} attempts on this entry — the retries are spent"
    mine = [f for f in fixes if str(f.get("experiment_id")) == str(exp_id)]
    if mine and str(mine[-1].get("error_type")) == error_type and error_type in DETERMINISTIC_CLASSES:
        return "escalate", f"{error_type} is deterministic and recurred after a recorded fix"
    return "act", ""


def free_vram_fraction(gpu) -> float | None:
    """Free VRAM on one card as a fraction of its total, or None when nothing can say."""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.free,memory.total",
                "--format=csv,noheader,nounits",
                "-i",
                str(gpu),
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    line = (out.stdout or "").strip().splitlines()
    if out.returncode != 0 or not line:
        return None
    try:
        free, total = (float(x) for x in line[0].split(",")[:2])
    except ValueError:
        return None
    return free / total if total else None


def tyro_bool_fix(command: str) -> str | None:
    """`--flag false` -> `--no-flag`, `--flag true` -> `--flag`. None when the command has no such pair.

    The ONE tyro correction a script may make: it needs no parser, because tyro's boolean spelling is
    the same for every entry point (`--flag` / `--no-flag`; `--flag false` is read as a positional).
    Any other flag correction needs the entry point's own parser and is the model rung's R2.
    """
    parts = command.split()
    out, changed = [], False
    index = 0
    while index < len(parts):
        token = parts[index]
        value = parts[index + 1].lower() if index + 1 < len(parts) else ""
        if token.startswith("--") and not token.startswith("--no-") and value in ("false", "true"):
            out.append(f"--no-{token[2:]}" if value == "false" else token)
            index += 2
            changed = True
            continue
        out.append(token)
        index += 1
    return " ".join(out) if changed else None


# Interpreter flags that run code or a module named on the command line: what they name is the program.
CODE_FLAGS = frozenset(
    {
        "-c", "-m", "-e", "-p", "--eval", "--exec", "--command",
        # launcher flags that pull in code or packages from somewhere else
        "--with", "--with-requirements", "--index-url", "--extra-index-url", "--find-links", "--from",
    }
)  # fmt: skip
# A head ending in one of these is a bare interpreter: its own flags and the script after them are the program too.
INTERPRETER_RE = re.compile(r"^(?:python[\d.]*|pypy[\d.]*|node|perl|ruby|bash|sh|zsh)$")
PROGRAM_SUFFIXES = (".py", ".sh", ".pl", ".rb", ".js", ".jl", ".R")


def _is_program_text(token: str) -> bool:
    """A token that names code to run: an interpreter, or a file with a script suffix."""
    return bool(INTERPRETER_RE.match(os.path.basename(token))) or token.endswith(PROGRAM_SUFFIXES)


def _classify_tail(tail: list[str]) -> tuple[list[str], list[str]]:
    """(positional tokens, program-text tokens) of the words after the head. A flag without `=` takes the next
    token as its value unless that token is program text; every other non-flag token is positional."""
    positional, program = [], []
    i = 0
    while i < len(tail):
        token = tail[i]
        if token.startswith("-"):
            if (
                "=" not in token
                and i + 1 < len(tail)
                and not tail[i + 1].startswith("-")
                and not _is_program_text(tail[i + 1])
            ):
                i += 1  # the flag's value
        else:
            positional.append(token)
            if _is_program_text(token):
                program.append(token)
        i += 1
    return positional, program


def flags_only_change(old: str, new: str) -> bool:
    """True when `new` differs from `old` only in flags: each token that starts with `-` and the non-flag tokens
    after it (its values). The program must be the same: the words before the first flag (env assignments,
    interpreter, script), and for a bare interpreter also its own flags up to the script, module or code they
    name (`python -u t.py`, `python -m pkg`, `python -c '...'`). Every CODE_FLAGS token anywhere, with the word
    after it, must also be the same in both, so no `-m pip` or `-c '...'` is added or swapped in.
    A headless check-in may change a command only this way (`--flag false` -> `--no-flag` is such a change);
    anything else would make the supervisor run what the check-in wrote. An unparseable command is False."""
    try:
        old_parts, new_parts = shlex.split(old), shlex.split(new)
    except ValueError:
        return False

    def head(parts):
        i = 0
        while i < len(parts) and not parts[i].startswith("-"):
            i += 1
        if i and INTERPRETER_RE.match(os.path.basename(parts[i - 1])):
            while i < len(parts):
                i += 1
                if parts[i - 1] in CODE_FLAGS:
                    i = min(i + 1, len(parts))
                    break
                if not parts[i - 1].startswith("-"):
                    break
        return parts[:i]

    def code_pairs(parts):
        return [(t, parts[i + 1] if i + 1 < len(parts) else None) for i, t in enumerate(parts) if t in CODE_FLAGS]

    old_head, new_head = head(old_parts), head(new_parts)
    if not old_head or old_head != new_head or code_pairs(old_parts) != code_pairs(new_parts):
        return False
    # What follows the head may change in flags and flag values only: the positional words (a launcher's script
    # after its own flags: `torchrun --nproc_per_node=1 train.py`) and the program text stay the same.
    return _classify_tail(old_parts[len(old_head) :]) == _classify_tail(new_parts[len(new_head) :])


# ---------------------------------------------------------------- the SLURM rewrites (pure)

MEM_RE = re.compile(r"--mem=(\d+)([KMGTkmgt]?)\b")


def bump_mem(body: str) -> str | None:
    """`#SBATCH --mem=<n>[unit]` x1.5, rounded up. None when there is no bumpable --mem.

    Only the `--mem=` value is rewritten and the rest of the line is kept verbatim: a directive line
    may carry more flags (`--mem=64G --time=1:00:00`), and reading every digit on it as the memory
    would submit a nonsense request. The unit stays as written, and a bare number stays bare (SLURM
    reads it as megabytes). Only the header is read, as sbatch reads it: directives stop at the first
    line that is neither blank nor a comment. `--mem=0` is SLURM's "all of the node's memory" — there is
    nothing above it to ask for, so it is not a fix this rung can make, and the row goes up instead.
    """
    out, changed, header = [], False, True
    for line in body.splitlines(True):
        head = line.strip()
        header = header and (not head or head.startswith("#"))
        if header and head.startswith("#SBATCH") and "--mem=" in head and "--mem-per" not in head:
            match = MEM_RE.search(line)
            if match and int(match.group(1)) > 0:
                bumped = f"--mem={int(int(match.group(1)) * 1.5 + 0.999)}{match.group(2)}"
                out.append(line[: match.start()] + bumped + line[match.end() :])
                changed = True
                continue
        out.append(line)
    return "".join(out) if changed else None


def failing_node(facts: dict, item: dict) -> str:
    """The node a second NODE_FAIL must exclude, or "" when nothing on this machine knows it.

    Two sources, in order: the parked item itself (an item carries arbitrary backend fields, so one
    that recorded a node is authoritative), then the entry's `node` in the mirror's fetched manifest
    — which is the source crash.md's `node_fail` row already names. The tick's CRASHED flag line
    carries no node, so a park made from it alone has none, and then the row is residue by
    construction.
    """
    parked = str((item.get("entry") or {}).get("node") or "").strip()
    if parked:
        return parked
    mirror = common.read_json(os.path.join(facts["sweep_dir"], "remote_manifest.json"), {}) or {}
    entry = next(
        (
            e
            for e in mirror.get("experiments") or []
            if isinstance(e, dict) and str(e.get("id")) == str(item.get("experiment_id"))
        ),
        None,
    )
    return str((entry or {}).get("node") or "").strip()


def submitted_sbatch(facts: dict, item: dict) -> str:
    """The cluster path of the sbatch this entry is CURRENTLY pointed at, or "" when nothing here
    knows it.

    Same two sources as failing_node(), in the same order: the parked item, then the entry in the
    mirror's fetched manifest. The field is `submission_script_path` — what slurm_tick.py submits
    from and what manifest_helper.py's `reset` rewrites. A re-pend is "submit that same script
    again", so this is the path it hands back unchanged; with no fetched manifest the mirror names
    no script at all, and then the row is residue by construction.
    """
    parked = str((item.get("entry") or {}).get("submission_script_path") or "").strip()
    if parked:
        return parked
    mirror = common.read_json(os.path.join(facts["sweep_dir"], "remote_manifest.json"), {}) or {}
    entry = next(
        (
            e
            for e in mirror.get("experiments") or []
            if isinstance(e, dict) and str(e.get("id")) == str(item.get("experiment_id"))
        ),
        None,
    )
    return str((entry or {}).get("submission_script_path") or "").strip()


def sbatch_jobname(facts: dict, sbatch: str) -> str:
    """The name squeue lists for a job submitted from `sbatch` (a cluster path): `--job-name`/`-J` in the
    header of its staged copy (`stage/sbatch/<name>`, push's mapping), else SLURM's default, the file name."""
    local = os.path.join(facts["sweep_dir"], "stage", "sbatch", os.path.basename(sbatch))
    try:
        with open(local, errors="replace") as f:
            named = slurm_report.sbatch_value(slurm_report.sbatch_directives(f.read()), "--job-name", "-J")
    except OSError:
        named = None
    return named or os.path.basename(sbatch)


NODE_NAME_RE = re.compile(r"^[\w.,\[\]-]+$")  # what a node list may hold: no whitespace, `#`, `;`, `$`, quotes


NODELIST_RE = re.compile(r"^\s*#SBATCH\b.*?(?:--nodelist\b|\s-w\s)", re.M)


def pins_nodelist(body: str) -> bool:
    """True when the sbatch pins its node (`--nodelist`/`-w`): an exclude there is no fix."""
    return bool(NODELIST_RE.search(body))


def exclude_node(body: str, node: str) -> str | None:
    """Append `#SBATCH --exclude=<node>` (merging with one already there). None without a node name,
    when the name is not a plain node name (it comes from sacct or the mirrored manifest and lands in a script),
    or when the sbatch pins `--nodelist` (excluding the pinned node makes the job unschedulable)."""
    if not node or not NODE_NAME_RE.match(node) or pins_nodelist(body):
        return None
    lines = body.splitlines(True)
    for index, line in enumerate(lines):
        if line.strip().startswith("#SBATCH") and "--exclude=" in line:
            existing = line.strip().split("--exclude=", 1)[1].split()[0]
            if node in existing.split(","):
                return None  # already excluded: this is not the fix
            lines[index] = line.replace(f"--exclude={existing}", f"--exclude={existing},{node}")
            return "".join(lines)
    last = max((i for i, line in enumerate(lines) if line.strip().startswith("#SBATCH")), default=None)
    if last is None:
        return None
    lines.insert(last + 1, f"#SBATCH --exclude={node}\n")
    return "".join(lines)


# ---------------------------------------------------------------- planning one item


def plan_item(facts: dict, item: dict) -> dict:
    """One open item -> {"decision": "act"|"residue"|"hold"|"transport", ...}. No writes, no judgment calls.

    The two ways out are the whole point of the rung: a row crash.md can act on mechanically becomes
    a plan from the closed list, and everything else becomes residue with the guard question spelled
    out, so the model rung answers a question instead of re-deriving the triage.
    """
    runner = facts["runner"]
    # v2: the tail is read fresh from the log; an unreadable log falls back to the excerpt the pass parked
    tail = (log_tail(item["log"]) if item.get("log") else "") or str(item.get("detail") or "")
    row = classify(runner, item.get("reason") or "", tail)
    exp_id = item.get("experiment_id") or item["key"]
    base = {"item": item["key"], "experiment_id": exp_id, "reason": item.get("reason"), "log": item.get("log") or ""}

    if item["kind"] in ("stalled", "systemic"):
        # A live-but-frozen run and the systemic latches both need a judgment the tick deliberately
        # refused to make (util/step disambiguation, one shared cause for a storm).
        # v2: the guard is the category's own, and an unknown category is R4 (see CATEGORY_RESIDUE);
        # a SLURM sweep's categories carry their own rows, consulted over the shared table
        kind, guard = residue(runner, item.get("category"))
        return {
            **base,
            "decision": "residue",
            "kind": kind,
            "guard": guard,
            "detail": item.get("detail", ""),
            "log_tail": tail[-1500:],
        }

    # A memory wait a session asked for (`rx.py edit wait-memory`, local only).
    wait = item.get("wait_memory") if runner == "local" else None
    error_type = str(item.get("reason") or (row or {}).get("reason") or "exit")
    verdict, why = retry_verdict(entry_attempts(facts, item), facts["fixes"], exp_id, error_type)
    if verdict == "escalate":
        return {
            **base,
            "decision": "act",
            "plan": _escalate_plan(facts, item, why),
            "why": why,
            "residue_after": {"kind": "R4", "guard": "escalated by the retry arithmetic — say what is left to try"},
            "log_tail": tail[-1500:],
        }
    if wait is not None:
        return _memory_wait_plan(facts, item, row, wait, error_type)
    if row is None:
        # No row matched. Escalating is itself a scriptable decision (crash.md's Tier-2 boundary);
        # WHY it died is not, so it goes up as residue with the tail already read.
        traceback_shaped = "Traceback (most recent call last)" in tail
        return {
            **base,
            "decision": "act",
            "plan": _escalate_plan(facts, item, "no Tier-1 row matched the log tail"),
            "why": "no Tier-1 row matched",
            "residue_after": {
                "kind": "R1" if traceback_shaped else "R4",
                "guard": "root-cause this traceback yourself (at most one per run, no agent), write diagnosis_<id>.md, leave it escalated"
                if traceback_shaped
                else "novel failure: describe what happened; never invent a fix",
            },
            "log_tail": tail[-1500:],
        }
    # v2: a row with an act AND a guard (tyro) tries the act and falls back to the guard inside
    # _scriptable_plan; v1's `row["guard"] or not row["act"]` made the tyro_bool branch unreachable.
    if not row["act"]:
        return {
            **base,
            "decision": "residue",
            "kind": "R2",
            "guard": row["guard"] or "no executor for this row",
            "row": row["reason"],
            "log_tail": tail[-1500:],
        }
    return _scriptable_plan(facts, item, row, tail)


def _escalate_plan(facts: dict, item: dict, why: str) -> dict:
    if facts["runner"] == "slurm":
        return {
            "action": "slurm_escalate",
            "experiment_id": str(item.get("experiment_id") or ""),
            "error_type": str(item.get("reason") or "failed"),
            "fix": f"escalated by the supervisor: {why}",  # v2: the probe is gone; the pass escalates
        }
    return {
        "action": "escalate",
        "logdir": facts["sweep_dir"],
        "experiment_id": str(item.get("experiment_id") or ""),
        "error_type": str(item.get("reason") or "exit"),
        "fix": f"escalated by the supervisor: {why}",  # v2: as above
    }


def _memory_wait_plan(facts: dict, item: dict, row: dict | None, wait: dict, error_type: str) -> dict:
    """A memory wait a session handed to the pass (`rx.py edit wait-memory`): the `killed` row's gate, at the
    larger of MEM_GATE_FREE_FRACTION and the request's `free`. Short of that (or a card nothing can read) ->
    hold, dated by the item's `triage.since` like every hold; enough -> the same reset the `killed` row
    makes, its fix_log text carrying who asked and why."""
    entry = item.get("entry") or {}
    gpu = entry.get("gpu")
    try:
        asked = float(wait.get("free") or 0.0)
    except (TypeError, ValueError):
        asked = 0.0
    threshold = max(MEM_GATE_FREE_FRACTION, asked)
    base = {
        "item": item["key"],
        "experiment_id": item.get("experiment_id"),
        "reason": item.get("reason"),
        "row": (row or {}).get("reason"),
    }
    free = free_vram_fraction(gpu)
    if free is None:
        return {**base, "decision": "hold", "why": f"nothing here can read GPU {gpu} (nvidia-smi missing or failing)"}
    if free < threshold:
        return {
            **base,
            "decision": "hold",
            "why": f"GPU {gpu} has {free:.0%} free; the requested memory wait resets at {threshold:.0%}",
        }
    return {
        **base,
        "decision": "act",
        "why": f"the requested memory wait is over: GPU {gpu} has {free:.0%} free (it waited for {threshold:.0%})",
        "plan": {
            "action": "reset",
            "logdir": facts["sweep_dir"],
            "experiment_id": str(item["experiment_id"]),
            "error_type": error_type,
            "fix": f"memory-gated reset to pending (GPU {gpu}: {free:.0%} free, the wait asked for {threshold:.0%}); "
            f"requested by {wait.get('by')}: {wait.get('fix')}",
        },
    }


def _scriptable_plan(facts: dict, item: dict, row: dict, tail: str) -> dict:  # noqa: C901 — one row per branch
    """The scriptable half of the table: crash.md's Tier-1 fix, spelled as a plan from ACTIONS_*."""
    base = {
        "item": item["key"],
        "experiment_id": item.get("experiment_id"),
        "reason": item.get("reason"),
        "row": row["reason"],
    }
    logdir, entry = facts["sweep_dir"], item.get("entry") or {}
    action = row["act"]

    if action == "cuda_reset":
        # First a plain relaunch; a recurrence on the SAME card is the card's fault, so it leaves the pool.
        prior = [
            f
            for f in facts["fixes"]
            if str(f.get("experiment_id")) == str(item["experiment_id"]) and f.get("error_type") == "cuda"
        ]
        if prior:
            return {
                **base,
                "decision": "act",
                "why": "cuda error recurred on this entry — dropping its GPU from the pool",
                "plan": {
                    "action": "drop_gpu",
                    "logdir": logdir,
                    "experiment_id": str(item["experiment_id"]),
                    "gpu": entry.get("gpu"),
                    "error_type": "cuda",
                    "fix": f"recurring CUDA error on GPU {entry.get('gpu')}: dropped from `gpus`, entry re-pended",
                },
            }
        return {
            **base,
            "decision": "act",
            "why": "first transient CUDA error — relaunch unchanged",
            "plan": {
                "action": "reset",
                "logdir": logdir,
                "experiment_id": str(item["experiment_id"]),
                "error_type": "cuda",
                "fix": "transient CUDA error: relaunched unchanged",
            },
        }
    if action == "memory_gated_reset":
        # crash.md's memory-gated reset: hold the entry in `crashed` while the card is full, pace
        # lazily, reset once there is headroom. A card nothing can READ (no nvidia-smi, or it
        # failed) is treated the same way — the comment on MEM_GATE_FREE_FRACTION says this gate
        # errs toward holding, and a hold that never clears surfaces itself after HOLD_MAX_SECS.
        free = free_vram_fraction(entry.get("gpu"))
        if free is None or free < MEM_GATE_FREE_FRACTION:
            return {
                **base,
                "decision": "hold",
                "why": f"GPU {entry.get('gpu')} is saturated ({free:.0%} free)"
                if free is not None
                else f"nothing here can read GPU {entry.get('gpu')} (nvidia-smi missing or failing)",
            }
        return {
            **base,
            "decision": "act",
            "why": "killed by an external signal, and the card has headroom",
            "plan": {
                "action": "reset",
                "logdir": logdir,
                "experiment_id": str(item["experiment_id"]),
                "error_type": "killed",
                "fix": "killed externally (not a code bug); memory-gated reset to pending",
            },
        }
    if action == "log_unreadable":
        prior = [
            f
            for f in facts["fixes"]
            if str(f.get("experiment_id")) == str(item["experiment_id"]) and f.get("error_type") == "log_unreadable"
        ]
        if prior:
            return {
                **base,
                "decision": "act",
                "why": "no readable log after a relaunch — escalating (crash.md: never mark it completed)",
                "plan": _escalate_plan(facts, item, "no readable log after one relaunch"),
            }
        return {
            **base,
            "decision": "act",
            "why": "the log was lost; relaunch regenerates it",
            "plan": {
                "action": "reset",
                "logdir": logdir,
                "experiment_id": str(item["experiment_id"]),
                "error_type": "log_unreadable",
                "fix": "log missing/unreadable: relaunched once to regenerate it",
            },
        }
    if action == "escalate":
        return {
            **base,
            "decision": "act",
            "why": "a second confirmed hang — the kill is a user-session action, escalation is the rest",
            "plan": _escalate_plan(facts, item, "hung again after the autokill relaunch"),
        }
    if action == "tyro_bool":
        fixed = tyro_bool_fix(str(entry.get("command") or ""))
        if not fixed:
            return {
                **base,
                "decision": "residue",
                "kind": "R2",
                "guard": row["guard"],
                "log_tail": tail[-1500:],
            }
        return {
            **base,
            "decision": "act",
            "why": "tyro boolean spelling — `--flag false` is read as a positional",
            "plan": {
                "action": "tyro_bool",
                "logdir": logdir,
                "experiment_id": str(item["experiment_id"]),
                "command": fixed,
                "error_type": "tyro",
                "fix": "tyro boolean form corrected to --flag/--no-flag",
            },
        }
    if action in ("slurm_mem_bump", "slurm_exclude_node"):
        item_with_paths = dict(item, remote_log_dir=(facts["pointer"] or {}).get("remote_log_dir"))
        if action == "slurm_mem_bump":
            local_path, remote_path, why = stage_new_attempt(facts["sweep_dir"], item_with_paths, bump_mem)
            fix = "host OOM (cgroup kill): new attempt with --mem x1.5"
        else:
            node = failing_node(facts, item)
            pinned = []

            def rewrite(body):
                pinned.append(pins_nodelist(body))
                return exclude_node(body, node)

            local_path, remote_path, why = stage_new_attempt(facts["sweep_dir"], item_with_paths, rewrite)
            if not node:
                why = (
                    "the failing node is not recorded — neither the parked item nor the mirror's "
                    "remote_manifest.json names one; `rx.py fetch` of the manifest is what puts it there"
                )
            elif any(pinned):
                why = (
                    "the sbatch pins --nodelist: excluding the pinned node leaves the job unschedulable — "
                    "a user session re-places it"
                )
            # A preemptible sweep parks on the 1st NODE_FAIL (slurm_owns_requeue refused the verbatim one).
            first = "slurm_owns_requeue" in str(item.get("requeue") or "")
            fix = f"{'NODE_FAIL' if first else 'second NODE_FAIL'}: new attempt excluding {node}"
        if not local_path:
            return {
                **base,
                "decision": "residue",
                "kind": "R2",
                "guard": f"cannot stage the fix: {why}",
                "log_tail": tail[-1500:],
            }
        return {
            **base,
            "decision": "act",
            "why": fix,
            "plan": {
                "action": action,
                "experiment_id": str(item.get("experiment_id") or ""),
                "remote_sbatch": remote_path,
                "error_type": str(item.get("reason")),
                "fix": fix,
            },
        }
    if action == "slurm_reconcile":
        # sbatch is not idempotent: read the queue first, adopt what is there, re-pend only what is not.
        rc, out, _err = remote_burst(facts["pointer"] or {}, 'squeue -u $USER -h -o "%i %j %T"')
        if rc == 255:
            # Transport, not a verdict: nothing was read, so nothing is known yet. The next pass
            # asks again rather than waking a model over a dropped ssh.
            return {**base, "decision": "transport", "why": "squeue over ssh did not connect (rc 255)"}
        if rc != 0:
            return {
                **base,
                "decision": "residue",
                "kind": "R2",
                "guard": "squeue itself failed — the login node may be unhealthy",
                "log_tail": tail[-1500:],
            }
        # A job is this entry's when its NAME (squeue's second column) is the id or holds it as a token
        # (`myproj_exp_001` for exp_001, never `exp_10` for exp_1); an empty id names no job.
        exp_id = str(item.get("experiment_id") or "")
        token = re.compile(rf"(?<![A-Za-z0-9]){re.escape(exp_id)}(?![A-Za-z0-9])")
        jobs = [line.split()[:2] for line in out.splitlines() if len(line.split()) >= 2]
        matches = [job for job, name in jobs if exp_id and token.search(name)]
        jobid = matches[0] if len(matches) == 1 else None
        # The re-pend lands through `manifest_helper.py reset`, whose --sbatch is REQUIRED: a re-pend
        # with no path is not a fix that might fail, it is a command argparse rejects (exit 2) before
        # the manifest is even opened. crash.md's row says which path — "the SAME sbatch", i.e. the
        # one the entry is already pointed at, unchanged.
        sbatch = "" if jobid else submitted_sbatch(facts, item)
        own_name = sbatch_jobname(facts, sbatch) if sbatch else ""
        if len(matches) > 1 or (not jobid and own_name and any(name == own_name for _job, name in jobs)):
            # Two jobs named for the entry, or jobs of this sweep's own name (an array shares one) of which
            # none is named for it: the submit may be queued, and a re-pend would submit it twice.
            return {
                **base,
                "decision": "residue",
                "kind": "R2",
                "guard": (
                    f"the queue cannot tell whether {exp_id}'s submit landed: "
                    + (
                        f"{len(matches)} jobs are named for it ({', '.join(matches)})"
                        if len(matches) > 1
                        else f"jobs named {own_name!r} (this sweep's sbatch) are queued, none named for {exp_id}"
                    )
                    + f". A user session matches `{paths.RX_CMD} remote squeue --sweep-dir <mirror>` against the "
                    f"remote manifest, then `edit adopt --jobid <J>` or `edit reset`; never re-pend while a job "
                    f"of it may be queued"
                ),
                "log_tail": tail[-1500:],
            }
        if not jobid and not sbatch:
            return {
                **base,
                "decision": "residue",
                "kind": "R2",
                "guard": (
                    f"the submit never reached the queue and no submission script is recorded for "
                    f"{item.get('experiment_id')} — neither the parked item nor the mirror's "
                    f"remote_manifest.json names one (`rx.py fetch` of the manifest is what puts it there); "
                    f"re-pend by hand with the entry's own path: {paths.RX_CMD} edit reset "
                    f"--sweep-dir <mirror> --id {item.get('experiment_id')} --sbatch <path> "
                    f'--error-type submit_timeout --fix "submit never reached the queue; re-pending"'
                ),
                "log_tail": tail[-1500:],
            }
        return {
            **base,
            "decision": "act",
            "why": "adopting the submitted job" if jobid else "the submit never reached the queue; re-pending the same sbatch",
            "plan": {
                "action": "slurm_reconcile",
                "experiment_id": str(item.get("experiment_id") or ""),
                "adopt_jobid": jobid,
                "remote_sbatch": sbatch,
                "error_type": "submit_timeout",
                "fix": "submit never reached the queue; re-pending" if not jobid else f"adopted {jobid}",
            },
        }
    if action == "slurm_surface":
        # v2: a parked `preempted` item means the verbatim requeue budget is spent; nothing here can
        # change the partition/QoS, so the item is residue (R4) rather than an act that only marks it.
        # In a preemptible sweep the helper refuses every verbatim requeue (slurm_owns_requeue), so a
        # parked one means SLURM itself did not requeue the job.
        if "slurm_owns_requeue" in str(item.get("requeue") or ""):
            guard = (
                "preemptible sweep: SLURM did not requeue this job — a user session confirms with `rx.py remote "
                "squeue` that it is gone, then `reset` onto the same sbatch; never while it is still listed"
            )
        else:
            guard = "preemption budget spent — a user session decides (a different partition/QoS is Invariant 14)"
        return {
            **base,
            "decision": "residue",
            "kind": "R4",
            "guard": guard,
            "log_tail": tail[-1500:],
        }
    return {
        **base,
        "decision": "residue",
        "kind": "R2",
        "guard": row["guard"] or "no executor for this row",
        "log_tail": tail[-1500:],
    }


# ---------------------------------------------------------------- the v2 entry point


def idle_floor() -> float:
    """check.sh's RX_IDLE_THRESHOLD_S (lib.sh's default 120), read from the environment the pass hands
    check.sh, so a selftest floor of 3 or 0 shapes the window on both sides the same way."""
    try:
        return max(0.0, float(os.environ.get("RX_IDLE_THRESHOLD_S") or 120))
    except ValueError:
        return 120.0


def _contradictory_window(item: dict, now: float) -> dict | None:
    """A local `contradictory` is a MOMENT's disagreement until it has outlived one idle floor.

    check.sh calls a token-less process `contradictory` while its log is fresher than
    RX_IDLE_THRESHOLD_S (no nvidia-smi to corroborate) or while the GPU is still held (a context
    tearing down): every exit passes through that window, and the next pass or the next floor turns it
    into `dead` — the crash lands under its own key and this item auto-resolves as transient. Classified
    R2 at once it bought a model run per exit on a GPU-less box. So it HOLDS, dated from
    `created_at`; a disagreement that survives the floor is the real thing (a leak, a missed token) and
    goes up as residue as before. SLURM keeps its own two-tick rule in `poll`, so this is local-only.
    """
    created = common._epoch(item.get("created_at"))
    floor = idle_floor()
    if created is None or now - created >= floor:
        return None
    return {
        "decision": "hold",
        "since": created,
        "why": (
            f"contradictory for {int(now - created)}s < idle floor {int(floor)}s: check.sh cannot tell an exit "
            "from a live run until the log has been idle that long"
        ),
        "row": None,
    }


def plan(sw, item: dict, now: float | None = None) -> Plan:
    """v1's `plan_item` over an OUTBOX ITEM: act | residue | hold | transport. No writes.

    The facts v1's ladder read once per sweep are read here per item — the fix log, the manifest
    entry — because a pass triages a handful of items and a fresh read is what makes
    the entry's `attempts[]` and the recorded fixes those of THIS moment (P4b: the retry count is the
    entry's, never the fix log's). The log tail is read fresh from `item["log"]`; an unreadable log
    falls back to the excerpt the pass parked. A hold that has outlived HOLD_MAX_SECS comes back as
    residue, dated by the item's own `triage.since` (v1's ladder rule, without hold.json).
    """
    now = time.time() if now is None else now
    facts = {
        "runner": sw.backend,
        "sweep_dir": sw.dir,
        "fixes": read_fix_log(sw.dir),
        "pointer": getattr(sw, "pointer", None) or {},  # the SLURM backend's SlurmSweep carries the pointer
    }
    category = str(item.get("category") or "")
    if category == "contradictory" and facts["runner"] == "local":
        window = _contradictory_window(item, now)
        if window is not None:
            return _to_plan(window)
    experiment_id = item.get("experiment_id")
    v1_item = {
        "key": item["id"],
        "kind": V1_KINDS.get(category, "systemic"),
        "category": category,
        "experiment_id": experiment_id,
        "reason": item.get("reason"),
        "attempt": item.get("attempt"),
        "log": item.get("log") or "",
        "detail": item.get("excerpt") or "",
        "entry": manifest_entry(sw, experiment_id) if experiment_id else {},
        "wait_memory": requested_wait(item),
        "requeue": item.get("requeue"),
    }
    result = plan_item(facts, v1_item)
    if result["decision"] == "hold":
        result = _hold_or_residue(item, result, now)
    return _to_plan(result)


def requested_wait(item: dict) -> dict | None:
    """The memory wait `rx.py edit wait-memory` recorded on a crashed item (`wait_memory`: free, by, fix, at),
    while it lasts: the verb clears the item's kind, so the wait lasts until the pass gives the item a kind
    again (a failed reset, the hold run past HOLD_MAX_SECS, an escalation) or closes it with the reset.
    The record itself stays on the item as provenance; a new request starts a new wait."""
    wait = item.get("wait_memory")
    if isinstance(wait, dict) and item.get("category") == "crashed" and not item.get("kind"):
        return wait
    return None


def _hold_or_residue(item: dict, result: dict, now: float) -> dict:
    """v1 ladder step 5's HOLD_MAX rule without hold.json: the item's `triage.since` dates the hold
    (the supervisor keeps it across re-plans); past HOLD_MAX_SECS the hold stops being pacing."""
    triage = item.get("triage") if isinstance(item.get("triage"), dict) else {}
    since = common._epoch(triage.get("since")) if triage.get("verdict") == "hold" else None
    since = float(now if since is None else since)
    if now - since >= common.HOLD_MAX_SECS:
        return {
            **result,
            "decision": "residue",
            "kind": "R2",
            "guard": f"held {round((now - since) / 3600, 1)}h: the card is still saturated "
            f"({result.get('why', '')}) — relaunch it elsewhere, free the card, or escalate",
        }
    return {**result, "since": since}


def _to_plan(result: dict) -> Plan:
    decision = result["decision"]
    if decision == "act":
        spec = dict(result["plan"])
        action = spec.pop("action")
        after = result.get("residue_after") or {}
        return Plan(
            decision="act",
            action=action,
            params=spec,
            kind=after.get("kind"),
            guard=after.get("guard"),
            why=str(result.get("why") or ""),
            residue_after=after.get("kind"),
            cost="burst" if action in ACTIONS_SLURM else "free",
            row=result.get("row"),
        )
    if decision == "hold":
        return Plan(
            decision="hold", params={"since": result["since"]}, why=str(result.get("why") or ""), row=result.get("row")
        )
    if decision == "transport":
        return Plan(decision="transport", why=str(result.get("why") or ""), row=result.get("row"))
    return Plan(
        decision="residue",
        kind=result.get("kind"),
        guard=result.get("guard"),
        why=str(result.get("why") or ""),
        row=result.get("row"),
    )


# ---------------------------------------------------------------- the table as documentation

# What each scriptable row DOES, in crash.md's words — the fix column of the printed table. Numbers
# come from the constants so the documentation cannot drift from the code.
ACTION_DOC = {
    "cuda_reset": "relaunch unchanged; a second CUDA error on the same entry drops its GPU from `gpus` and re-pends it",
    "memory_gated_reset": (
        f"memory-gated reset: hold in `crashed` while the card has under {MEM_GATE_FREE_FRACTION:.0%} free (or "
        f"cannot be read), reset to `pending` once it has headroom; a hold past {common.HOLD_MAX_SECS // 3600} h is R2"
    ),
    "log_unreadable": "relaunch once to regenerate the log; no readable log after that relaunch -> escalate",
    "escalate": "escalate (the kill a hang needs is a user-session action)",
    "tyro_bool": "`--flag false` -> `--no-flag` (`--flag true` -> `--flag`) in `command`, then reset",
    "slurm_mem_bump": "new attempt with `#SBATCH --mem` x1.5, pushed, then `reset`",
    "slurm_exclude_node": (
        "new attempt appending `#SBATCH --exclude=<failing node>`, pushed, then `reset`; an sbatch pinning "
        "`--nodelist` is R2 (the exclude would leave it unschedulable)"
    ),
    "slurm_reconcile": "read `squeue` first: the job is there -> `adopt` it; absent -> re-pend the SAME sbatch",
    "slurm_surface": (
        "the verbatim requeue budget is spent -> R4: a partition/QoS change needs a user session; a preemptible "
        "sweep (`slurm_owns_requeue`): SLURM did not requeue -> R4: confirm it gone in squeue, then `reset` the same sbatch"
    ),
}


# Categories of the shared table that only one runner parks: left out of the other runner's printout.
ONE_RUNNER_ONLY = {"stalled": "local", "launch_hold": "local", "cancelled": "slurm"}


def item_instructions(backend: str) -> list[str]:
    """The instruction of every parked item that is not a crash, one line per category: what is stored on
    the item (`guard`) and printed beside it in a check-in's prompt. `table()` prints them so that a session
    with no item in front of it (Courier Mode parks nothing) reads the same text."""
    categories = [c for c in CATEGORY_RESIDUE if ONE_RUNNER_ONLY.get(c, backend) == backend]
    if backend == "slurm":
        categories += [c for c in CATEGORY_RESIDUE_SLURM if c not in categories]
    lines = []
    for category in categories:
        kind, guard = residue(backend, category)
        lines.append(f"- `{category}` [{kind or 'warning, never handed to a check-in'}] {guard}")
    if backend == "slurm":
        lines.append(f"- `<breaker>_halt` [R4] {HALT_GUARD}")
    return lines


def table(backend: str = "local") -> str:
    """The Tier-1 table as documentation: one row per reason — detection patterns verbatim, then the
    script fix and/or the judgment the model rung answers. What crash.md's table said, from the data.
    Below it, the instruction of every other parked item (`item_instructions`)."""
    rows = TRIAGE_SLURM if backend == "slurm" else TRIAGE_LOCAL
    actions = ACTIONS_SLURM if backend == "slurm" else ACTIONS_LOCAL
    out = [
        f"Tier-1 triage table — {backend} (`rx.triage.TRIAGE_{backend.upper()}`; "
        f"`{paths.RX_CMD} triage-table --backend {backend}`)",
        "",
        "| `reason` | Detection in the log tail | Tier-1 fix: script, or the judgment the model rung answers (R2) |",
        "|---|---|---|",
    ]
    for row in rows:
        detection = (
            ", ".join(f"`{p}`" for p in row["patterns"]) or f"`reason={row['reason']}` (the tick's hint; no log pattern)"
        )
        fix = []
        if row["act"]:
            fix.append(f"script: {ACTION_DOC[row['act']]}")
        if row["guard"]:
            fix.append(f"{'else ' if row['act'] else ''}judgment (R2): {row['guard']}")
        cells = (f"`{row['reason']}`", detection, "; ".join(fix))
        out.append("| " + " | ".join(cell.replace("|", "\\|") for cell in cells) + " |")
    out += [
        "",
        'Every script fix lands in the pass that saw the crash (`fix_log.json`, `by: "tick"`) and closes its '
        "item; a judgment row parks an R2 item carrying the guard; no row matched -> the entry is escalated and "
        "the item is R1 (a `Traceback` in the tail: root-cause it) or R4 (describe only).",
        f"Safety rails: at most {MAX_TIER1_RETRIES} attempts of one error class in a row on an entry (counted from "
        f"the entry's own `attempts[]`, never the fix log); a deterministic class ({', '.join(DETERMINISTIC_CLASSES)}) "
        "recurring after a recorded fix escalates on sight.",
        f"Actions the script rung may take (closed list): {', '.join(actions)}.",
    ]
    if backend == "local":
        out.append(
            'A crash item answered with `rx.py edit wait-memory --id <exp> [--free F] --fix "<why>"` hands the wait '
            "for GPU memory to the pass: it holds the item (no check-in is handed it meanwhile) until the entry's GPU "
            f"has at least the larger of {MEM_GATE_FREE_FRACTION:.0%} and F free, then resets the entry to `pending` as "
            'the `killed` row does (`by: "tick"`, carrying the requester\'s text); a wait past '
            f"{common.HOLD_MAX_SECS // 3600} h becomes the R2 item a pass-made hold becomes."
        )
    out += [
        "",
        "Instructions of the other parked items. Each is stored on its item (`guard` in `attention/<key>.json`) "
        "and printed with it in a check-in's prompt:",
        *item_instructions(backend),
    ]
    return "\n".join(out)
