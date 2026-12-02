#!/usr/bin/env python3
"""stop_guard.py — the one Stop hook's decision, run by stop_guard.sh once its front gate opens.

Two independent conditions can hold a turn open, and until this file they were two separately
registered Stop hooks (`wake_source_guard.sh` and `auditor_gate.py`) that shared ONE
`stop_hook_active` flag. Both fired on the same event, both blocked, and on the next Stop the flag
silenced whichever had not been answered — so an analyze-results block could eat the single nudge an
unwatched sweep was going to get. Here they are one hook, one re-entry gate, one decision:

  1. WAKE SOURCE (first — time-critical). A sweep in this project is still running with no live wake
     source: its clock is dead, or its check-in chain is switched off. Nobody learns anything about
     it until a human happens to look, so this reason leads.
  2. AUDITOR (second, optional). The final message presents results produced by /analyze-results
     and no results-auditor agent checked them. Nothing is running; the cost of waiting is a wrong
     number in a report, not a stalled sweep. That half lives in stop_guard_auditor.py beside this
     file and runs only when the file exists; without it this hook is the wake-source half alone.

Both true -> ONE block whose `reason` carries both, wake-source first. `stop_hook_active` gates the
merged hook exactly once: the next Stop passes silently, so each condition costs one nudge and
neither can consume the other's. The two halves are also independently fail-open — a half that
raises is dropped, never allowed to suppress the other's block.

CONTRACT
  In : hook JSON in $HOOK_INPUT (stop_guard.sh reads stdin so its front gate can see the payload);
       falls back to reading stdin when run directly. Fields used: stop_hook_active, cwd,
       session_id, transcript_path, last_assistant_message.
  Out: BLOCK   exit 0 + {"decision": "block", "reason": ..., "systemMessage": ...}
       SILENT  exit 0, no output (Claude stops normally)
       Never exit non-zero, never write to stderr: for a Stop hook both are ALSO a block, and an
       accidental one would be a block with no instructions in it.
  Env: HOOK_DIR (sibling scripts), HOOK_STATE_DIR / CLAUDE_HOOKS_STATE_DIR (registry root — the test
       seam), HOOK_PWD (cwd fallback), GATE_SWEEPS / GATE_RESULTS (which half the front gate let
       through; absent = run both, so the file works standalone).

Stop hook I/O (Claude Code 2.1.246, verified against the CLI bundle's zod schemas):
  stdin  : {session_id, transcript_path, cwd, permission_mode, hook_event_name, stop_hook_active,
            last_assistant_message?, background_tasks?, session_crons?}
  stdout : top-level {"decision": "block", "reason": ...} is the honored blocking form. The bundle
           computes `blocked` as `status === 2 || output.decision === "block"` and shows top-level
           `reason` to the model. For Stop, `hookSpecificOutput` accepts only `additionalContext` --
           a nested `decision` there does NOT block.
"""

import json
import os
import sys

HOOK_DIR = os.environ.get("HOOK_DIR") or os.path.dirname(os.path.abspath(__file__))

# ------------------------------------------------------------------ 1. wake source
# The command lines name the stack where it lives (`rx.paths`, for example ~/.claude). The
# import is guarded so a tree without the rx package beside the hooks still runs the rest of this
# file: the wake half needs rx anyway and drops out in `in_scope`.
sys.path.insert(0, os.path.dirname(HOOK_DIR))
try:
    from rx import paths, site_defaults

    # Whether a sweep with no `enabled` key has check-ins on: then "off" is an explicit opt-out. Only the
    # wake half reads it, and that half needs rx too (`in_scope`), so the fallback below leaves it unset.
    CHECKIN_DEFAULT_ON = site_defaults.CHECKIN_ENABLED
    # Braces doubled: every use below is a str.format template.
    RX = paths.RX_CMD.replace("{", "{{").replace("}", "}}")
    SWEEP_OWNER = paths.SWEEP_OWNER_CMD.replace("{", "{{").replace("}", "}}")
except Exception:  # noqa: BLE001
    paths = None
    RX = SWEEP_OWNER = "<rx not found>"
# ONE command set: a registered sweep is restarted through `rx.py start` (local) or `rx.py resume`
# (a SLURM mirror). This hook restarts nothing itself — it only names the command.
TICK_CMD = RX + " start --sweep-dir {logdir}"
SLURM_CMD = RX + " resume --sweep-dir {logdir}"
CHECKIN_CMD = RX + " checkin --sweep-dir {logdir} --enable"
# The delivery address: a check-in SendMessages its note to the owner session by name, so an
# unowned sweep has nowhere to deliver. Wording fixed by the dispatcher — resume_context.sh emits
# the same sentence, so it must stay character-identical in both.
CLAIM_CMD = "`" + SWEEP_OWNER + " --sweep-dir {dir} --claim`"
CLAIM_SENTENCE = "claim it, so its check-ins have a session to reach: " + CLAIM_CMD
# The owner is recorded but nameless: the address is the NAME, so the note reaches no session.
# Wording fixed by the dispatcher the same way CLAIM_SENTENCE is — resume_context.sh emits the same
# sentence, so it must stay character-identical in both.
NAME_SENTENCE = (
    "no session name is recorded, so its check-in notes reach no session (they stay in `checkins/`) — name this session"
    " (`/rename <name>`; the next Stop hook re-records it) or re-claim with "
    "`" + SWEEP_OWNER + " --sweep-dir {dir} --claim --session-name <name>`"
)
# "Am I a headless check-in?" — a check-in exports exactly one of these into every Bash call inside
# the run (RX_LOCAL_CHECKIN on a local sweep, RX_SLURM_CHECKIN on a mirror), and the CLI's own
# headless refusals read the same signal. Such a run CAN restart a clock (it has Bash) but owns nothing by
# construction, so it still gets blocked on a dead clock and is handed only the half it may carry
# out. A live `checkin.running` is a different fact — a check-in running somewhere, not proof that
# this session is one — and `unwatched` already handles it.
HEADLESS = bool(os.environ.get("RX_LOCAL_CHECKIN") or os.environ.get("RX_SLURM_CHECKIN"))


def beat_phrase(age):
    return "none" if age is None else f"{int(age)}s old"


def stale(age, limit):
    """A beat is stale when it is missing entirely or older than `limit` seconds."""
    return age is None or age > limit


def unwatched(sweep, common):
    """True when nothing is left to wake this sweep, it still has work to do, and it is ours to act on.

    Sets `_clock_dead` on the sweep, because the reason text forks on it and recomputing the
    per-runner threshold in two places is how the two drift apart. `common` is `rx.common`, passed in
    rather than imported so the deferred import in `wake_source_reasons` stays the only one.
    """
    if sweep.get("_verdict") == "foreign":
        return False  # someone else's sweep, or an owner we cannot settle — never this turn's problem
    if sweep["stopped"] or sweep["non_terminal"] < 1:
        return False  # deliberate stop (`sweep_status` in state.json), or done
    if sweep.get("checkin_running"):
        # A live headless check-in is mid-triage: it IS the responder right now, and it can restart
        # a dead clock itself. Nagging over it would only duplicate what it is already doing.
        return False
    if sweep["kind"] == "local":
        sweep["_clock_dead"] = stale(sweep["daemon_age_s"], common.LOCAL_STALE_SECS)
    else:
        if sweep["status"] != "running":
            return False  # halted/stopped/done: a dead supervisor is expected, not a surprise
        sweep["_clock_dead"] = stale(sweep["daemon_age_s"], 3 * float(sweep["poll_secs"] or common.DEFAULT_POLL_SECS))
    # One path, two links. A dead clock produces no events; check-ins off means the events it does
    # produce reach no session. Either alone leaves the sweep running with nobody watching it.
    # The second link counts only where check-ins are on by default: there, off is an opt-out that
    # must not go unnoticed. Where they are off by default, a live clock with check-ins off is the
    # normal state, and blocking on it would block the end of every turn of the owning session.
    return bool(sweep["_clock_dead"]) or (CHECKIN_DEFAULT_ON and not sweep.get("checkin_enabled"))


def reason_for(sweep):
    """The block text for one unwatched sweep: restart the clock, claim it, flag an opt-out.

    The head names which link broke. A dead clock carries the restart one-liner, because only the
    clock advances the sweep; a live clock with check-ins off carries no command at all — turning
    them back on is the user's call. A sweep with no recorded owner also gets the claim command,
    since a check-in delivers its note to the owner session by name. An owning session with no
    recorded name is told its notes reach no session and how to name itself. A run that IS a
    headless check-in (`HEADLESS`) owns nothing, so it gets the clock half alone. A foreign sweep
    never reaches here — `unwatched` drops it, as it does a sweep with a check-in mid-run.
    """
    logdir = sweep["logdir"]
    beat = beat_phrase(sweep["daemon_age_s"])
    reenable = CHECKIN_CMD.format(logdir=logdir)
    # Where an event lands, for the check-ins-on tail. Only the own branch knows more than this:
    # every other verdict is about a session that is not this one.
    reach = "reaches a session"
    if sweep["kind"] != "local":
        detail = f"supervisor beat {beat}, sweep_status running"
        restart = SLURM_CMD.format(logdir=logdir)
    else:
        n = sweep["non_terminal"]
        detail = f"daemon beat {beat}, {n} run{'' if n == 1 else 's'} non-terminal"
        restart = TICK_CMD.format(logdir=logdir)
    if not sweep["_clock_dead"]:
        # The clock is turning; the second link is what is missing. No command here — the only fix
        # is re-enabling check-ins, and the tail below says whose call that is.
        head = f"{logdir}: no live wake source ({detail}) — the clock runs, but nothing carries its events to a session"
    elif HEADLESS:
        # This run is a check-in wrapper's own `claude -p`: it can restart the clock, and that is the
        # whole of what it is asked for. Claiming the sweep is not a check-in's to do.
        head = f"{logdir}: no live wake source ({detail}). Restart the clock: {restart}"
    elif sweep.get("_verdict") == "claim":
        gone = sweep.get("owner_session_id")
        why = f"Its owner session ({gone}) is gone" if gone else "No owner recorded"
        head = (
            f"{logdir}: no live wake source ({detail}). {why} — "
            f"{CLAIM_SENTENCE.format(dir=logdir)} ; and restart the clock: {restart}"
        )
    else:
        # No promise about delivery here: the tail says whether the second link is on, and a head
        # that said "its check-ins reach you" would contradict it whenever they are off.
        # The fork on a recorded name mirrors `rx owner`'s responder=here|notes.
        if sweep.get("_owner_name"):
            head = (
                f"{logdir}: no live wake source ({detail}). You own this sweep, so you are its responder — "
                f"restart the clock: {restart}"
            )
            reach = "reaches this session by name"
        else:
            head = (
                f"{logdir}: no live wake source ({detail}). You own this sweep, but "
                + NAME_SENTENCE.format(dir=logdir)
                + f" ; restart the clock: {restart}"
            )
            reach = "is noted in `checkins/` but reaches no session"
    if sweep.get("checkin_enabled"):
        # " ; " and never a bare "." — the clause before it ends in a command, and a period glued to
        # a path reads as part of the path.
        return f"{head} ; check-ins are on: once the clock turns, every event {reach} through them."
    # Check-ins off: the one path from an event to a session is switched off. With check-ins on
    # by default, "off" is an explicit `--no-checkin` / `checkin --disable` / manifest edit — the
    # user's call, not something to quietly undo. Where they are off by default, off is just the default,
    # and turning them on is the user's call all the same.
    if not CHECKIN_DEFAULT_ON:
        return (
            f"{head} ; check-ins are off (the default here), so no event reaches a session: flag it, "
            f"do not turn them on yourself ({reenable} is the user's call)."
        )
    return (
        f"{head} ; check-ins are off — a deliberate opt-out: flag it, do not re-enable it "
        f"yourself ({reenable} is the user's call)."
    )


def in_scope(payload):
    """(rx modules, the cwd-matched sweeps with `_verdict` set, this session's id).

    One walk for both halves of the sweep gate — the block reasons and the name refresh — because
    each row costs a manifest read and an ownership verdict.
    """
    sys.path.insert(0, os.path.dirname(HOOK_DIR))
    # Deferred so a missing/broken module cannot take the auditor half down (the caller's except).
    from rx import common, registry  # noqa: PLC0415 — see above

    cwd = payload.get("cwd") or os.environ.get("HOOK_PWD") or os.getcwd()
    me = payload.get("session_id") or os.environ.get("CLAUDE_CODE_SESSION_ID")

    # cwd first, then ownership: the cwd test is two realpath calls, the ownership verdict reads
    # files and may walk /proc, and only a cwd-matched sweep could ever block this turn anyway.
    mine = []
    for sweep in registry.active_sweeps(os.environ.get("HOOK_STATE_DIR")):
        if not registry.under_cwd(sweep, cwd):
            continue
        verdict, info = registry.sweep_ownership(sweep, me)
        sweep["_verdict"] = verdict
        sweep["_owner_name"] = info.get("name")
        mine.append(sweep)
    return common, registry, mine, me


def wake_source_reasons(payload, scope=None):
    """One reason per sweep this session may act on that has no live wake source left."""
    common, _registry, mine, _me = scope or in_scope(payload)
    return [reason_for(s) for s in mine if unwatched(s, common)]


def refresh_owner_names(payload, scope=None) -> int:
    """Re-record the claim on each OWN sweep under cwd whose stored owner name is out of date.

    A check-in delivers its note by SendMessage to the session whose harness NAME matches the one
    the claim recorded. Renaming a session therefore silently breaks delivery until the sweep is
    re-claimed, and the Stop hook is the one place that runs in the renamed session, in the right
    cwd, on every turn. Cheap: only `own` rows are considered, and only when the name actually moved.

    Never from a headless check-in (a check-in claims nothing, by contract), and never at the cost of
    the turn — a busy `tick.lock` means "not this time", since the next Stop is a free retry. A name
    that cannot be looked up is NOT a rename: the sessions registry is incomplete by contract, and
    overwriting a good recorded name with null would break the very delivery this repairs.
    """
    if HEADLESS:
        return 0
    _common, _registry, mine, me = scope or in_scope(payload)
    if not me:
        return 0
    sys.path.insert(0, os.path.dirname(HOOK_DIR))
    import sweep_owner  # noqa: PLC0415 — the sole writer of the owner_* fields

    name = sweep_owner.session_name(me)
    if not name:
        return 0
    refreshed = 0
    for sweep in mine:
        if sweep.get("_verdict") != "own":
            continue
        logdir = sweep["logdir"]
        if sweep_owner.read_owner(logdir).get("name") == name:
            continue
        # The session id from the payload, not from the environment: a hook process need not carry
        # CLAUDE_CODE_SESSION_ID, and `own` already proved that `me` is the recorded owner.
        written, _detail = sweep_owner.claim(logdir, sweep_owner.current_session(me, name=name), lock_wait=3)
        refreshed += 1 if written else 0
    return refreshed


# ------------------------------------------------------------------ 2. auditor (optional)
def load_auditor():
    """The results-auditor half (stop_guard_auditor.py beside this file), or None when the file is absent."""
    if HOOK_DIR not in sys.path:
        sys.path.insert(0, HOOK_DIR)
    try:
        import stop_guard_auditor  # noqa: PLC0415 — optional by design
    except ModuleNotFoundError as exc:
        if exc.name != "stop_guard_auditor":
            raise
        return None
    return stop_guard_auditor


# ------------------------------------------------------------------ the one decision
def gate_open(name):
    """Which half stop_guard.sh let through. Absent = open, so the file also runs standalone."""
    return os.environ.get(name, "1") == "1"


def decide(payload):
    """Return the single block payload for this Stop event, or None to let the turn end."""
    if payload.get("stop_hook_active"):
        return None  # already blocked once this turn — one gate for the WHOLE hook, never a loop

    reasons = []
    messages = []

    # Wake source first: a sweep with nobody watching it is the time-critical half, and its reason
    # leads the block. Each half is wrapped on its own — a half that raises is dropped, never
    # allowed to swallow the other half's block (that swallowing is the bug this file exists to fix).
    wake = []
    if gate_open("GATE_SWEEPS"):
        scope = None
        try:
            scope = in_scope(payload)
            wake = wake_source_reasons(payload, scope)
        except Exception:
            wake = []
        # Its own arm: a claim that cannot be recorded may not cost the turn its block, and a block
        # that was already computed may not be lost to a write that failed.
        try:
            refresh_owner_names(payload, scope)
        except Exception:
            pass
    if wake:
        reasons.extend(wake)
        messages.append(f"Stop blocked: {len(wake)} sweep{'' if len(wake) == 1 else 's'} left with no live wake source.")

    if gate_open("GATE_RESULTS"):
        auditor = None
        try:
            auditor = load_auditor()
            audit = auditor.auditor_reason(payload) if auditor else None
        except Exception:
            audit = None
        if audit:
            reasons.append(audit)
            messages.append(auditor.AUDITOR_MESSAGE)

    if not reasons:
        return None
    return {"decision": "block", "reason": "\n".join(reasons), "systemMessage": " ".join(messages)}


def main():
    raw = os.environ.get("HOOK_INPUT")
    if raw is None:
        raw = sys.stdin.read()
    payload = json.loads(raw or "{}")
    if not isinstance(payload, dict):
        payload = {}
    result = decide(payload)
    if result:
        sys.stdout.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        pass  # a hook that cannot read its own input must never block the turn
    sys.exit(0)
