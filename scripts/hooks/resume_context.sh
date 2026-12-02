#!/usr/bin/env bash
# resume_context.sh — PostCompact + SessionStart(compact|resume|fork) hook: re-inject what a
# context reset just erased. Two things survive compaction on disk but not in the transcript:
#   1. (optional) the RESUME PROTOCOL of an open study — resume_context_ledger.py beside this file,
#      loaded only when that file exists; without it this hook reports sweeps alone;
#   2. what is happening on a sweep that kept running while the context that was watching it died.
# It reports; it never acts. A resume that OWNS a sweep is told it is the sweep's responder — the
# clock (the sweep's supervisor, local or SLURM) hands every event to a headless `claude -p` check-in,
# and that check-in delivers its note to the owner session by name; with no name recorded the note
# reaches no session, and the owning resume is told how to name itself — and a resume that does not
# own the sweep is told to keep its hands off. Ownership is the sweep's own recorded claim
# (sweep_owner.py), never cwd containment: every session in a shared repo satisfies that, so
# inferring ownership from it hands one sweep to every resumed session at once. cwd is the SCOPE
# filter (which sweeps this session might care about); the recorded owner is the AUTHORITY filter
# (which of them it may act on). An UNCLAIMED sweep is the one case with a command attached: a
# check-in addresses the owner session by name, so until someone claims it its notes stay in
# `checkins/` and reach no session. A run that IS a check-in claims nothing — recognized by the
# `RX_LOCAL_CHECKIN` / `RX_SLURM_CHECKIN` env marker its wrapper exports, not by a live
# `checkin.running`, which only means a check-in is running somewhere and is reported as context.
# With check-ins on (a pointer with no limits.checkin block, or a manifest with no `checkin` block,
# follows `site_defaults.CHECKIN_ENABLED`), a sweep's line points at the last check-in note (and, for the owner,
# counts the trailing notes that were never delivered) and at where its
# open items live (`rx.py status`); with them off, it flags the opt-out and names what would
# re-enable it without asking for that to be done — turning check-ins back on is the user's call.
#
# CONTRACT
#   In : hook JSON on stdin (hook_event_name, cwd, and for SessionStart `source`; SessionStart
#        input carries no permission_mode).
#   Out: exit 0 with the context to inject when there is something to say, otherwise exit 0 with
#        NO output. The shape depends on the event, because the harness validates hookEventName:
#          SessionStart -> {"hookSpecificOutput": {"hookEventName": "SessionStart",
#                            "additionalContext": ...}, "additionalContext": ...} (identical text;
#                          the top-level alias is there so either reader picks it up)
#          PostCompact  -> {"additionalContext": ...} ONLY. A nested block naming "PostCompact" is
#                          rejected outright, and relabeling it "SessionStart" on a PostCompact
#                          run is untested against the harness — so the nested form is omitted.
#   Env: CLAUDE_HOOKS_STATE_DIR   registry root (default $CLAUDE_CONFIG_DIR/state, else ~/.claude/state)
#                                 — the test seam.
#   Never fails: any error, missing python3, or unreadable state -> exit 0, silent.
#
# Wire it up in settings.json (this script does NOT edit settings.json):
#   "PostCompact":  [{"matcher": "", "hooks": [{"type": "command", "command": "bash <plugin>/scripts/hooks/resume_context.sh"}]}]
#   "SessionStart": [{"matcher": "compact|resume|fork", "hooks": [{"type": "command", "command": "bash <plugin>/scripts/hooks/resume_context.sh"}]}]

set -u

# This file's directory by expansion alone (no subshell, no `dirname`): the front gate needs it to
# see whether the optional ledger half is installed.
case "$0" in */*) SELF_DIR="${0%/*}" ;; *) SELF_DIR=. ;; esac

STATE_DIR="${CLAUDE_HOOKS_STATE_DIR:-${CLAUDE_CONFIG_DIR:-$HOME/.claude}/state}"

# ---------------------------------------------------------------- front gate
# Pure bash builtins: no stdin read, no subprocess, no interpreter start. The overwhelmingly
# common case is a session with no sweeps and no ledger, and that case must cost ~nothing.
# `$PWD` is the session cwd the harness launched us in; the JSON `cwd` is authoritative past
# the gate and is what the ledger scan below actually walks.
# `sweeps.json` is the registry — every sweep of either backend lands there.
gate=0
if [ -s "$STATE_DIR/sweeps.json" ]; then
  # "> 3 bytes" == more than an empty `{}` (with or without a trailing newline), read without
  # spawning stat: grab at most 4 bytes, NUL as the delimiter so a newline counts as content.
  probe=""
  IFS= read -r -d '' -n 4 probe < "$STATE_DIR/sweeps.json" 2>/dev/null || true
  [ ${#probe} -gt 3 ] && gate=1
fi
if [ "$gate" = 0 ] && [ -f "$SELF_DIR/resume_context_ledger.py" ]; then
  # The ledger half's probe, only while that half is installed. LEDGER.md is checked whether or not a
  # sweep is registered: a study can be mid-round with nothing launched. Globs only, depth <= 3
  # (logs/<date>_<topic>/LEDGER.md), no `find` process.
  for candidate in "$PWD"/LEDGER.md "$PWD"/*/LEDGER.md "$PWD"/*/*/LEDGER.md; do
    if [ -f "$candidate" ]; then gate=1; break; fi
  done
fi
[ "$gate" = 1 ] || exit 0

# ---------------------------------------------------------------- past the gate
command -v python3 >/dev/null 2>&1 || exit 0
HOOK_DIR=$(cd "$(dirname "$0")" && pwd) || exit 0
HOOK_INPUT=$(cat 2>/dev/null) || HOOK_INPUT=""

HOOK_INPUT="$HOOK_INPUT" HOOK_DIR="$HOOK_DIR" HOOK_STATE_DIR="$STATE_DIR" HOOK_PWD="$PWD" \
python3 - <<'PY' 2>/dev/null || exit 0
import sys

# `python3 -` puts the working directory first on sys.path, and the hook runs in whatever project the
# session opened: a json.py there would be imported below. Drop it before any import that reads the path.
sys.path[:] = [p for p in sys.path if p not in ("", ".")]

import json  # noqa: E402
import os  # noqa: E402

sys.path.insert(0, os.path.dirname(os.environ["HOOK_DIR"]))
from rx import common, paths, registry  # noqa: E402

# The optional ledger half (resume_context_ledger.py beside this hook): absent -> no ledger lines.
sys.path.insert(0, os.environ["HOOK_DIR"])
try:
    import resume_context_ledger as ledger  # noqa: E402
except ModuleNotFoundError as exc:
    if exc.name != "resume_context_ledger":
        raise
    ledger = None

# The command lines name the stack where it lives (`rx.paths`, for example ~/.claude).
# Braces doubled: every use below is a str.format template.
RX = paths.RX_CMD.replace("{", "{{").replace("}", "}}")
SWEEP_OWNER = paths.SWEEP_OWNER_CMD.replace("{", "{{").replace("}", "}}")
CHECKIN_CMD = RX + " checkin --sweep-dir {mirror} --enable"
NEXT_READ = "`" + RX + " status --sweep-dir {dir}`"
# The delivery address: a check-in SendMessages its note to the owner session by name, so an
# unowned sweep has nowhere to deliver. Wording fixed by the dispatcher — stop_guard.py emits the
# same sentence, so it must stay character-identical in both.
CLAIM_CMD = "`" + SWEEP_OWNER + " --sweep-dir {dir} --claim`"
CLAIM_SENTENCE = "claim it, so its check-ins have a session to reach: " + CLAIM_CMD
# The owner is recorded but nameless: the address is the NAME, so the note reaches no session.
# Wording fixed by the dispatcher the same way CLAIM_SENTENCE is — stop_guard.py emits the same
# sentence, so it must stay character-identical in both.
NAME_SENTENCE = (
    "no session name is recorded, so its check-in notes reach no session (they stay in `checkins/`) — name this session"
    " (`/rename <name>`; the next Stop hook re-records it) or re-claim with "
    "`" + SWEEP_OWNER + " --sweep-dir {dir} --claim --session-name <name>`"
)
# The two tails for a sweep this session does not own. The head (clock beat + check-in state) is
# built for all three verdicts and already carries the sweep dir, so neither of these repeats it.
# The opening clause names WHY, because a recorded-but-unreachable owner and an unowned sweep are
# different situations; the instruction after the dash is the same either way.
FOREIGN_TAIL = " {who} — hands off: report events, never triage, never claim."
CLAIM_TAIL = " {why} — unclaimed. If it is yours, {claim}. Read {next_read} first."
# "Am I a headless check-in?" — a check-in exports exactly one of these into every Bash call inside
# the run (RX_LOCAL_CHECKIN on a local sweep, RX_SLURM_CHECKIN on a mirror), and the CLI's own
# headless refusals read the same signal. A headless run owns nothing by construction, so the claim
# sentence must never be addressed to one.
# A live `checkin.running` is NOT this signal and must not stand in for it: it says a check-in is
# running SOMEWHERE, not that this session is it. An owner session resuming while a check-in happens
# to be mid-run is still the sweep's responder and is told so.
HEADLESS = bool(os.environ.get("RX_LOCAL_CHECKIN") or os.environ.get("RX_SLURM_CHECKIN"))

CHECKIN_TAIL_LINES = 200  # only the newest records matter; bounds the read on a long log
UNDELIVERED_SENTENCE = (
    " The {n} newest check-in note{s} reached no session — read {them} unless already read: `{dir}/checkins/<stamp>.md` (`"
    + RX
    + " checkin --sweep-dir {dir} --log` lists the last 10)."
)


def undelivered_count(logdir):
    """Length of the run of records at the END of checkins.jsonl that were not delivered.

    Walk newest to oldest and stop at the first record whose `delivery.ok` is exactly True. A record
    whose `ok` is missing, None or False counts, whatever its mode; a record with no `delivery` key
    (older format) stops the walk uncounted. Missing, unreadable or corrupt input -> 0.
    """
    try:
        from collections import deque

        with open(os.path.join(logdir, "checkins.jsonl"), errors="replace") as f:
            tail = deque(f, maxlen=CHECKIN_TAIL_LINES)
        records = []
        for line in tail:
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if isinstance(rec, dict):
                records.append(rec)
        count = 0
        for rec in reversed(records):
            delivery = rec.get("delivery")
            if not isinstance(delivery, dict):
                if "delivery" not in rec:
                    break
                delivery = {}
            if delivery.get("ok") is True:
                break
            count += 1
        return count
    except Exception:
        return 0


def checkin_line(sweep, verdict, owner=None, name=None):
    """The line for a sweep of either kind: what the clock is doing, then what this session may do.

    The HEAD (clock beat, check-in state) is the same for every verdict — it is what the resumed
    context lost, and it is worth reporting whoever owns the sweep. Only the TAIL forks:
      own      this session is the recorded owner, so it is the responder: the sweep's check-ins
               deliver their notes here, and it says where to read what happened while it was gone.
               The responder sentence needs a recorded NAME, which is the delivery address — without
               one the notes reach no session, and the line says how to name the session instead.
      foreign  another session's sweep, or an owner whose liveness cannot be settled: report
               events, never triage, never claim. Its check-in opt-out is that owner's to flag, not
               this session's, so the nag is suppressed too.
      claim    nobody owns it: claiming is what gives its check-ins a session to reach.
    `HEADLESS` is checked FIRST and beats all three: a run carrying a check-in wrapper's env marker
    claims nothing whoever owns the sweep. A live `checkin.running` only adds a mention — useful
    context, never a reason to withhold the rest of the line.
    """
    logdir = sweep["logdir"]
    clock = "daemon" if sweep["kind"] == "local" else "supervisor"
    reenable = CHECKIN_CMD.format(mirror=logdir)
    next_read = NEXT_READ.format(dir=logdir)
    # A deliberately stopped sweep with work left is still listed (its unfinished runs are its owner's
    # business), and says so: a silent clock there is a stop, not a death.
    stopped = "sweep stopped; " if sweep.get("stopped") else ""
    head = f"{logdir}: {stopped}{clock} beat {common.age_text(sweep['daemon_age_s'])}; "
    running = " A headless check-in is mid-run." if sweep.get("checkin_running") else ""
    if HEADLESS:
        tail = f"{running} This run is a headless check-in, which claims nothing. Read {next_read} first."
    elif verdict == "foreign":
        who = f"Managed by session {owner}" if owner else "Another session owns it"
        tail = running + FOREIGN_TAIL.format(who=who)
    elif verdict == "claim":
        why = f"Its owner session ({owner}) is gone" if owner else "No owner recorded"
        tail = running + CLAIM_TAIL.format(
            why=why, claim=CLAIM_SENTENCE.format(dir=logdir), next_read=next_read
        )
    else:
        # "addressed to", not "delivered here": with check-ins off the off-branch below says
        # nothing is arriving, and the two clauses must not contradict each other.
        # The fork on a recorded name mirrors `rx owner`'s responder=here|notes.
        if name:
            tail = (
                f"{running} You own this sweep, so you are its responder — its check-in notes are"
                f" addressed to this session. Read {next_read} first."
            )
        else:
            tail = (
                f"{running} You own this sweep, but "
                + NAME_SENTENCE.format(dir=logdir)
                + f". Read {next_read} first."
            )
        missed = undelivered_count(logdir)
        if missed:
            many = missed > 1
            tail += UNDELIVERED_SENTENCE.format(
                n=f"{missed}+" if missed >= CHECKIN_TAIL_LINES else missed,  # the read is capped
                s="s" if many else "",
                them="them" if many else "it",
                dir=logdir,
            )
    if not sweep.get("checkin_enabled"):
        if verdict == "foreign" and not HEADLESS:
            return head + "check-ins off (the owner session's opt-out to flag, not this one's)." + tail
        if not common.DEFAULT_CHECKIN_LIMITS["enabled"]:
            # Off by default here: no opt-out to speak of, and turning them on is the user's call.
            return (
                head + "check-ins off (the default here), so nothing reaches a session at all: flag it, "
                f"do not turn them on yourself ({reenable} is the user's call)." + tail
            )
        return (
            head + "check-ins off — a deliberate opt-out, so nothing reaches a session at all by the "
            f"user's choice: flag it, do not re-enable it yourself ({reenable} is the user's call)." + tail
        )
    last = sweep.get("last_checkin") or {}
    if last:
        triggers = ", ".join(last.get("triggers") or []) or "unknown trigger"
        recap = f"last {triggers} {last.get('outcome') or 'unknown'} {common.age_text(last.get('age_s'))}"
        if last.get("note_path"):
            recap += f", note {last['note_path']}"
    else:
        recap = "no check-in yet"
    return head + f"headless check-ins on — {recap}." + tail


def main():
    payload = json.loads(os.environ.get("HOOK_INPUT") or "{}")
    if not isinstance(payload, dict):
        payload = {}
    event = payload.get("hook_event_name") or "SessionStart"
    cwd = payload.get("cwd") or os.environ.get("HOOK_PWD") or os.getcwd()
    me = payload.get("session_id") or os.environ.get("CLAUDE_CODE_SESSION_ID")

    lines = ledger.lines(cwd) if ledger else []
    for sweep in registry.active_sweeps(os.environ.get("HOOK_STATE_DIR")):
        # cwd is the SCOPE filter (is this sweep any of this project's business), the recorded
        # owner is the AUTHORITY filter (may this session act on it).
        if sweep["non_terminal"] < 1 or not registry.under_cwd(sweep, cwd):
            continue
        verdict, info = registry.sweep_ownership(sweep, me)
        lines.append(checkin_line(sweep, verdict, info.get("owner"), info.get("name")))
    if not lines:
        return  # nothing to say: no output at all, so nothing is prepended to the system message
    context = "\n".join(lines)
    out = {}
    if event == "SessionStart":
        out["hookSpecificOutput"] = {"hookEventName": "SessionStart", "additionalContext": context}
    out["additionalContext"] = context  # the only form PostCompact accepts; a SessionStart alias
    print(json.dumps(out))


try:
    main()
except Exception:
    pass  # a hook that cannot read state stays silent rather than spraying into the context
PY
exit 0
