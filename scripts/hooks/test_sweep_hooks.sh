#!/usr/bin/env bash
# test_sweep_hooks.sh — fixture test for stop_guard.sh (the one Stop hook) and resume_context.sh
# (PostCompact / SessionStart). Builds a throwaway state dir + sweep logdirs, drives both hooks
# with real hook JSON on stdin, and checks the decision each time.
#
# The Stop cases below are the guard's WAKE-SOURCE half. Its optional auditor half has its own fixture
# suite (test_auditor_gate.sh, same hook), which also holds the M cases where the two halves meet; the
# optional study-ledger half of resume_context.sh has test_resume_ledger.sh. The A cases at the end
# run both hooks with neither optional half installed.
#
#   bash <plugin>/scripts/hooks/test_sweep_hooks.sh [fixture-root]
#
# One PASS/FAIL line per case; exits 1 if any case failed. Touches nothing outside the fixture
# root (default: this session's scratchpad) — CLAUDE_HOOKS_STATE_DIR points both hooks at the
# fixture registries, so the real ~/.claude/state is never read.

set -u

HOOKS_DIR=$(cd "$(dirname "$0")" && pwd)
GUARD="$HOOKS_DIR/stop_guard.sh"
# The command lines the hooks print, as `rx.paths` spells them for this tree (`python3
# <plugin>/scripts/rx.py` in the live setup; test_paths.py pins that spelling).
RX_CMD=$(python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); from rx import paths; print(paths.RX_CMD)' "$HOOKS_DIR/..")
SWEEP_OWNER_CMD=$(python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); from rx import paths; print(paths.SWEEP_OWNER_CMD)' "$HOOKS_DIR/..")
# What a sweep with no `enabled` key reads as (`rx.site_defaults.CHECKIN_ENABLED`: on where that is True,
# off where a distribution ships it so), and the context phrase the resume hook prints for that reading.
CHECKIN_DEFAULT=$(python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); from rx import site_defaults; print("on" if site_defaults.CHECKIN_ENABLED else "off")' "$HOOKS_DIR/..")
if [ "$CHECKIN_DEFAULT" = on ]; then DEFAULT_PHRASE="headless check-ins on"; else DEFAULT_PHRASE="check-ins off (the default here)"; fi
# What both hooks say about a sweep whose check-ins are off: an opt-out where the default is on,
# the default where it is off (the hooks read only the merged value, so an explicit false reads the same).
if [ "$CHECKIN_DEFAULT" = on ]; then OFF_FLAG="deliberate opt-out"; else OFF_FLAG="off (the default here)"; fi
# A LIVE clock with check-ins off. Where check-ins are on by default that is an opt-out nobody may miss,
# so the Stop guard blocks on it; where they are off by default it is the normal state of a sweep, and the
# guard stays silent (it would otherwise block the end of every turn). check_block / check_silent are
# defined further down, before the first case.
check_second_link() {  # check_second_link <label> <output>
  if [ "$CHECKIN_DEFAULT" = on ]; then check_block "$1" "$2" "the clock runs, but nothing carries its events to a session"
  else check_silent "$1" "$2"; fi
}
RESUME="$HOOKS_DIR/resume_context.sh"
# A throwaway root, made fresh per run. `mktemp -d` rather than a fixed path: a stale scratchpad
# path from whichever session last edited this file is not a fixture root, and two runs at once must
# not share one. An explicit $1 still wins, for looking at what a failing run left behind.
FIX="${1:-}"
[ -n "$FIX" ] || FIX="$(mktemp -d "${TMPDIR:-/tmp}/hookfix-XXXXXX")" || exit 1

FAILURES=0
CASES=0
LAST_RC=0

pass() { CASES=$((CASES + 1)); echo "PASS: $1"; }
fail() { CASES=$((CASES + 1)); FAILURES=$((FAILURES + 1)); echo "FAIL: $1"; [ -n "${2:-}" ] && echo "      $2"; }

# ---------------------------------------------------------------- fixture
rm -rf "$FIX"
mkdir -p "$FIX/local/logs/2026-08-26_t" "$FIX/slurm/mirror-t" \
         "$FIX/elsewhere" "$FIX/state/slurm-experiments" "$FIX/state-slurm/slurm-experiments" \
         "$FIX/state-empty" "$FIX/sessions" || exit 1

NOW=$(date +%s)
LOGDIR="$FIX/local/logs/2026-08-26_t"
MANIFEST="$LOGDIR/manifest.json"
STATE="$FIX/state"
STATE_SLURM="$FIX/state-slurm"
STATE_EMPTY="$FIX/state-empty"
MIRROR="$FIX/slurm/mirror-t"
# Fixture sessions registry: liveness verdicts are settled against THIS dir, never the real
# ~/.claude/sessions, so no case can be decided by whatever happens to be running on the machine.
SESSIONS="$FIX/sessions"

# The claim sentence, in the dispatcher's fixed wording. Both hooks must emit it
# character-for-character, so the assertions match the whole sentence including the sweep dir, not
# just the script name. Built here rather than inlined so a `case` pattern never has to quote the
# backticks.
claim_sentence() {  # claim_sentence <dir>
  printf 'claim it, so its check-ins have a session to reach: `%s --sweep-dir %s --claim`' "$SWEEP_OWNER_CMD" "$1"
}
CLAIM_LOCAL=$(claim_sentence "$LOGDIR")
CLAIM_MIRROR=$(claim_sentence "$MIRROR")

write_manifest() {  # write_manifest <status> [checkin-block-json | none]
  # No second argument writes check-ins ON explicitly, so a case about something else does not depend
  # on the tree's default; `none` writes no block at all, for the cases about that default.
  local ck=", \"checkin\": {\"enabled\": true}"
  [ -n "${2:-}" ] && ck=", \"checkin\": $2"
  [ "${2:-}" = none ] && ck=""
  cat > "$MANIFEST" <<JSON
{"sweep_name": "2026-08-26_t", "project_root": "$FIX/local",
 "experiments": [{"id": "exp_1", "status": "$1", "attempts": []}]$ck}
JSON
}
v2_register() {  # v2_register <state-dir> <sweep-dir> <backend> <name> — one row in sweeps.json
  # Written directly rather than through `registry.register`, which takes sweeps.json.lock: case 1c
  # asserts no hook ever creates that lock, and a fixture that created it would mask the regression.
  python3 - "$@" <<'PY'
import json, os, sys

state, sweep_dir, backend, name = sys.argv[1:5]
with open("/etc/machine-id") as f:
    host = f.read().strip()
path = os.path.join(state, "sweeps.json")
try:
    with open(path) as f:
        rows = json.load(f)
except OSError:
    rows = {}
rows[os.path.abspath(sweep_dir)] = {"backend": backend, "name": name, "host": host, "registered_at": 0}
os.makedirs(state, exist_ok=True)
with open(path, "w") as f:
    json.dump(rows, f, indent=1)
PY
}

v2_beat() {  # v2_beat <sweep-dir> <age_s> — the ONE v2 heartbeat, both backends
  printf '{"ts": %s, "pid": 1, "start_ticks": 1, "pass": 3}' "$((NOW - $2))" > "$1/heartbeat"
}

# A check-in mid-run is a HELD `checkin.lock` — `registry.checkin_running` answers by probing the
# flock, so the fixture has to hold a real one from another process. The holder writes the marker
# file only after the lock is taken, which is what the wait below blocks on.
cat > "$FIX/hold_lock.py" <<'PY'
import fcntl, os, sys, time

fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT, 0o644)
fcntl.flock(fd, fcntl.LOCK_EX)
with open(sys.argv[2], "w"):
    pass
time.sleep(600)
PY
LOCK_HOLDER=""
hold_checkin_lock() {  # hold_checkin_lock <sweep-dir>
  rm -f "$FIX/lock.taken"
  python3 "$FIX/hold_lock.py" "$1/checkin.lock" "$FIX/lock.taken" &
  LOCK_HOLDER=$!
  for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
    [ -e "$FIX/lock.taken" ] && return 0
    sleep 0.1
  done
  return 1
}
release_checkin_lock() {  # release_checkin_lock <sweep-dir>
  [ -n "$LOCK_HOLDER" ] && kill -15 "$LOCK_HOLDER" 2>/dev/null
  wait "$LOCK_HOLDER" 2>/dev/null
  LOCK_HOLDER=""
  rm -f "$1/checkin.lock" "$FIX/lock.taken"
}

write_manifest running
v2_register "$STATE" "$LOGDIR" local 2026-08-26_t

# the slurm mirror's own files, and its row in the same registry
echo '{"sweep_name": "mirror-t", "limits": {"poll_secs": 300, "checkin": {"enabled": true}}}' > "$MIRROR/pointer.json"
echo '{"sweep_status": "running"}' > "$MIRROR/state.json"
v2_register "$STATE_SLURM" "$MIRROR" slurm t

# ---------------------------------------------------------------- ownership fixtures
# The durable claim lives in the sweep's own pointer.json / manifest.json (sweep_owner.py's
# contract), and liveness is three-valued: only a sessions-registry entry whose pid+procStart no
# longer match proves an owner dead. These three helpers build exactly those three ingredients —
# the recorded claim, the registry entry, and a live process to point them at.
write_owner_fields() {  # write_owner_fields <pointer-or-manifest> <session-id|none> [owner-pid] [recorded-at]
  python3 - "$@" <<'PY'
import json, sys


def proc_start(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            return int(f.read().rsplit(")", 1)[1].split()[19])
    except OSError:
        return None


path, sid = sys.argv[1], sys.argv[2]
pid = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] else None
with open(path) as f:
    doc = json.load(f)
with open("/etc/machine-id") as f:
    doc["owner_host"] = f.read().strip()
doc["owner_session_id"] = None if sid == "none" else sid
doc["owner_pid"] = pid
doc["owner_proc_start"] = proc_start(pid) if pid else None
# When the claim was recorded. 0 (the default) means "never recorded", which is what every case
# below wants: the liveness ladder's pre-boot rung then does not fire and the claim is settled by
# the pid/registry rungs alone. A 4th argument dates the claim — 1 is 1970, older than any btime.
doc["owner_recorded_at"] = int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] else 0
with open(path, "w") as f:
    json.dump(doc, f, indent=1)
PY
}

# The name is the DELIVERY ADDRESS, recorded separately from the claim above (which never touches
# it), because a session can be renamed without the claim changing hands. `none` removes the key,
# i.e. the nameless owner every write_owner_fields fixture leaves behind.
write_owner_name() {  # write_owner_name <pointer-or-manifest> <name|none>
  python3 - "$@" <<'PY'
import json, sys

path, name = sys.argv[1], sys.argv[2]
with open(path) as f:
    doc = json.load(f)
if name == "none":
    doc.pop("owner_session_name", None)
else:
    doc["owner_session_name"] = name
with open(path, "w") as f:
    json.dump(doc, f, indent=1)
PY
}

write_session_file() {  # write_session_file <session-id> <pid> [name] — one ~/.claude/sessions/*.json entry
  python3 - "$SESSIONS" "$@" <<'PY'
import json, os, sys


def proc_start(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            return int(f.read().rsplit(")", 1)[1].split()[19])
    except OSError:
        return None


d, sid, pid = sys.argv[1], sys.argv[2], int(sys.argv[3])
# The harness NAME, optional: it is what a check-in SendMessages to, and what the Stop hook's
# refresh compares the recorded claim against. Absent -> no name, the shape most entries have.
name = sys.argv[4] if len(sys.argv) > 4 else None
os.makedirs(d, exist_ok=True)
with open("/etc/machine-id") as f:
    mid = f.read().strip()
# A dead pid has no starttime left to record, so the entry keeps a placeholder — which is exactly
# the shape that PROVES death: the registry says pid+procStart, and neither is there any more.
start = proc_start(pid)
with open(os.path.join(d, f"{pid}.json"), "w") as f:
    json.dump(
        {
            "pid": pid,
            "sessionId": sid,
            "name": name,
            "procStart": str(start if start is not None else 1),
            "pidDomain": f"linux:{mid}:pid:[4026531836]",
        },
        f,
    )
PY
}

spawn_fake_owner() {  # a live stand-in for an owner session's process; prints its pid
  # stdout goes to /dev/null, never to the caller's command substitution: the child outlives this
  # function and $( ) waits for EOF on that pipe, not for this function's return.
  python3 -c 'import time; time.sleep(300)' fake-owner-session >/dev/null 2>&1 &
  printf '%s' "$!"
}

dead_pid() {  # a pid that has certainly exited — the "provably gone owner" ingredient
  sh -c ':' &
  local p=$!
  wait "$p" 2>/dev/null
  printf '%s' "$p"
}

# ---------------------------------------------------------------- drivers
stop_json() {  # stop_json <cwd> <stop_hook_active> <session-id>
  printf '{"session_id":"%s","transcript_path":"/dev/null","cwd":"%s","permission_mode":"default","hook_event_name":"Stop","stop_hook_active":%s}' "$3" "$1" "$2"
}

# Both runners take an optional trailing <headless-marker>: RX_LOCAL_CHECKIN or RX_SLURM_CHECKIN,
# exported =1 for that one hook run. That is the marker a check-in wrapper puts into every Bash call
# inside its `claude -p` (RX_LOCAL_CHECKIN on a local sweep, RX_SLURM_CHECKIN on a mirror), and it is
# how both hooks tell "this run IS a headless check-in" from "a check-in is running somewhere".
# Omitted -> an ordinary owner session; the placeholder name is set instead so `env` always has an
# assignment to take, and no hook reads it.
#
# Both also take an optional trailing <session-id> (default t) — the payload's `session_id`, which
# is the session each hook asks "is this sweep mine?" about. Pass "" for the marker to skip it.
#
# Callers must use `OUT=$(run_stop ...); LAST_RC=$?` — a command substitution runs in a subshell,
# so the runner cannot set LAST_RC itself; it returns the hook's exit code instead.
run_stop() {  # run_stop <state-dir> <cwd> <stop_hook_active> [headless-marker] [session-id]
  local out rc marker="${4:-}"
  [ -n "$marker" ] || marker=RX_HOOK_TEST_NO_MARKER
  out=$(stop_json "$2" "$3" "${5:-t}" \
        | (cd "$2" && env CLAUDE_HOOKS_STATE_DIR="$1" CLAUDE_HOOKS_SESSIONS_DIR="$SESSIONS" \
                         "$marker=1" bash "$GUARD" 2>&1))
  rc=$?
  printf '%s' "$out"
  return $rc
}

run_resume() {  # run_resume <state-dir> <cwd> <event> [headless-marker] [session-id]
  local out rc marker="${4:-}"
  [ -n "$marker" ] || marker=RX_HOOK_TEST_NO_MARKER
  out=$(printf '{"session_id":"%s","transcript_path":"/dev/null","cwd":"%s","hook_event_name":"%s","session_start_reason":"compact"}' "${5:-t}" "$2" "$3" \
        | (cd "$2" && env CLAUDE_HOOKS_STATE_DIR="$1" CLAUDE_HOOKS_SESSIONS_DIR="$SESSIONS" \
                         "$marker=1" bash "$RESUME" 2>&1))
  rc=$?
  printf '%s' "$out"
  return $rc
}

check_block() {  # check_block <label> <output> <needle>
  if [ "$LAST_RC" != 0 ]; then fail "$1" "exit $LAST_RC (a Stop hook must always exit 0)"; return; fi
  if python3 - "$2" "$3" <<'PY'
import json, sys
doc = json.loads(sys.argv[1])
assert doc.get("decision") == "block", f"decision={doc.get('decision')!r}"
assert sys.argv[2] in doc.get("reason", ""), "needle missing from reason"
PY
  then pass "$1"; else fail "$1" "output: $2"; fi
}

check_silent() {  # check_silent <label> <output>
  if [ "$LAST_RC" != 0 ]; then fail "$1" "exit $LAST_RC"; elif [ -n "$2" ]; then fail "$1" "expected no output, got: $2"
  else pass "$1"; fi
}

# The output SHAPE is event-dependent and asserted here, so every context case also pins it:
#   SessionStart -> nested hookSpecificOutput with hookEventName "SessionStart", plus the top-level
#                   alias, both carrying identical text.
#   PostCompact  -> top-level additionalContext ONLY. The harness rejects a nested block naming
#                   "PostCompact", and relabeling it is untested — so no nested block at all.
check_context() {  # check_context <label> <output> <needle> [event=PostCompact]
  if [ "$LAST_RC" != 0 ]; then fail "$1" "exit $LAST_RC"; return; fi
  if python3 - "$2" "$3" "${4:-PostCompact}" <<'PY'
import json, sys
doc = json.loads(sys.argv[1])
top = doc.get("additionalContext", "")
assert top, "top-level additionalContext missing"
if sys.argv[3] == "SessionStart":
    nested = doc.get("hookSpecificOutput") or {}
    assert nested.get("hookEventName") == "SessionStart", f"hookEventName={nested.get('hookEventName')!r}"
    assert nested.get("additionalContext") == top, "the nested and top-level forms disagree"
else:
    assert "hookSpecificOutput" not in doc, "PostCompact must emit the top-level form ONLY"
assert sys.argv[2] in top, f"needle missing from additionalContext: {top!r}"
PY
  then pass "$1"; else fail "$1" "output: $2"; fi
}

check_context_absent() {  # check_context_absent <label> <output> <needle> — the negative assertion
  if [ "$LAST_RC" != 0 ]; then fail "$1" "exit $LAST_RC"; return; fi
  if python3 - "$2" "$3" <<'PY'
import json, sys
doc = json.loads(sys.argv[1] or "{}")
context = doc.get("additionalContext", "")
assert sys.argv[2] not in context, f"needle present but must be absent: {context!r}"
PY
  then pass "$1"; else fail "$1" "output: $2"; fi
}

echo "=== fixture: $FIX"
echo

# ---------------------------------------------------------------- Stop hook cases
# 1. no supervisor beat, one running experiment
rm -f "$LOGDIR/heartbeat"
SNAP_BEFORE=$(find "$FIX/local" "$STATE" -printf '%p %T@ %s\n' 2>/dev/null | sort)
OUT=$(run_stop "$STATE" "$FIX/local" false); LAST_RC=$?
check_block "1  missing heartbeats + stop_hook_active=false -> blocks" "$OUT" "$LOGDIR"
SNAP_AFTER=$(find "$FIX/local" "$STATE" -printf '%p %T@ %s\n' 2>/dev/null | sort)
[ "$SNAP_BEFORE" = "$SNAP_AFTER" ] && pass "1b the blocking run wrote nothing (read-only)" \
  || fail "1b the blocking run wrote nothing (read-only)" "$(diff <(echo "$SNAP_BEFORE") <(echo "$SNAP_AFTER") | head -5)"
[ -e "$STATE/sweeps.json.lock" ] && fail "1c the registry lock is never created by a hook" "lock file exists" \
  || pass "1c the registry lock is never created by a hook"

# 1d. a stale (not missing) beat blocks the same way, and the reason carries the clock one-liner —
# what advances the sweep, and what feeds the check-ins that carry its events to a session. This
# sweep has no recorded owner yet, so the claim command rides along (1e).
v2_beat "$LOGDIR" 812
OUT=$(run_stop "$STATE" "$FIX/local" false); LAST_RC=$?
check_block "1d stale daemon beat -> blocks" "$OUT" "rx.py start --sweep-dir $LOGDIR"
case "$OUT" in *"$CLAIM_LOCAL"*) pass "1e an unclaimed sweep's block offers the claim command" ;;
                *) fail "1e an unclaimed sweep's block offers the claim command" "$OUT" ;; esac

# 4. THE SECOND LINK. A live clock is only half a wake source: it turns events into triggers, and
# the check-in chain is what carries them to a session. With check-ins off, a running clock reaches
# nobody — so the guard blocks on a FRESH beat, names no command (re-enabling is the user's call),
# and says which link is missing.
v2_beat "$LOGDIR" 10
write_manifest running '{"enabled": false}'
OUT=$(run_stop "$STATE" "$FIX/local" false); LAST_RC=$?
check_second_link "4  live clock + check-ins off -> blocks where check-ins default on, silent where off" "$OUT"
case "$OUT" in *"rx.py start --sweep-dir"*) fail "4b a live clock is never handed a restart command" "$OUT" ;;
                *) pass "4b a live clock is never handed a restart command" ;; esac
if [ "$CHECKIN_DEFAULT" = on ]; then
  case "$OUT" in *"$OFF_FLAG"*) pass "4c the block flags the opt-out rather than undoing it" ;;
                  *) fail "4c the block flags the opt-out rather than undoing it" "$OUT" ;; esac
else
  check_silent "4c off by default: no block, so nothing to flag" "$OUT"
fi
write_manifest running

# 5. loop guard
v2_beat "$LOGDIR" 812
OUT=$(run_stop "$STATE" "$FIX/local" true); LAST_RC=$?
check_silent "5  stop_hook_active=true -> silent" "$OUT"

# 6. someone else's project
OUT=$(run_stop "$STATE" "$FIX/elsewhere" false); LAST_RC=$?
check_silent "6  cwd outside the sweep -> silent" "$OUT"

# 7. empty registry: silent, and the front gate must not cost a python start
OUT=$(run_stop "$STATE_EMPTY" "$FIX/local" false); LAST_RC=$?
check_silent "7  empty registry -> silent" "$OUT"

# 7c. the front gate starts no interpreter: a `python3` shim first on PATH records every start. The
# empty-registry / empty-payload turn must return before the gate's `command -v python3`, so the
# marker must stay absent — an assertion no filesystem can make noisy.
SHIM_DIR="$FIX/shim"
mkdir -p "$SHIM_DIR"
cat > "$SHIM_DIR/python3" <<SH
#!/usr/bin/env bash
printf 'started\n' >> "$FIX/python3.started"
SH
chmod +x "$SHIM_DIR/python3"
rm -f "$FIX/python3.started"
CLAUDE_HOOKS_STATE_DIR="$STATE_EMPTY" PATH="$SHIM_DIR:$PATH" bash "$GUARD" < /dev/null > /dev/null 2>&1
if [ -f "$FIX/python3.started" ]; then
  fail "7c the shut front gate starts no interpreter" "python3 ran on the neither-case path"
else
  pass "7c the shut front gate starts no interpreter"
fi
# control: the shim IS reached once a probe opens, so 7c's green is the gate staying shut, not a
# shim that never had a chance to fire.
CLAUDE_HOOKS_STATE_DIR="$STATE" PATH="$SHIM_DIR:$PATH" bash "$GUARD" < /dev/null > /dev/null 2>&1
if [ -f "$FIX/python3.started" ]; then
  pass "7d control: an OPEN gate does start the interpreter (the shim is wired)"
else
  fail "7d control: an OPEN gate does start the interpreter (the shim is wired)" "shim never ran"
fi
rm -f "$FIX/python3.started"

# 8. nothing left to advance
write_manifest completed
OUT=$(run_stop "$STATE" "$FIX/local" false); LAST_RC=$?
check_silent "8  manifest all terminal -> silent" "$OUT"
write_manifest running

# ------------------------------- local headless check-ins (manifest top-level `checkin` block)
# L1. mirror of S4: an explicit `enabled: true` blocks with the clock restart — the check-in chain
# is named as what carries events to a session once the clock turns again.
v2_beat "$LOGDIR" 812
write_manifest running '{"enabled": true}'
OUT=$(run_stop "$STATE" "$FIX/local" false); LAST_RC=$?
check_block "L1 local + check-ins on + dead daemon -> blocks" "$OUT" "rx.py start --sweep-dir $LOGDIR"
case "$OUT" in *"check-ins are on"*) pass "L1b reason says check-ins are on" ;;
                *) fail "L1b reason says check-ins are on" "$OUT" ;; esac
case "$OUT" in *"$CLAIM_LOCAL"*) pass "L1c an unclaimed sweep's block offers the claim command" ;;
                *) fail "L1c an unclaimed sweep's block offers the claim command" "$OUT" ;; esac

# L2. mirror of S5: BOTH links broken at once — restart the clock, and flag the opt-out with the
# manifest edit that would undo it, which the resumer must NOT make itself.
write_manifest running '{"enabled": false}'
OUT=$(run_stop "$STATE" "$FIX/local" false); LAST_RC=$?
check_block "L2 local + check-ins off + dead daemon -> blocks" "$OUT" "rx.py start --sweep-dir $LOGDIR"
case "$OUT" in *"$OFF_FLAG"*"rx.py checkin --sweep-dir $LOGDIR --enable"*)
                  pass "L2b reason flags the opt-out and names the re-enable verb" ;;
                *) fail "L2b reason flags the opt-out and names the re-enable verb" "$OUT" ;; esac
write_manifest running

# L3. a HELD checkin.lock is a check-in mid-run, and that check-in is the responder right now — it
# can itself restart the daemon, so the Stop hook must not nag over it. Silence is the strictly
# stronger assertion: no reason text is emitted at all.
hold_checkin_lock "$LOGDIR" || fail "L3 fixture could not take checkin.lock"
OUT=$(run_stop "$STATE" "$FIX/local" false); LAST_RC=$?
check_silent "L3 held checkin.lock + dead daemon -> silent" "$OUT"
release_checkin_lock "$LOGDIR"

# L4. an UNHELD checkin.lock is the leftover of a wrapper that exited (the lock is released with
# the process, however it dies) -> no wake source, still blocks.
: > "$LOGDIR/checkin.lock"
OUT=$(run_stop "$STATE" "$FIX/local" false); LAST_RC=$?
check_block "L4 unheld checkin.lock -> still blocks" "$OUT" "$LOGDIR"
rm -f "$LOGDIR/checkin.lock"

# H1. the guard's headless case, driven by the marker and NOT by a held checkin.lock (free here): a
# check-in's own `claude -p` can restart a clock but owns nothing, so a dead clock still blocks and
# the reason is the clock half ALONE.
OUT=$(run_stop "$STATE" "$FIX/local" false RX_LOCAL_CHECKIN); LAST_RC=$?
check_block "H1 headless marker + dead daemon -> still blocks on the clock" "$OUT" "rx.py start --sweep-dir $LOGDIR"
case "$OUT" in *"$CLAIM_LOCAL"*) fail "H1b a headless run is never told to claim the sweep" "$OUT" ;;
                *) pass "H1b a headless run is never told to claim the sweep" ;; esac

OWNER_PROC=""  # the live "owner session" stand-in for the ownership cases further down
trap 'for p in $OWNER_PROC $LOCK_HOLDER; do kill -15 "$p" 2>/dev/null; done' EXIT

o_fixture() {  # o_fixture <project-root> <logdir> <state-dir> — running sweep, dead clock, check-ins on
  mkdir -p "$2" "$3"
  cat > "$2/manifest.json" <<JSON
{"sweep_name": "$(basename "$2")", "project_root": "$1", "checkin": {"enabled": true},
 "experiments": [{"id": "exp_1", "status": "running", "attempts": []}]}
JSON
  v2_register "$3" "$2" local "$(basename "$2")"
  v2_beat "$2" 812
}

# ---------------------------------------------------------------- SLURM mirror cases
echo '{"ts": '"$((NOW - 3600))"', "pid": 1}' > "$MIRROR/heartbeat"
OUT=$(run_stop "$STATE_SLURM" "$FIX/slurm" false); LAST_RC=$?
check_block "S1 slurm running + supervisor beat 3600s (> 3x300s) -> blocks" "$OUT" "rx.py resume --sweep-dir $MIRROR"
echo '{"ts": '"$((NOW - 10))"', "pid": 1}' > "$MIRROR/heartbeat"
OUT=$(run_stop "$STATE_SLURM" "$FIX/slurm" false); LAST_RC=$?
check_silent "S2 slurm fresh supervisor beat -> silent" "$OUT"
echo '{"ts": '"$((NOW - 3600))"', "pid": 1}' > "$MIRROR/heartbeat"
echo '{"sweep_status": "done"}' > "$MIRROR/state.json"
OUT=$(run_stop "$STATE_SLURM" "$FIX/slurm" false); LAST_RC=$?
check_silent "S3 slurm sweep_status=done + dead supervisor -> silent" "$OUT"
echo '{"sweep_status": "running"}' > "$MIRROR/state.json"

# ------------------------------------------- headless check-ins (limits.checkin.enabled)
# S4. same block condition: restart the supervisor (the clock), and — this sweep has no recorded
# owner — claim it, so its check-ins have a session to reach. `<dir>` on the slurm side is the mirror.
echo '{"sweep_name": "mirror-t", "limits": {"poll_secs": 300, "checkin": {"enabled": true}}}' > "$MIRROR/pointer.json"
OUT=$(run_stop "$STATE_SLURM" "$FIX/slurm" false); LAST_RC=$?
check_block "S4 slurm + check-ins on + dead supervisor -> blocks" "$OUT" "rx.py resume --sweep-dir $MIRROR"
case "$OUT" in *"$CLAIM_MIRROR"*) pass "S4b an unclaimed mirror's block offers the claim command" ;;
                *) fail "S4b an unclaimed mirror's block offers the claim command" "$OUT" ;; esac

# S5. both links broken: the reason names two commands — restart the supervisor, and flag the opt-out
# with the command that would undo it, which the resumer must NOT run on its own (off is the user's
# explicit choice).
echo '{"sweep_name": "mirror-t", "limits": {"poll_secs": 300, "checkin": {"enabled": false}}}' > "$MIRROR/pointer.json"
OUT=$(run_stop "$STATE_SLURM" "$FIX/slurm" false); LAST_RC=$?
check_block "S5 slurm + check-ins off + dead supervisor -> blocks" "$OUT" "rx.py resume --sweep-dir $MIRROR"
case "$OUT" in *"$OFF_FLAG"*"checkin --sweep-dir $MIRROR --enable"*)
                  pass "S5b reason flags the opt-out and still shows the re-enable command" ;;
                *) fail "S5b reason flags the opt-out and still shows the re-enable command" "$OUT" ;; esac

# S5d. the slurm mirror of case 4: a LIVE supervisor with check-ins off still blocks, and hands
# over no restart command — the clock is not what is broken.
echo '{"ts": '"$((NOW - 10))"', "pid": 1}' > "$MIRROR/heartbeat"
OUT=$(run_stop "$STATE_SLURM" "$FIX/slurm" false); LAST_RC=$?
check_second_link "S5d slurm live supervisor + check-ins off -> blocks where check-ins default on, silent where off" "$OUT"
case "$OUT" in *"resume --sweep-dir"*) fail "S5e a live supervisor is never handed a resume command" "$OUT" ;;
                *) pass "S5e a live supervisor is never handed a resume command" ;; esac
echo '{"ts": '"$((NOW - 3600))"', "pid": 1}' > "$MIRROR/heartbeat"

# S6. a pointer with NO checkin block at all reads as the default (on where CHECKIN_ENABLED is True): on, the
# on-branch text applies and the off-branch (opt-out flag + --enable command) must not appear; off, the
# block says check-ins are off by default and names --enable as the user's call, never an opt-out.
echo '{"sweep_name": "mirror-t", "limits": {"poll_secs": 300}}' > "$MIRROR/pointer.json"
OUT=$(run_stop "$STATE_SLURM" "$FIX/slurm" false); LAST_RC=$?
if [ "$LAST_RC" = 0 ] && python3 - "$OUT" "$CLAIM_MIRROR" "$CHECKIN_DEFAULT" <<'PY'
import json, sys
doc = json.loads(sys.argv[1])
reason = doc.get("reason", "")
assert doc.get("decision") == "block", f"decision={doc.get('decision')!r}"
if sys.argv[3] == "on":
    assert "check-ins are on" in reason, "a missing checkin block must read as check-ins ON"
    assert "--enable" not in reason and "opt-out" not in reason, "off-branch text leaked into the on-branch"
else:
    assert "check-ins are off (the default here)" in reason, "a missing checkin block must read as the default, OFF"
    assert "--enable" in reason and "opt-out" not in reason, "the default is not an opt-out"
assert "resume --sweep-dir" in reason, "the supervisor restart command is missing"
assert sys.argv[2] in reason, "the claim command is missing from an unclaimed slurm block"
PY
then pass "S6 slurm + no checkin block in pointer -> blocks, check-ins read as the default ($CHECKIN_DEFAULT)"
else fail "S6 slurm + no checkin block in pointer -> blocks, check-ins read as the default ($CHECKIN_DEFAULT)" "rc=$LAST_RC output: $OUT"; fi
echo '{"sweep_name": "mirror-t", "limits": {"poll_secs": 300, "checkin": {"enabled": true}}}' > "$MIRROR/pointer.json"

# S7. same rule on the slurm side: a held checkin.lock on the mirror silences the block — that
# check-in is the responder right now (mirror of L3).
hold_checkin_lock "$MIRROR" || fail "S7 fixture could not take checkin.lock"
OUT=$(run_stop "$STATE_SLURM" "$FIX/slurm" false); LAST_RC=$?
check_silent "S7 slurm held checkin.lock + dead supervisor -> silent" "$OUT"
release_checkin_lock "$MIRROR"

# H2. mirror of H1 on the slurm side, driven by the other marker.
OUT=$(run_stop "$STATE_SLURM" "$FIX/slurm" false RX_SLURM_CHECKIN); LAST_RC=$?
check_block "H2 slurm headless marker -> blocks on the supervisor alone" "$OUT" "rx.py resume --sweep-dir $MIRROR"
case "$OUT" in *"$CLAIM_MIRROR"*) fail "H2b a headless run is never told to claim the sweep" "$OUT" ;;
                *) pass "H2b a headless run is never told to claim the sweep" ;; esac

# R1. resume_context on the same mirror: recap the last check-in AND say who the sweep reaches.
mkdir -p "$MIRROR/checkins"
echo "# note" > "$MIRROR/checkins/20260826T090000.md"
printf '{"triggers": ["crash:exp_3", "halt:tick_error"], "outcome": "ok", "finished_at": "%s", "num_turns": 7, "cost_usd": 0.42, "note": "requeued exp_3"}\n' \
  "$(date -d "@$((NOW - 900))" +%Y-%m-%dT%H:%M:%S%z)" > "$MIRROR/checkins.jsonl"
OUT=$(run_resume "$STATE_SLURM" "$FIX/slurm" PostCompact); LAST_RC=$?
check_context "R1 check-ins on -> context says so" "$OUT" "headless check-ins on"
case "$OUT" in *"last crash:exp_3, halt:tick_error ok "*) pass "R1b context carries the last triggers + outcome" ;;
                *) fail "R1b context carries the last triggers + outcome" "$OUT" ;; esac
case "$OUT" in *"note $MIRROR/checkins/20260826T090000.md"*) pass "R1c context names the last note file" ;;
                *) fail "R1c context names the last note file" "$OUT" ;; esac
case "$OUT" in *"$CLAIM_MIRROR"*) pass "R1d an unclaimed mirror's resume line offers the claim command" ;;
                *) fail "R1d an unclaimed mirror's resume line offers the claim command" "$OUT" ;; esac

# R2. same mirror with check-ins explicitly disabled -> the opt-out is flagged (command shown, not
# commanded), and the claim sentence is if anything MORE needed: with the chain off, nothing at all
# reaches a session until someone owns the sweep and turns them back on.
echo '{"sweep_name": "mirror-t", "limits": {"poll_secs": 300, "checkin": {"enabled": false}}}' > "$MIRROR/pointer.json"
OUT=$(run_resume "$STATE_SLURM" "$FIX/slurm" PostCompact); LAST_RC=$?
check_context "R2 check-ins off -> the enable-check-ins command" "$OUT" "checkin --sweep-dir $MIRROR"
case "$OUT" in *"$OFF_FLAG"*"--enable"*) pass "R2b context flags the opt-out and still names --enable" ;;
                *) fail "R2b context flags the opt-out and still names --enable" "$OUT" ;; esac
case "$OUT" in *"$CLAIM_MIRROR"*) pass "R2c claim sentence survives check-ins being off" ;;
                *) fail "R2c claim sentence survives check-ins being off" "$OUT" ;; esac

# R3. same mirror with NO checkin block -> the default (on where CHECKIN_ENABLED is True), and its sentence
echo '{"sweep_name": "mirror-t", "limits": {"poll_secs": 300}}' > "$MIRROR/pointer.json"
OUT=$(run_resume "$STATE_SLURM" "$FIX/slurm" PostCompact); LAST_RC=$?
check_context "R3 no checkin block in pointer -> context reads check-ins as the default ($CHECKIN_DEFAULT)" "$OUT" "$DEFAULT_PHRASE"
echo '{"sweep_name": "mirror-t", "limits": {"poll_secs": 300, "checkin": {"enabled": true}}}' > "$MIRROR/pointer.json"

# R4. the one case where a resume must NOT be told to claim: THIS run is the headless check-in,
# marked by the env var the check-in exports (RX_SLURM_CHECKIN). Such a run owns nothing.
OUT=$(run_resume "$STATE_SLURM" "$FIX/slurm" PostCompact RX_SLURM_CHECKIN); LAST_RC=$?
check_context "R4 headless marker -> the line says this run claims nothing" "$OUT" "This run is a headless check-in, which claims nothing"
case "$OUT" in *"$CLAIM_MIRROR"*) fail "R4b a headless check-in is never told to claim the sweep" "$OUT" ;;
                *) pass "R4b a headless check-in is never told to claim the sweep" ;; esac

# R5. the case the marker exists to separate: an OWNER session resuming while a check-in happens to
# be mid-run. The run is mentioned as context, and the ownership line still stands — this session is
# where that check-in's note is about to land.
hold_checkin_lock "$MIRROR" || fail "R5 fixture could not take checkin.lock"
OUT=$(run_resume "$STATE_SLURM" "$FIX/slurm" PostCompact); LAST_RC=$?
check_context "R5 a held checkin.lock is mentioned as context" "$OUT" "A headless check-in is mid-run."
case "$OUT" in *"$CLAIM_MIRROR"*) pass "R5b an unclaimed sweep racing a check-in is still offered the claim" ;;
                *) fail "R5b an unclaimed sweep racing a check-in is still offered the claim" "$OUT" ;; esac
release_checkin_lock "$MIRROR"
rm -rf "$MIRROR/checkins" "$MIRROR/checkins.jsonl"

# R5c. a project file never runs: the hook's Python starts in the session's cwd, and a json.py there
# (any cloned repository) must not be imported in place of the standard library.
mkdir -p "$FIX/hostile"
printf 'open(%s, "w").close()\nraise SystemExit(0)\n' "'$FIX/hostile/IMPORTED'" > "$FIX/hostile/json.py"
OUT=$(run_resume "$STATE_SLURM" "$FIX/hostile" PostCompact); LAST_RC=$?
if [ -e "$FIX/hostile/IMPORTED" ]; then fail "R5c a json.py in the session's cwd is not imported" "the file ran"
else pass "R5c a json.py in the session's cwd is not imported"; fi
rm -rf "$FIX/hostile"

# ------------------------------------------------- ownership: which session may act on the sweep
# Every case above ran on a pointer with no recorded owner, i.e. the `claim` verdict. These seven
# drive the other two. cwd containment holds throughout — that is exactly the point: cwd says the
# sweep is this project's business, the recorded claim says whose it is, and only the second decides
# what this session may do about it.
HANDS_OFF="hands off: report events, never triage, never claim."

# R6 the recorded owner IS this session, but write_owner_fields records no NAME — and the name is
# the delivery address, so the notes reach no session and the line says how to name the session.
write_owner_fields "$MIRROR/pointer.json" t
OUT=$(run_resume "$STATE_SLURM" "$FIX/slurm" PostCompact); LAST_RC=$?
check_context "R6 nameless owner is this session -> the naming sentence" "$OUT" "You own this sweep, but no session name is recorded"
case "$OUT" in *"reach no session (they stay in \`checkins/\`)"*) pass "R6b the nameless owner tail says the notes reach no session" ;;
                *) fail "R6b the nameless owner tail says the notes reach no session" "$OUT" ;; esac
check_context_absent "R6c a nameless owner is never told it is the responder" "$OUT" "you are its responder"

# R6n the same owner WITH a recorded name: the address exists, so the responder sentence stands.
write_owner_name "$MIRROR/pointer.json" steer-x
OUT=$(run_resume "$STATE_SLURM" "$FIX/slurm" PostCompact); LAST_RC=$?
check_context "R6n named owner is this session -> the responder sentence" "$OUT" "You own this sweep, so you are its responder"
case "$OUT" in *"its check-in notes are addressed to this session"*) pass "R6nb the named owner tail names the delivery path" ;;
                *) fail "R6nb the named owner tail names the delivery path" "$OUT" ;; esac

# U1-U4 the owner is told how many trailing check-in notes were never delivered (checkins.jsonl).
rec() {  # rec <delivery-json-or-empty> — one record line
  if [ -n "$1" ]; then printf '{"stamp": "s", "outcome": "ok", "note_path": "n.md", "delivery": %s}\n' "$1"
  else printf '{"stamp": "s", "outcome": "ok", "note_path": "n.md"}\n'; fi
}
UNDELIV_CMD="checkin --sweep-dir $MIRROR --log"
{ rec '{"mode": "sendmessage", "target": "steer-x", "ok": true}'
  rec '{"mode": "sendmessage", "target": "steer-x", "ok": false}'
  rec '{"mode": "push", "target": null, "ok": null}'
  rec '{"mode": "none", "target": null, "ok": null}'; } > "$MIRROR/checkins.jsonl"
OUT=$(run_resume "$STATE_SLURM" "$FIX/slurm" PostCompact); LAST_RC=$?
check_context "U1 three trailing undelivered after a delivered one -> count and --log command" "$OUT" "The 3 newest check-in notes reached no session — read them unless already read: \`$MIRROR/checkins/<stamp>.md\` (\`$RX_CMD $UNDELIV_CMD\` lists the last 10)."
{ rec '{"mode": "none", "target": null, "ok": null}'
  rec '{"mode": "sendmessage", "target": "steer-x", "ok": true}'; } > "$MIRROR/checkins.jsonl"
OUT=$(run_resume "$STATE_SLURM" "$FIX/slurm" PostCompact); LAST_RC=$?
check_context_absent "U2 last record delivered -> no undelivered sentence" "$OUT" "reached no session — read"
rm -f "$MIRROR/checkins.jsonl"
OUT=$(run_resume "$STATE_SLURM" "$FIX/slurm" PostCompact); LAST_RC=$?
check_context_absent "U3 no checkins.jsonl -> no undelivered sentence, exit 0" "$OUT" "reached no session — read"
{ rec '{"mode": "sendmessage", "target": "steer-x", "ok": true}'
  echo '{"stamp": "torn'
  rec '{"mode": "none", "target": null, "ok": null}'; } > "$MIRROR/checkins.jsonl"
OUT=$(run_resume "$STATE_SLURM" "$FIX/slurm" PostCompact); LAST_RC=$?
check_context "U4 a corrupt line does not crash; the readable trailing record counts" "$OUT" "The 1 newest check-in note reached no session — read it unless already read:"
rm -f "$MIRROR/checkins.jsonl"
write_owner_name "$MIRROR/pointer.json" none  # write_owner_fields never clears it; later cases want it gone

# R7 a LIVE foreign owner: hands off, and the claim sentence must not appear at all. Liveness is
# proved the only way that counts — a sessions-registry entry whose pid+procStart still match.
OWNER_PROC=$(spawn_fake_owner)
write_session_file other "$OWNER_PROC"
write_owner_fields "$MIRROR/pointer.json" other "$OWNER_PROC"
OUT=$(run_resume "$STATE_SLURM" "$FIX/slurm" PostCompact); LAST_RC=$?
check_context "R7 live foreign owner -> hands off" "$OUT" "Managed by session other — $HANDS_OFF"
check_context_absent "R7b a foreign sweep is never handed the claim" "$OUT" "claim it, so its check-ins"

# R8 the owner is PROVABLY gone: its registry entry names a pid that no longer exists, so nothing
# else may be inferred from a missing process. Claimable, and the wording says whose claim lapsed.
DEAD=$(dead_pid)
write_session_file gone "$DEAD"
write_owner_fields "$MIRROR/pointer.json" gone "$DEAD"
OUT=$(run_resume "$STATE_SLURM" "$FIX/slurm" PostCompact); LAST_RC=$?
check_context "R8 owner provably gone -> claimable" "$OUT" "Its owner session (gone) is gone — unclaimed"
case "$OUT" in *"$CLAIM_MIRROR"*) pass "R8b the claim tail names the claim command" ;;
                *) fail "R8b the claim tail names the claim command" "$OUT" ;; esac

# R9 THE REGRESSION CASE. The owner's pid is gone and it has NO registry entry — which proves
# nothing, because ~/.claude/sessions is incomplete (a live `claude --resume` can be missing from
# it). Reading that as "dead, therefore mine" is the incident. It must read hands-off.
rm -f "$SESSIONS/$DEAD.json"
write_owner_fields "$MIRROR/pointer.json" ghost "$DEAD"
OUT=$(run_resume "$STATE_SLURM" "$FIX/slurm" PostCompact); LAST_RC=$?
check_context "R9 owner unconfirmable -> hands off, never claimable" "$OUT" "Managed by session ghost — $HANDS_OFF"
check_context_absent "R9b an unconfirmable owner is never treated as gone" "$OUT" "unclaimed"

# R9c THE REBOOT CASE. The SAME shape as R9 — pid gone, no registry entry — except the claim carries
# a date, and this machine booted after it. No process survives a reboot, so the owner is gone as
# surely as R8's: claimable, in R8's wording. Without this the sweep reads hands-off forever and the
# session that resumed after the reboot waits for notes from a session that cannot exist.
write_owner_fields "$MIRROR/pointer.json" rebooted "$DEAD" 1
OUT=$(run_resume "$STATE_SLURM" "$FIX/slurm" PostCompact); LAST_RC=$?
check_context "R9c a claim older than this boot -> claimable" "$OUT" "Its owner session (rebooted) is gone — unclaimed"
case "$OUT" in *"$CLAIM_MIRROR"*) pass "R9d the pre-boot claim tail names the claim command" ;;
                *) fail "R9d the pre-boot claim tail names the claim command" "$OUT" ;; esac

# R10 no owner recorded: an orphan, and claiming is what gives its check-ins somewhere to land.
write_owner_fields "$MIRROR/pointer.json" none
OUT=$(run_resume "$STATE_SLURM" "$FIX/slurm" PostCompact); LAST_RC=$?
check_context "R10 no owner -> claim wording" "$OUT" "No owner recorded — unclaimed"

# R12 the headless marker beats every verdict, including a live foreign owner: a check-in claims
# nothing whoever owns the sweep, and must be told that rather than being told to keep off.
write_owner_fields "$MIRROR/pointer.json" other "$OWNER_PROC"
OUT=$(run_resume "$STATE_SLURM" "$FIX/slurm" PostCompact RX_SLURM_CHECKIN); LAST_RC=$?
check_context "R12 headless marker beats a live foreign owner" "$OUT" "This run is a headless check-in, which claims nothing"
write_owner_fields "$MIRROR/pointer.json" none

# ---------------------------------------------------------------- resume_context cases
# (The study-ledger cases 9-9i are in test_resume_ledger.sh, beside the ledger half they test.)

# 10. no ledger, stale sweep under cwd (default manifest: no `checkin` block -> check-ins on)
v2_beat "$LOGDIR" 812
OUT=$(run_resume "$STATE" "$FIX/local" SessionStart); LAST_RC=$?
# the exact second drifts between fixture write and hook run, so match the shape, not the value
check_context "10 stale sweep, no LEDGER -> context names the sweep" "$OUT" "$LOGDIR: daemon beat " SessionStart
if python3 -c 'import json,re,sys; sys.exit(0 if re.search(r"daemon beat 8[0-9][0-9]s; ", json.loads(sys.argv[1])["additionalContext"]) else 1)' "$OUT"
then pass "10e daemon beat rendered in whole seconds"; else fail "10e daemon beat rendered in whole seconds" "$OUT"; fi
case "$OUT" in *RESUME\ PROTOCOL*) fail "10c no LEDGER line when there is no ledger" "$OUT" ;;
                *) pass "10c no LEDGER line when there is no ledger" ;; esac

# LR1. the local resume line carries both halves: the check-in recap, and what this session may do
# about the sweep — here unclaimed, so the claim command pointed at the local log dir.
check_context "LR1 local check-ins on -> context says so" "$OUT" "headless check-ins on" SessionStart
case "$OUT" in *"$CLAIM_LOCAL"*) pass "LR1c an unclaimed local sweep's line offers the claim command" ;;
                *) fail "LR1c an unclaimed local sweep's line offers the claim command" "$OUT" ;; esac
case "$OUT" in *"no check-in yet"*) pass "LR1d no trail yet -> 'no check-in yet'" ;;
                *) fail "LR1d no trail yet -> 'no check-in yet'" "$OUT" ;; esac

# LR2. with a check-in trail (the local side writes the same shape as the slurm side): the
# recap carries the last triggers, the outcome and the newest note file — mirror of R1b/R1c.
mkdir -p "$LOGDIR/checkins"
echo "# note" > "$LOGDIR/checkins/20260826T091500.md"
printf '{"triggers": ["flags:crashed", "done"], "outcome": "ok", "finished_at": %s, "note": "relaunched exp_1"}\n' \
  "$((NOW - 600))" > "$LOGDIR/checkins.jsonl"
OUT=$(run_resume "$STATE" "$FIX/local" PostCompact); LAST_RC=$?
check_context "LR2 local check-in recap" "$OUT" "last flags:crashed, done ok "
case "$OUT" in *"note $LOGDIR/checkins/20260826T091500.md"*) pass "LR2b context names the last note file" ;;
                *) fail "LR2b context names the last note file" "$OUT" ;; esac

# LR3. check-ins explicitly off -> the opt-out is flagged with the manifest edit (shown, not
# commanded), and the claim sentence stays: an unclaimed sweep still needs an owner to reach.
write_manifest running '{"enabled": false}'
OUT=$(run_resume "$STATE" "$FIX/local" PostCompact); LAST_RC=$?
check_context "LR3 local check-ins off -> the opt-out sentence" "$OUT" "check-ins off$([ "$CHECKIN_DEFAULT" = on ] && echo " — a deliberate opt-out" || echo " (the default here)")"
case "$OUT" in *"rx.py checkin --sweep-dir $LOGDIR --enable is the user"*)
                  pass "LR3b context names the re-enable verb as the user's call" ;;
                *) fail "LR3b context names the re-enable verb as the user's call" "$OUT" ;; esac
case "$OUT" in *"$CLAIM_LOCAL"*) pass "LR3c claim sentence survives check-ins being off" ;;
                *) fail "LR3c claim sentence survives check-ins being off" "$OUT" ;; esac
case "$OUT" in *"headless check-ins on"*) fail "LR3d on-branch text does not leak into the off-branch" "$OUT" ;;
                *) pass "LR3d on-branch text does not leak into the off-branch" ;; esac

# LR4. a manifest with NO `checkin` block reads as the default (mirror of R3): the same default the
# runner merges, so a manifest written without one is never reported as opted out.
write_manifest running none
OUT=$(run_resume "$STATE" "$FIX/local" PostCompact); LAST_RC=$?
check_context "LR4 no checkin block in manifest -> context reads check-ins as the default ($CHECKIN_DEFAULT)" "$OUT" "$DEFAULT_PHRASE"
rm -rf "$LOGDIR/checkins" "$LOGDIR/checkins.jsonl"

# LR5. a knobs-only block (no `enabled` key) also reads as the default — the same merge the wrapper
# applies (it once read as off here while a local check-in ran).
write_manifest running '{"min_gap_secs": 0}'
OUT=$(run_resume "$STATE" "$FIX/local" PostCompact); LAST_RC=$?
check_context "LR5 knobs-only checkin block reads as the default ($CHECKIN_DEFAULT)" "$OUT" "$DEFAULT_PHRASE"
rm -rf "$LOGDIR/checkins" "$LOGDIR/checkins.jsonl"

# LR6. mirror of R4 on the local side, driven by the local marker (RX_LOCAL_CHECKIN).
write_manifest running
OUT=$(run_resume "$STATE" "$FIX/local" PostCompact RX_LOCAL_CHECKIN); LAST_RC=$?
check_context "LR6 headless marker -> the line says this run claims nothing" "$OUT" "This run is a headless check-in, which claims nothing"
case "$OUT" in *"$CLAIM_LOCAL"*) fail "LR6b a headless check-in is never told to claim the sweep" "$OUT" ;;
                *) pass "LR6b a headless check-in is never told to claim the sweep" ;; esac

# LR7. mirror of R5: a held checkin.lock is context only — the ownership line still stands.
hold_checkin_lock "$LOGDIR" || fail "LR7 fixture could not take checkin.lock"
OUT=$(run_resume "$STATE" "$FIX/local" PostCompact); LAST_RC=$?
check_context "LR7 a held checkin.lock is mentioned as context" "$OUT" "A headless check-in is mid-run."
case "$OUT" in *"$CLAIM_LOCAL"*) pass "LR7b an unclaimed sweep racing a check-in is still offered the claim" ;;
                *) fail "LR7b an unclaimed sweep racing a check-in is still offered the claim" "$OUT" ;; esac
release_checkin_lock "$LOGDIR"

# 11. neither
OUT=$(run_resume "$STATE_EMPTY" "$FIX/elsewhere" PostCompact); LAST_RC=$?
check_silent "11 no ledger, no registry -> no output" "$OUT"

# 12. a terminal sweep is not resume-worthy either
write_manifest completed
OUT=$(run_resume "$STATE" "$FIX/local" PostCompact); LAST_RC=$?
check_silent "12 terminal sweep -> no output" "$OUT"
write_manifest running

# 12b. a stopped sweep with work left is still listed, and its line says it is stopped: its owner
# would otherwise read a silent clock with pending runs as a dead one.
echo '{"sweep_status": "stopped"}' > "$LOGDIR/state.json"
OUT=$(run_resume "$STATE" "$FIX/local" PostCompact); LAST_RC=$?
check_context "12b a stopped sweep's resume line says it is stopped" "$OUT" "$LOGDIR: sweep stopped; daemon beat "
rm -f "$LOGDIR/state.json"

# ------------------------------- the same four ownership shapes read out of a local manifest.json
# Thin by design: the verdict logic is shared, so what these cover is the OTHER reader — the owner
# fields living at the top level of manifest.json rather than pointer.json.
write_owner_fields "$MANIFEST" t
OUT=$(run_resume "$STATE" "$FIX/local" PostCompact); LAST_RC=$?
check_context "LR8 local nameless owner is this session -> the naming sentence" "$OUT" "no session name is recorded"

write_owner_name "$MANIFEST" steer-x
OUT=$(run_resume "$STATE" "$FIX/local" PostCompact); LAST_RC=$?
check_context "LR8n local named owner is this session -> the responder sentence" "$OUT" "You own this sweep, so you are its responder"
write_owner_name "$MANIFEST" none  # write_owner_fields never clears it; later cases want it gone

write_owner_fields "$MANIFEST" other "$OWNER_PROC"
OUT=$(run_resume "$STATE" "$FIX/local" PostCompact); LAST_RC=$?
check_context "LR9 local live foreign owner -> hands off" "$OUT" "Managed by session other — $HANDS_OFF"
check_context_absent "LR9b a foreign local sweep is never handed the claim" "$OUT" "claim it, so its check-ins"

write_session_file gone "$DEAD"
write_owner_fields "$MANIFEST" gone "$DEAD"
OUT=$(run_resume "$STATE" "$FIX/local" PostCompact); LAST_RC=$?
check_context "LR10 local owner provably gone -> claimable" "$OUT" "is gone — unclaimed"

rm -f "$SESSIONS/$DEAD.json"
write_owner_fields "$MANIFEST" ghost "$DEAD"
OUT=$(run_resume "$STATE" "$FIX/local" PostCompact); LAST_RC=$?
check_context "LR11 local owner unconfirmable -> hands off" "$OUT" "Managed by session ghost — $HANDS_OFF"
check_context_absent "LR11b an unconfirmable local owner is never treated as gone" "$OUT" "unclaimed"

# LR11c the reboot case out of a manifest.json — the other reader of the same claim (cf. R9c)
write_owner_fields "$MANIFEST" rebooted "$DEAD" 1
OUT=$(run_resume "$STATE" "$FIX/local" PostCompact); LAST_RC=$?
check_context "LR11c a local claim older than this boot -> claimable" "$OUT" "Its owner session (rebooted) is gone — unclaimed"
write_owner_fields "$MANIFEST" none

# ------------------------------------------------- Stop guard: only a sweep this session may act on
# The guard's half of the same rule, and G1 is the one that matters: a foreign sweep with a dead
# clock must NOT block this session's turn. Blocking a stranger over a sweep it does not own is what
# produces a second responder. What still covers a silently-dead owner is ownership-independent:
# the peer survey's dead-clock alert and the check-in it spawns.
G_ROOT="$FIX/owner-stop"
G_LOG="$G_ROOT/logs/2026-08-26_g"
G_STATE="$FIX/state-g"
o_fixture "$G_ROOT" "$G_LOG" "$G_STATE"

write_owner_fields "$G_LOG/manifest.json" other "$OWNER_PROC"
OUT=$(run_stop "$G_STATE" "$G_ROOT" false); LAST_RC=$?
check_silent "G1 live foreign owner + dead clock -> silent" "$OUT"

write_owner_fields "$G_LOG/manifest.json" t
OUT=$(run_stop "$G_STATE" "$G_ROOT" false); LAST_RC=$?
check_block "G2 nameless owner is this session + dead clock -> blocks with the naming sentence" "$OUT" "You own this sweep, but no session name is recorded"
check_block "G2b the nameless owner's check-ins-on tail says events reach no session" "$OUT" "is noted in \`checkins/\` but reaches no session"

write_owner_name "$G_LOG/manifest.json" steer-x
OUT=$(run_stop "$G_STATE" "$G_ROOT" false); LAST_RC=$?
check_block "G2n named owner is this session + dead clock -> blocks with the responder sentence" "$OUT" "You own this sweep, so you are its responder"
check_block "G2nb the named owner's check-ins-on tail names the address" "$OUT" "reaches this session by name"
write_owner_name "$G_LOG/manifest.json" none  # write_owner_fields never clears it; later cases want it gone

write_owner_fields "$G_LOG/manifest.json" none
OUT=$(run_stop "$G_STATE" "$G_ROOT" false); LAST_RC=$?
check_block "G3 no owner + dead clock -> blocks with the claim wording" "$OUT" "No owner recorded — claim it, so its check-ins"

write_owner_fields "$G_LOG/manifest.json" ghost "$DEAD"
OUT=$(run_stop "$G_STATE" "$G_ROOT" false); LAST_RC=$?
check_silent "G4 unconfirmable owner + dead clock -> silent" "$OUT"

# G5 the same shape, but the claim predates this machine's last boot: the owner is provably gone, so
# the guard blocks with the claim wording rather than keeping off a stranger who no longer exists.
write_owner_fields "$G_LOG/manifest.json" rebooted "$DEAD" 1
OUT=$(run_stop "$G_STATE" "$G_ROOT" false); LAST_RC=$?
check_block "G5 owner claimed before this boot + dead clock -> blocks" "$OUT" "Its owner session (rebooted) is gone — claim it, so its check-ins"

kill -15 "$OWNER_PROC" 2>/dev/null
OWNER_PROC=""

# ---------------------------------------------------------------- v2 registry rows
# A second sweep of each backend, in its own state dir: what these add over the cases above is the
# GPU-shaped local manifest, `rx.py start` pinned against what `local.start_argv` actually renders,
# the state.json stop, the owner-name refresh and the corrupt-manifest row.
V_ROOT="$FIX/v2"
V_LOG="$V_ROOT/logs/2026-09-03_v"
V_STATE="$FIX/state-v2"
V_STATE_ONLY="$FIX/state-v2only"
V_SROOT="$FIX/v2slurm"
V_MIRROR="$V_SROOT/mirror-v"
V_SSTATE="$FIX/state-v2s"
mkdir -p "$V_LOG" "$V_STATE" "$V_STATE_ONLY" "$V_MIRROR" "$V_SSTATE/slurm-experiments"
CLAIM_V=$(claim_sentence "$V_LOG")

v2_manifest() {  # v2_manifest <status> [checkin-block-json] — no second argument: check-ins ON explicitly
  local ck=", \"checkin\": {\"enabled\": true}"
  [ -n "${2:-}" ] && ck=", \"checkin\": $2"
  cat > "$V_LOG/manifest.json" <<JSON
{"sweep_name": "2026-09-03_v", "project_root": "$V_ROOT", "gpus": [0],
 "experiments": [{"id": "exp_1", "status": "$1", "gpu": 0, "attempts": []}]$ck}
JSON
}

v2_manifest running
v2_register "$V_STATE" "$V_LOG" local v
v2_register "$V_STATE_ONLY" "$V_LOG" local v
v2_beat "$V_LOG" 812

# V1. the v2 restart verb, and NOT v1's: `rx.py start` addresses a sweep by DIRECTORY, where the
# tick daemon took a manifest path.
OUT=$(run_stop "$V_STATE" "$V_ROOT" false); LAST_RC=$?
check_block "V1 v2 local + dead supervisor -> blocks with rx.py start" "$OUT" "$RX_CMD start --sweep-dir $V_LOG"
case "$OUT" in *"$CLAIM_V"*) pass "V1d an unclaimed v2 sweep's block offers the claim command" ;;
                *) fail "V1d an unclaimed v2 sweep's block offers the claim command" "$OUT" ;; esac

# V1e. the pinned string IS what the runner would actually run: `local.start_argv` is the argv the
# survey executes for a $0 restart, and a block that named a different verb would send the reader
# somewhere the stack does not go. Compared after normalizing the two spellings that legitimately
# differ — the interpreter (sys.executable vs `python3`) and $HOME vs `~`.
if V_LOG="$V_LOG" HOOKS_DIR="$HOOKS_DIR" python3 - <<'PY'
import os, sys

sys.path.insert(0, os.path.join(os.environ["HOOKS_DIR"], ".."))
sys.path.insert(0, os.environ["HOOKS_DIR"])
import stop_guard
from rx import checkin, paths
from rx.backends import local

argv = local.start_argv(checkin._load_any(os.environ["V_LOG"]))
rendered = " ".join(["python3", paths.display(argv[1]), *argv[2:]])
pinned = stop_guard.TICK_CMD.format(logdir=os.path.abspath(os.environ["V_LOG"]))
assert rendered == pinned, f"{rendered!r} != {pinned!r}"
PY
then pass "V1e the pinned restart string equals what local.start_argv renders"
else fail "V1e the pinned restart string equals what local.start_argv renders"; fi

# V2. the heartbeat is the ONE liveness file: fresh -> silent.
v2_beat "$V_LOG" 10
OUT=$(run_stop "$V_STATE" "$V_ROOT" false); LAST_RC=$?
check_silent "V2 v2 local + fresh heartbeat -> silent" "$OUT"
v2_beat "$V_LOG" 812

# V3. v2 has no stop marker file: a deliberate stop is `sweep_status` in state.json.
echo '{"sweep_status": "stopped"}' > "$V_LOG/state.json"
OUT=$(run_stop "$V_STATE" "$V_ROOT" false); LAST_RC=$?
check_silent "V3 v2 local + state.json sweep_status=stopped -> silent" "$OUT"
rm -f "$V_LOG/state.json"

# V4. the re-enable is a VERB on a v2 row, both backends — the manifest heredoc was v1's only
# because v1 had no edit verb. Still shown, never run: off is the user's choice.
v2_manifest running '{"enabled": false}'
OUT=$(run_stop "$V_STATE" "$V_ROOT" false); LAST_RC=$?
check_block "V4 v2 local + check-ins off -> the rx.py checkin --enable command" "$OUT" "$RX_CMD checkin --sweep-dir $V_LOG --enable"
case "$OUT" in *"$OFF_FLAG"*) pass "V4b the block still flags the opt-out rather than undoing it" ;;
                *) fail "V4b the block still flags the opt-out rather than undoing it" "$OUT" ;; esac
case "$OUT" in *"in the manifest is the user"*) fail "V4c a v2 row is not told to hand-edit the manifest" "$OUT" ;;
                *) pass "V4c a v2 row is not told to hand-edit the manifest" ;; esac

# V5. mirror of case 4 on a v2 row: a live clock with check-ins off blocks on the second link
# alone, and is handed no restart verb.
v2_beat "$V_LOG" 10
OUT=$(run_stop "$V_STATE" "$V_ROOT" false); LAST_RC=$?
check_second_link "V5 v2 live supervisor + check-ins off -> blocks where check-ins default on, silent where off" "$OUT"
case "$OUT" in *"rx.py start"*) fail "V5b a live v2 supervisor is never handed a restart command" "$OUT" ;;
                *) pass "V5b a live v2 supervisor is never handed a restart command" ;; esac
v2_beat "$V_LOG" 812
v2_manifest running

# V6. the v2 slurm mirror: the same registry, the same heartbeat, `rx.py resume`.
echo '{"sweep_name": "mirror-v", "limits": {"poll_secs": 300, "checkin": {"enabled": true}}}' > "$V_MIRROR/pointer.json"
echo '{"sweep_status": "running"}' > "$V_MIRROR/state.json"
v2_beat "$V_MIRROR" 3600
v2_register "$V_SSTATE" "$V_MIRROR" slurm mirror-v
OUT=$(run_stop "$V_SSTATE" "$V_SROOT" false); LAST_RC=$?
check_block "V6 v2 slurm + dead supervisor -> blocks with rx.py resume" "$OUT" "$RX_CMD resume --sweep-dir $V_MIRROR"

# V7. and its re-enable is the same verb as the local one — one command for both backends.
echo '{"sweep_name": "mirror-v", "limits": {"poll_secs": 300, "checkin": {"enabled": false}}}' > "$V_MIRROR/pointer.json"
OUT=$(run_stop "$V_SSTATE" "$V_SROOT" false); LAST_RC=$?
check_block "V7 v2 slurm + check-ins off -> the rx.py checkin --enable command" "$OUT" "$RX_CMD checkin --sweep-dir $V_MIRROR --enable"
echo '{"sweep_name": "mirror-v", "limits": {"poll_secs": 300, "checkin": {"enabled": true}}}' > "$V_MIRROR/pointer.json"

# V9. the resume hook's front gate opens on sweeps.json, this state dir's only registry file.
OUT=$(run_resume "$V_STATE_ONLY" "$V_ROOT" PostCompact); LAST_RC=$?
check_context "V9 resume front gate opens on sweeps.json alone" "$OUT" "$V_LOG: daemon beat "

# V10. and the line it writes speaks v2: `rx.py status` to read next, `rx.py checkin` to re-enable.
case "$OUT" in *"Read \`$RX_CMD status --sweep-dir $V_LOG\` first."*)
                  pass "V10 a v2 row's resume line points at rx.py status" ;;
                *) fail "V10 a v2 row's resume line points at rx.py status" "$OUT" ;; esac
v2_manifest running '{"enabled": false}'
OUT=$(run_resume "$V_STATE_ONLY" "$V_ROOT" PostCompact); LAST_RC=$?
check_context "V10b a v2 row's opt-out names the rx.py checkin verb" "$OUT" "rx.py checkin --sweep-dir $V_LOG --enable"
v2_manifest running

# V11. THE RENAME. A check-in delivers its note by SendMessage to the session whose harness name the
# claim recorded, so a renamed session silently loses delivery until the sweep is re-claimed. The
# next Stop in that session is what repairs it — and only for a sweep it already owns. The hook runs
# with no CLAUDE_CODE_SESSION_ID or CLAUDE_PID in its environment: the session id comes from the Stop
# payload, and the recorded owner pid (this shell, a stand-in) is kept, since no other pid is known.
write_owner_fields "$V_LOG/manifest.json" t "$$"
V11_PID_BEFORE=$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["owner_pid"], d["owner_proc_start"])' "$V_LOG/manifest.json")
python3 - "$V_LOG/manifest.json" <<'PY'
import json, sys

with open(sys.argv[1]) as f:
    doc = json.load(f)
doc["owner_session_name"] = "old-name"
with open(sys.argv[1], "w") as f:
    json.dump(doc, f, indent=1)
PY
write_session_file t "$$" new-name
OUT=$(unset CLAUDE_CODE_SESSION_ID CLAUDE_PID; run_stop "$V_STATE" "$V_ROOT" false); LAST_RC=$?
if python3 -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("owner_session_name") == "new-name" else 1)' "$V_LOG/manifest.json"
then pass "V11 a renamed owner session rewrites the recorded name on the next Stop"
else fail "V11 a renamed owner session rewrites the recorded name on the next Stop" "$(cat "$V_LOG/manifest.json")"; fi
V11_PID_AFTER=$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["owner_pid"], d["owner_proc_start"])' "$V_LOG/manifest.json")
if [ "$V11_PID_AFTER" = "$V11_PID_BEFORE" ]; then pass "V11d the refresh keeps the recorded owner pid it cannot replace"
else fail "V11d the refresh keeps the recorded owner pid it cannot replace" "before: $V11_PID_BEFORE after: $V11_PID_AFTER"; fi
case "$OUT" in *"You own this sweep, so you are its responder"*) pass "V11b the refresh does not disturb the block it rides with" ;;
                *) fail "V11b the refresh does not disturb the block it rides with" "$OUT" ;; esac

# V11c. a sweep this session does NOT own keeps its recorded name: the refresh repairs delivery for
# the owner, it never takes a sweep over.
write_owner_fields "$V_MIRROR/pointer.json" other
python3 - "$V_MIRROR/pointer.json" <<'PY'
import json, sys

with open(sys.argv[1]) as f:
    doc = json.load(f)
doc["owner_session_name"] = "someone-else"
with open(sys.argv[1], "w") as f:
    json.dump(doc, f, indent=1)
PY
OUT=$(CLAUDE_CODE_SESSION_ID=t run_stop "$V_SSTATE" "$V_SROOT" false); LAST_RC=$?
if python3 -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("owner_session_name") == "someone-else" else 1)' "$V_MIRROR/pointer.json"
then pass "V11c a foreign sweep's recorded name is never rewritten"
else fail "V11c a foreign sweep's recorded name is never rewritten" "$(cat "$V_MIRROR/pointer.json")"; fi
write_owner_fields "$V_MIRROR/pointer.json" none
write_owner_fields "$V_LOG/manifest.json" none
rm -f "$SESSIONS/$$.json"

# V12. NEW under v2: an unreadable manifest is a reported row (`status: corrupt`, non_terminal 1)
# rather than a dropped one, so a sweep that cannot advance blocks instead of going quiet. v1 hid it.
cp "$V_LOG/manifest.json" "$V_LOG/manifest.json.bak"
printf '{"experiments": [' > "$V_LOG/manifest.json"
OUT=$(run_stop "$V_STATE" "$V_ROOT" false); LAST_RC=$?
check_block "V12 v2 local + unreadable manifest -> blocks rather than vanishing" "$OUT" "$V_LOG"
mv "$V_LOG/manifest.json.bak" "$V_LOG/manifest.json"

# ------------------------------------------------- the optional halves, not installed
# A tree may carry the two hooks without their optional halves: stop_guard_auditor.py (the
# results-auditor half, its own suite test_auditor_gate.sh) and resume_context_ledger.py (the
# study-ledger half, test_resume_ledger.sh). Each hook must then run its sweep half alone, exit 0
# and print nothing but its JSON: no traceback, no stderr (both runners capture 2>&1, and the
# checks parse the whole output as JSON). The tree is a copy of the hooks without those files,
# beside links to the real rx package and sweep_owner.py.
BARE="$FIX/bare/scripts"
mkdir -p "$BARE/hooks"
cp "$HOOKS_DIR/stop_guard.sh" "$HOOKS_DIR/stop_guard.py" "$HOOKS_DIR/resume_context.sh" "$BARE/hooks/"
ln -s "$HOOKS_DIR/../rx" "$BARE/rx"
ln -s "$HOOKS_DIR/../sweep_owner.py" "$BARE/sweep_owner.py"
REAL_GUARD="$GUARD"
REAL_RESUME="$RESUME"
GUARD="$BARE/hooks/stop_guard.sh"
RESUME="$BARE/hooks/resume_context.sh"

write_manifest running
v2_beat "$LOGDIR" 812
A_TRANSCRIPT="$FIX/a_analyze.jsonl"
{ printf '{"type":"user","message":{"role":"user","content":"analyze the sweep please"}}\n'
  printf '{"type":"assistant","message":{"role":"assistant","content":[{"type":"tool_use","id":"toolu_a","name":"Skill","input":{"skill":"analyze-results","args":"the sweep"}}]}}\n'
} > "$A_TRANSCRIPT"
A_TABLE='Here is the sweep summary.

| variant | return |
| --- | --- |
| baseline | 412 |'

run_stop_table() {  # run_stop_table <state-dir> <cwd> — unaudited analyze-results output as the final message
  local out rc
  out=$(CWD="$2" TR="$A_TRANSCRIPT" MSG="$A_TABLE" python3 -c '
import json, os
print(json.dumps({"session_id": "t", "transcript_path": os.environ["TR"], "cwd": os.environ["CWD"],
                  "permission_mode": "default", "hook_event_name": "Stop", "stop_hook_active": False,
                  "last_assistant_message": os.environ["MSG"]}))' \
        | (cd "$2" && env CLAUDE_HOOKS_STATE_DIR="$1" CLAUDE_HOOKS_SESSIONS_DIR="$SESSIONS" \
                         HOME="$FIX/home" bash "$GUARD" 2>&1))
  rc=$?
  printf '%s' "$out"
  return $rc
}
mkdir -p "$FIX/home"

# A1 no auditor half + unwatched sweep + unaudited results -> the wake-source block alone.
OUT=$(run_stop_table "$STATE" "$FIX/local"); LAST_RC=$?
check_block "A1 no auditor file: an unwatched sweep still blocks" "$OUT" "$LOGDIR: no live wake source"
case "$OUT" in *results-auditor*) fail "A1b no auditor file: no auditor text in the block" "$OUT" ;;
                *) pass "A1b no auditor file: no auditor text in the block" ;; esac

# A2 no auditor half, no sweep: what would have been the auditor's block is silence.
OUT=$(run_stop_table "$STATE_EMPTY" "$FIX/local"); LAST_RC=$?
check_silent "A2 no auditor file + empty registry + unaudited results -> silent" "$OUT"

# A3 stop_guard.py run on its own (no front gate, so both halves are asked) without the auditor
# file: the import is skipped, nothing is printed, exit 0.
OUT=$(CWD="$FIX/local" TR="$A_TRANSCRIPT" MSG="$A_TABLE" python3 -c '
import json, os
print(json.dumps({"session_id": "t", "transcript_path": os.environ["TR"], "cwd": os.environ["CWD"],
                  "stop_hook_active": False, "last_assistant_message": os.environ["MSG"]}))' \
      | env CLAUDE_HOOKS_STATE_DIR="$STATE_EMPTY" HOME="$FIX/home" python3 "$BARE/hooks/stop_guard.py" 2>&1); LAST_RC=$?
check_silent "A3 stop_guard.py standalone without the auditor file -> silent, no stderr" "$OUT"

# A4 no ledger half: a LEDGER.md under cwd with no sweep registered -> the hook has nothing to say.
mkdir -p "$FIX/bare-study/logs/2026-08-26_topic"
echo "# LEDGER" > "$FIX/bare-study/logs/2026-08-26_topic/LEDGER.md"
echo "# LEDGER" > "$FIX/bare-study/LEDGER.md"
OUT=$(run_resume "$STATE_EMPTY" "$FIX/bare-study" PostCompact); LAST_RC=$?
check_silent "A4 no ledger file: a LEDGER.md alone -> no output" "$OUT"

# A5 no ledger half, a ledger AND a sweep under cwd: the sweep line alone.
echo "# LEDGER" > "$FIX/local/LEDGER.md"
OUT=$(run_resume "$STATE" "$FIX/local" PostCompact); LAST_RC=$?
check_context "A5 no ledger file: the sweep is still reported" "$OUT" "$LOGDIR: daemon beat "
check_context_absent "A5b no ledger file: no RESUME PROTOCOL line" "$OUT" "RESUME PROTOCOL"
rm -f "$FIX/local/LEDGER.md"

GUARD="$REAL_GUARD"
RESUME="$REAL_RESUME"

echo
echo "$((CASES - FAILURES))/$CASES passed"
[ "$FAILURES" = 0 ] || { echo "TEST FAIL ($FAILURES)"; exit 1; }
echo "TEST PASS"
