#!/usr/bin/env bash
# stop_guard.sh — the ONE Stop hook. Front gate here, decision in stop_guard.py.
#
# Two conditions can hold a turn open, and this file is what decides whether either is worth
# looking at. Both used to be their own registered Stop hook — see stop_guard.py for the
# `stop_hook_active` bug that merging them fixes.
#
#   1. WAKE SOURCE  a sweep in this project is running with no live wake source (dead clock, or
#                   check-ins off). Gated by the REGISTRY PROBE below.
#   2. AUDITOR      the final message names a report, analysis or status file that /analyze-results
#                   findings went into, and results-auditor never checked them. Optional: it exists only when stop_guard_auditor.py sits beside this
#                   file, and the RESULTS PROBE below runs only then.
#
# THE FRONT GATE. Every turn of every session pays this, and almost none of them are either case,
# so the neither-case path must stay free: pure bash builtins plus one `cat`, no interpreter start,
# no transcript read. `python3 stop_guard.py` runs only when a probe opens, and the two GATE_* flags
# tell it which half to evaluate — the half whose probe stayed shut is not just false, it is unasked,
# so a session with no sweep never pays for the registry read and a turn that names no report file
# never opens a transcript.
#
# The results probe is a deliberate SUPERSET of what stop_guard_auditor.py's looks_like_results() accepts
# (any report, analysis or status path anywhere in the payload, and every shape where the real check
# falls back to reading the transcript: a missing or blank last_assistant_message). Superset is the
# only safe direction — the exact test runs behind it, so a false open costs one interpreter start
# and a false shut would lose a block.
#
#   In : hook JSON on stdin. Out: stop_guard.py's JSON, or nothing. Always exit 0 — for a Stop hook
#   a non-zero exit and anything on stderr are ALSO a block, and an accidental one blocks with no
#   instructions in it.
#   Env: CLAUDE_HOOKS_STATE_DIR   registry root (default $CLAUDE_CONFIG_DIR/state, else ~/.claude/state)
#                                 — the test seam.
#
# Wire it up in settings.json (this script does NOT edit settings.json):
#   "Stop": [{"matcher": "", "hooks": [{"type": "command", "command": "bash <plugin>/scripts/hooks/stop_guard.sh"}]}]

set -u

# This file's directory by expansion alone (no subshell, no `dirname`): the front gate needs it to
# see whether the optional auditor half is installed.
case "$0" in */*) SELF_DIR="${0%/*}" ;; *) SELF_DIR=. ;; esac

STATE_DIR="${CLAUDE_HOOKS_STATE_DIR:-${CLAUDE_CONFIG_DIR:-$HOME/.claude}/state}"

# -------------------------------------------------------- probe 1: is any sweep registered?
# `sweeps.json` is the registry — every sweep of either backend lands there.
gate_sweeps=0
if [ -s "$STATE_DIR/sweeps.json" ]; then
  # "> 3 bytes" == more than an empty `{}` (with or without a trailing newline), read without
  # spawning stat: grab at most 4 bytes, NUL as the delimiter so a newline counts as content.
  probe=""
  IFS= read -r -d '' -n 4 probe < "$STATE_DIR/sweeps.json" 2>/dev/null || true
  [ ${#probe} -gt 3 ] && gate_sweeps=1
fi

HOOK_INPUT=$(cat 2>/dev/null) || HOOK_INPUT=""

# -------------------------------------------------------- probe 2: could this be presented results?
# nocasematch for the whole case: the real test behind this gate matches report paths with
# re.IGNORECASE, so a shut arm that is case-SENSITIVE would lose a block on `REPORT.md`. Matching
# more here only costs an interpreter start; matching less loses the block outright.
# Shut outright when the auditor half (stop_guard_auditor.py) is not installed: nothing to ask then.
gate_results=0
if [ -f "$SELF_DIR/stop_guard_auditor.py" ]; then
  shopt -s nocasematch
  gate_results=1
  case "$HOOK_INPUT" in
    "")                                                            gate_results=0 ;;  # no payload, nothing to judge
    *'"last_assistant_message":""'*|*'"last_assistant_message": ""'*) : ;;            # blank -> transcript fallback
    *'"last_assistant_message":null'*|*'"last_assistant_message": null'*) : ;;        # null  -> transcript fallback
    *analysis/*|*status/*|*report.md*|*report.html*)               : ;;               # a report, analysis or status path
    *'"last_assistant_message"'*)                                  gate_results=0 ;;  # a message, and nothing resultsy in it
  esac
  shopt -u nocasematch
fi

[ "$gate_sweeps" = 1 ] || [ "$gate_results" = 1 ] || exit 0

# ---------------------------------------------------------------- past the gate
command -v python3 >/dev/null 2>&1 || exit 0
HOOK_DIR=$(cd "$(dirname "$0")" && pwd) || exit 0

# HOOK_DIR is already set in this shell, so "$HOOK_DIR/stop_guard.py" below expands correctly.
# shellcheck disable=SC2097,SC2098
HOOK_INPUT="$HOOK_INPUT" HOOK_DIR="$HOOK_DIR" HOOK_STATE_DIR="$STATE_DIR" HOOK_PWD="$PWD" \
GATE_SWEEPS="$gate_sweeps" GATE_RESULTS="$gate_results" \
python3 "$HOOK_DIR/stop_guard.py" 2>/dev/null || exit 0
exit 0
