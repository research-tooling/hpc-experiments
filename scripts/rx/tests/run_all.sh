#!/usr/bin/env bash
# Every suite the runner stack is gated on, one line per suite. This is what a wave gate runs.
#
# Line format:  <suite>: <summary> [PASS|FAIL]
# Exit:         0 only when every suite passed.
#
# The suites live in three languages and stay where they test their own thing: the rx unit suites
# are Python, the hook and runner suites are bash because they test bash. Nothing here runs in the
# background (no `&`): a gate that returns before its suites finish is not a gate.
#
# Logs are kept under a mktemp directory and named in the line of any suite that failed.
#
# ROOT is the tree this file sits in (ROOT/scripts/rx/tests/run_all.sh) unless RX_ROOT names another.
# A suite that tests something outside the runner (the auditor half of the Stop hook, the ledger half
# of the resume hook, the skill prose audit) runs when its files are in that tree; otherwise its line
# reads `<label>: not present in this tree`, which is not a failure.

set -u

ROOT="${RX_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
LOGDIR="$(mktemp -d "${TMPDIR:-/tmp}/rx-run-all-XXXXXX")"
FAILURES=0
RC=0
LOG=""

run() { # run <label> <command...> — captures output, sets RC and LOG
    local label="$1"
    shift
    LOG="$LOGDIR/$label.log"
    RC=0
    (cd "$ROOT" && "$@") >"$LOG" 2>&1 || RC=$?
}

emit() { # emit <label> <summary> — verdict from RC; a failing suite names its log
    local label="$1" summary="$2" verdict="PASS"
    if [ "$RC" -ne 0 ]; then
        verdict="FAIL"
        summary="$summary (rc=$RC, log: $LOG)"
        FAILURES=$((FAILURES + 1))
    fi
    printf '%s: %s [%s]\n' "$label" "$summary" "$verdict"
    # A failed suite also prints its FAIL lines, so a CI log names the failing checks without the
    # log file (which lives on the runner and is gone after the job).
    if [ "$verdict" = FAIL ]; then
        grep -E '(^|[^A-Z_])FAIL' "$LOG" | grep -vE '^PASS=[0-9]+ FAIL=' | head -20 | sed 's/^/    /'
    fi
}

present() { # present <label> <path...> — true when every path exists under ROOT, else says so
    local label="$1" path
    shift
    for path in "$@"; do
        if [ ! -e "$ROOT/$path" ]; then
            printf '%s: not present in this tree\n' "$label"
            return 1
        fi
    done
}

line_or() { # line_or <extended-regex> <fallback> — the last matching line of the log
    local found
    found="$(grep -E "$1" "$LOG" | tail -1)"
    if [ -n "$found" ]; then printf '%s' "$found"; else printf '%s' "$2"; fi
}

# 1. the rx unit suites (common, registry, outbox, codesync, and everything later waves add: discover
#    picks up every tests/test_*.py, so a new suite needs no line of its own)
run rx-unittest python3 -m unittest discover -s scripts/rx/tests -t scripts
CASES="$(grep -oE '^Ran [0-9]+ tests?' "$LOG" | awk '{print $2}')"
emit rx-unittest "${CASES:-0} cases"

# 2-3. the hook suites (bash, because the hooks are bash); the two optional halves only when installed
run sweep-hooks bash scripts/hooks/test_sweep_hooks.sh
emit sweep-hooks "$(line_or '[0-9]+/[0-9]+ passed' 'no summary line')"

if present auditor-gate scripts/hooks/test_auditor_gate.sh scripts/hooks/stop_guard_auditor.py; then
    run auditor-gate bash scripts/hooks/test_auditor_gate.sh
    emit auditor-gate "$(line_or '[0-9]+ passed, [0-9]+ failed' 'no summary line')"
fi

if present resume-ledger scripts/hooks/test_resume_ledger.sh scripts/hooks/resume_context_ledger.py; then
    run resume-ledger bash scripts/hooks/test_resume_ledger.sh
    emit resume-ledger "$(line_or '[0-9]+/[0-9]+ passed' 'no summary line')"
fi

# 4. run-experiments: launch.sh / check.sh / lib.sh / the tick sections
run run-exp-selftest bash skills/run-experiments/scripts/selftest.sh
emit run-exp-selftest "$(line_or '^RESULT: ' 'no RESULT line')"

# 5. slurm-experiments, hermetic only (the cluster sections need a real cluster)
run slurm-hermetic bash skills/slurm-experiments/scripts/selftest.sh --hermetic-only
SUMMARY="$(line_or '^PASS=[0-9]+ FAIL=[0-9]+' 'no PASS=/FAIL= line')"
# A skipped section (no PyYAML) passes, so the summary says so: a green line must not hide checks that never ran.
SKIPS="$(grep -E '^SKIP ' "$LOG" | sed 's/^SKIP //' | paste -sd ';' -)"
[ -n "$SKIPS" ] && SUMMARY="$SUMMARY (skipped: $SKIPS)"
emit slurm-hermetic "$SUMMARY"

# 6. the prose audit (pins, FACT_REGISTRY, cross-file sync), where the update-skill skill is in the tree
if present audit skills/update-skill/scripts/audit_check.py; then
    run audit python3 skills/update-skill/scripts/audit_check.py
    emit audit "$(line_or '^Summary: [0-9]+ FAIL' 'no Summary line')"
fi

[ "$FAILURES" -eq 0 ]
