#!/usr/bin/env bash
# scripts/cancel.sh — scancel wrapper for one or more SLURM job IDs.
#
# Usage:
#   bash cancel.sh --jobid 12345 [--jobid 12346_3 ...] [--manifest /path/manifest.json]
#
# Output (KEY=VALUE):
#   CANCELLED=<csv jobids successfully scancel'd>
#   FAILED=<csv jobid:reason>
#   FINALIZED=<csv jobids closed in the manifest here (empty without --manifest)>
#   NOTES=<csv jobid:detail>   (only printed when non-empty)
#   VERDICT=ok|partial|failed|unsupported
#
# Notes:
#   - Array form `jobid_taskid` is supported by scancel directly.
#   - With --manifest we snapshot `squeue -r` BEFORE scancel'ing and finalize the
#     elements that were still PENDING, via `manifest_helper.py cancel`. A pending
#     array element cancelled before it starts never gets a sacct row at all, so no
#     later tick can ever close it — here is the only place it can be finalized.
#     RUNNING ids (and ids absent from the snapshot) are left alone: sacct reports
#     them as `CANCELLED by <uid>` and the next tick finalizes them.
#   - manifest_helper.py takes the tick lock itself, so it is NOT wrapped in `flock`
#     (a second flock on the same file would deadlock against its own).
#   - scancel itself returns 0 even when a jobid is unknown (it only warns to stderr),
#     and this script branches on that exit status alone — it never re-checks the job.
#     So CANCELLED= is "scancel accepted it", not "the job is gone", and FAILED= carries
#     only scancel's own non-zero exits (transport or controller errors): a jobid listed
#     in FAILED= has unknown liveness — it may still be queued or running.
#   - Caller is responsible for confirmation before invoking this script.
#     This script does no prompting.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
# shellcheck source=./lib.sh
. "$SCRIPT_DIR/lib.sh"

JOBIDS=()
MANIFEST=""

while [ $# -gt 0 ]; do
    case "$1" in
        --jobid)  JOBIDS+=("$2"); shift 2 ;;
        --manifest) MANIFEST="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,/^set -euo/p' "$0" | sed 's/^# \{0,1\}//' >&2
            exit 0 ;;
        *) echo "REASON=unknown arg: $1" >&2; exit 2 ;;
    esac
done

# A job id is digits, or `<array>_<task>`: anything else (`--user=me`, `-A x`) would reach scancel as an option.
for _j in "${JOBIDS[@]}"; do
    if ! [[ "$_j" =~ ^[0-9]+(_[0-9]+)?$ ]]; then
        echo "CANCELLED="
        echo "FAILED=none"
        echo "FINALIZED="
        echo "VERDICT=unsupported"
        echo "REASON=invalid --jobid '$_j' (want digits or <array>_<task>)" >&2
        exit 2
    fi
done

if [ ${#JOBIDS[@]} -eq 0 ]; then
    echo "CANCELLED="
    echo "FAILED=none"
    echo "FINALIZED="
    echo "VERDICT=unsupported"
    echo "REASON=no --jobid passed"
    exit 0
fi

if ! command -v scancel >/dev/null 2>&1; then
    echo "CANCELLED="
    echo "FAILED=${JOBIDS[*]}:scancel not on PATH"
    echo "FINALIZED="
    echo "VERDICT=unsupported"
    exit 0
fi

# Snapshot the live states BEFORE scancel: after it, a pending element is simply gone
# from squeue and we could no longer tell it from one that had already started.
# `-r` expands an array into one row per task, so a pending element shows as `<A>_<T>|PENDING`.
# -u, not -j: a -j list errors on a purged id, which would leave the whole snapshot empty and
# finalize none of the other PENDING elements (inspect.sh reads squeue the same way). The loop
# below looks up only the ids passed in, so the user's other jobs in the snapshot are ignored.
declare -A PRE_STATE=()
if [ -n "$MANIFEST" ]; then
    while IFS='|' read -r _jid _state; do
        [ -n "${_jid:-}" ] && PRE_STATE["$_jid"]="$_state"
    done <<< "$(squeue -h -r -u "$(id -un)" -o '%i|%T' 2>/dev/null || true)"
fi

CANCELLED=()
FAILED=()
FINALIZED=()
NOTES=()

for j in "${JOBIDS[@]}"; do
    if err="$(scancel "$j" 2>&1)"; then
        CANCELLED+=("$j")
        if [ -n "$MANIFEST" ] && [ "${PRE_STATE[$j]:-}" = "PENDING" ]; then
            hrc=0
            hout="$(python3 "$SCRIPT_DIR/manifest_helper.py" cancel --manifest "$MANIFEST" --jobid "$j" 2>&1)" || hrc=$?
            if echo "$hout" | grep -q '^RESULT=ok$'; then
                FINALIZED+=("$j")
            else
                detail="$(echo "$hout" | grep -E '^(RESULT|REASON)=' | tr '\n' ' ' | cut -c1-200)"
                # rc 5 is the helper's lock timeout (transient): a NOTE, never a script failure.
                [ -z "$detail" ] && detail="helper rc=$hrc"
                NOTES+=("${j}:${detail}")
            fi
        fi
    else
        FAILED+=("${j}:$(echo "$err" | tr '\n' ' ' | sed 's/  */ /g' | cut -c1-200)")
    fi
done

JOIN() {
    local IFS=','
    echo "$*"
}

# VERDICT: ok = all cancelled; partial = at least one failed but >=1 cancelled;
# failed = none cancelled. The caller inspects FAILED= for details either way.
VERDICT="ok"
if [ ${#FAILED[@]} -gt 0 ]; then
    if [ ${#CANCELLED[@]} -gt 0 ]; then
        VERDICT="partial"
    else
        VERDICT="failed"
    fi
fi

echo "CANCELLED=$(JOIN "${CANCELLED[@]:-}")"
echo "FAILED=$(JOIN "${FAILED[@]:-}")"
echo "FINALIZED=$(JOIN "${FINALIZED[@]:-}")"
if [ ${#NOTES[@]} -gt 0 ]; then
    echo "NOTES=$(JOIN "${NOTES[@]}")"
fi
echo "VERDICT=$VERDICT"
