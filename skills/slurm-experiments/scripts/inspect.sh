#!/usr/bin/env bash
# scripts/inspect.sh — Multi-signal status check for one or more SLURM job IDs.
#
# Usage:
#   bash inspect.sh --jobid 12345 [--jobid 12346_0 ...]
#
# Reconciles two sources:
#   - squeue  (authoritative while it lists the job: PD, R, CF, CG, ... — beats any sacct row)
#   - sacct   (terminal state once squeue no longer lists the job: COMPLETED, FAILED, ...; ~30s lag)
#
# Output (KEY=VALUE; one block per jobid then a final summary line):
#   JOBID=<id>
#   ARRAY_TASKID=<int|>            # if `id_task` form
#   STATE=<SLURM state from squeue|sacct>   # squeue's while it lists the job, else sacct's
#   SQ_STATE=<squeue state|>       # blank when squeue does not list the job
#   SA_STATE=<sacct state|>        # the newest accounting row's state; blank when sacct has none
#   EXIT_CODE=<n:m|>
#   ELAPSED=<HH:MM:SS|D-HH:MM:SS|>
#   ELAPSED_S=<int|>
#   ELAPSED_TOTAL_S=<int>          # Elapsed summed over every sacct -D row (all segments of a requeued job)
#   SUBMIT=<ISO|>
#   START=<ISO|>
#   END=<ISO|>
#   REASON=<squeue reason|>        # only meaningful for queued
#   NODE=<nodelist|>              # squeue's while it names nodes, else sacct's NodeList
#   RESTARTS=<int>                 # sacct -D rows for the id minus 1 (SLURM requeues, same job id)
#   VERDICT_<jobid>=queued|running|completed|failed|cancelled|timeout|node_failed|preempted|oom|contradictory|unknown
#   ----
#   ...next jobid block...
#   ----
#   VERDICT=ok|partial|unsupported
#
# Contract: VERDICT=ok if every jobid produced a non-`unknown` verdict; partial
# if at least one is unknown; unsupported if sbatch/sacct missing.
#
# This script self-checks the binaries it needs (no preflight; see lib.sh
# header). Empty squeue + empty sacct → unknown (could be too new — caller
# decides whether to wait).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
# shellcheck source=./lib.sh
. "$SCRIPT_DIR/lib.sh"

JOBIDS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --jobid) JOBIDS+=("$2"); shift 2 ;;
        -h|--help)
            sed -n '2,/^set -euo/p' "$0" | sed 's/^# \{0,1\}//' >&2
            exit 0 ;;
        *) echo "REASON=unknown arg: $1" >&2; exit 2 ;;
    esac
done

if [ "${#JOBIDS[@]}" -eq 0 ]; then
    echo "VERDICT=unsupported"
    echo "REASON=no --jobid passed"
    exit 0
fi

if ! command -v squeue >/dev/null 2>&1 || ! command -v sacct >/dev/null 2>&1; then
    echo "VERDICT=unsupported"
    echo "REASON=squeue/sacct not on PATH"
    exit 0
fi

# Comma-join for the SLURM tools (both accept comma-separated ids).
IDS_COMMA="$(IFS=','; echo "${JOBIDS[*]}")"

# 1. squeue: live state for active jobs. -h = no header.
#    Format: JobID|State|Reason|NodeList (%N: empty while pending; %R would put the
#    pending reason there instead).
#    -r prints one row per array task, never the compact "12345_[0-11%4]" form, so
#    the lookup below is an exact match on the id.
#    -u, not -j: a -j list errors on purged ids, so it can't tell "gone" from
#    "controller down"; the lookups filter locally. SQ_OK=0 = squeue failed.
if SQ_RAW="$(squeue -u "$(id -un)" -h -r -o '%i|%T|%r|%N' 2>/dev/null)"; then
    SQ_OK=1
else
    SQ_RAW=""; SQ_OK=0
fi

# 2. sacct: terminal state + history. -X = job-only (no .batch/.extern steps).
#    -D = every incarnation of a requeued job (same id); lookup_sacct takes the newest.
#    -n = no header. --parsable2 = pipe-separated.
#    -u, -S: with -j alone sacct searches all of history, so once a cluster's job-id counter wraps,
#    -D also returns other users' old jobs with the same id (phantom RESTARTS, a summed ELAPSED_TOTAL_S).
#    -u keeps this user's jobs; -S drops our own records from an earlier counter cycle, and 180 days
#    still covers a long requeue chain.
SACCT_FILTER=(-u "$(id -un)")
SACCT_SINCE="$(date -d '180 days ago' +%Y-%m-%dT%H:%M:%S 2>/dev/null || true)"
if [ -n "$SACCT_SINCE" ]; then SACCT_FILTER+=(-S "$SACCT_SINCE"); fi
SACCT_RAW="$(sacct -j "$IDS_COMMA" "${SACCT_FILTER[@]}" \
    --format=JobID,State,ExitCode,Elapsed,Submit,Start,End,NodeList \
    --parsable2 -X -D -n 2>/dev/null || true)"

# Helper: pull the squeue row matching a jobid (or empty).
lookup_squeue() {
    echo "$SQ_RAW" | awk -F'|' -v id="$1" '$1==id {print; exit}'
}
# The row with the greatest Submit (field 5): with -D the older incarnations come too.
lookup_sacct() {
    local id="$1"
    echo "$SACCT_RAW" | awk -F'|' -v id="$id" '$1==id && (row=="" || $5>=best) {best=$5; row=$0} END {if (row!="") print row}'
}
count_sacct() {
    local id="$1"
    echo "$SACCT_RAW" | awk -F'|' -v id="$id" '$1==id {n++} END {print n+0}'
}
# Elapsed (field 4) summed over every row of the id, in seconds.
sum_elapsed_sacct() {
    local id="$1" e total=0
    while IFS= read -r e; do
        [ -n "$e" ] || continue
        total=$(( total + $(elapsed_to_seconds "$e" 2>/dev/null || echo 0) ))
    done <<<"$(echo "$SACCT_RAW" | awk -F'|' -v id="$id" '$1==id {print $4}')"
    echo "$total"
}

ANY_UNKNOWN=0
TOTAL=${#JOBIDS[@]}

for jobid in "${JOBIDS[@]}"; do
    # Parse array taskid if present.
    if [[ "$jobid" == *_* ]]; then
        ARRAY_TASKID="${jobid#*_}"
    else
        ARRAY_TASKID=""
    fi

    SQ_ROW="$(lookup_squeue "$jobid")"
    SA_ROW="$(lookup_sacct "$jobid")"

    STATE=""; REASON=""; NODE=""; EXIT_CODE=""; ELAPSED=""; ELAPSED_S=0
    SUBMIT=""; START=""; END=""
    RESTARTS="$(count_sacct "$jobid")"
    if [ "$RESTARTS" -gt 0 ]; then RESTARTS=$(( RESTARTS - 1 )); fi

    # Reconcile. Priority:
    #   - Any squeue row wins over any sacct row, terminal included: SLURM still holds the job
    #     (requeued under the same id, held as REQUEUE_HOLD/SPECIAL_EXIT, or COMPLETING), so
    #     the entry must not finalize yet — it does once squeue drops the job.
    #   - With squeue down (SQ_OK=0) a requeue-class sacct row (PREEMPTED/NODE_FAIL/BOOT_FAIL/
    #     REQUEUED) reads unknown: requeued and gone look alike.
    #   - Else sacct's state (terminal, or rarely a non-terminal record).
    #   - Else: unknown.
    if [ -n "$SA_ROW" ]; then
        IFS='|' read -r _ SA_STATE EXIT_CODE ELAPSED SUBMIT START END NODE <<<"$SA_ROW"
    else
        SA_STATE=""
    fi
    if [ -n "$SQ_ROW" ]; then
        IFS='|' read -r _ SQ_STATE REASON SQ_NODE <<<"$SQ_ROW"
        [ -n "$SQ_NODE" ] && [ "$SQ_NODE" != "(null)" ] && NODE="$SQ_NODE"
    else
        SQ_STATE=""
    fi
    SA_REQUEUE=0
    if [ -n "$SA_STATE" ] && is_requeue_class_state "$SA_STATE"; then SA_REQUEUE=1; fi

    if [ -n "$SQ_STATE" ]; then
        STATE="$SQ_STATE"
    elif [ "$SA_REQUEUE" -eq 1 ] && [ "$SQ_OK" -eq 0 ]; then
        STATE=""
    elif [ -n "$SA_STATE" ]; then
        STATE="$SA_STATE"
    else
        STATE=""
    fi

    if [ -z "$STATE" ]; then
        VERDICT_THIS="unknown"
        ANY_UNKNOWN=1
    else
        VERDICT_THIS="$(slurm_state_to_verdict "$STATE")"
        # Contradiction sniff: squeue PENDING over a non-requeue terminal sacct row
        # (e.g. COMPLETED) — a stale row or an unannounced requeue. squeue's state
        # already won above; mark it `contradictory` (flagged, never finalized).
        # A requeue-class row under PENDING is a requeue, not a contradiction.
        if [ -n "$SA_STATE" ] && [ -n "$SQ_STATE" ] && [ "$SA_REQUEUE" -eq 0 ]; then
            if is_terminal_state "$SA_STATE" && [ "$SQ_STATE" = "PENDING" ]; then
                VERDICT_THIS="contradictory"
            fi
        fi
    fi

    ELAPSED_S="$(elapsed_to_seconds "$ELAPSED" 2>/dev/null || echo 0)"
    ELAPSED_TOTAL_S="$(sum_elapsed_sacct "$jobid")"

    cat <<EOF
JOBID=$jobid
ARRAY_TASKID=$ARRAY_TASKID
STATE=$STATE
SQ_STATE=$SQ_STATE
SA_STATE=$SA_STATE
EXIT_CODE=$EXIT_CODE
ELAPSED=$ELAPSED
ELAPSED_S=$ELAPSED_S
ELAPSED_TOTAL_S=$ELAPSED_TOTAL_S
SUBMIT=$SUBMIT
START=$START
END=$END
REASON=$REASON
NODE=$NODE
RESTARTS=$RESTARTS
VERDICT_$jobid=$VERDICT_THIS
----
EOF
done

if [ "$ANY_UNKNOWN" -eq 0 ]; then
    echo "VERDICT=ok"
elif [ "$ANY_UNKNOWN" -eq "$TOTAL" ]; then
    echo "VERDICT=partial"
    echo "REASON=all jobids unknown (just submitted? sacct lag?)"
else
    echo "VERDICT=partial"
fi
