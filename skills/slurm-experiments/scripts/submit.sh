#!/usr/bin/env bash
# scripts/submit.sh — Submit a pre-written sbatch file to SLURM.
#
# Usage:
#   bash submit.sh --sbatch-file path/to/job.sh [--array-spec 2,5,7%4]
#
# The agent writes sbatch files into <log_dir>/sbatch/ before this script
# runs — this script does NOT generate sbatch from a template. Generation
# lives in the launch flow (setup.md Step 3.3) and the Tier-1 retry path
# (crash.md). Dry-run validation is dry_run.sh's job.
#
# --array-spec overrides the file's #SBATCH --array directive (sbatch CLI
# options beat in-file directives) — the tick passes exactly the pending
# taskids so a partial resubmit never re-runs the file's whole range.
#
# Output (KEY=VALUE):
#   SBATCH_FILE=<path>
#   JOBID=<id|>                    # only on VERDICT=submitted
#   ARRAY_RANGE=<range|>           # the submitted array range (throttle stripped)
#   SUBMITTED_AT=<ISO>             # only on VERDICT=submitted
#   VERDICT=submitted|submit_failed|unsupported
#   SUBMIT_ERROR=<one-line|>       # only on submit_failed
#
# Exit code is always 0 (parsing errors aside) — caller dispatches on VERDICT.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
# shellcheck source=./lib.sh
. "$SCRIPT_DIR/lib.sh"

SBATCH_FILE=""
ARRAY_SPEC=""

while [ $# -gt 0 ]; do
    case "$1" in
        --sbatch-file) SBATCH_FILE="$2"; shift 2 ;;
        --array-spec)  ARRAY_SPEC="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,/^set -euo/p' "$0" | sed 's/^# \{0,1\}//' >&2
            exit 0 ;;
        *) echo "REASON=unknown arg: $1" >&2; exit 2 ;;
    esac
done

if [ -z "$SBATCH_FILE" ] || [ ! -f "$SBATCH_FILE" ]; then
    cat <<EOF
SBATCH_FILE=$SBATCH_FILE
JOBID=
ARRAY_RANGE=
SUBMITTED_AT=
VERDICT=unsupported
SUBMIT_ERROR=--sbatch-file missing or unreadable
EOF
    exit 0
fi

if ! command -v sbatch >/dev/null 2>&1; then
    cat <<EOF
SBATCH_FILE=$SBATCH_FILE
JOBID=
ARRAY_RANGE=
SUBMITTED_AT=
VERDICT=unsupported
SUBMIT_ERROR=sbatch not on PATH
EOF
    exit 0
fi

# The submitted array range: the --array-spec override when given, else the file's own
# array directive (header only, as sbatch reads it). Reported for the audit trail (throttle stripped).
if [ -n "$ARRAY_SPEC" ]; then
    ARRAY_RANGE="${ARRAY_SPEC%\%*}"
else
    SPEC="$(sbatch_array_spec "$SBATCH_FILE" || true)"
    ARRAY_RANGE="${SPEC%\%*}"
fi

# Real submission. sbatch prints "Submitted batch job <id>" on stdout when
# successful; errors go to stderr with rc != 0.
SUBMITTED_AT="$(iso_now)"
if [ -n "$ARRAY_SPEC" ]; then
    OUT="$(sbatch --array="$ARRAY_SPEC" "$SBATCH_FILE" 2>&1)" && RC=0 || RC=$?
else
    OUT="$(sbatch "$SBATCH_FILE" 2>&1)" && RC=0 || RC=$?
fi

if [ "$RC" -ne 0 ]; then
    # An "allocation failure:" line names the real cause behind a site filter's "error: setting ..." lines.
    ERR="$(echo "$OUT" | grep -iE 'allocation failure:' | head -1 | sed 's/^sbatch: //' || true)"
    [ -z "$ERR" ] && ERR="$(echo "$OUT" | grep -iE 'error|invalid|denied|exceeds' | head -1 | sed 's/^sbatch: //' || true)"
    [ -z "$ERR" ] && ERR="$(echo "$OUT" | head -1)"
    cat <<EOF
SBATCH_FILE=$SBATCH_FILE
JOBID=
ARRAY_RANGE=$ARRAY_RANGE
SUBMITTED_AT=$SUBMITTED_AT
VERDICT=submit_failed
SUBMIT_ERROR=$ERR
EOF
    exit 0
fi

JOBID="$(echo "$OUT" | extract_jobid_from_sbatch_stdout || true)"
if [ -z "$JOBID" ]; then
    cat <<EOF
SBATCH_FILE=$SBATCH_FILE
JOBID=
ARRAY_RANGE=$ARRAY_RANGE
SUBMITTED_AT=$SUBMITTED_AT
VERDICT=submit_failed
SUBMIT_ERROR=sbatch returned 0 but no jobid in stdout: $(echo "$OUT" | head -1)
EOF
    exit 0
fi

cat <<EOF
SBATCH_FILE=$SBATCH_FILE
JOBID=$JOBID
ARRAY_RANGE=$ARRAY_RANGE
SUBMITTED_AT=$SUBMITTED_AT
VERDICT=submitted
SUBMIT_ERROR=
EOF
