#!/usr/bin/env bash
# scripts/dry_run.sh — Wrap `sbatch --test-only` to pre-validate an sbatch file.
#
# Usage:
#   bash dry_run.sh --sbatch-file path/to/job.sh [--cluster discoverer] [--array-spec 0-7%4]
#
# Which array range gets validated (first match wins):
#   1. --array-spec S  → S is tested verbatim. Explicit wins: no clamp, no squeue call.
#   2. --cluster <c>   → if ../resources/clusters/<c>.yaml declares max_submit_jobs, lib.sh's
#                        submit_slots counts the free submit slots (cap − my live pending+
#                        running tasks) and the file's own array directive is clamped to
#                        the first SUBMIT_SLOTS ids, keeping any `%m` throttle: `0-11%4` with
#                        2 slots → `0-1%4`, `0,3,5,7%2` with 2 slots → `0,3%2`. Under a
#                        per-user submit cap sbatch rejects the file's full range by design,
#                        so a first-wave-sized range is what tells you whether the FILE is
#                        valid. Parsed forms: `a-b[%m]`, `a,b,c[%m]`.
#   3. neither         → the file's directive is tested as written (no extra command runs).
#
# Clamp edge cases — each degrades, never guesses:
#   no array directive            ⇒ one task, nothing to clamp. Directives are read from the
#                                   header only (`--array=S`, `--array S`, `-a S`), as sbatch does.
#   any other directive form      ⇒ unclamped, NOTE=array directive not clamped: unparsed form
#                                   (e.g. step syntax `0-9:3`).
#   live count failed (LIVE blank)⇒ unclamped, SUBMIT_SLOTS blank.
#   SUBMIT_SLOTS=0 (cap full)     ⇒ nothing to validate against: sbatch is NOT called and the
#                                   block is VERDICT=unsupported with REJECT_REASON=submit cap
#                                   full (live=<n> cap=<K>): nothing to validate against.
#   YAML missing, or uncapped     ⇒ unclamped, and no cluster command runs.
#
# --array-spec overrides the file's #SBATCH --array for the test, exactly as it does on the
# real submit.sh (sbatch CLI options beat in-file directives).
#
# Output (KEY=VALUE):
#   DRY_RUN_OK=0|1
#   EST_START=<ISO|>                 # parsed from sbatch's "would be scheduled at..."
#   PARTITION=<name|>                # parsed from sbatch test-only stderr if shown
#   REJECT_REASON=<one-line|>        # rejection message, if any
#   RAW_OUTPUT=<base64|>
#   VERDICT=valid|invalid|unsupported
#   SUBMIT_SLOTS=<int|>              # free submit slots; blank ⇒ uncapped, not asked, unknown
#   ARRAY_SPEC=<spec|>               # range actually tested; blank ⇒ the file's own directive
#   CLAMPED=0|1                      # 1 ⇒ a first wave was tested, not the file's full range
#   NOTE=<one-line|>                 # why a clamp was skipped, when one was expected
#
# sbatch --test-only writes to stderr lines like:
#   sbatch: Job 0 to start at 2026-05-28T14:30:00 using 1 processors on nodes bignode in partition p_caldera
# or, on rejection:
#   sbatch: error: invalid generic resource specification: gpu
# Exit code is 0 on accept, non-zero on reject.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
# shellcheck source=./lib.sh
. "$SCRIPT_DIR/lib.sh"

SBATCH_FILE=""
ARRAY_SPEC=""
CLUSTER=""
while [ $# -gt 0 ]; do
    case "$1" in
        --sbatch-file) SBATCH_FILE="$2"; shift 2 ;;
        --array-spec)  ARRAY_SPEC="$2"; shift 2 ;;
        --cluster)     CLUSTER="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,/^set -euo/p' "$0" | sed 's/^# \{0,1\}//' >&2
            exit 0 ;;
        *) echo "REASON=unknown arg: $1" >&2; exit 2 ;;
    esac
done

# The four clamp keys, printed after the existing keys of EVERY block below. TESTED_SPEC is
# assigned only right before sbatch actually runs, so a block that tested nothing says so.
SUBMIT_CAP=""
SUBMIT_LIVE=""
SUBMIT_SLOTS=""
TESTED_SPEC=""
CLAMPED=0
NOTE=""
emit_clamp_keys() {
    echo "SUBMIT_SLOTS=$SUBMIT_SLOTS"
    echo "ARRAY_SPEC=$TESTED_SPEC"
    echo "CLAMPED=$CLAMPED"
    echo "NOTE=$NOTE"
}

if [ -z "$SBATCH_FILE" ] || [ ! -f "$SBATCH_FILE" ]; then
    cat <<EOF
DRY_RUN_OK=0
EST_START=
PARTITION=
REJECT_REASON=--sbatch-file missing or unreadable
RAW_OUTPUT=
VERDICT=unsupported
EOF
    emit_clamp_keys
    exit 0
fi

if ! command -v sbatch >/dev/null 2>&1; then
    cat <<EOF
DRY_RUN_OK=0
EST_START=
PARTITION=
REJECT_REASON=sbatch not on PATH
RAW_OUTPUT=
VERDICT=unsupported
EOF
    emit_clamp_keys
    exit 0
fi

# --- Submit-cap clamp ----------------------------------------------------
# Only when the caller asked for a cluster AND gave no explicit --array-spec.
if [ -z "$ARRAY_SPEC" ] && [ -n "$CLUSTER" ]; then
    CLUSTER_YAML="$SCRIPT_DIR/../resources/clusters/$CLUSTER.yaml"
    if [ -f "$CLUSTER_YAML" ]; then
        # Sets SUBMIT_CAP/LIVE/SLOTS; an uncapped YAML leaves them blank and runs no squeue.
        # `|| true` so an unreadable YAML (no pyyaml on this login node) degrades to unclamped
        # instead of killing the script before it can print a block at all.
        submit_slots "$CLUSTER_YAML" || true

        if [ "$SUBMIT_SLOTS" = "0" ]; then
            # Cap full: sbatch would reject ANY range for a reason that says nothing about the
            # file. Refuse to test rather than report a rejection the caller would misread.
            cat <<EOF
DRY_RUN_OK=0
EST_START=
PARTITION=
REJECT_REASON=submit cap full (live=$SUBMIT_LIVE cap=$SUBMIT_CAP): nothing to validate against
RAW_OUTPUT=
VERDICT=unsupported
EOF
            emit_clamp_keys
            exit 0
        fi

        if [ -n "$SUBMIT_SLOTS" ]; then
            # First array directive in the header wins, as it does for sbatch itself.
            FILE_SPEC="$(sbatch_array_spec "$SBATCH_FILE" || true)"
            if [ -n "$FILE_SPEC" ]; then
                # Prints "<clamped|unchanged|unparsed>:<spec>" — one line, fixed vocabulary.
                CLAMP="$(python3 - "$FILE_SPEC" "$SUBMIT_SLOTS" <<'PY'
import re, sys
spec, slots = sys.argv[1], int(sys.argv[2])
ids, throttle = spec, ""
if "%" in spec:
    ids, _, thr = spec.partition("%")
    if not re.match(r"^\d+$", thr):
        print("unparsed:"); sys.exit(0)
    throttle = "%" + thr
if re.match(r"^\d+-\d+$", ids):                      # a-b: a contiguous range
    lo, hi = (int(x) for x in ids.split("-"))
    if hi < lo:
        print("unparsed:"); sys.exit(0)
    if hi - lo + 1 <= slots:
        print("unchanged:")
    else:
        print("clamped:%d-%d%s" % (lo, lo + slots - 1, throttle))
elif re.match(r"^\d+(,\d+)*$", ids):                 # a,b,c: an explicit id list
    parts = ids.split(",")
    if len(parts) <= slots:
        print("unchanged:")
    else:
        print("clamped:%s%s" % (",".join(parts[:slots]), throttle))
else:                                                # step syntax, ranges mixed with lists, ...
    print("unparsed:")
PY
)"
                case "${CLAMP%%:*}" in
                    clamped)  ARRAY_SPEC="${CLAMP#*:}"; CLAMPED=1 ;;
                    unparsed) NOTE="array directive not clamped: unparsed form" ;;
                esac
            fi
        fi
    fi
fi

# sbatch --test-only writes its decision to stderr; stdout is usually empty.
# sbatch returns non-zero on rejection — capture RC explicitly so `set -e`
# doesn't kill us before we report a verdict.
TESTED_SPEC="$ARRAY_SPEC"
if [ -n "$ARRAY_SPEC" ]; then
    RAW="$(sbatch --test-only --array="$ARRAY_SPEC" "$SBATCH_FILE" 2>&1)" && RC=0 || RC=$?
else
    RAW="$(sbatch --test-only "$SBATCH_FILE" 2>&1)" && RC=0 || RC=$?
fi

B64="$(printf '%s' "$RAW" | b64_encode_stdin)"

# Try to extract est-start time and partition. `|| true` keeps `set -e` happy
# when grep finds no match (rejection cases).
EST_START="$(echo "$RAW" | grep -oE 'start at [0-9T:-]+' | head -1 | awk '{print $NF}' || true)"
PARTITION="$(echo "$RAW" | grep -oE 'in partition [^ ]+' | head -1 | awk '{print $NF}' || true)"

if [ $RC -eq 0 ]; then
    cat <<EOF
DRY_RUN_OK=1
EST_START=${EST_START:-}
PARTITION=${PARTITION:-}
REJECT_REASON=
RAW_OUTPUT=$B64
VERDICT=valid
EOF
    emit_clamp_keys
else
    # Pull first error line; sbatch tends to put one diagnostic per line. A site submit filter
    # (MUSICA) prints "error: setting ..." lines first, so an "allocation failure:" line wins.
    REASON="$(echo "$RAW" | grep -iE 'allocation failure:' | head -1 | sed 's/^sbatch: //' || true)"
    [ -z "$REASON" ] && REASON="$(echo "$RAW" | grep -iE 'error|invalid|requested|denied|exceeds' | head -1 | sed 's/^sbatch: //' || true)"
    cat <<EOF
DRY_RUN_OK=0
EST_START=
PARTITION=${PARTITION:-}
REJECT_REASON=${REASON:-sbatch --test-only returned non-zero (no diagnostic)}
RAW_OUTPUT=$B64
VERDICT=invalid
EOF
    emit_clamp_keys
fi
