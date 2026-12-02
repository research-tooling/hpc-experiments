#!/usr/bin/env bash
# scripts/quota.sh — Cluster-aware quota check for the slurm-experiments skill.
#
# Reads cluster YAML to find `quota_command` + `quota_parser`, runs the
# command, and prints a KEY=VALUE block (the tick reads it line by line).
#
# Usage:
#   bash quota.sh --cluster caldera
#   bash quota.sh --cluster mesa [--account q900100] [--estimate-node-hours 96.0]
#   bash quota.sh --cluster discoverer --account <a> --estimate-node-hours 480 --estimate-gpu-hours 96
#
# --estimate-gpu-hours gates on the second, GPU-hour counter where a cluster has one
# (Discoverer); elsewhere it is ignored.
#
# Cluster YAML keys read here:
#   quota_command        binary name, or (with quota_command_shell) a shell string.
#                        May contain the placeholder `{account}`, which is replaced by
#                        --account. Interpolation is refused unless the account matches
#                        ^[A-Za-z0-9._-]+$ — the one injection surface shell mode opens.
#   quota_command_shell  true → run the command through `bash -lc` (Discoverer: the Lmod
#                        `module` function exists only in a login shell) and fold stderr
#                        into the captured output. The PATH probe is skipped in this mode
#                        (`command -v` on a shell string is meaningless); a missing tool
#                        degrades through the parser to VERDICT=unknown with the failure
#                        text in RAW_OUTPUT.
#   quota_unit           label for the *_NODE_HOURS numbers when the cluster does not bill
#                        in node-hours (Discoverer: "billing-hours"). Echoed as QUOTA_UNIT
#                        and used in NOTE; empty ⇒ node-h.
#   max_submit_jobs      per-user SUBMIT cap (SLURM MaxSubmitJobsPerUser / AssocMaxSubmit),
#                        counting every array task, pending+running. null/absent ⇒ uncapped,
#                        and then NO extra cluster command runs. Distinct from the %MAX
#                        running throttle: this limits how many jobs may EXIST at once.
#
# Output (always; missing fields blank):
#   CLUSTER=<name>
#   QUOTA_APPLICABLE=0|1
#   USED_NODE_HOURS=<float|>
#   REMAINING_NODE_HOURS=<float|>
#   ESTIMATED_NODE_HOURS=<float|>
#   QUOTA_UNIT=<unit|>             # blank ⇒ node-hours (the historical unit)
#   USED_GPU_HOURS / REMAINING_GPU_HOURS   # ONLY when the cluster reports a second,
#                                          # GPU-hour counter (Discoverer).
#   ESTIMATED_GPU_HOURS=<float>            # ONLY with that counter and --estimate-gpu-hours;
#                                          # exceeding REMAINING_GPU_HOURS is VERDICT=over
#   OVER_BUDGET=0|1|unknown
#   RAW_OUTPUT=<base64|>           # only for clusters with a quota command
#   NOTE=<one-line description|>
#   SUBMIT_CAP=<int|>              # max_submit_jobs; blank ⇒ uncapped
#   SUBMIT_LIVE=<int|>             # my pending+running jobs, array tasks expanded;
#                                  # blank ⇒ the count failed (only meaningful with a cap)
#   SUBMIT_SLOTS=<int|>            # max(0, CAP − LIVE); blank ⇒ uncapped or unknown
#   VERDICT=ok|over|unknown|unsupported
#
# Contract: when QUOTA_APPLICABLE=0 (no quota_command), VERDICT is always `ok` and
# OVER_BUDGET=0 (the soft GPU-concurrent cap is enforced by array sizing,
# not by this script).
#
# This script self-checks the binaries it needs (no preflight; see lib.sh header).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
# shellcheck source=./lib.sh
. "$SCRIPT_DIR/lib.sh"

# --- Args ----------------------------------------------------------------
CLUSTER=""
ACCOUNT=""
ESTIMATE=""
ESTIMATE_GPU=""

while [ $# -gt 0 ]; do
    case "$1" in
        --cluster)               CLUSTER="$2"; shift 2 ;;
        --account)               ACCOUNT="$2"; shift 2 ;;
        --estimate-node-hours)   ESTIMATE="$2"; shift 2 ;;
        --estimate-gpu-hours)    ESTIMATE_GPU="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,/^set -euo/p' "$0" | sed 's/^# \{0,1\}//' >&2
            exit 0 ;;
        *) echo "REASON=unknown arg: $1" >&2; exit 2 ;;
    esac
done

if [ -z "$CLUSTER" ]; then
    echo "CLUSTER="
    echo "VERDICT=unsupported"
    echo "NOTE=--cluster is required"
    exit 0
fi

# The name becomes a path under resources/clusters/: letters, digits, `.`, `_`, `-` only, and no `..`.
if ! [[ "$CLUSTER" =~ ^[A-Za-z0-9._-]+$ ]] || [[ "$CLUSTER" == *..* ]]; then
    echo "CLUSTER="
    echo "VERDICT=unsupported"
    echo "NOTE=invalid --cluster name"
    exit 0
fi

CLUSTER_YAML="$SCRIPT_DIR/../resources/clusters/$CLUSTER.yaml"
if [ ! -f "$CLUSTER_YAML" ]; then
    echo "CLUSTER=$CLUSTER"
    echo "VERDICT=unsupported"
    echo "NOTE=no cluster YAML found at $CLUSTER_YAML"
    exit 0
fi

# Every key below comes from the cluster YAML. When python3 cannot read it at all (no pyyaml on this
# login node, a YAML syntax error), say so in a block instead of dying under `set -e` with no output:
# VERDICT=unknown, which the tick treats as an unanswered quota check and holds the group.
YAML_RC=0
QUOTA_COMMAND="$(cluster_yaml_get "$CLUSTER_YAML" quota_command)" || YAML_RC=$?
if [ "$YAML_RC" -ne 0 ]; then
    YAML_WHY="python3 failed to parse it (exit $YAML_RC)"
    [ "$YAML_RC" -eq 2 ] && YAML_WHY="python3 has no yaml module (install pyyaml)"
    echo "CLUSTER=$CLUSTER"
    echo "VERDICT=unknown"
    echo "NOTE=cannot read cluster YAML $CLUSTER_YAML: $YAML_WHY"
    exit 0
fi
QUOTA_PARSER="$(cluster_yaml_get "$CLUSTER_YAML" quota_parser)"
QUOTA_SHELL="$(cluster_yaml_get "$CLUSTER_YAML" quota_command_shell)"   # bool → true/false/empty
QUOTA_UNIT="$(cluster_yaml_get "$CLUSTER_YAML" quota_unit)"
UNIT="${QUOTA_UNIT:-node-h}"                                            # used in NOTE strings only

# --- Submit cap ----------------------------------------------------------
# Sets SUBMIT_CAP / SUBMIT_LIVE / SUBMIT_SLOTS. The computation lives in lib.sh because
# dry_run.sh clamps its test array to the same numbers — one reader, no drift. An uncapped
# YAML leaves all three blank and runs no extra cluster command.
submit_slots "$CLUSTER_YAML"

# Printed before every VERDICT= line from here on. The early exits above print none of the three
# keys; their VERDICT is unsupported or unknown, on which the tick holds the group anyway.
emit_submit_cap() {
    echo "SUBMIT_CAP=$SUBMIT_CAP"
    echo "SUBMIT_LIVE=$SUBMIT_LIVE"
    echo "SUBMIT_SLOTS=$SUBMIT_SLOTS"
}

# --- No quota command: nothing to gate -----------------------------------
if [ -z "$QUOTA_COMMAND" ] || [ "$QUOTA_COMMAND" = "null" ]; then
    echo "CLUSTER=$CLUSTER"
    echo "QUOTA_APPLICABLE=0"
    echo "USED_NODE_HOURS="
    echo "REMAINING_NODE_HOURS="
    echo "ESTIMATED_NODE_HOURS=${ESTIMATE:-}"
    echo "QUOTA_UNIT=$QUOTA_UNIT"
    echo "OVER_BUDGET=0"
    echo "RAW_OUTPUT="
    echo "NOTE=cluster has no node-hour quota; concurrent-GPU cap enforced by array sizing"
    emit_submit_cap
    echo "VERDICT=ok"
    exit 0
fi

# --- {account} interpolation ---------------------------------------------
# Only templates that actually contain {account} are affected; every existing
# cluster's quota_command is a bare binary name and passes through untouched.
QUOTA_CMD_RESOLVED="$QUOTA_COMMAND"
case "$QUOTA_COMMAND" in
    *'{account}'*)
        if [ -z "$ACCOUNT" ]; then
            echo "CLUSTER=$CLUSTER"
            echo "QUOTA_APPLICABLE=1"
            echo "USED_NODE_HOURS="
            echo "REMAINING_NODE_HOURS="
            echo "ESTIMATED_NODE_HOURS=${ESTIMATE:-}"
            echo "QUOTA_UNIT=$QUOTA_UNIT"
            echo "OVER_BUDGET=unknown"
            echo "RAW_OUTPUT="
            echo "NOTE=quota_command requires {account} but --account was not supplied"
            emit_submit_cap
            echo "VERDICT=unknown"
            exit 0
        fi
        # The account is about to be spliced into a command line: allow only the
        # characters real SLURM account names use. Note the hostile value is never
        # evaluated — this is a glob test, and it is not echoed back either.
        case "$ACCOUNT" in
            *[!A-Za-z0-9._-]*)
                echo "CLUSTER=$CLUSTER"
                echo "QUOTA_APPLICABLE=1"
                echo "USED_NODE_HOURS="
                echo "REMAINING_NODE_HOURS="
                echo "ESTIMATED_NODE_HOURS=${ESTIMATE:-}"
                echo "QUOTA_UNIT=$QUOTA_UNIT"
                echo "OVER_BUDGET=unknown"
                echo "RAW_OUTPUT="
                echo "NOTE=refusing to run quota_command: --account has characters outside [A-Za-z0-9._-]"
                emit_submit_cap
                echo "VERDICT=unknown"
                exit 0 ;;
        esac
        QUOTA_CMD_RESOLVED="${QUOTA_COMMAND//\{account\}/$ACCOUNT}" ;;
esac

# --- Meluxina-style: parse a quota command -------------------------------
# Shell mode runs a whole command line (module load && tool), so there is no single
# binary to probe — skip straight to running it; failure degrades via the parser.
if [ "$QUOTA_SHELL" != "true" ] && ! command -v "$QUOTA_COMMAND" >/dev/null 2>&1; then
    echo "CLUSTER=$CLUSTER"
    echo "QUOTA_APPLICABLE=1"
    echo "USED_NODE_HOURS="
    echo "REMAINING_NODE_HOURS="
    echo "ESTIMATED_NODE_HOURS=${ESTIMATE:-}"
    echo "QUOTA_UNIT=$QUOTA_UNIT"
    echo "OVER_BUDGET=unknown"
    echo "RAW_OUTPUT="
    echo "NOTE=quota command '$QUOTA_COMMAND' not on PATH"
    emit_submit_cap
    echo "VERDICT=unknown"
    exit 0
fi

# Capture raw ONCE for both the audit trail and the parser. myquota renders a
# rich table (force COLUMNS so it isn't wrapped under non-TTY ssh) and is
# rate-limited (rapid repeats return empty) — retry-on-empty with backoff.
# Shell mode keeps stderr (2>&1) on purpose: a failed `module load` then lands in
# the base64 RAW_OUTPUT for diagnosis. Safe because the parser brace-extracts the
# JSON out of whatever banners/errors surround it. Worst case 3x20s < TICK_TIMEOUT_S.
RAW=""
for _attempt in 1 2 3; do
    if [ "$QUOTA_SHELL" = "true" ]; then
        RAW="$(COLUMNS=200 bash -lc "$QUOTA_CMD_RESOLVED" 2>&1 || true)"
    else
        RAW="$(COLUMNS=200 $QUOTA_CMD_RESOLVED 2>/dev/null || true)"
    fi
    [ -n "$(printf '%s' "$RAW" | tr -d '[:space:]')" ] && break
    [ "$_attempt" -lt 3 ] && sleep 20
done
B64="$(printf '%s' "$RAW" | b64_encode_stdin)"

# Run parser. Each parser writes the KEY=VALUE block to a tmp file so we can
# read out the structured values. Parsers read RAW on stdin (single myquota call).
# `|| PARSER_RC=$?` keeps `set -e` off inside the case: a parser that exits non-zero (a Python
# traceback) becomes PARSE_OK=0 below instead of killing the script with nothing printed.
PARSE_OUT="$(mktemp)"
trap 'rm -f "$PARSE_OUT"' EXIT
PARSER_RC=0

case "$QUOTA_PARSER" in
    meluxina_myquota)
        printf '%s\n' "$RAW" | meluxina_myquota "$ACCOUNT" >"$PARSE_OUT" ;;
    deucalion_billing)
        printf '%s\n' "$RAW" | deucalion_billing "$ACCOUNT" >"$PARSE_OUT" ;;
    discoverer_accountcheck)
        printf '%s\n' "$RAW" | discoverer_accountcheck "$ACCOUNT" \
            "$(cluster_yaml_get "$CLUSTER_YAML" "allocation_billing_hours.$ACCOUNT")" \
            "$(cluster_yaml_get "$CLUSTER_YAML" "allocation_gpu_hours.$ACCOUNT")" >"$PARSE_OUT" ;;
    vega_sreport_billing)
        printf '%s\n' "$RAW" | vega_sreport_billing "$ACCOUNT" \
            "$(cluster_yaml_get "$CLUSTER_YAML" "allocation_gpu_core_hours.$ACCOUNT")" \
            "$(cluster_yaml_get "$CLUSTER_YAML" "billing.core_hours_per_unit")" >"$PARSE_OUT" ;;
    musica_sreport_billing)
        printf '%s\n' "$RAW" | musica_sreport_billing "$ACCOUNT" \
            "$(cluster_yaml_get "$CLUSTER_YAML" "allocation_tokens.$ACCOUNT")" \
            "$(cluster_yaml_get "$CLUSTER_YAML" "billing.core_hours_per_unit")" "$CLUSTER" >"$PARSE_OUT" ;;
    *_sreport_billing)
        # Any other `<site>_sreport_billing`: the generic sreport parser, with the marker
        # <SITE>_SREPORT_OK (upper-cased, `-` -> `_`) that the quota_command must echo, and the grant
        # under allocation_<quota_unit>.<account> (`-` -> `_`, e.g. gpu-hours -> allocation_gpu_hours).
        SREPORT_SITE="${QUOTA_PARSER%_sreport_billing}"
        SREPORT_MARKER="$(printf '%s' "$SREPORT_SITE" | tr 'a-z-' 'A-Z_')_SREPORT_OK"
        ALLOC_KEY="allocation_$(printf '%s' "$QUOTA_UNIT" | tr '-' '_')"
        printf '%s\n' "$RAW" | sreport_billing "$SREPORT_MARKER" "$ACCOUNT" \
            "$(cluster_yaml_get "$CLUSTER_YAML" "$ALLOC_KEY.$ACCOUNT")" \
            "$(cluster_yaml_get "$CLUSTER_YAML" "billing.core_hours_per_unit")" "$CLUSTER.yaml $ALLOC_KEY" >"$PARSE_OUT" ;;
    "")
        echo "QUOTA_PARSE_OK=0" >"$PARSE_OUT"
        echo "QUOTA_PARSE_REASON=cluster YAML defines quota_command but no quota_parser" >>"$PARSE_OUT" ;;
    *)
        echo "QUOTA_PARSE_OK=0" >"$PARSE_OUT"
        echo "QUOTA_PARSE_REASON=unknown quota_parser: $QUOTA_PARSER" >>"$PARSE_OUT" ;;
esac || PARSER_RC=$?
if [ "$PARSER_RC" -ne 0 ]; then
    printf 'QUOTA_PARSE_OK=0\nQUOTA_PARSE_REASON=quota parser %s exited %s; decode RAW_OUTPUT\n' \
        "$QUOTA_PARSER" "$PARSER_RC" >"$PARSE_OUT"
fi

# Read the block as data, never `.`-source it: a reason text with spaces or parentheses would run as
# shell code. Only QUOTA_* keys are taken, and one pair of surrounding double quotes is stripped
# (the Discoverer and sreport parsers quote their reason).
while IFS= read -r _line; do
    _key="${_line%%=*}"; _val="${_line#*=}"
    [[ "$_line" == *=* && "$_key" =~ ^QUOTA_[A-Z_]+$ ]] || continue
    [[ "$_val" == \"*\" ]] && _val="${_val:1:${#_val}-2}"
    printf -v "$_key" '%s' "$_val"
done <"$PARSE_OUT"

USED="${QUOTA_USED_NODE_HOURS:-}"
REMAINING="${QUOTA_REMAINING_NODE_HOURS:-}"
PARSE_OK="${QUOTA_PARSE_OK:-0}"
PARSE_REASON="${QUOTA_PARSE_REASON:-}"

# Decide OVER_BUDGET / VERDICT.
OVER="unknown"; VERDICT="unknown"; NOTE=""
if [ "$PARSE_OK" = "1" ] && [ -n "$REMAINING" ]; then
    if [ -n "$ESTIMATE" ]; then
        # An estimate that is not a finite number counts as over: never read a typo or a NaN as "fits".
        if ! python3 -c 'import math, sys; e, r = float(sys.argv[1]), float(sys.argv[2]); sys.exit(0 if math.isfinite(e) and math.isfinite(r) and e <= r else 1)' \
                "$ESTIMATE" "$REMAINING" 2>/dev/null; then
            OVER=1; VERDICT="over"
            NOTE="estimated ${ESTIMATE} > remaining ${REMAINING} ${UNIT}"
        else
            OVER=0; VERDICT="ok"
            NOTE="estimated ${ESTIMATE} <= remaining ${REMAINING} ${UNIT}"
        fi
    else
        OVER=0; VERDICT="ok"
        NOTE="no estimate provided; remaining ${REMAINING} ${UNIT}"
    fi
else
    NOTE="quota parse failed${PARSE_REASON:+: $PARSE_REASON}"
fi

# Second counter, when the parser reports one (Discoverer: gres/gpu GPU-hours beside the
# billing-hours). It blocks submission on its own, so --estimate-gpu-hours gates on it too:
# `over` on either counter is `over`. The keys are emitted ONLY when the counter is present
# (ESTIMATED_GPU_HOURS only when the estimate was passed), so every other cluster's block is
# byte-identical to before.
GPU_BLOCK=""
REMAINING_GPU="${QUOTA_REMAINING_GPU_HOURS:-}"
if [ -n "${QUOTA_USED_GPU_HOURS:-}" ] || [ -n "$REMAINING_GPU" ]; then
    GPU_BLOCK="USED_GPU_HOURS=${QUOTA_USED_GPU_HOURS:-}
REMAINING_GPU_HOURS=${REMAINING_GPU}
"
fi
if [ -n "$ESTIMATE_GPU" ]; then
    # Parse failed -> the verdict is already unknown. No GPU-hour counter -> ignored silently, so
    # the tick can pass the estimate on every cluster.
    if [ "$PARSE_OK" = "1" ] && [ -n "$REMAINING_GPU" ]; then
        GPU_BLOCK="${GPU_BLOCK}ESTIMATED_GPU_HOURS=${ESTIMATE_GPU}
"
        # An estimate that is not a finite number counts as over: never read a typo or a NaN as "fits".
        if ! python3 -c 'import math, sys; e, r = float(sys.argv[1]), float(sys.argv[2]); sys.exit(0 if math.isfinite(e) and math.isfinite(r) and e <= r else 1)' \
                "$ESTIMATE_GPU" "$REMAINING_GPU" 2>/dev/null; then
            OVER=1; VERDICT="over"
            NOTE="$NOTE; estimated ${ESTIMATE_GPU} > remaining ${REMAINING_GPU} GPU-h"
        else
            NOTE="$NOTE; estimated ${ESTIMATE_GPU} <= remaining ${REMAINING_GPU} GPU-h"
        fi
    fi
fi

cat <<EOF
CLUSTER=$CLUSTER
QUOTA_APPLICABLE=1
USED_NODE_HOURS=${USED}
REMAINING_NODE_HOURS=${REMAINING}
ESTIMATED_NODE_HOURS=${ESTIMATE:-}
QUOTA_UNIT=${QUOTA_UNIT}
${GPU_BLOCK}OVER_BUDGET=$OVER
RAW_OUTPUT=$B64
NOTE=$NOTE
SUBMIT_CAP=$SUBMIT_CAP
SUBMIT_LIVE=$SUBMIT_LIVE
SUBMIT_SLOTS=$SUBMIT_SLOTS
VERDICT=$VERDICT
EOF
