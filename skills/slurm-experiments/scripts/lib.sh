#!/usr/bin/env bash
# scripts/lib.sh — shared helpers for the slurm-experiments skill scripts.
#
# Source this file from other scripts:
#   SCRIPTS_DIR="$(dirname "$(readlink -f "$0")")"
#   . "$SCRIPTS_DIR/lib.sh"
#
# Design rules:
#   - Functions print KEY=VALUE to stdout when they return data; everything
#     else (progress, warnings) goes to stderr.
#   - No global state mutation. Each function uses `local`.
#   - Trust nothing: every external command's exit code is checked.
#   - Never `exit` from a sourced helper — return a code instead.
#
# preflight is the full SLURM-CLI gate used by selftest.sh. Production scripts
# deliberately do NOT call it: each self-checks only the binaries it needs so
# it can emit its own VERDICT=unsupported (exit 0) for the tick to dispatch on.

# ---------------------------------------------------------------------------
# preflight: verify the SLURM CLI is on PATH.
# Prints REASON=... + returns 2 (unsupported) on missing binary.
# ---------------------------------------------------------------------------
preflight() {
    local missing=""
    for bin in sbatch squeue sacct scancel; do
        command -v "$bin" >/dev/null 2>&1 || missing="$missing $bin"
    done
    if [ -n "$missing" ]; then
        echo "REASON=missing SLURM binaries:$missing" >&2
        return 2
    fi
    command -v python3 >/dev/null 2>&1 || {
        echo "REASON=python3 not on PATH (needed for YAML parsing)" >&2
        return 2
    }
    # The bundled runner scripts are written to 3.6, so 3.6 is the floor, not a preference.
    python3 -c 'import sys; sys.exit(sys.version_info < (3, 6))' 2>/dev/null || {
        echo "REASON=python3 older than 3.6 ($(python3 --version 2>&1)); the runner scripts need >= 3.6" >&2
        return 2
    }
    return 0
}

# ---------------------------------------------------------------------------
# detect_cluster: figure out which cluster we're on. Prints the `name` of the
# matching cluster YAML, or `unknown`. Order of priority:
#   1. $SLURM_CLUSTER_NAME (set inside running jobs — usually empty on login)
#   2. hostname matched against each cluster YAML's login_nodes_regex
#   3. each cluster YAML's optional top-level detect keys, all of which must hold:
#        detect_command     must be on PATH
#        detect_dir         must exist (`$USER` in the value is expanded)
#        detect_dir_absent  must not exist (`$USER` expanded too)
#      A YAML that sets none of the three never matches at this priority.
# Inputs:
#   $1 (optional): directory containing clusters/*.yaml. Defaults to
#                  ../resources/clusters relative to this file.
# ---------------------------------------------------------------------------
detect_cluster() {
    local clusters_dir="${1:-}"
    if [ -z "$clusters_dir" ]; then
        local script_dir
        script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
        clusters_dir="$script_dir/../resources/clusters"
    fi

    # Priority 1: env var (set only inside running SLURM jobs).
    if [ -n "${SLURM_CLUSTER_NAME:-}" ]; then
        echo "$SLURM_CLUSTER_NAME"
        return 0
    fi

    # Priority 2: hostname regex match against each YAML.
    local fqdn host
    fqdn="$(hostname -f 2>/dev/null || hostname)"
    host="$(hostname)"

    local yaml name regex matched=""
    for yaml in "$clusters_dir"/*.yaml; do
        [ -e "$yaml" ] || continue
        name="$(cluster_yaml_get "$yaml" name)"
        regex="$(cluster_yaml_get "$yaml" login_nodes_regex)"
        [ -z "$name" ] || [ -z "$regex" ] && continue
        if echo "$fqdn" | grep -qE "$regex" || echo "$host" | grep -qE "$regex"; then
            matched="$name"
            break
        fi
    done
    if [ -n "$matched" ]; then
        echo "$matched"
        return 0
    fi

    # Priority 3: each YAML's detect_* keys. The keys of the real sites are mutually exclusive
    # (no host satisfies two YAMLs' sets), so the loop takes the first match in glob order.
    local row cmd dir dir_absent
    while IFS= read -r row; do
        IFS=$'\x1f' read -r name cmd dir dir_absent <<<"$row"
        [ -n "$name" ] || continue
        [ -n "$cmd$dir$dir_absent" ] || continue
        if [ -n "$cmd" ] && ! command -v "$cmd" >/dev/null 2>&1; then continue; fi
        if [ -n "$dir" ] && ! [ -d "$dir" ]; then continue; fi
        if [ -n "$dir_absent" ] && [ -d "$dir_absent" ]; then continue; fi
        echo "$name"
        return 0
    done < <(cluster_yaml_detect_rows "$clusters_dir"/*.yaml)

    echo "unknown"
    return 1
}

# ---------------------------------------------------------------------------
# cluster_yaml_detect_rows YAML...
# One line per YAML, in argument order: name, detect_command, detect_dir and
# detect_dir_absent, separated by \x1f (a non-whitespace IFS character, so an
# empty field survives `read`). `$USER` / `${USER}` in the two directory values
# is replaced by $USER. A missing file or key is an empty field; without
# pyyaml no line is printed (the caller then reports `unknown`).
# ---------------------------------------------------------------------------
cluster_yaml_detect_rows() {
    [ $# -gt 0 ] || return 0
    USER_FOR_DETECT="${USER:-}" python3 - "$@" <<'PY'
import os, sys
try:
    import yaml
except ImportError:
    sys.exit(0)
user = os.environ.get("USER_FOR_DETECT", "")
def scalar(data, key):
    v = data.get(key)
    return "" if v is None or isinstance(v, (list, dict)) else str(v)
for path in sys.argv[1:]:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:  # not the locale's codec (3.6 + C locale: ASCII)
            data = yaml.safe_load(f)
    except (OSError, yaml.YAMLError):
        continue
    if not isinstance(data, dict):
        continue
    dirs = [scalar(data, k).replace("${USER}", user).replace("$USER", user) for k in ("detect_dir", "detect_dir_absent")]
    print("\x1f".join([scalar(data, "name"), scalar(data, "detect_command")] + dirs))
PY
}

# ---------------------------------------------------------------------------
# cluster_yaml_get YAML KEY[.SUBKEY...]
# Reads a (possibly dotted) key from a YAML file via python3+pyyaml.
# Returns scalar as-is; lists/dicts as JSON. Missing key → empty string + ret=0
# (the caller checks for empty).
# ---------------------------------------------------------------------------
cluster_yaml_get() {
    local yaml_path="$1" key_path="$2"
    [ -f "$yaml_path" ] || { return 0; }
    python3 - "$yaml_path" "$key_path" <<'PY'
import sys, json
try:
    import yaml
except ImportError:
    sys.stderr.write("lib.sh: PyYAML is not installed for the python3 on PATH (cluster YAML unreadable)\n")
    sys.exit(2)
path, key = sys.argv[1], sys.argv[2]
with open(path, encoding="utf-8", errors="replace") as f:  # not the locale's codec (3.6 + C locale: ASCII)
    data = yaml.safe_load(f)
keys = key.split(".") if key else []
v = data
for k in keys:
    if isinstance(v, dict) and k in v:
        v = v[k]
    else:
        sys.exit(0)
if v is None:
    print("")
elif isinstance(v, bool):
    print("true" if v else "false")
elif isinstance(v, (list, dict)):
    print(json.dumps(v))
else:
    print(v)
PY
}

# ---------------------------------------------------------------------------
# submit_slots CLUSTER_YAML
# How many more jobs may I submit right now? Sets three shell globals (the one
# deliberate exception to this file's no-global rule — quota.sh emits them as keys
# and dry_run.sh clamps its array with them, so both must read the same numbers):
#   SUBMIT_CAP    the YAML's max_submit_jobs; blank ⇒ uncapped
#   SUBMIT_LIVE   my pending+running tasks; blank ⇒ the count failed
#   SUBMIT_SLOTS  max(0, CAP − LIVE); blank ⇒ uncapped or unknown
# Blank/null/non-integer cap ⇒ all three blank and NO cluster command runs at all.
# ---------------------------------------------------------------------------
submit_slots() {
    local cluster_yaml="$1" submit_user submit_raw
    # "May I spend?" and "how many may I submit?" are answered by the same gate, so the tick
    # gets both from one call. cluster_yaml_get prints blank for a YAML null; a literal "null"
    # (hand-quoted in the YAML) is treated the same, as is a non-integer typo — degrading to
    # "uncapped" is safe, because SLURM's own rejection still parks the group (submit_limit).
    SUBMIT_CAP="$(cluster_yaml_get "$cluster_yaml" max_submit_jobs)"
    case "$SUBMIT_CAP" in
        ""|"null"|*[!0-9]*) SUBMIT_CAP="" ;;
    esac
    SUBMIT_LIVE=""
    SUBMIT_SLOTS=""
    if [ -n "$SUBMIT_CAP" ]; then
        submit_user="${USER:-}"
        [ -n "$submit_user" ] || submit_user="$(id -un 2>/dev/null || true)"
        # -r expands array jobs to one line per task, which is what SLURM counts against the cap.
        # No QOS/account filter: caps differ in scope per cluster and over-counting is the safe
        # direction. GUARDED assignment, never a bare pipeline: under `set -euo pipefail` a failing
        # squeue would kill the script before it printed anything, and slurm_tick.run() ignores exit
        # codes — the tick would then see an empty block and submit with NO quota check at all.
        if submit_raw="$(squeue -h -u "$submit_user" -r 2>/dev/null)"; then
            # Count non-empty lines, so a genuine 0 is distinguishable from the failure above.
            SUBMIT_LIVE="$(printf '%s\n' "$submit_raw" | grep -c '[^[:space:]]' || true)"
            SUBMIT_SLOTS=$(( SUBMIT_CAP - SUBMIT_LIVE ))
            [ "$SUBMIT_SLOTS" -ge 0 ] || SUBMIT_SLOTS=0
        fi
    fi
}

# ---------------------------------------------------------------------------
# time_to_seconds STRING
# Convert a SLURM time spec to integer seconds.
# Accepted formats: D-HH:MM:SS, HH:MM:SS, MM:SS, MM.
# Prints integer seconds. Returns 2 on parse failure.
# ---------------------------------------------------------------------------
time_to_seconds() {
    local s="$1"
    python3 - "$s" <<'PY'
import sys, re
s = sys.argv[1].strip()
m = re.match(r"^(?:(\d+)-)?(\d+):(\d+):(\d+)$", s)
if m:
    d, h, mi, se = (int(x) if x else 0 for x in m.groups())
    print(d*86400 + h*3600 + mi*60 + se); sys.exit(0)
m = re.match(r"^(\d+):(\d+)$", s)
if m:
    mi, se = int(m.group(1)), int(m.group(2))
    print(mi*60 + se); sys.exit(0)
m = re.match(r"^(\d+)$", s)
if m:
    print(int(s)*60); sys.exit(0)   # bare integer = minutes (per SLURM convention)
sys.exit(2)
PY
}

# ---------------------------------------------------------------------------
# extract_jobid_from_sbatch_stdout
# Reads sbatch stdout from $1 (file or "-" for stdin) and prints JOBID.
# Empty on no match. sbatch prints `Submitted batch job 12345`.
# ---------------------------------------------------------------------------
extract_jobid_from_sbatch_stdout() {
    local src="${1:--}"
    if [ "$src" = "-" ]; then
        grep -oE 'Submitted batch job [0-9]+' | awk '{print $NF}' | head -1
    else
        grep -oE 'Submitted batch job [0-9]+' "$src" | awk '{print $NF}' | head -1
    fi
}

# ---------------------------------------------------------------------------
# sbatch_directives FILE
# The #SBATCH lines sbatch reads from FILE: only the header, which ends at the
# first line that is neither blank nor a comment, each with its leading blanks
# and any inline ` # ...` comment removed. A `#SBATCH` in the job body (say, in
# a heredoc) is not a directive.
# ---------------------------------------------------------------------------
sbatch_directives() {
    awk '/^[[:space:]]*(#|$)/ { if ($0 ~ /^[[:space:]]*#SBATCH/) { sub(/^[[:space:]]+/, ""); sub(/[[:space:]]+#.*$/, ""); print }; next } { exit }' "$1"
}

# ---------------------------------------------------------------------------
# sbatch_array_spec FILE
# The spec of FILE's first array directive (`--array=S`, `--array S` or `-a S`);
# empty when it has none.
# ---------------------------------------------------------------------------
sbatch_array_spec() {
    sbatch_directives "$1" | sed -nE 's/^.*[[:space:]](--array|-a)(=|[[:space:]]+)([^[:space:]]+).*$/\3/p' | head -1
}

# ---------------------------------------------------------------------------
# is_terminal_state STATE
# Returns 0 if STATE is a SLURM terminal state, else 1.
# Normalizes the two decorated forms sacct emits: the "+" suffix
# (e.g. "CANCELLED+") and the user-cancel form "CANCELLED by <uid>".
# ---------------------------------------------------------------------------
is_terminal_state() {
    local s="${1%% by *}"; s="${s%%+*}"
    case "$s" in
        COMPLETED|FAILED|CANCELLED|TIMEOUT|NODE_FAIL|OUT_OF_MEMORY|PREEMPTED|BOOT_FAIL|DEADLINE|REVOKED|SPECIAL_EXIT)
            return 0 ;;
        *) return 1 ;;
    esac
}

# ---------------------------------------------------------------------------
# is_requeue_class_state STATE
# Returns 0 if STATE is one SLURM may requeue under the same job id (a
# `--requeue` job's old incarnation leaves this sacct row), else 1.
# Same normalization as is_terminal_state.
# ---------------------------------------------------------------------------
is_requeue_class_state() {
    local s="${1%% by *}"; s="${s%%+*}"
    case "$s" in
        PREEMPTED|NODE_FAIL|BOOT_FAIL|REQUEUED) return 0 ;;
        *) return 1 ;;
    esac
}

# ---------------------------------------------------------------------------
# slurm_state_to_verdict STATE
# Map a SLURM State to the skill's per-jobid VERDICT vocabulary.
# (Used by inspect.sh after reconciling squeue + sacct.)
# REQUEUE_HOLD/REQUEUE_FED are a requeued job waiting (held, or being
# resubmitted): queued, squeue's reason kept. SPECIAL_EXIT is a requeued job
# SLURM held on a special exit code: `contradictory`, the verdict that is
# flagged and parked but never finalized.
# ---------------------------------------------------------------------------
slurm_state_to_verdict() {
    local s="${1%% by *}"; s="${s%%+*}"
    case "$s" in
        PENDING|REQUEUED|CONFIGURING|REQUEUE_HOLD|REQUEUE_FED) echo "queued" ;;
        SPECIAL_EXIT)                              echo "contradictory" ;;
        RUNNING|COMPLETING|STAGE_OUT|SUSPENDED)   echo "running" ;;
        COMPLETED)                                 echo "completed" ;;
        FAILED|BOOT_FAIL|DEADLINE)                 echo "failed" ;;
        CANCELLED|REVOKED)                         echo "cancelled" ;;
        TIMEOUT)                                   echo "timeout" ;;
        NODE_FAIL)                                 echo "node_failed" ;;
        OUT_OF_MEMORY)                             echo "oom" ;;
        PREEMPTED)                                 echo "preempted" ;;
        *)                                         echo "unknown" ;;
    esac
}

# ---------------------------------------------------------------------------
# elapsed_to_seconds STR
# Convert sacct's Elapsed format ("D-HH:MM:SS" or "HH:MM:SS") to seconds.
# Empty input → 0.
# ---------------------------------------------------------------------------
elapsed_to_seconds() {
    if [ -z "${1:-}" ]; then echo 0; return 0; fi
    time_to_seconds "$1" 2>/dev/null || echo 0
}

# ---------------------------------------------------------------------------
# meluxina_myquota
# Parse `myquota` output (read from STDIN) into KEY=VALUE pairs for quota.sh:
# QUOTA_USED_NODE_HOURS, QUOTA_REMAINING_NODE_HOURS, QUOTA_PARSE_OK,
# QUOTA_PARSE_REASON. Reads the GPU node-hours column by sub-header span, so it
# is robust to myquota's variable rich-table width. Optional $1 = account to
# select (else the first p<digits> data row). The caller runs myquota ONCE (with
# COLUMNS=200 + retry-on-empty) and pipes the output in — myquota is rate-limited,
# so this function must NOT re-run it. Unrecognized/empty input -> PARSE_OK=0.
# ---------------------------------------------------------------------------
# NB: script is passed via `python3 -c` (NOT `python3 - <<HEREDOC`) so STDIN stays
# free to carry the piped myquota output. Keep the script single-quote-clean.
meluxina_myquota() {
    python3 -c '
import re, sys
acct = sys.argv[1] if len(sys.argv) > 1 else ""
raw = re.sub(r"\x1b\[[0-9;]*m", "", sys.stdin.buffer.read().decode("utf-8", "replace"))
lines = raw.splitlines()
hdr = next((l for l in lines if "node-hours" in l.lower() and "gpu" in l.lower()), None)
sub = next((l for l in lines if l.lower().count("used") >= 2 and "max" in l.lower()), None)
def is_row(l):
    t = l.split()
    if not t:
        return False
    return t[0] == acct if acct else bool(re.match(r"p\d{5,}$", t[0]))
row = next((l for l in lines if is_row(l)), None)
if not (hdr and sub and row):
    print("QUOTA_PARSE_OK=0")
    print("QUOTA_PARSE_REASON=myquota output empty/unrecognized (rate-limited or rich-wrapped?)")
    sys.exit(0)
cats = [m.group(1) for m in re.finditer(r"(CPU|GPU|FPGA|LargeMem)\s+node-hours", hdr)]
used_pos = [m.start() for m in re.finditer(r"Used", sub)]
if "GPU" not in cats:
    print("QUOTA_PARSE_OK=0"); print("QUOTA_PARSE_REASON=no GPU node-hours column"); sys.exit(0)
gi = cats.index("GPU")
if gi >= len(used_pos):
    print("QUOTA_PARSE_OK=0"); print("QUOTA_PARSE_REASON=fewer Used columns than node-hour categories"); sys.exit(0)
mid = lambda i: 0 if i == 0 else (used_pos[i - 1] + used_pos[i]) // 2
seg = row[mid(gi):(mid(gi + 1) if gi + 1 < len(used_pos) else len(row))]
nums = re.findall(r"\d+(?:\.\d+)?", seg)
if len(nums) >= 2:
    used, mx = float(nums[0]), float(nums[1])
    print("QUOTA_PARSE_OK=1")
    print(f"QUOTA_USED_NODE_HOURS={used}")
    print(f"QUOTA_REMAINING_NODE_HOURS={max(0.0, mx - used)}")
else:
    print("QUOTA_PARSE_OK=0")
    print("QUOTA_PARSE_REASON=could not read GPU used/max from the data row")
' "${1:-}"
}

# ---------------------------------------------------------------------------
# deucalion_billing
# Parse Deucalion `billing` output (read from STDIN) into the KEY=VALUE block quota.sh
# reads: QUOTA_USED_NODE_HOURS, QUOTA_REMAINING_NODE_HOURS, QUOTA_PARSE_OK, QUOTA_PARSE_REASON.
# `billing` is rich-rendered (Account | Used (h) | Limit (h) | Used (%)); quota.sh runs it ONCE
# (COLUMNS=200 + retry-on-empty) and pipes it in — do NOT re-run it. $1 = account to select
# (else the first eehpc- data row). Unrecognized/empty input -> PARSE_OK=0.
# ---------------------------------------------------------------------------
# NB: passed via `python3 -c` (NOT a heredoc) so STDIN stays free for the piped billing output.
deucalion_billing() {
    python3 -c '
import re, sys
acct = sys.argv[1] if len(sys.argv) > 1 else ""
raw = re.sub(r"\x1b\[[0-9;]*m", "", sys.stdin.buffer.read().decode("utf-8", "replace"))
raw = "".join(" " if 0x2500 <= ord(c) <= 0x257f else c for c in raw)   # box chars -> spaces (ASCII-safe)
def is_row(l):
    t = l.split()
    if not t:
        return False
    return t[0] == acct if acct else bool(re.match(r"eehpc-", t[0]))
row = next((l for l in raw.splitlines() if is_row(l)), None)
if not row:
    print("QUOTA_PARSE_OK=0")
    print("QUOTA_PARSE_REASON=billing row for account not found (empty/rich-wrapped?)")
    sys.exit(0)
# Skip the account token (it contains digits), strip thousands separators, read Used + Limit.
parts = row.split(maxsplit=1)
nums = re.findall(r"\d+(?:\.\d+)?", (parts[1] if len(parts) > 1 else "").replace(",", ""))
if len(nums) >= 2:
    used, limit = float(nums[0]), float(nums[1])
    print("QUOTA_PARSE_OK=1")
    print(f"QUOTA_USED_NODE_HOURS={used}")
    print(f"QUOTA_REMAINING_NODE_HOURS={max(0.0, limit - used)}")
else:
    print("QUOTA_PARSE_OK=0")
    print("QUOTA_PARSE_REASON=could not read used/limit from the billing row")
' "${1:-}"
}

# ---------------------------------------------------------------------------
# discoverer_accountcheck
# Parse Discoverer `accountcheck <account> --json` output (read from STDIN) into the
# KEY=VALUE block quota.sh reads: QUOTA_USED_NODE_HOURS, QUOTA_REMAINING_NODE_HOURS,
# QUOTA_PARSE_OK, QUOTA_PARSE_REASON, plus the additive QUOTA_USED_GPU_HOURS /
# QUOTA_REMAINING_GPU_HOURS.
#
# UNIT: the *_NODE_HOURS keys carry BILLING-HOURS here, not node-hours — Discoverer bills
# a TRES-weighted sum (threads+mem+GPUs), so there is no node-hour. The key names are the
# generic contract; discoverer.yaml's `quota_unit: billing-hours` is what labels them.
# $1 = account, $2 = granted billing-hours, $3 = granted GPU-hours (discoverer.yaml
# allocation_billing_hours / allocation_gpu_hours). remaining = grant − used: accountcheck's own
# `remaining_resources` is the fixed ceiling whatever has been used (and `allocated_resources`
# is used + ceiling), so neither can serve — checked against sacctmgr GrpTRESMins.
#
# quota.sh runs the command ONCE through `bash -lc` (Lmod) with stderr folded in and pipes
# the result here — so the input may carry login-shell banners and `module load` errors
# around (or instead of) the JSON. Hence: strip ANSI, then decode from the first `{` at which a
# JSON object parses (a banner may hold braces or brackets of its own). No JSON object at all →
# PARSE_OK=0 naming the likely cause.
# ---------------------------------------------------------------------------
# NB: passed via `python3 -c` (NOT a heredoc) so STDIN stays free for the piped output.
# Keep the script single-quote-clean and python3.6-safe (Meluxina login is 3.6.8 and these
# scripts are shared across clusters). PARSE_REASON is emitted double-quoted; quota.sh strips
# the quotes when it reads the block.
discoverer_accountcheck() {
    python3 -c '
import json, re, sys
acct = sys.argv[1] if len(sys.argv) > 1 else ""
raw = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", sys.stdin.buffer.read().decode("utf-8", "replace"))
def fail(reason):
    reason = re.sub(r"\s+", " ", str(reason))
    reason = "".join(c for c in reason if 32 <= ord(c) < 127 and c not in "$`\\\"")
    print("QUOTA_PARSE_OK=0")
    print("QUOTA_PARSE_REASON=\"" + reason[:200] + "\"")
    sys.exit(0)
data = None
for brace in re.finditer(r"\{", raw):
    try:
        data = json.JSONDecoder().raw_decode(raw, brace.start())[0]
        break
    except ValueError:
        continue
if data is None:
    fail("no JSON object in accountcheck output - module load accountcheck failed? decode RAW_OUTPUT")
reported = str(data.get("account", ""))
if acct and reported != acct:
    fail("accountcheck reported account %s, expected %s" % (reported, acct))
def value(section, key):
    sec = data.get(section)
    ent = sec.get(key) if isinstance(sec, dict) else None
    try:
        return float(ent.get("value"))
    except (AttributeError, TypeError, ValueError):
        return None
def counter(key, argi, alloc_key):
    used = value("used_resources", key)
    try:
        alloc = float(sys.argv[argi])
    except (IndexError, ValueError):
        alloc = 0.0
    if used is None:
        # A granted counter with no "used" entry has spent nothing; with no grant either, the
        # counter does not exist for this account.
        if alloc <= 0 or key == "billing":
            return None
        used = 0.0
    if alloc <= 0:
        fail("fill discoverer.yaml %s.%s (the grant; accountcheck does not report it)" % (alloc_key, acct))
    return (used, max(0.0, alloc - used))
billing = counter("billing", 2, "allocation_billing_hours")
if billing is None:
    fail("accountcheck JSON has no usable billing counter (used_resources.billing.value)")
gpu = counter("gres/gpu", 3, "allocation_gpu_hours")
print("QUOTA_PARSE_OK=1")
print("QUOTA_USED_NODE_HOURS=%s" % billing[0])
print("QUOTA_REMAINING_NODE_HOURS=%s" % billing[1])
if gpu is not None:
    print("QUOTA_USED_GPU_HOURS=%s" % gpu[0])
    print("QUOTA_REMAINING_GPU_HOURS=%s" % gpu[1])
' "${1:-}" "${2:-}" "${3:-}"
}

# ---------------------------------------------------------------------------
# sreport_billing — generic; vega_sreport_billing / musica_sreport_billing wrap it, and quota.sh calls it
# directly for any other `<site>_sreport_billing` parser (marker and grant key from the cluster YAML)
# Parse `sreport -nP … -T billing` output (read from STDIN) into the KEY=VALUE
# block quota.sh reads: QUOTA_USED_NODE_HOURS, QUOTA_REMAINING_NODE_HOURS,
# QUOTA_PARSE_OK, QUOTA_PARSE_REASON.
#
# UNIT: the *_NODE_HOURS keys carry the cluster's quota_unit — GPU CORE-HOURS on Vega,
# GPU-HOURS on a site whose quota_unit is gpu-hours: unit = billing-h × core_hours_per_unit, the factor passed in
# from the cluster YAML's billing.core_hours_per_unit so the site weights have one owner.
# Replaced the weekly accountingreport.sh on Vega (see vega.yaml): a stale
# site table reads used=0, which the gate treats as headroom.
#
# The account row is the one whose Account cell equals $1 exactly AND whose Login cell
# is empty (sreport also prints per-user rows, which would double-count). Exact-cell
# match, not substring: vega login-shell profiles print the accountingreport banner
# into `bash -lc` captures, so RAW carries pipe-table noise around the sreport rows.
# quota_command appends `&& echo <MARKER>` (VEGA_SREPORT_OK / <SITE>_SREPORT_OK); a
# missing marker means sreport itself failed → PARSE_OK=0, never a silent used=0. Marker
# present with no account row genuinely is used=0 (sreport omits accounts with nothing
# billed).
#
# sreport_billing args: $1 = marker string, $2 = account (required), $3 = granted units
# from the cluster YAML's allocation_<unit>.<account> (remaining = alloc − used), $4 =
# units per hour of the queried TRES (billing.core_hours_per_unit), $5 = "<yaml> <alloc key>" hint
# for the PARSE_REASON text. sreport reports usage only — with no alloc or factor,
# PARSE_OK=0 naming exactly what to fill in.
# ---------------------------------------------------------------------------
# NB: passed via `python3 -c` (NOT a heredoc) so STDIN stays free for the piped output.
# Keep single-quote-clean; PARSE_REASON is double-quoted, and quota.sh strips the quotes.
sreport_billing() {
    python3 -c '
import re, sys
marker = sys.argv[1] if len(sys.argv) > 1 else "SREPORT_OK"
acct = sys.argv[2] if len(sys.argv) > 2 else ""
alloc_s = sys.argv[3] if len(sys.argv) > 3 else ""
factor_s = sys.argv[4] if len(sys.argv) > 4 else ""
hint = sys.argv[5] if len(sys.argv) > 5 else "<cluster>.yaml allocation_<unit>"
yaml_name, _, alloc_key = hint.partition(" ")
raw = re.sub(r"\x1b\[[0-9;]*m", "", sys.stdin.buffer.read().decode("utf-8", "replace"))
def fail(reason):
    reason = re.sub(r"\s+", " ", str(reason))
    reason = "".join(c for c in reason if 32 <= ord(c) < 127 and c not in "$`\\\"")
    print("QUOTA_PARSE_OK=0")
    print("QUOTA_PARSE_REASON=\"" + reason[:200] + "\"")
    sys.exit(0)
if not acct:
    fail("--account is required (sreport is queried per account)")
try:
    factor = float(factor_s)
except ValueError:
    factor = 0.0
if factor <= 0:
    fail("fill %s billing.core_hours_per_unit (quota units per hour of the queried TRES)" % yaml_name)
if marker not in [l.strip() for l in raw.splitlines()]:
    fail("sreport did not complete (no %s marker) - decode RAW_OUTPUT" % marker)
used = None
for line in raw.splitlines():
    cells = [c.strip() for c in line.split("|")]
    if len(cells) >= 3 and cells[0] == acct and cells[1] == "":
        m = re.search(r"\d+(?:\.\d+)?", cells[2].replace(",", ""))
        if m is None:
            fail("could not read billing-hours from the %s row" % acct)
        used = float(m.group(0)) * factor   # billing-h -> quota units
        break
if used is None:
    used = 0.0   # marker present, no row: nothing billed to this account yet
try:
    alloc = float(alloc_s) if alloc_s else None
except ValueError:
    alloc = None
if alloc is None or alloc <= 0:
    print("QUOTA_USED_NODE_HOURS=%s" % used)
    fail("remaining unknowable: fill %s %s.%s (sreport reports usage only)" % (yaml_name, alloc_key, acct))
print("QUOTA_PARSE_OK=1")
print("QUOTA_USED_NODE_HOURS=%s" % used)
print("QUOTA_REMAINING_NODE_HOURS=%s" % max(0.0, alloc - used))
' "${1:-}" "${2:-}" "${3:-}" "${4:-}" "${5:-}"
}

# vega_sreport_billing $account $alloc_core_hours $core_hours_per_unit — units: GPU core-h.
vega_sreport_billing() {
    sreport_billing VEGA_SREPORT_OK "${1:-}" "${2:-}" "${3:-}" "vega.yaml allocation_gpu_core_hours"
}

# musica_sreport_billing $account $alloc_tokens $tokens_per_gpu_hour $cluster — units: ASC
# tokens; the YAML's quota_command queries -T gres/gpu, so $3 converts GPU-hours to tokens.
# One wrapper for vie-/inn-/lnz-musica; $4 names the YAML in the PARSE_REASON text.
musica_sreport_billing() {
    sreport_billing MUSICA_SREPORT_OK "${1:-}" "${2:-}" "${3:-}" "${4:-<cluster>-musica}.yaml allocation_tokens"
}

# ---------------------------------------------------------------------------
# b64_encode_stdin
# Base64-encode stdin in a single line. Used to embed multi-line raw command
# output in a KEY=VALUE line without quoting concerns.
# ---------------------------------------------------------------------------
b64_encode_stdin() {
    # `base64 -w 0` keeps it on one line (GNU). BSD base64 omits newlines by default.
    if base64 --help 2>&1 | grep -q -- '-w'; then
        base64 -w 0
    else
        base64 | tr -d '\n'
    fi
}

# ---------------------------------------------------------------------------
# iso_now
# Print current time in ISO 8601 with timezone offset.
# ---------------------------------------------------------------------------
iso_now() {
    date -Iseconds
}
