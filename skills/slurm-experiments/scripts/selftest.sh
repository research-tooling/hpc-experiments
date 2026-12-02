#!/usr/bin/env bash
# scripts/selftest.sh — End-to-end validation of the slurm-experiments scripts.
#
# Usage:
#   bash selftest.sh --cluster caldera --account cald-general
#   bash selftest.sh --cluster mesa --account q900100 --accept-cost
#   bash selftest.sh --hermetic-only          # no cluster needed: section 8 only
#
# What it does:
#   1. preflight                    — sbatch/squeue/sacct/scancel + python3 >= 3.6 present
#   2. detect_cluster + YAML parse  — confirms the configured cluster looks right
#   3. dry_run.sh on a valid sbatch — should produce VERDICT=valid
#   4. dry_run.sh on a broken sbatch — should produce VERDICT=invalid
#   5. submit.sh on a tiny CPU job (sleep 30) — captures JOBID
#   6. inspect.sh — polls until VERDICT_<id>=running, then VERDICT_<id>=completed
#                   (with a 5-minute wall-clock budget)
#   7. cancel.sh smoke — submit a second sleep 600 and immediately cancel
#   8. slurm_tick.py — HERMETIC pure-logic cases (mocked submit/inspect/quota via
#                   RX_SLURM_SCRIPTS_DIR): array fan-out, unknown->untouched (the
#                   sacct-lag invariant), completed/host_oom/oom/contradictory/
#                   cancelled, quota over+override, submit_failed, re-surface, exit 4,
#                   timeout degradation (inspect/quota -> NOTE+safe, submit -> crashed),
#                   tyro reason hint (RX_SLURM_TICK_TIMEOUT_S injects a short timeout);
#                   then lib.sh's `CANCELLED by <uid>` / `CANCELLED+` state normalization and
#                   cancel.sh --manifest finalizing the PENDING elements (fake squeue/scancel);
#                   then quota.sh + dry_run.sh themselves (real scripts, temp cluster YAML,
#                   fake squeue/sbatch on PATH): the SUBMIT_* keys and the array clamp
#   9. slurm_tick.py — LIVE array (--array=0-1, sleep 30) driven through the operator:
#                   queued->running->completed, proving no false-finalize during sacct lag
#
# --hermetic-only runs ONLY section 8 (no SLURM binaries, no cluster, no cost) — the
# laptop-side dev regression gate. The full run stays the per-cluster validation.
# (The laptop supervisor + manifest_helper have their own cluster-free gate:
#  `python3 rx.py selftest`.)
#
# Each step prints PASS / FAIL <reason>. Exits 0 on all-PASS, 1 if any FAIL.
#
# IMPORTANT: the full run submits four real jobs: sleep 30 (section 5), sleep 600
# cancelled at once (section 7) and a two-task array of sleep 30 (section 9). On
# quota-bound clusters that is a small real cost (the cluster YAML notes state it,
# e.g. ~0.01 node-h on Meluxina, ~0.04 billing-h on Discoverer). Pass --accept-cost
# to acknowledge. Their output files go to a folder in the sweep log directory
# (two levels above this script, on the shared filesystem the compute nodes write
# to), which the exit trap removes.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
# shellcheck source=./lib.sh
. "$SCRIPT_DIR/lib.sh"

CLUSTER=""
ACCOUNT=""
ACCEPT_COST=0
HERMETIC_ONLY=0
TMP_DIR=""
LIVE_DIR=""

cleanup() {
    if [ -n "$TMP_DIR" ] && [ -d "$TMP_DIR" ]; then
        rm -rf "$TMP_DIR"
    fi
    if [ -n "$LIVE_DIR" ] && [ -d "$LIVE_DIR" ]; then
        rm -rf "$LIVE_DIR"
    fi
}
trap cleanup EXIT

while [ $# -gt 0 ]; do
    case "$1" in
        --cluster)        CLUSTER="$2"; shift 2 ;;
        --account)        ACCOUNT="$2"; shift 2 ;;
        --accept-cost)    ACCEPT_COST=1; shift ;;
        --hermetic-only)  HERMETIC_ONLY=1; shift ;;
        -h|--help)
            sed -n '2,/^set -euo/p' "$0" | sed 's/^# \{0,1\}//' >&2
            exit 0 ;;
        *) echo "REASON=unknown arg: $1" >&2; exit 2 ;;
    esac
done

if [ "$HERMETIC_ONLY" -eq 0 ]; then
if [ -z "$CLUSTER" ]; then
    echo "FAIL preamble — --cluster is required (or pass --hermetic-only)" >&2
    exit 1
fi
if [ -z "$ACCOUNT" ]; then
    # Take account_default from cluster YAML.
    ACCOUNT="$(cluster_yaml_get "$SCRIPT_DIR/../resources/clusters/$CLUSTER.yaml" account_default 2>/dev/null || true)"
    if [ -z "$ACCOUNT" ]; then
        echo "FAIL preamble — could not infer --account from cluster YAML" >&2
        exit 1
    fi
    echo "INFO using account_default from YAML: $ACCOUNT" >&2
fi

# Billed-cluster cost gate (fires on any cluster whose YAML sets quota_command).
QUOTA_APPLICABLE="$(cluster_yaml_get "$SCRIPT_DIR/../resources/clusters/$CLUSTER.yaml" quota_command 2>/dev/null || true)"
if [ -n "$QUOTA_APPLICABLE" ] && [ "$QUOTA_APPLICABLE" != "null" ] && [ "$ACCEPT_COST" -ne 1 ]; then
    cat >&2 <<EOF
WARN selftest on $CLUSTER will submit four real jobs: sleep 30, sleep 600 (cancelled
     at once) and a two-task array of sleep 30.
     Cost is small but real — see the cluster YAML notes for the number and
     unit (e.g. ~0.01 node-h on Meluxina). Pass --accept-cost to proceed.
EOF
    exit 1
fi
fi  # HERMETIC_ONLY preamble guard

TMP_DIR="$(mktemp -d)"
# The live jobs write their output on a compute node, where the login node's /tmp does not exist:
# a folder in the sweep log directory (this script sits in <log_dir>/runner/scripts), not $PWD,
# which is the project checkout, where a leftover folder would make git report the tree dirty.
if [ "$HERMETIC_ONLY" -eq 0 ]; then
    LIVE_DIR="$(mktemp -d "$SCRIPT_DIR/../../selftest_live.XXXXXX")"
fi
PASS=0
FAIL=0

report() {
    local kind="$1" name="$2" reason="${3:-}"
    if [ "$kind" = "PASS" ]; then
        printf "PASS %s\n" "$name"
        PASS=$((PASS+1))
    else
        printf "FAIL %s — %s\n" "$name" "$reason"
        FAIL=$((FAIL+1))
    fi
}

if [ "$HERMETIC_ONLY" -eq 0 ]; then  # sections 1-7 need a real cluster

# ---------------------------------------------------------------------------
# 1. preflight
# ---------------------------------------------------------------------------
if preflight 2>/dev/null; then
    report PASS "preflight"
else
    report FAIL "preflight" "SLURM binaries missing, or python3 absent or older than 3.6"
fi

# ---------------------------------------------------------------------------
# 2. detect_cluster + YAML
# ---------------------------------------------------------------------------
DETECTED="$(detect_cluster 2>/dev/null || true)"
if [ "$DETECTED" = "$CLUSTER" ]; then
    report PASS "detect_cluster matches --cluster ($DETECTED)"
elif [ "$DETECTED" = "unknown" ]; then
    report FAIL "detect_cluster" "got 'unknown'; the YAML's login_nodes_regex may not match $(hostname -f)"
else
    report FAIL "detect_cluster" "got '$DETECTED', expected '$CLUSTER'"
fi

YAML_NAME="$(cluster_yaml_get "$SCRIPT_DIR/../resources/clusters/$CLUSTER.yaml" name || true)"
if [ "$YAML_NAME" = "$CLUSTER" ]; then
    report PASS "cluster YAML loads (name=$YAML_NAME)"
else
    report FAIL "cluster YAML loads" "name in YAML=$YAML_NAME, expected $CLUSTER"
fi

# ---------------------------------------------------------------------------
# 3. dry_run.sh on a VALID sbatch
# ---------------------------------------------------------------------------
VALID_SH="$TMP_DIR/valid.sh"
cat >"$VALID_SH" <<EOF
#!/bin/bash
#SBATCH --job-name=selftest_valid
#SBATCH --account=$ACCOUNT
#SBATCH --time=00:01:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
echo ok
EOF

DRY_VALID="$(bash "$SCRIPT_DIR/dry_run.sh" --sbatch-file "$VALID_SH" || true)"
if echo "$DRY_VALID" | grep -q '^VERDICT=valid$'; then
    report PASS "dry_run.sh on valid sbatch → VERDICT=valid"
else
    report FAIL "dry_run.sh on valid sbatch" "$(echo "$DRY_VALID" | grep -E '^(VERDICT|REJECT_REASON)=' | tr '\n' ' ')"
fi

# ---------------------------------------------------------------------------
# 4. dry_run.sh on an INVALID sbatch (bad --gres token)
# ---------------------------------------------------------------------------
INVALID_SH="$TMP_DIR/invalid.sh"
cat >"$INVALID_SH" <<EOF
#!/bin/bash
#SBATCH --job-name=selftest_invalid
#SBATCH --account=$ACCOUNT
#SBATCH --time=00:01:00
#SBATCH --gres=gpu_BOGUS_NONSENSE
echo ok
EOF

DRY_INVALID="$(bash "$SCRIPT_DIR/dry_run.sh" --sbatch-file "$INVALID_SH" || true)"
if echo "$DRY_INVALID" | grep -q '^VERDICT=invalid$'; then
    report PASS "dry_run.sh on invalid sbatch → VERDICT=invalid"
else
    report FAIL "dry_run.sh on invalid sbatch" "$(echo "$DRY_INVALID" | grep -E '^(VERDICT|REJECT_REASON)=' | tr '\n' ' ')"
fi

# ---------------------------------------------------------------------------
# 5. submit.sh: REAL sleep-30 job (CPU only). Capture JOBID.
# ---------------------------------------------------------------------------
SLEEP_SH="$TMP_DIR/sleep30.sh"
cat >"$SLEEP_SH" <<EOF
#!/bin/bash
#SBATCH --job-name=selftest_sleep30
#SBATCH --account=$ACCOUNT
#SBATCH --time=00:05:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=$LIVE_DIR/sleep30_%j.out
#SBATCH --error=$LIVE_DIR/sleep30_%j.err
echo "selftest: start at \$(date -Iseconds)"
sleep 30
echo "selftest: end at \$(date -Iseconds)"
EOF

SUB_OUT="$(bash "$SCRIPT_DIR/submit.sh" --sbatch-file "$SLEEP_SH" || true)"
JOBID="$(echo "$SUB_OUT" | grep -E '^JOBID=' | cut -d= -f2- || true)"
SUB_VERDICT="$(echo "$SUB_OUT" | grep -E '^VERDICT=' | cut -d= -f2- || true)"
if [ "$SUB_VERDICT" = "submitted" ] && [ -n "$JOBID" ]; then
    report PASS "submit.sh real job — JOBID=$JOBID"
else
    report FAIL "submit.sh real job" "$(echo "$SUB_OUT" | grep -E '^(VERDICT|SUBMIT_ERROR)=' | tr '\n' ' ')"
fi

# ---------------------------------------------------------------------------
# 6. inspect.sh: poll until the sleep job is done (or 5-minute wall budget).
# ---------------------------------------------------------------------------
SAW_QUEUED=0
SAW_RUNNING=0
SAW_COMPLETED=0
DEADLINE=$(( $(date +%s) + 300 ))   # 5 min hard ceiling

if [ -n "$JOBID" ]; then
    while [ "$(date +%s)" -lt "$DEADLINE" ]; do
        INSP="$(bash "$SCRIPT_DIR/inspect.sh" --jobid "$JOBID" 2>/dev/null || true)"
        V="$(echo "$INSP" | grep -E "^VERDICT_${JOBID}=" | cut -d= -f2- || true)"
        case "$V" in
            queued)    SAW_QUEUED=1 ;;
            running)   SAW_RUNNING=1 ;;
            completed) SAW_COMPLETED=1; break ;;
            failed|cancelled|timeout|node_failed|oom|preempted)
                report FAIL "inspect.sh poll" "job ended early with VERDICT=$V"
                break ;;
        esac
        sleep 5
    done

    if [ "$SAW_COMPLETED" -eq 1 ]; then
        report PASS "inspect.sh queued→running→completed (queued=$SAW_QUEUED running=$SAW_RUNNING)"
    elif [ "$(date +%s)" -ge "$DEADLINE" ]; then
        # Best-effort cancel.
        bash "$SCRIPT_DIR/cancel.sh" --jobid "$JOBID" >/dev/null 2>&1 || true
        report FAIL "inspect.sh poll" "5-minute budget elapsed without seeing COMPLETED"
    fi
else
    report FAIL "inspect.sh poll" "skipped (submit failed)"
fi

# ---------------------------------------------------------------------------
# 7. cancel.sh: submit a long-running sleep, cancel it immediately.
# ---------------------------------------------------------------------------
LONG_SH="$TMP_DIR/sleep600.sh"
cat >"$LONG_SH" <<EOF
#!/bin/bash
#SBATCH --job-name=selftest_cancel
#SBATCH --account=$ACCOUNT
#SBATCH --time=00:15:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=$LIVE_DIR/sleep600_%j.out
sleep 600
EOF

SUB_LONG="$(bash "$SCRIPT_DIR/submit.sh" --sbatch-file "$LONG_SH" || true)"
LONG_JOBID="$(echo "$SUB_LONG" | grep -E '^JOBID=' | cut -d= -f2- || true)"
if [ -z "$LONG_JOBID" ]; then
    report FAIL "cancel.sh test setup" "could not submit the long job"
else
    sleep 2
    CAN_OUT="$(bash "$SCRIPT_DIR/cancel.sh" --jobid "$LONG_JOBID" || true)"
    CAN_VERDICT="$(echo "$CAN_OUT" | grep -E '^VERDICT=' | cut -d= -f2- || true)"
    if [ "$CAN_VERDICT" = "ok" ]; then
        # Confirm via inspect.sh — accept either cancelled or queued/running
        # in the same iteration (sacct lags); just check that scancel didn't
        # error out.
        report PASS "cancel.sh scancel'd JOBID=$LONG_JOBID"
    else
        report FAIL "cancel.sh" "scancel returned VERDICT=$CAN_VERDICT"
    fi
fi

fi  # HERMETIC_ONLY sections 1-7 guard

# ===========================================================================
# 8. slurm_tick.py — hermetic pure-logic cases (mocked scripts, NO cluster).
#    SLURM's ~30s sacct lag makes the critical `unknown`→wait invariant
#    impossible to test deterministically with real jobs, so we inject stub
#    submit.sh/inspect.sh/quota.sh via RX_SLURM_SCRIPTS_DIR and feed canned
#    KEY=VALUE. (The live cluster round-trip is section 9.)
# ===========================================================================
TICK_BIN="$SCRIPT_DIR/slurm_tick.py"
if ! command -v python3 >/dev/null 2>&1; then
    report FAIL "slurm_tick.py cases" "python3 absent (slurm_tick.py requires python3)"
else
    STUB="$TMP_DIR/stub"; mkdir -p "$STUB" "$TMP_DIR/jt"

    # Stubs cat canned output from files we control per case; submit logs its calls. Defined as
    # helpers so a timeout case can swap in a slow body (slow_stub) and restore the default after.
    mk_submit_stub() { cat > "$STUB/submit.sh" <<'EOF'
#!/usr/bin/env bash
echo "$@" >> "$(dirname "$0")/submit_calls"
cat "$(dirname "$0")/submit_out.txt"
EOF
chmod +x "$STUB/submit.sh"; }
    mk_inspect_stub() { cat > "$STUB/inspect.sh" <<'EOF'
#!/usr/bin/env bash
cat "$(dirname "$0")/inspect_out.txt" 2>/dev/null
EOF
chmod +x "$STUB/inspect.sh"; }
    mk_quota_stub() { cat > "$STUB/quota.sh" <<'EOF'
#!/usr/bin/env bash
echo "$@" >> "$(dirname "$0")/quota_calls"
cat "$(dirname "$0")/quota_out.txt" 2>/dev/null
EOF
chmod +x "$STUB/quota.sh"; }
    # slow_stub <submit|inspect|quota> : replace a stub with one that wedges past the injected timeout.
    slow_stub() { cat > "$STUB/$1.sh" <<'EOF'
#!/usr/bin/env bash
sleep 5
EOF
chmod +x "$STUB/$1.sh"; }
    mk_submit_stub; mk_inspect_stub; mk_quota_stub

    # A real array sbatch so resolve_io has --output/--job-name/--error to substitute.
    JT_SBATCH="$TMP_DIR/jt/batch1__attempt1.sh"
    cat > "$JT_SBATCH" <<EOF
#!/usr/bin/env bash
#SBATCH --job-name=jt
#SBATCH --array=0-3%4
#SBATCH --output=$TMP_DIR/jt/%x_%A_%a.out
#SBATCH --error=$TMP_DIR/jt/%x_%A_%a.err
echo hi
EOF

    def_submit() { printf 'SBATCH_FILE=stub\nJOBID=900001\nARRAY_RANGE=0-3\nSUBMITTED_AT=2026-05-30T10:00:00+02:00\nVERDICT=submitted\nSUBMIT_ERROR=\n' > "$STUB/submit_out.txt"; }
    def_quota()  { printf 'CLUSTER=caldera\nQUOTA_APPLICABLE=0\nOVER_BUDGET=0\nVERDICT=ok\n' > "$STUB/quota_out.txt"; }
    def_submit; def_quota; : > "$STUB/inspect_out.txt"

    # run_tick <manifest>  -> sets $out and $rc (works under set -e regardless of exit code)
    run_tick() { out=$(RX_SLURM_SCRIPTS_DIR="$STUB" python3 "$TICK_BIN" --manifest "$1") && rc=0 || rc=$?; }
    # run_tick_args <manifest> <extra argv...>  -> run_tick with the submit-mode flags appended
    run_tick_args() { local mp="$1"; shift; out=$(RX_SLURM_SCRIPTS_DIR="$STUB" python3 "$TICK_BIN" --manifest "$mp" "$@") && rc=0 || rc=$?; }
    # run_tick_to <timeout_s> <manifest>  -> like run_tick but with an injected per-call timeout (degradation tests)
    run_tick_to() { out=$(RX_SLURM_SCRIPTS_DIR="$STUB" RX_SLURM_TICK_TIMEOUT_S="$1" python3 "$TICK_BIN" --manifest "$2") && rc=0 || rc=$?; }
    # tf <manifest> <python-expr over m/E/e0>  -> read back a field for assertions
    tf() { python3 - "$1" "$2" <<'PY'
import sys, json
m = json.load(open(sys.argv[1])); E = m["experiments"]; e0 = E[0]
# Timestamps are compared as instants: the tick writes them in the machine's own offset.
from datetime import datetime; fromiso = datetime.fromisoformat
print(eval(sys.argv[2]))
PY
}
    # inspect_blocks <n> <verdict> <state> <elapsed_s> <node> <start> <end>  (jobids 900001_0..n-1)
    inspect_blocks() { python3 - "$@" <<'PY' > "$STUB/inspect_out.txt"
import sys
n = int(sys.argv[1]); verdict, state, es, node, start, end = (sys.argv[2:8] + [""] * 6)[:6]
for i in range(n):
    jid = f"900001_{i}"; ec = "0:0" if verdict == "completed" else ""
    print(f"JOBID={jid}\nARRAY_TASKID={i}\nSTATE={state}\nEXIT_CODE={ec}\nELAPSED=\nELAPSED_S={es}\n"
          f"SUBMIT=\nSTART={start}\nEND={end}\nREASON=\nNODE={node}\nVERDICT_{jid}={verdict}\n----")
print("VERDICT=partial" if verdict == "unknown" else "VERDICT=ok")
PY
}
    # blk1 <verdict> <state> <elapsed_s> <end>  (single block for 900001_0)
    blk1() { printf 'JOBID=900001_0\nARRAY_TASKID=0\nSTATE=%s\nEXIT_CODE=\nELAPSED=\nELAPSED_S=%s\nSUBMIT=\nSTART=\nEND=%s\nREASON=\nNODE=gpu01\nVERDICT_900001_0=%s\n----\nVERDICT=ok\n' "$2" "$3" "$4" "$1" > "$STUB/inspect_out.txt"; }
    # mkarray <path> : 4 pending sharing one array sbatch
    mkarray() { python3 - "$1" "$JT_SBATCH" <<'PY'
import sys, json, os
mp, sb = sys.argv[1], sys.argv[2]
e = lambda i: {"id": f"exp_{i:03d}", "swept_values": {"seed": i}, "batch": 1, "command": "uv run python x.py",
               "log": None, "err": None, "slurm_jobid": None,
               "slurm_array_jobid": None, "slurm_array_taskid": i, "submission_script_path": sb,
               "status": "pending", "attempts": []}
json.dump({"schema_version": 1, "experiment_name": "jt", "project_root": os.path.dirname(os.path.abspath(mp)),
           "cluster": "caldera", "account": "cald-general",
           "sbatch_template_summary": {"time": "04:00:00"}, "experiments": [e(i) for i in range(4)]},
          open(mp, "w"), indent=2)
PY
}
    # mk1 <path> <status> <logpath> : one entry, array jobid 900001 task 0
    mk1() { python3 - "$1" "$2" "$3" "$JT_SBATCH" <<'PY'
import sys, json, os
mp, st, lp, sb = sys.argv[1:5]
json.dump({"schema_version": 1, "project_root": os.path.dirname(os.path.abspath(mp)),
           "cluster": "caldera", "account": "cald-general",
           "sbatch_template_summary": {"time": "04:00:00"},
           "experiments": [{"id": "exp_001", "batch": 1, "command": "x", "log": lp or None, "err": None,
                            "slurm_jobid": "900001", "slurm_array_jobid": "900001",
                            "slurm_array_taskid": 0, "submission_script_path": sb, "status": st,
                            "attempts": [{"slurm_jobid": "900001", "slurm_array_jobid": "900001",
                                          "slurm_array_taskid": 0,
                                          "status": "queued", "started": None, "ended": None}]}]},
          open(mp, "w"), indent=2)
PY
}

    # --- jt1: array submit fan-out (one submit, distinct taskids, logs resolved) ---
    M="$TMP_DIR/jt1.json"; mkarray "$M"; def_submit; rm -f "$STUB/submit_calls"; : > "$STUB/inspect_out.txt"
    run_tick "$M"
    echo "$out" | grep -q "^TICK ok .*queued=4" && report PASS "jt: array submit -> queued=4" || report FAIL "jt: array submit" "$out"
    { [ "$(tf "$M" 'len({e["slurm_array_jobid"] for e in E})')" = "1" ] && [ "$(tf "$M" 'sorted(e["slurm_array_taskid"] for e in E)')" = "[0, 1, 2, 3]" ]; } && report PASS "jt: one array jobid, distinct taskids" || report FAIL "jt: array distribution" "$(tf "$M" '[(e["slurm_array_jobid"],e["slurm_array_taskid"]) for e in E]')"
    [ -f "$STUB/submit_calls" ] && [ "$(wc -l < "$STUB/submit_calls")" = "1" ] && report PASS "jt: submit called once (dedupe)" || report FAIL "jt: submit dedupe" "calls=$(cat "$STUB/submit_calls" 2>/dev/null | wc -l)"
    grep -q -- "--array-spec 0,1,2,3%4" "$STUB/submit_calls" 2>/dev/null && report PASS "jt: full submit passes explicit --array-spec (taskids from manifest)" || report FAIL "jt: full submit missing --array-spec" "call: $(cat "$STUB/submit_calls" 2>/dev/null)"
    [ "$(tf "$M" 'e0["log"].endswith("jt_900001_0.out")')" = "True" ] && report PASS "jt: log resolved from sbatch --output (%x_%A_%a)" || report FAIL "jt: log resolve" "$(tf "$M" 'e0["log"]')"
    [ "$(tf "$M" 'm.get("launched_at")')" = "2026-05-30T10:00:00+02:00" ] && report PASS "jt: first submission sets launched_at (submit.sh's SUBMITTED_AT)" || report FAIL "jt: launched_at not set at the first submission" "$(tf "$M" 'm.get("launched_at")')"

    # --- jt2: idempotent re-tick, all unknown -> UNTOUCHED, no resubmit (THE invariant) ---
    inspect_blocks 4 unknown "" 0 "" "" ""; rm -f "$STUB/submit_calls"
    run_tick "$M"
    echo "$out" | grep -q "^TICK ok .*queued=4" && [ "$rc" = "0" ] && report PASS "jt: unknown -> stays queued, exit 0" || report FAIL "jt: unknown re-tick" "$out (rc=$rc)"
    [ ! -f "$STUB/submit_calls" ] && report PASS "jt: nothing pending -> no resubmit" || report FAIL "jt: spurious resubmit" "resubmitted"
    [ "$(tf "$M" 'sum(len(e["attempts"]) for e in E)')" = "4" ] && report PASS "jt: unknown adds no attempts (byte-untouched)" || report FAIL "jt: unknown mutated state" "$(tf "$M" '[len(e["attempts"]) for e in E]')"

    # --- jt3: running flip (node + started from sacct) ---
    inspect_blocks 4 running RUNNING 0 gpu01 "2026-05-30T10:01:00+02:00" ""
    run_tick "$M"
    { echo "$out" | grep -q "running=4" && [ "$(tf "$M" 'e0["node"]')" = "gpu01" ] && [ "$(tf "$M" 'e0.get("started") is not None')" = "True" ] && [ "$(tf "$M" 'e0["attempts"][-1].get("started") is not None')" = "True" ]; } && report PASS "jt: queued->running (node/started from sacct, entry + attempt)" || report FAIL "jt: running flip" "$out / $(tf "$M" '(e0["status"],e0.get("node"),e0.get("started"),e0["attempts"][-1].get("started"))')"

    # --- jt3b: queued -> terminal in ONE tick still records started (no running tick in between) ---
    MS="$TMP_DIR/jt3b.json"; mk1 "$MS" queued ""
    inspect_blocks 1 completed COMPLETED 126 gpu01 "2026-05-30T10:01:00+02:00" "2026-05-30T10:03:06+02:00"
    run_tick "$MS"
    { [ "$(tf "$MS" 'e0.get("started") is not None')" = "True" ] && [ "$(tf "$MS" 'e0["attempts"][-1].get("started") is not None')" = "True" ] && [ "$(tf "$MS" 'bool(e0["attempts"][-1].get("ended"))')" = "True" ]; } && report PASS "jt3b: queued->completed backfills started on entry + closed attempt" || report FAIL "jt3b: started lost on a direct terminal" "$(tf "$MS" '(e0["status"],e0.get("started"),e0["attempts"][-1].get("started"),e0["attempts"][-1].get("ended"))')"

    # --- jt4: completed finalize (runtime from ELAPSED_S, no metric scrape, TICK done) ---
    inspect_blocks 4 completed COMPLETED 126 gpu01 "2026-05-30T10:01:00+02:00" "2026-05-30T10:03:06+02:00"
    run_tick "$M"
    echo "$out" | grep -q "^TICK done .*completed=4" && report PASS "jt: completed -> TICK done" || report FAIL "jt: completed" "$out"
    [ "$(tf "$M" 'e0["runtime_min"]')" = "2.1" ] && report PASS "jt: runtime_min=ELAPSED_S/60 (126->2.1)" || report FAIL "jt: runtime_min" "$(tf "$M" 'e0.get("runtime_min")')"
    [ "$(tf "$M" '"best_seen" in e0 or "metrics" in e0')" = "False" ] && report PASS "jt: no metric scraping into manifest" || report FAIL "jt: metrics leaked" ""

    # --- jt5/6/7: failure reason hints (host_oom vs gpu-oom vs plain failed) ---
    M1="$TMP_DIR/jtc.json"; LG="$TMP_DIR/jtc.log"
    mk1 "$M1" queued "$LG"; : > "$LG"; blk1 oom OUT_OF_MEMORY 60 "x"; run_tick "$M1"
    { echo "$out" | grep -q "^CRASHED=exp_001 .*reason=host_oom" && [ "$rc" = "10" ]; } && report PASS "jt: oom verdict + silent log -> reason=host_oom" || report FAIL "jt: host_oom" "$out (rc=$rc)"
    mk1 "$M1" queued "$LG"; printf 'jaxlib.xla_extension.XlaRuntimeError: RESOURCE_EXHAUSTED: Out of memory\n' > "$LG"; blk1 failed FAILED 60 "x"; run_tick "$M1"
    echo "$out" | grep -q "^CRASHED=exp_001 .*reason=oom" && report PASS "jt: failed + XLA OOM marker -> reason=oom (JAX-token fix)" || report FAIL "jt: gpu oom" "$out"
    mk1 "$M1" queued "$LG"; printf 'RuntimeError: boom\n' > "$LG"; blk1 failed FAILED 60 "x"; run_tick "$M1"
    echo "$out" | grep -q "^CRASHED=exp_001 .*reason=failed" && report PASS "jt: failed + no OOM marker -> reason=failed" || report FAIL "jt: plain failed" "$out"
    echo "$out" | sed -n 's/.*excerpt_b64=\([^ ]*\).*/\1/p' | base64 -d 2>/dev/null | grep -q "RuntimeError: boom" && report PASS "jt: CRASHED line carries excerpt_b64 of the log tail" || report FAIL "jt: no/undecodable excerpt_b64 on CRASHED" "$out"

    # --- jt8: contradictory -> flag, NOT finalized ---
    mk1 "$M1" queued "$LG"; blk1 contradictory COMPLETED 0 ""; run_tick "$M1"
    { echo "$out" | grep -q "^CONTRADICTORY=exp_001 " && [ "$(tf "$M1" 'e0["status"]')" = "queued" ] && [ "$rc" = "10" ]; } && report PASS "jt: contradictory -> flag, not finalized" || report FAIL "jt: contradictory" "$out / $(tf "$M1" 'e0["status"]')"
    # jt8b: the check text carries inspect.sh's own squeue and sacct states, not STATE twice
    mk1 "$M1" queued "$LG"
    printf 'JOBID=900001_0\nSTATE=PENDING\nSQ_STATE=PENDING\nSA_STATE=COMPLETED\nREASON=Priority\nNODE=\nVERDICT_900001_0=contradictory\n----\nVERDICT=ok\n' > "$STUB/inspect_out.txt"
    run_tick "$M1"
    echo "$out" | grep -q '^CONTRADICTORY=exp_001 jobid=900001_0 check="STATE=PENDING SQ=PENDING SA=COMPLETED"$' && report PASS "jt8b: CONTRADICTORY check shows SQ= and SA= from inspect.sh's SQ_STATE/SA_STATE" || report FAIL "jt8b: CONTRADICTORY check values" "$out"

    # --- jt9: cancelled -> finalize terminal, no flag (rc 0) ---
    mk1 "$M1" queued "$LG"; blk1 cancelled CANCELLED 45 "2026-05-30T10:00:45+02:00"; run_tick "$M1"
    { echo "$out" | grep -q "^TICK done .*cancelled=1" && [ "$rc" = "0" ]; } && report PASS "jt: cancelled -> terminal, no flag" || report FAIL "jt: cancelled" "$out (rc=$rc)"

    # --- jt10: crashed re-surfaces (missed-wakeup self-heal) ---
    mk1 "$M1" crashed "$LG"
    python3 - "$M1" <<'PY'
import sys, json
m = json.load(open(sys.argv[1])); m["experiments"][0]["attempts"][-1]["error_type"] = "host_oom"
json.dump(m, open(sys.argv[1], "w"))
PY
    run_tick "$M1"
    { echo "$out" | grep -q "^CRASHED=exp_001 .*reason=host_oom" && [ "$(tf "$M1" 'e0["status"]')" = "crashed" ] && [ "$rc" = "10" ]; } && report PASS "jt: crashed re-surfaces (self-heal)" || report FAIL "jt: re-surface" "$out"
    # jt10b: a re-surfaced submit crash still carries the stored submit_error of its last attempt
    python3 - "$M1" <<'PY'
import sys, json
m = json.load(open(sys.argv[1])); m["experiments"][0]["attempts"][-1].update(error_type="submit_failed", submit_error="Invalid account banana")
json.dump(m, open(sys.argv[1], "w"))
PY
    run_tick "$M1"
    echo "$out" | grep -q '^CRASHED=exp_001 .*reason=submit_failed .*submit_error="Invalid account banana"' && report PASS "jt10b: re-surfaced submit crash carries the stored submit_error" || report FAIL "jt10b: re-surfaced submit crash lost submit_error" "$out"

    # --- jt11: submit_failed -> CRASHED carrying submit_error ---
    printf 'SBATCH_FILE=stub\nJOBID=\nARRAY_RANGE=\nSUBMITTED_AT=\nVERDICT=submit_failed\nSUBMIT_ERROR=Invalid account banana\n' > "$STUB/submit_out.txt"
    M2="$TMP_DIR/jtsf.json"; mk1 "$M2" pending ""; run_tick "$M2"
    { echo "$out" | grep -q "^CRASHED=exp_001 .*reason=submit_failed" && [ "$(tf "$M2" 'e0["status"]')" = "crashed" ]; } && report PASS "jt: submit_failed -> CRASHED w/ submit_error" || report FAIL "jt: submit_failed" "$out"
    def_submit

    # --- jt12: quota over (meluxina) -> QUOTA, no submit; then override -> submits ---
    printf 'CLUSTER=meluxina\nQUOTA_APPLICABLE=1\nREMAINING_NODE_HOURS=3.0\nOVER_BUDGET=1\nVERDICT=over\n' > "$STUB/quota_out.txt"
    rm -f "$STUB/submit_calls"; MQ="$TMP_DIR/jtq.json"
    python3 - "$MQ" "$JT_SBATCH" <<'PY'
import sys, json
mp, sb = sys.argv[1], sys.argv[2]
e = lambda i: {"id": f"exp_{i:03d}", "batch": 2, "command": "x", "log": None, "err": None,
               "slurm_jobid": None, "slurm_array_jobid": None,
               "slurm_array_taskid": i, "submission_script_path": sb, "status": "pending", "attempts": []}
json.dump({"schema_version": 1, "cluster": "meluxina", "account": "q900100", "quota_override": False,
           "sbatch_template_summary": {"time": "04:00:00"}, "experiments": [e(0), e(1)]}, open(mp, "w"), indent=2)
PY
    run_tick "$MQ"
    { echo "$out" | grep -q "^QUOTA=2 over=8.0>rem=3.0" && [ ! -f "$STUB/submit_calls" ] && [ "$(tf "$MQ" 'all(e["status"]=="pending" for e in E)')" = "True" ]; } && report PASS "jt: quota over -> QUOTA flag, no submit" || report FAIL "jt: quota gate" "$out"
    python3 - "$MQ" <<'PY'
import sys, json
m = json.load(open(sys.argv[1])); m["quota_override"] = True; json.dump(m, open(sys.argv[1], "w"))
PY
    rm -f "$STUB/submit_calls"; run_tick "$MQ"
    { [ -f "$STUB/submit_calls" ] && [ "$(tf "$MQ" 'all(e["status"]=="queued" for e in E)')" = "True" ]; } && report PASS "jt: quota_override -> submits over budget" || report FAIL "jt: quota override" "$out"
    def_quota

    # --- jt12b: the gate prices a group at the --time of the sbatch it will submit, not at the
    # launch-time summary (a `timeout` new attempt grows --time). The stub compares the estimate
    # with 9 h remaining: 2 x 04:00:00 (summary) fits, 2 x 06:00:00 (the new attempt) does not.
    # A malformed --time falls back to the summary — never to a free job. ---
    cat > "$STUB/quota.sh" <<'EOF'
#!/usr/bin/env bash
echo "$@" >> "$(dirname "$0")/quota_calls"
while [ $# -gt 0 ]; do [ "$1" = "--estimate-node-hours" ] && est="$2"; shift; done
v=$(awk -v e="$est" 'BEGIN { print (e > 9.0) ? "over" : "ok" }')
printf 'CLUSTER=meluxina\nQUOTA_APPLICABLE=1\nREMAINING_NODE_HOURS=9.0\nVERDICT=%s\n' "$v"
EOF
    mkq2() { python3 - "$1" "$2" <<'PY'
import sys, json
mp, sb = sys.argv[1], sys.argv[2]
e = lambda i: {"id": f"exp_{i:03d}", "batch": 2, "command": "x", "log": None, "err": None,
               "slurm_jobid": None, "slurm_array_jobid": None,
               "slurm_array_taskid": i, "submission_script_path": sb, "status": "pending", "attempts": []}
json.dump({"schema_version": 1, "cluster": "meluxina", "account": "q900100", "quota_override": False,
           "sbatch_template_summary": {"time": "04:00:00"}, "experiments": [e(0), e(1)]}, open(mp, "w"), indent=2)
PY
}
    JT_SB2="$TMP_DIR/jt/batch2__attempt2.sh"
    printf '#!/usr/bin/env bash\n#SBATCH --job-name=jt\n#SBATCH --array=0-1\n#SBATCH --time=06:00:00\necho hi\n' > "$JT_SB2"
    rm -f "$STUB/submit_calls" "$STUB/quota_calls"; MQT="$TMP_DIR/jtqtime.json"; mkq2 "$MQT" "$JT_SB2"; run_tick "$MQT"
    { echo "$out" | grep -q "^QUOTA=2 over=12.0>rem=9.0" && [ ! -f "$STUB/submit_calls" ] && [ "$(tf "$MQT" 'all(e["status"]=="pending" for e in E)')" = "True" ]; } && report PASS "jt: quota gate prices a new attempt at its own sbatch --time (2 x 6h > 9h -> over, no submit)" || report FAIL "jt: quota gate priced a grown --time at the launch summary" "$out / $(cat "$STUB/quota_calls" 2>/dev/null)"
    printf '#!/usr/bin/env bash\n#SBATCH --job-name=jt\n#SBATCH --array=0-1\n#SBATCH --time=banana\necho hi\n' > "$JT_SB2"
    rm -f "$STUB/submit_calls" "$STUB/quota_calls"; mkq2 "$MQT" "$JT_SB2"; run_tick "$MQT"
    { grep -q -- "--estimate-node-hours 8.0" "$STUB/quota_calls" 2>/dev/null && [ -f "$STUB/submit_calls" ] && [ "$(tf "$MQT" 'all(e["status"]=="queued" for e in E)')" = "True" ]; } && report PASS "jt: unparseable sbatch --time -> quota estimate falls back to the launch summary (2 x 4h)" || report FAIL "jt: unparseable sbatch --time mispriced" "$out / $(cat "$STUB/quota_calls" 2>/dev/null)"

    # --- jt12c-h: the quota command bills only walltime already consumed, so the gate adds to each
    # group's estimate what this pass already submitted and the unbilled part of what earlier
    # passes submitted. Same stub: `over` above 9 h remaining. mkqs <manifest> <spec>... builds one
    # single-task entry per spec `<hours>:<status>[:started|:ago<minutes>]`, each on its own sbatch;
    # `started` is a start long past, `ago<minutes>` one that many minutes before now (the tick
    # reads the real clock), and status `submit_timeout` is a crashed entry of that error type. ---
    mkqs() { python3 - "$TMP_DIR/jt" "$@" <<'PY'
import sys, json
from datetime import datetime, timedelta
d, mp, specs = sys.argv[1], sys.argv[2], sys.argv[3:]
E = []
for i, spec in enumerate(specs):
    hours, status, *started = spec.split(":")
    sb = f"{d}/qs{i}__attempt2.sh"
    open(sb, "w").write(f"#!/usr/bin/env bash\n#SBATCH --job-name=jt\n#SBATCH --time={int(hours):02d}:00:00\necho hi\n")
    live = status != "pending"
    start = "2026-05-30T09:05:00+02:00" if started else None
    if started and started[0].startswith("ago"):
        start = (datetime.now().astimezone() - timedelta(minutes=int(started[0][3:]))).replace(microsecond=0).isoformat()
    at = [{"slurm_jobid": str(800 + i), "slurm_array_jobid": None, "slurm_array_taskid": None, "status": status,
           "submitted": "2026-05-30T09:00:00+02:00", "started": start, "ended": None}] if live else []
    if status == "submit_timeout":
        status = "crashed"
        at = [{"status": status, "error_type": "submit_timeout", "submit_error": "sbatch timed out; submission state unknown",
               "submitted": "2026-05-30T09:00:00+02:00", "ended": "2026-05-30T09:00:00+02:00"}]
    E.append({"id": f"exp_{i:03d}", "batch": 2, "command": "x", "log": None, "err": None,
              "slurm_jobid": str(800 + i) if live else None, "slurm_array_jobid": None, "slurm_array_taskid": None,
              "submission_script_path": sb, "status": status, "attempts": at})
json.dump({"schema_version": 1, "cluster": "meluxina", "account": "q900100", "quota_override": False,
           "sbatch_template_summary": {"time": "04:00:00"}, "experiments": E}, open(mp, "w"), indent=2)
PY
}
    qests() { grep -o -- '--estimate-node-hours [0-9.]*' "$STUB/quota_calls" 2>/dev/null | cut -d' ' -f2 | tr '\n' ' '; }
    printf 'SBATCH_FILE=stub\nJOBID=900002\nARRAY_RANGE=\nSUBMITTED_AT=2026-05-30T10:00:00+02:00\nVERDICT=submitted\nSUBMIT_ERROR=\n' > "$STUB/submit_out.txt"
    # jt12c: 6 h + 6 h + 2 h pending in one pass -> the first submits, the second is over (12 > 9)
    # and stays pending, the third is checked against the same running total (8 <= 9) and submits.
    rm -f "$STUB/submit_calls" "$STUB/quota_calls"; MQS="$TMP_DIR/jtqsum.json"; mkqs "$MQS" 6:pending 6:pending 2:pending; run_tick "$MQS"
    { [ "$(qests)" = "6.0 12.0 8.0 " ] && echo "$out" | grep -q "^QUOTA=2 over=12.0>rem=9.0" && [ "$(tf "$MQS" '[e["status"] for e in E]')" = "['queued', 'pending', 'queued']" ] && [ "$(wc -l < "$STUB/submit_calls")" = "2" ]; } && report PASS "jt: quota gate sums one pass's groups (6h submits, +6h over and pending, +2h still fits)" || report FAIL "jt: quota gate checked each sbatch alone within one pass" "$out / $(qests) / $(tf "$MQS" '[e["status"] for e in E]')"
    # jt12d: a never-started queued entry from an earlier pass counts against a new group.
    rm -f "$STUB/submit_calls" "$STUB/quota_calls"; mkqs "$MQS" 6:queued 6:pending; run_tick "$MQS"
    { [ "$(qests)" = "12.0 " ] && echo "$out" | grep -q "^QUOTA=2 over=12.0>rem=9.0" && [ ! -f "$STUB/submit_calls" ] && [ "$(tf "$MQS" '[e["status"] for e in E]')" = "['queued', 'pending']" ]; } && report PASS "jt: quota gate adds a queued entry's cost from an earlier pass (6h queued + 6h new -> over)" || report FAIL "jt: quota gate ignored a queued entry" "$out / $(qests)"
    # jt12e: a running entry past its walltime is fully billed -> adds nothing; an entry back in the
    # queue after a start gets a full walltime again -> adds its whole cost (0 + 2 + 6 = 8 <= 9).
    rm -f "$STUB/submit_calls" "$STUB/quota_calls"; mkqs "$MQS" 6:running:started 2:queued:started 6:pending; run_tick "$MQS"
    { [ "$(qests)" = "8.0 " ] && [ -f "$STUB/submit_calls" ] && [ "$(tf "$MQS" '[e["status"] for e in E]')" = "['running', 'queued', 'queued']" ]; } && report PASS "jt: quota gate adds nothing for a running entry past its walltime, full cost for a started entry back in the queue (2h + 6h new -> submits)" || report FAIL "jt: quota gate mispriced a started entry" "$out / $(qests)"
    # jt12f/g: a running entry holds back its unspent walltime. 30 min into 6 h leaves ~5.5 h, so a
    # 6 h group that fits alone is over; 345 min in leaves ~0.25 h and the group submits.
    qin() { awk -v e="$(qests)" -v lo="$1" -v hi="$2" 'BEGIN { exit !(e + 0 > lo && e + 0 <= hi) }'; }
    rm -f "$STUB/submit_calls" "$STUB/quota_calls"; mkqs "$MQS" 6:running:ago30 6:pending; run_tick "$MQS"
    { qin 11.4 11.5 && echo "$out" | grep -q "^QUOTA=2 over=11\.[0-9]*>rem=9.0" && [ ! -f "$STUB/submit_calls" ] && [ "$(tf "$MQS" '[e["status"] for e in E]')" = "['running', 'pending']" ]; } && report PASS "jt: quota gate holds back a running entry's unspent walltime (30 min into 6h + 6h new -> over)" || report FAIL "jt: quota gate ignored a running entry's unspent walltime" "$out / $(qests)"
    rm -f "$STUB/submit_calls" "$STUB/quota_calls"; mkqs "$MQS" 6:running:ago345 6:pending; run_tick "$MQS"
    { qin 6.2 6.25 && [ -f "$STUB/submit_calls" ] && [ "$(tf "$MQS" '[e["status"] for e in E]')" = "['running', 'queued']" ]; } && report PASS "jt: quota gate holds back little for a running entry near its walltime (345 min into 6h + 6h new -> submits)" || report FAIL "jt: quota gate overpriced a nearly finished running entry" "$out / $(qests)"
    # jt12h: a submit_timeout entry from an earlier pass may be queued in SLURM -> full cost.
    rm -f "$STUB/submit_calls" "$STUB/quota_calls"; mkqs "$MQS" 6:submit_timeout 6:pending; run_tick "$MQS"
    { [ "$(qests)" = "12.0 " ] && echo "$out" | grep -q "^QUOTA=2 over=12.0>rem=9.0" && [ ! -f "$STUB/submit_calls" ] && [ "$(tf "$MQS" '[e["status"] for e in E]')" = "['crashed', 'pending']" ]; } && report PASS "jt: quota gate adds a submit_timeout entry's cost on a later pass (6h unknown + 6h new -> over)" || report FAIL "jt: quota gate ignored a submit_timeout entry" "$out / $(qests)"
    mk_quota_stub; def_quota; def_submit; rm -f "$STUB/submit_calls"

    # --- jt12i-j: a cluster that also caps GPU-hours (Discoverer). The tick passes the group's
    # GPU-hours (--time x the sbatch's --gres GPUs) plus the same hold-back as --estimate-gpu-hours;
    # when quota.sh answers `over` with the quota-unit estimate inside its remaining, the flag shows
    # the GPU-hour pair. gpuq <manifest>: 6 h queued + 6 h pending, 2 GPUs each -> 12 + 12 GPU-h. ---
    # gpuq <manifest> <sbatch index>...: only the named sbatch files get the GPU request.
    gpuq() { mkqs "$1" 6:queued 6:pending; shift; python3 - "$TMP_DIR/jt" "$@" <<'PY'
import sys
for i in sys.argv[2:]:
    p = f"{sys.argv[1]}/qs{i}__attempt2.sh"
    s = open(p).read().replace("#SBATCH --time", "#SBATCH --gres=gpu:h200:2\n#SBATCH --time")
    open(p, "w").write(s)
PY
}
    gests() { grep -o -- '--estimate-gpu-hours [0-9.]*' "$STUB/quota_calls" 2>/dev/null | cut -d' ' -f2 | tr '\n' ' '; }
    printf 'CLUSTER=meluxina\nQUOTA_APPLICABLE=1\nREMAINING_NODE_HOURS=900.0\nREMAINING_GPU_HOURS=20.0\nESTIMATED_GPU_HOURS=24.0\nOVER_BUDGET=1\nVERDICT=over\n' > "$STUB/quota_out.txt"
    rm -f "$STUB/submit_calls" "$STUB/quota_calls"; MQG="$TMP_DIR/jtqgpu.json"; gpuq "$MQG" 0 1; run_tick "$MQG"
    { [ "$(gests)" = "24.0 " ] && echo "$out" | grep -q "^QUOTA=2 over=24.0>rem=20.0GPU-h " && [ ! -f "$STUB/submit_calls" ] && [ "$(tf "$MQG" '[e["status"] for e in E]')" = "['queued', 'pending']" ]; } && report PASS "jt: quota gate passes GPU-hours with the queued hold-back (2 GPUs x (6h queued + 6h new) = 24) and flags the GPU-hour counter" || report FAIL "jt: GPU-hour quota gate" "$out / $(gests) / $(cat "$STUB/quota_calls" 2>/dev/null)"
    # jt12j: an sbatch with no GPU request -> the quota call carries no --estimate-gpu-hours, even
    # while a queued GPU job of the same sweep is held back.
    def_quota; rm -f "$STUB/submit_calls" "$STUB/quota_calls"; gpuq "$MQG" 0; run_tick "$MQG"
    { [ -f "$STUB/quota_calls" ] && ! grep -q -- "--estimate-gpu-hours" "$STUB/quota_calls"; } && report PASS "jt: CPU-only sbatch -> quota call unchanged (no --estimate-gpu-hours)" || report FAIL "jt: CPU-only quota call changed" "$(cat "$STUB/quota_calls" 2>/dev/null)"
    def_quota; def_submit; rm -f "$STUB/submit_calls"

    # --- jt12k: a summary --time or billing rate that is present but unparsable holds the groups
    # (NOTE=time_unparsable, entries stay pending, no quota call, no sbatch): never priced at zero, and
    # never the traceback that stopped the supervisor. JT_SBATCH has no --time, so the summary prices it. ---
    for bad in 'time=UNLIMITED' 'billing_units_per_task_hour=n/a'; do
        MTU="$TMP_DIR/jttime.json"; mk1 "$MTU" pending ""
        python3 - "$MTU" "$bad" <<'PY'
import sys, json
m = json.load(open(sys.argv[1])); k, v = sys.argv[2].split("=", 1); m["sbatch_template_summary"][k] = v
json.dump(m, open(sys.argv[1], "w"))
PY
        rm -f "$STUB/submit_calls" "$STUB/quota_calls"; run_tick "$MTU"
        { echo "$out" | grep -qx "NOTE=time_unparsable" && [ "$rc" = "0" ] && [ ! -f "$STUB/submit_calls" ] && [ ! -f "$STUB/quota_calls" ] && [ "$(tf "$MTU" 'e0["status"]')" = "pending" ]; } && report PASS "jt12k: unparsable summary $bad -> NOTE=time_unparsable, held pending" || report FAIL "jt12k: unparsable summary $bad" "$out (rc=$rc)"
    done

    # --- jt13: corrupt + missing cluster -> exit 4, byte-untouched ---
    printf '{bad json' > "$TMP_DIR/jtcorrupt.json"; CB="$(cat "$TMP_DIR/jtcorrupt.json")"
    run_tick "$TMP_DIR/jtcorrupt.json"
    { [ "$rc" = "4" ] && [ "$(cat "$TMP_DIR/jtcorrupt.json")" = "$CB" ]; } && report PASS "jt: corrupt manifest -> exit 4, untouched" || report FAIL "jt: corrupt" "rc=$rc"
    printf '{"experiments":[],"account":"x"}' > "$TMP_DIR/jtnocl.json"; NB="$(cat "$TMP_DIR/jtnocl.json")"
    run_tick "$TMP_DIR/jtnocl.json"
    { [ "$rc" = "4" ] && [ "$(cat "$TMP_DIR/jtnocl.json")" = "$NB" ]; } && report PASS "jt: missing cluster -> exit 4, untouched" || report FAIL "jt: missing cluster" "rc=$rc"

    # --- jt14: inspect.sh wedged -> active UNTOUCHED + NOTE=inspect_timeout, exit 0 (no false finalize) ---
    slow_stub inspect; M5="$TMP_DIR/jtit.json"; mk1 "$M5" queued "$LG"
    run_tick_to 1 "$M5"
    { echo "$out" | grep -q "^NOTE=inspect_timeout" && echo "$out" | grep -q "^TICK ok " && [ "$rc" = "0" ] && [ "$(tf "$M5" 'e0["status"]')" = "queued" ] && [ "$(tf "$M5" 'len(e0["attempts"])')" = "1" ]; } && report PASS "jt: inspect timeout -> untouched + NOTE, exit 0" || report FAIL "jt: inspect timeout" "$out (rc=$rc, status=$(tf "$M5" 'e0["status"]'))"
    mk_inspect_stub

    # --- jt15: quota.sh wedged -> skip submit + NOTE=quota_timeout, stays pending, exit 0 (no double-submit) ---
    slow_stub quota; rm -f "$STUB/submit_calls"; M6="$TMP_DIR/jtqt.json"; mk1 "$M6" pending ""
    run_tick_to 1 "$M6"
    { echo "$out" | grep -q "^NOTE=quota_timeout" && [ "$rc" = "0" ] && [ ! -f "$STUB/submit_calls" ] && [ "$(tf "$M6" 'e0["status"]')" = "pending" ]; } && report PASS "jt: quota timeout -> skip submit + NOTE, stays pending" || report FAIL "jt: quota timeout" "$out (rc=$rc, submit=$([ -f "$STUB/submit_calls" ] && echo yes || echo no))"
    mk_quota_stub

    # --- jt15b: a quota check that did not answer holds the group like a wedged one (a NOTE, entries
    # stay pending, no sbatch); quota_override submits through it. The no-quota cluster (VERDICT=ok,
    # QUOTA_APPLICABLE=0) is the control: it submits either way. The stub's exit code comes from quota_rc. ---
    cat > "$STUB/quota.sh" <<'EOF'
#!/usr/bin/env bash
cat "$(dirname "$0")/quota_out.txt"
exit "$(cat "$(dirname "$0")/quota_rc")"
EOF
    # qg <label> <quota exit code> <expected NOTE, or - for a submit> <quota output (printf %b)>
    qg() {
        local ov MG="$TMP_DIR/jtqg.json"
        printf '%b' "$4" > "$STUB/quota_out.txt"; echo "$2" > "$STUB/quota_rc"
        for ov in 0 1; do
            mk1 "$MG" pending ""
            [ "$ov" = 0 ] || python3 -c 'import sys, json; p = sys.argv[1]; m = json.load(open(p)); m["quota_override"] = True; json.dump(m, open(p, "w"))' "$MG"
            rm -f "$STUB/submit_calls"; run_tick "$MG"
            if [ "$ov" = 0 ] && [ "$3" != "-" ]; then
                { echo "$out" | grep -qx "NOTE=$3" && [ "$rc" = "0" ] && [ ! -f "$STUB/submit_calls" ] && [ "$(tf "$MG" 'e0["status"]')" = "pending" ]; } && report PASS "jt15b: quota $1 -> NOTE=$3, held pending, no sbatch" || report FAIL "jt15b: quota $1 not held" "$out (rc=$rc, submit=$([ -f "$STUB/submit_calls" ] && echo yes || echo no))"
            else
                { [ -f "$STUB/submit_calls" ] && [ "$(tf "$MG" 'e0["status"]')" = "queued" ] && ! echo "$out" | grep -q '^NOTE='; } && report PASS "jt15b: quota $1, quota_override=$ov -> submits" || report FAIL "jt15b: quota $1, quota_override=$ov did not submit" "$out (rc=$rc)"
            fi
        done
    }
    qg "empty output" 0 quota_error ''
    qg "non-zero exit" 1 quota_error 'CLUSTER=meluxina\nQUOTA_APPLICABLE=1\nVERDICT=ok\n'
    qg "VERDICT=unknown" 0 quota_unknown 'CLUSTER=meluxina\nQUOTA_APPLICABLE=1\nOVER_BUDGET=unknown\nNOTE=quota parse failed\nSUBMIT_CAP=\nSUBMIT_LIVE=\nSUBMIT_SLOTS=\nVERDICT=unknown\n'
    qg "VERDICT=unsupported" 0 quota_unknown 'CLUSTER=meluxina\nVERDICT=unsupported\nNOTE=no cluster YAML found\n'
    qg "no quota command (control)" 0 - 'CLUSTER=caldera\nQUOTA_APPLICABLE=0\nOVER_BUDGET=0\nNOTE=cluster has no node-hour quota\nSUBMIT_CAP=\nSUBMIT_LIVE=\nSUBMIT_SLOTS=\nVERDICT=ok\n'
    # quota_override skips the quota verdict, not the submit cap: a declared cap with no live count still parks
    printf 'CLUSTER=meluxina\nQUOTA_APPLICABLE=1\nSUBMIT_CAP=8\nSUBMIT_LIVE=\nSUBMIT_SLOTS=\nVERDICT=unknown\n' > "$STUB/quota_out.txt"; echo 0 > "$STUB/quota_rc"
    MG="$TMP_DIR/jtqg.json"; mk1 "$MG" pending ""
    python3 -c 'import sys, json; p = sys.argv[1]; m = json.load(open(p)); m["quota_override"] = True; json.dump(m, open(p, "w"))' "$MG"
    rm -f "$STUB/submit_calls"; run_tick "$MG"
    { echo "$out" | grep -q '^SUBMITCAP=1 reason=slots_unknown' && [ ! -f "$STUB/submit_calls" ]; } && report PASS "jt15b: quota_override with VERDICT=unknown still obeys the submit cap" || report FAIL "jt15b: override bypassed the submit cap" "$out"
    mk_quota_stub; def_quota; rm -f "$STUB/quota_rc" "$STUB/submit_calls"

    # --- jt16: sbatch wedged -> crashed/submit_timeout + CRASHED flag, exit 10 (never a blind resubmit) ---
    slow_stub submit; rm -f "$STUB/submit_calls"; M7="$TMP_DIR/jtst.json"; mk1 "$M7" pending ""
    run_tick_to 1 "$M7"
    { echo "$out" | grep -q "^CRASHED=exp_001 .*reason=submit_timeout" && [ "$rc" = "10" ] && [ "$(tf "$M7" 'e0["status"]')" = "crashed" ]; } && report PASS "jt: submit timeout -> crashed/submit_timeout, exit 10" || report FAIL "jt: submit timeout" "$out (rc=$rc, status=$(tf "$M7" 'e0["status"]'))"
    mk_submit_stub

    # --- jt17: FAILED + tyro/argparse marker -> reason=tyro (mechanical CLI typo, not over-escalated) ---
    mk1 "$M1" queued "$LG"; printf 'Unrecognized options: --lr-rate\n' > "$LG"; blk1 failed FAILED 60 ""; run_tick "$M1"
    echo "$out" | grep -q "^CRASHED=exp_001 .*reason=tyro" && report PASS "jt: failed + tyro marker -> reason=tyro" || report FAIL "jt: tyro reason" "$out"

    # --- jt18: single-task retry (post-reset) severs the stale array linkage; the entry must be
    # tracked and finalized from ITS OWN jobid, never the dead <old_array>_<taskid> sacct row ---
    M8="$TMP_DIR/jtretry.json"; mk1 "$M8" pending "$LG"
    printf 'SBATCH_FILE=stub\nJOBID=900777\nARRAY_RANGE=\nSUBMITTED_AT=2026-05-30T11:00:00+02:00\nVERDICT=submitted\nSUBMIT_ERROR=\n' > "$STUB/submit_out.txt"
    : > "$STUB/inspect_out.txt"; run_tick "$M8"
    { [ "$(tf "$M8" 'e0["slurm_jobid"]')" = "900777" ] && [ "$(tf "$M8" 'e0["slurm_array_jobid"] is None')" = "True" ]; } && report PASS "jt: single-task resubmit clears stale array jobid" || report FAIL "jt: stale array linkage survives resubmit" "$(tf "$M8" '(e0["slurm_jobid"], e0["slurm_array_jobid"])')"
    printf 'JOBID=900777\nARRAY_TASKID=\nSTATE=COMPLETED\nEXIT_CODE=0:0\nELAPSED=\nELAPSED_S=50\nSUBMIT=\nSTART=2026-05-30T11:00:10+02:00\nEND=2026-05-30T11:01:00+02:00\nREASON=\nNODE=gpu01\nVERDICT_900777=completed\n----\nVERDICT=ok\n' > "$STUB/inspect_out.txt"
    run_tick "$M8"
    { echo "$out" | grep -q "^TICK done .*completed=1" && [ "$(tf "$M8" 'fromiso(e0["finished"]) == fromiso("2026-05-30T11:01:00+02:00")')" = "True" ]; } && report PASS "jt: retry finalized from its own sacct row" || report FAIL "jt: retry finalized from wrong row" "$out / $(tf "$M8" '(e0["status"], e0.get("finished"))')"
    def_submit

    # --- jt18b: an --array sbatch under an entry with no taskid can only yield the bare array
    # jobid, which inspect.sh (sacct <id>_<task> rows) never matches — the entry would sit queued
    # forever. Both writers of that shape must refuse it: the tick before sbatch, the helper at reset. ---
    JT_ARR="$TMP_DIR/jt/arr__attempt2.sh"; printf '#!/usr/bin/env bash\n#SBATCH --job-name=jt\n#SBATCH --array=1-4%%4\necho hi\n' > "$JT_ARR"
    JT_SOLO="$TMP_DIR/jt/solo__attempt2.sh"; printf '#!/usr/bin/env bash\n#SBATCH --job-name=jt\necho hi\n' > "$JT_SOLO"
    # notask <manifest> <status> <sbatch> : mk1's entry with slurm_array_taskid cleared and no ids/attempts
    notask() { mk1 "$1" "$2" ""; python3 - "$1" "$3" <<'PY'
import sys, json
mp, sb = sys.argv[1], sys.argv[2]
m = json.load(open(mp)); e = m["experiments"][0]
e["slurm_array_taskid"] = None; e["slurm_jobid"] = None; e["slurm_array_jobid"] = None
e["submission_script_path"] = sb; e["attempts"] = []
json.dump(m, open(mp, "w"), indent=2)
PY
}
    MA1="$TMP_DIR/jtarrsolo.json"; notask "$MA1" pending "$JT_ARR"
    rm -f "$STUB/submit_calls"; : > "$STUB/inspect_out.txt"
    run_tick "$MA1"
    { echo "$out" | grep -q "^CRASHED=exp_001 .*reason=submit_failed" && echo "$out" | grep -q 'submit_error=".*one entry per task' && [ "$rc" = "10" ] && [ "$(tf "$MA1" 'e0["status"]')" = "crashed" ] && [ ! -f "$STUB/submit_calls" ]; } && report PASS "jt: array sbatch on a single-task entry -> submit_failed backstop, sbatch never called" || report FAIL "jt: array sbatch on a single-task entry submitted anyway" "$out (rc=$rc, submit=$([ -f "$STUB/submit_calls" ] && echo yes || echo no))"

    MA2="$TMP_DIR/jtarrreset.json"; notask "$MA2" crashed "$JT_SOLO"
    HOUT="$(python3 "$SCRIPT_DIR/manifest_helper.py" reset --manifest "$MA2" --id exp_001 --sbatch "$JT_ARR" --error-type timeout --fix x || true)"
    { echo "$HOUT" | grep -q "RESULT=refused" && echo "$HOUT" | grep -q "^REASON=array_sbatch_for_single_task_entry$" && [ "$(tf "$MA2" 'e0["submission_script_path"]')" = "$JT_SOLO" ] && [ "$(tf "$MA2" 'e0["status"]')" = "crashed" ]; } && report PASS "jt: helper reset refuses an array sbatch for a single-task entry" || report FAIL "jt: helper reset landed an array sbatch on a single-task entry" "$HOUT / $(tf "$MA2" '(e0["status"], e0["submission_script_path"])')"
    HOUT="$(python3 "$SCRIPT_DIR/manifest_helper.py" reset --manifest "$MA2" --id exp_001 --sbatch "$JT_SOLO" --error-type timeout --fix x || true)"
    { echo "$HOUT" | grep -q "RESULT=reset" && [ "$(tf "$MA2" 'e0["status"]')" = "pending" ]; } && report PASS "jt: helper reset still lands a non-array sbatch on the same entry" || report FAIL "jt: helper reset refused a non-array sbatch" "$HOUT"

    # --- jt18c: a queued entry with no job id (hand edit, `adopt --jobid ""`) is flagged CONTRADICTORY,
    # as the submit path flags a missing id, instead of sitting queued forever ---
    MEJ="$TMP_DIR/jtnojid.json"; notask "$MEJ" queued "$JT_SOLO"
    run_tick "$MEJ"
    { echo "$out" | grep -q '^CONTRADICTORY=exp_001 jobid= check="queued/running entry has no slurm job id"$' && [ "$rc" = "10" ] && [ "$(tf "$MEJ" 'e0["status"]')" = "queued" ]; } && report PASS "jt18c: queued entry with an empty job id -> CONTRADICTORY, not inspected" || report FAIL "jt18c: empty job id" "$out (rc=$rc)"

    # --- jt19: PARTIAL array resubmit must override --array to ONLY the pending taskids — the
    # shared sbatch file's own range would re-run every finished task untracked (and the quota
    # estimate, len(pending) x hours, would under-check the real submission by the same factor) ---
    M9="$TMP_DIR/jtpartial.json"; mkarray "$M9"
    python3 - "$M9" <<'PY'
import sys, json
m = json.load(open(sys.argv[1]))
for e in m["experiments"]:
    if e["slurm_array_taskid"] != 2:
        e["status"] = "completed"
m["launched_at"] = "2026-05-29T09:00:00+02:00"
json.dump(m, open(sys.argv[1], "w"))
PY
    printf 'SBATCH_FILE=stub\nJOBID=900555\nARRAY_RANGE=2\nSUBMITTED_AT=2026-05-30T12:00:00+02:00\nVERDICT=submitted\nSUBMIT_ERROR=\n' > "$STUB/submit_out.txt"
    rm -f "$STUB/submit_calls"; : > "$STUB/inspect_out.txt"
    run_tick "$M9"
    grep -q -- "--array-spec 2%4" "$STUB/submit_calls" 2>/dev/null && report PASS "jt: partial resubmit overrides --array to the pending taskid only" || report FAIL "jt: partial resubmit re-runs the whole array" "call: $(cat "$STUB/submit_calls" 2>/dev/null)"
    { [ "$(tf "$M9" '[e["status"] for e in E].count("completed")')" = "3" ] && [ "$(tf "$M9" 'E[2]["slurm_array_jobid"]')" = "900555" ] && [ "$(tf "$M9" 'E[2]["slurm_array_taskid"]')" = "2" ]; } && report PASS "jt: only the pending entry re-linked (new array jobid, kept taskid)" || report FAIL "jt: partial relink wrong" "$(tf "$M9" '[(e["status"], e.get("slurm_array_jobid"), e["slurm_array_taskid"]) for e in E]')"
    [ "$(tf "$M9" 'm["launched_at"]')" = "2026-05-29T09:00:00+02:00" ] && report PASS "jt: a later submission keeps launched_at" || report FAIL "jt: launched_at overwritten" "$(tf "$M9" 'm["launched_at"]')"
    def_submit

    # --- jt20: adopt by plain jobid severs the stale array linkage (jt18's bug, helper-side) and
    # the adopted entry finalizes from ITS OWN sacct row ---
    M10="$TMP_DIR/jtadopt.json"; mk1 "$M10" crashed "$LG"
    HOUT="$(python3 "$SCRIPT_DIR/manifest_helper.py" adopt --manifest "$M10" --id exp_001 --jobid 900888 || true)"
    { echo "$HOUT" | grep -q "RESULT=adopted" && [ "$(tf "$M10" 'e0["slurm_array_jobid"] is None')" = "True" ]; } && report PASS "jt: adopt severs stale array linkage" || report FAIL "jt: adopt keeps stale array linkage" "$HOUT / $(tf "$M10" '(e0["slurm_jobid"], e0["slurm_array_jobid"])')"
    printf 'JOBID=900888\nARRAY_TASKID=\nSTATE=COMPLETED\nEXIT_CODE=0:0\nELAPSED=\nELAPSED_S=70\nSUBMIT=\nSTART=2026-05-30T13:00:10+02:00\nEND=2026-05-30T13:01:20+02:00\nREASON=\nNODE=gpu02\nVERDICT_900888=completed\n----\nVERDICT=ok\n' > "$STUB/inspect_out.txt"
    run_tick "$M10"
    { echo "$out" | grep -q "^TICK done .*completed=1" && [ "$(tf "$M10" 'fromiso(e0["finished"]) == fromiso("2026-05-30T13:01:20+02:00")')" = "True" ]; } && report PASS "jt: adopted entry finalized from its own sacct row" || report FAIL "jt: adopted entry tracked via the dead array row" "$out / $(tf "$M10" '(e0["status"], e0.get("finished"))')"
    : > "$STUB/inspect_out.txt"

    # --- jt21: SLURM reads a 2-part --time as MM:SS, not HH:MM — the quota estimate must agree
    # ("30:00" = 0.5h; reading it as 30h inflates the Meluxina gate 60x and wrongly withholds) ---
    MQ3="$TMP_DIR/jtmmss.json"; mk1 "$MQ3" pending ""
    python3 - "$MQ3" <<'PY'
import sys, json
m = json.load(open(sys.argv[1])); m["sbatch_template_summary"]["time"] = "30:00"
json.dump(m, open(sys.argv[1], "w"))
PY
    rm -f "$STUB/quota_calls"; run_tick "$MQ3"
    grep -q -- "--estimate-node-hours 0.5" "$STUB/quota_calls" 2>/dev/null && report PASS "jt: 2-part --time read as MM:SS (30:00 -> 0.5h) in the quota estimate" || report FAIL "jt: 2-part --time misread as HH:MM" "$(cat "$STUB/quota_calls" 2>/dev/null)"
    def_submit

    # --- jt22-27: per-user SUBMIT cap (cluster YAML max_submit_jobs, delivered by quota.sh as
    # SUBMIT_CAP/LIVE/SLOTS) and the two submit-mode flags. A capped tick may submit at most
    # cap-live tasks per pass; the remainder must stay pending for a later tick, silently. ---
    # cap_quota <cap> <live> <slots> : quota stub output carrying the three submit-cap keys
    cap_quota() { printf 'CLUSTER=caldera\nQUOTA_APPLICABLE=0\nOVER_BUDGET=0\nSUBMIT_CAP=%s\nSUBMIT_LIVE=%s\nSUBMIT_SLOTS=%s\nVERDICT=ok\n' "$1" "$2" "$3" > "$STUB/quota_out.txt"; }

    # jt22: cap 8, 6 live -> 2 slots -> the two lowest taskids submit, the other two stay pending
    MC1="$TMP_DIR/jtcap.json"; mkarray "$MC1"; cap_quota 8 6 2; rm -f "$STUB/submit_calls"; : > "$STUB/inspect_out.txt"
    run_tick "$MC1"
    { echo "$out" | grep -q "^TICK ok .*pending=2 queued=2" && [ "$rc" = "0" ] && ! echo "$out" | grep -q "^SUBMITCAP="; } && report PASS "jt22: submit cap slices the wave (queued=2 pending=2, no flag)" || report FAIL "jt22: cap slice" "$out (rc=$rc)"
    grep -q -- "--array-spec 0,1%4" "$STUB/submit_calls" 2>/dev/null && report PASS "jt22: capped wave submits only the first slots taskids" || report FAIL "jt22: capped wave submitted the wrong taskids" "call: $(cat "$STUB/submit_calls" 2>/dev/null)"

    # jt23: cap full (slots=0) -> nothing submitted, no flag. This is the normal capped steady
    # state for hours, so it must stay silent — the only signal is pending=N.
    MC2="$TMP_DIR/jtcap0.json"; mkarray "$MC2"; cap_quota 8 8 0; rm -f "$STUB/submit_calls"
    run_tick "$MC2"
    { echo "$out" | grep -q "^TICK ok .*pending=4 queued=0" && [ "$rc" = "0" ] && [ ! -f "$STUB/submit_calls" ]; } && report PASS "jt23: slots=0 -> no submit, silent, exit 0" || report FAIL "jt23: cap full" "$out (rc=$rc)"

    # jt24: cap declared but the live count failed -> park, never submit blind
    MC3="$TMP_DIR/jtcapu.json"; mkarray "$MC3"; cap_quota 8 "" ""; rm -f "$STUB/submit_calls"
    run_tick "$MC3"
    { echo "$out" | grep -q '^SUBMITCAP=1 reason=slots_unknown cap=8 live= err="' && [ "$rc" = "10" ] && [ ! -f "$STUB/submit_calls" ] && [ "$(tf "$MC3" 'all(e["status"]=="pending" for e in E)')" = "True" ]; } && report PASS "jt24: cap set + live count failed -> SUBMITCAP slots_unknown, no submit, exit 10" || report FAIL "jt24: slots_unknown" "$out (rc=$rc)"

    # jt25: SLURM rejects the submit with its own cap reason -> entries stay pending with NO
    # attempt record (an attempt would inflate attempt=<n> and the verbatim retry budgets)
    MC4="$TMP_DIR/jtcapl.json"; mkarray "$MC4"; cap_quota 8 4 4; rm -f "$STUB/submit_calls"
    printf 'SBATCH_FILE=stub\nJOBID=\nARRAY_RANGE=\nSUBMITTED_AT=\nVERDICT=submit_failed\nSUBMIT_ERROR=QOSMaxSubmitJobPerUserLimit\n' > "$STUB/submit_out.txt"
    run_tick "$MC4"
    { echo "$out" | grep -q '^SUBMITCAP=1 reason=submit_limit cap=8 live=4 err="QOSMaxSubmitJobPerUserLimit"' && [ "$rc" = "10" ] && [ "$(tf "$MC4" 'all(e["status"]=="pending" for e in E)')" = "True" ] && [ "$(tf "$MC4" 'sum(len(e["attempts"]) for e in E)')" = "0" ]; } && report PASS "jt25: submit-limit rejection -> pending kept, no attempt, SUBMITCAP submit_limit" || report FAIL "jt25: submit_limit" "$out (rc=$rc, attempts=$(tf "$MC4" 'sum(len(e["attempts"]) for e in E)'))"
    # any OTHER submit failure under the same cap still crashes the group (unchanged path)
    printf 'SBATCH_FILE=stub\nJOBID=\nARRAY_RANGE=\nSUBMITTED_AT=\nVERDICT=submit_failed\nSUBMIT_ERROR=Invalid account banana\n' > "$STUB/submit_out.txt"
    run_tick "$MC4"
    { echo "$out" | grep -q "^CRASHED=exp_000 .*reason=submit_failed" && [ "$rc" = "10" ]; } && report PASS "jt25: non-cap submit failure under a cap still crashes" || report FAIL "jt25: non-cap submit failure swallowed by the cap branch" "$out"
    def_submit; def_quota

    # jt26: --no-submit runs pass 1 only (the peek, and the post-halt casualty pull that a
    # capped sweep's pending>0 would otherwise block)
    MC5="$TMP_DIR/jtnosub.json"; mkarray "$MC5"; rm -f "$STUB/submit_calls"
    run_tick_args "$MC5" --no-submit
    { echo "$out" | grep -q "^TICK ok .*pending=4 queued=0" && [ "$rc" = "0" ] && [ ! -f "$STUB/submit_calls" ] && [ "$(tf "$MC5" 'sum(len(e["attempts"]) for e in E)')" = "0" ]; } && report PASS "jt26: --no-submit -> pass 1 only, nothing submitted, pending untouched" || report FAIL "jt26: --no-submit" "$out (rc=$rc)"

    # jt27: --cancel-pending closes never-submitted entries instead of spending the slots that
    # `stop --cancel`'s scancel just freed on the next wave
    MC6="$TMP_DIR/jtcancelp.json"; mkarray "$MC6"; rm -f "$STUB/submit_calls"
    run_tick_args "$MC6" --cancel-pending
    { echo "$out" | grep -q "^TICK done .*cancelled=4" && [ "$rc" = "0" ] && [ ! -f "$STUB/submit_calls" ]; } && report PASS "jt27: --cancel-pending -> all cancelled, nothing submitted, TICK done" || report FAIL "jt27: --cancel-pending" "$out (rc=$rc)"
    [ "$(tf "$MC6" 'all(e["attempts"][-1]["error_type"] == "cancelled_before_submit" for e in E)')" = "True" ] && report PASS "jt27: cancelled entries carry the cancelled_before_submit attempt" || report FAIL "jt27: missing cancelled_before_submit attempt" "$(tf "$MC6" '[e["attempts"] for e in E]')"

    # --- jt28: sacct emits NAIVE local stamps; submitted/last_iteration_at and every iso_now()
    # fallback are offset-aware, so a naive END must not flip the format of finished/ended ---
    MTZ="$TMP_DIR/jtnaive.json"; mk1 "$MTZ" running "$LG"; blk1 completed COMPLETED 70 2026-05-30T13:01:20
    run_tick "$MTZ"
    { [ "$(tf "$MTZ" 'e0["finished"].startswith("2026-05-30T13:01:20") and len(e0["finished"]) > 19')" = "True" ] && [ "$(tf "$MTZ" 'e0["attempts"][-1]["ended"] == e0["finished"]')" = "True" ]; } && report PASS "jt28: naive sacct END normalized to an offset-aware finished/ended" || report FAIL "jt28: naive sacct END left naive" "$(tf "$MTZ" '(e0.get("finished"), e0["attempts"][-1].get("ended"))')"
    : > "$STUB/inspect_out.txt"

    # --- jt29: sacct spells a user cancel `CANCELLED by <uid>`, which the bare `%%+*` strip missed:
    # the state fell through to `unknown` and the entry froze `running` forever. ---
    is_terminal_state "CANCELLED by 21026" && report PASS "jt29: is_terminal_state 'CANCELLED by <uid>' -> terminal" || report FAIL "jt29: 'CANCELLED by <uid>' not terminal" "is_terminal_state returned 1"
    [ "$(slurm_state_to_verdict "CANCELLED by 21026")" = "cancelled" ] && report PASS "jt29: slurm_state_to_verdict 'CANCELLED by <uid>' -> cancelled" || report FAIL "jt29: 'CANCELLED by <uid>' verdict" "$(slurm_state_to_verdict "CANCELLED by 21026")"
    [ "$(slurm_state_to_verdict "CANCELLED+")" = "cancelled" ] && report PASS "jt29: 'CANCELLED+' still -> cancelled" || report FAIL "jt29: '+' form regressed" "$(slurm_state_to_verdict "CANCELLED+")"
    is_terminal_state "RUNNING" && report FAIL "jt29: RUNNING must not be terminal" "is_terminal_state returned 0" || report PASS "jt29: RUNNING still non-terminal"

    # --- jt30: cancel.sh --manifest finalizes the elements that were PENDING at scancel time.
    # They never get a sacct row, so no later tick can close them; RUNNING ids are left to sacct.
    # The fake squeue lists the user's jobs (one of them another sweep's) and, as SLURM does, errors
    # on a -j list that holds a purged id: 899_0 below is one, and must not cost 900_1 its close. ---
    CB="$TMP_DIR/cb"; mkdir -p "$CB"
    cat > "$CB/squeue" <<'EOF'
#!/usr/bin/env bash
echo "$@" >> "$(dirname "$0")/squeue_calls"
case " $* " in *" -j "*899_0*) echo "slurm_load_jobs error: Invalid job id specified" >&2; exit 1 ;; esac
printf '900_1|PENDING\n900_2|RUNNING\n777|PENDING\n'
EOF
    cat > "$CB/scancel" <<'EOF'
#!/usr/bin/env bash
echo "$@" >> "$(dirname "$0")/scancel_calls"
exit 0
EOF
    chmod +x "$CB/squeue" "$CB/scancel"
    # mkcancel <path> : two queued array elements 900_1 / 900_2, each with one OPEN attempt
    mkcancel() { python3 - "$1" <<'PY'
import sys, json, os
mp = sys.argv[1]
e = lambda t: {"id": "exp_%03d" % t, "batch": 1, "command": "x", "log": None, "err": None,
               "slurm_jobid": "900", "slurm_array_jobid": "900", "slurm_array_taskid": t,
               "submission_script_path": "x.sh", "status": "queued",
               "attempts": [{"slurm_jobid": "900", "slurm_array_jobid": "900", "slurm_array_taskid": t,
                             "status": "queued", "started": None, "ended": None}]}
json.dump({"schema_version": 1, "project_root": os.path.dirname(os.path.abspath(mp)),
           "cluster": "caldera", "account": "cald-general",
           "sbatch_template_summary": {"time": "04:00:00"}, "experiments": [e(1), e(2)]},
          open(mp, "w"), indent=2)
PY
}
    CM="$TMP_DIR/cancelm.json"; mkcancel "$CM"
    cout=$(PATH="$CB:$PATH" bash "$SCRIPT_DIR/cancel.sh" --manifest "$CM" --jobid 900_1 --jobid 900_2 --jobid 899_0) && crc=0 || crc=$?
    { echo "$cout" | grep -q '^CANCELLED=900_1,900_2,899_0$' && echo "$cout" | grep -q '^FINALIZED=900_1$' && echo "$cout" | grep -q '^VERDICT=ok$' && [ "$crc" = "0" ]; } && report PASS "jt30: cancel.sh --manifest -> all scancel'd, the PENDING one FINALIZED despite a purged id in the list" || report FAIL "jt30: cancel.sh --manifest keys" "$cout (rc=$crc)"
    { [ "$(tf "$CM" 'e0["status"]')" = "cancelled" ] && [ "$(tf "$CM" 'e0["attempts"][-1]["error_type"]')" = "cancelled_before_start" ] && [ "$(tf "$CM" 'e0["attempts"][-1]["state_at_close"]')" = "CANCELLED" ]; } && report PASS "jt30: pending element closed with the cancelled_before_start attempt" || report FAIL "jt30: pending element not closed" "$(tf "$CM" '(e0["status"], e0["attempts"][-1])')"
    [ "$(tf "$CM" 'E[1]["status"]')" = "queued" ] && report PASS "jt30: the RUNNING element is left to sacct (still queued)" || report FAIL "jt30: RUNNING element finalized locally" "$(tf "$CM" 'E[1]["status"]')"

    # no --manifest: today's behavior exactly, plus an empty FINALIZED= line
    CM2="$TMP_DIR/cancelm2.json"; mkcancel "$CM2"
    cout=$(PATH="$CB:$PATH" bash "$SCRIPT_DIR/cancel.sh" --jobid 900_1 --jobid 900_2) && crc=0 || crc=$?
    { echo "$cout" | grep -q '^CANCELLED=900_1,900_2$' && echo "$cout" | grep -q '^FINALIZED=$' && [ "$(tf "$CM2" 'all(e["status"] == "queued" for e in E)')" = "True" ]; } && report PASS "jt30: without --manifest nothing is finalized, FINALIZED= empty" || report FAIL "jt30: no-manifest path touched the manifest" "$cout / $(tf "$CM2" '[e["status"] for e in E]')"

    # the helper's own guards: a non-queued entry is refused, an unknown jobid is an error
    hout=$(python3 "$SCRIPT_DIR/manifest_helper.py" cancel --manifest "$CM" --jobid 900_1) && hrc=0 || hrc=$?
    { echo "$hout" | grep -q '^RESULT=refused$' && [ "$hrc" = "0" ]; } && report PASS "jt30: manifest_helper cancel on an already-cancelled element -> refused" || report FAIL "jt30: helper refused" "$hout (rc=$hrc)"
    hout=$(python3 "$SCRIPT_DIR/manifest_helper.py" cancel --manifest "$CM" --jobid 777_9) && hrc=0 || hrc=$?
    { echo "$hout" | grep -q '^RESULT=error$' && [ "$hrc" = "0" ]; } && report PASS "jt30: manifest_helper cancel on an unknown jobid -> error" || report FAIL "jt30: helper unknown jobid" "$hout (rc=$hrc)"

    # --- jt31: an entry reset onto a single-task sbatch keeps its pre-assigned
    # slurm_array_taskid while slurm_tick.py clears slurm_array_jobid; the tick tracks it as the
    # plain jobid, so match_by_jobid must key the plain form on the ABSENT array jobid, not on a
    # null taskid — else `cancel --jobid <plain>` came back "no experiment with jobid". ---
    # mkreset <path> : one queued entry, plain jobid 777001, taskid 2 left over, no array jobid
    mkreset() { python3 - "$1" <<'PY'
import sys, json, os
mp = sys.argv[1]
e = {"id": "exp_000", "batch": 1, "command": "x", "log": None, "err": None,
     "slurm_jobid": "777001", "slurm_array_jobid": None, "slurm_array_taskid": 2,
     "submission_script_path": "x.sh", "status": "queued",
     "attempts": [{"slurm_jobid": "777001", "slurm_array_jobid": None, "slurm_array_taskid": 2,
                   "status": "queued", "started": None, "ended": None}]}
json.dump({"schema_version": 1, "project_root": os.path.dirname(os.path.abspath(mp)),
           "cluster": "caldera", "account": "cald-general",
           "sbatch_template_summary": {"time": "04:00:00"}, "experiments": [e]},
          open(mp, "w"), indent=2)
PY
}
    CM3="$TMP_DIR/cancelreset.json"; mkreset "$CM3"
    hout=$(python3 "$SCRIPT_DIR/manifest_helper.py" cancel --manifest "$CM3" --jobid 777001) && hrc=0 || hrc=$?
    { echo "$hout" | grep -q '^RESULT=ok$' && [ "$hrc" = "0" ] && [ "$(tf "$CM3" 'e0["status"]')" = "cancelled" ]; } && report PASS "jt31: plain jobid matches a reset entry that kept its stale taskid -> cancelled" || report FAIL "jt31: reset entry not matched by its plain jobid" "$hout (rc=$hrc, status=$(tf "$CM3" 'e0["status"]'))"

    # the other half of the same key: a BARE array jobid must still match no array element
    CM4="$TMP_DIR/cancelbare.json"; mkcancel "$CM4"
    hout=$(python3 "$SCRIPT_DIR/manifest_helper.py" cancel --manifest "$CM4" --jobid 900) && hrc=0 || hrc=$?
    { echo "$hout" | grep -q '^RESULT=error$' && [ "$hrc" = "0" ] && [ "$(tf "$CM4" 'all(e["status"] == "queued" for e in E)')" = "True" ]; } && report PASS "jt31: bare array jobid still matches nothing (array elements keep slurm_array_jobid)" || report FAIL "jt31: bare array jobid matched an element" "$hout (rc=$hrc, $(tf "$CM4" '[e["status"] for e in E]'))"

    # --- jt32-38: preemptible (resumable) sweeps. The converged invariant: no path leaves SLURM
    # holding a job for an entry the tick no longer watches, or submits a second job for it. ---
    JP="$TMP_DIR/jp"; mkdir -p "$JP/proj/.git"
    JP_HASH="0123456789abcdef0123456789abcdef01234567"
    printf '%s\n' "$JP_HASH" > "$JP/proj/.git/HEAD"  # detached HEAD == git_hash: no DRIFT
    JP_SB="$JP/batch1__attempt1.sh"
    printf '#!/usr/bin/env bash\n#SBATCH --job-name=jp\n#SBATCH --array=0-1%%2\n#SBATCH --requeue\n#SBATCH --open-mode=append\n#SBATCH --output=%s/%%x_%%A_%%a.out\necho hi\n' "$JP" > "$JP_SB"
    JP_SOLO="$JP/exp_000__attempt2.sh"
    printf '#!/usr/bin/env bash\n#SBATCH --job-name=jp\n#SBATCH --requeue\n#SBATCH --open-mode=append\n#SBATCH --output=%s/%%x_%%j.out\necho hi\n' "$JP" > "$JP_SOLO"
    # mkpre <path> <preemptible 1|0> <experiments JSON> : defaults fill id/batch/taskid/sbatch/command
    mkpre() { python3 - "$1" "$2" "$3" "$JP/proj" "$JP_SB" "$JP_HASH" <<'PY'
import sys, json
mp, pre, spec, root, sb, gh = sys.argv[1:7]
E = json.loads(spec)
for i, e in enumerate(E):
    for k, v in (("id", "exp_%03d" % i), ("batch", 1), ("log", None), ("err", None), ("slurm_array_taskid", i),
                 ("submission_script_path", sb), ("attempts", []), ("command", "x --resume_checkpoint_minutes 30")):
        e.setdefault(k, v)
m = {"schema_version": 1, "project_root": root, "git_hash": gh, "cluster": "caldera", "account": "cald-general",
     "sbatch_template_summary": {"time": "04:00:00"}, "experiments": E}
if pre == "1":
    m["preemptible"] = True
json.dump(m, open(mp, "w"), indent=2)
PY
}
    # The helper asks squeue before it escalates or fails a queued/running entry: a stub on PATH answers
    # with the ids in squeue_out.txt, or fails when squeue_rc holds a non-zero code.
    mkdir -p "$STUB/bin"
    cat > "$STUB/bin/squeue" <<'SQUEUE_STUB'
#!/usr/bin/env bash
echo "$@" >> "$(dirname "$0")/../squeue_calls"
cat "$(dirname "$0")/../squeue_out.txt" 2>/dev/null
exit "$(cat "$(dirname "$0")/../squeue_rc" 2>/dev/null || echo 0)"
SQUEUE_STUB
    chmod +x "$STUB/bin/squeue"
    squeue_lists() { printf '%s\n' "$@" > "$STUB/squeue_out.txt"; echo 0 > "$STUB/squeue_rc"; }
    squeue_lists
    helper() { hout=$(PATH="$STUB/bin:$PATH" python3 "$SCRIPT_DIR/manifest_helper.py" "$@") && hrc=0 || hrc=$?; }
    LIVE_Q='{"status": "queued", "slurm_jobid": "900001", "slurm_array_jobid": "900001", "attempts": [{"slurm_jobid": "900001", "slurm_array_jobid": "900001", "slurm_array_taskid": 0, "status": "queued", "started": "2026-09-28T10:00:00+02:00", "ended": null, "restarts": %s}]}'

    # jt32: escalate/fail/reset refuse a requeued (started / restarts>0) queued entry — SLURM still holds it.
    MP="$JP/live.json"; mkpre "$MP" 1 "[$(printf "$LIVE_Q" 1)]"
    for verb in escalate fail; do
        helper "$verb" --manifest "$MP" --id exp_000 --note x
        { echo "$hout" | grep -q '^REASON=live_slurm_job$' && echo "$hout" | grep -q '^RESULT=refused$' && [ "$(tf "$MP" 'e0["status"]')" = "queued" ]; } && report PASS "jt32: preemptible $verb refuses a requeued queued entry (live_slurm_job)" || report FAIL "jt32: $verb on a live preemptible entry" "$hout / $(tf "$MP" 'e0["status"]')"
    done
    helper reset --manifest "$MP" --id exp_000 --sbatch "$JP_SOLO" --error-type x --fix x
    { echo "$hout" | grep -q '^REASON=live_slurm_job$' && [ "$(tf "$MP" 'e0["submission_script_path"]')" = "$JP_SB" ]; } && report PASS "jt32: preemptible reset refuses a live entry (live_slurm_job)" || report FAIL "jt32: reset on a live preemptible entry" "$hout"
    # started alone (restarts 0) is enough
    MP="$JP/live2.json"; mkpre "$MP" 1 "[$(printf "$LIVE_Q" 0)]"
    helper escalate --manifest "$MP" --id exp_000
    echo "$hout" | grep -q '^REASON=live_slurm_job$' && report PASS "jt32: started alone -> live_slurm_job" || report FAIL "jt32: started alone" "$hout"
    # cancelled-before-start (no started, no restarts): still editable, so Bulk re-point works
    MP="$JP/cbs.json"; mkpre "$MP" 1 '[{"status": "queued", "slurm_jobid": "900001", "slurm_array_jobid": "900001", "attempts": [{"slurm_jobid": "900001", "slurm_array_jobid": "900001", "slurm_array_taskid": 0, "status": "queued", "started": null, "ended": null}]}]'
    helper escalate --manifest "$MP" --id exp_000 --note re-point
    { echo "$hout" | grep -q '^RESULT=ok$' && [ "$(tf "$MP" 'e0["status"]')" = "escalated" ]; } && report PASS "jt32: never-started queued entry -> escalate allowed (bulk re-point)" || report FAIL "jt32: cancelled-before-start refused" "$hout"
    # a non-preemptible sweep has no started/restarts rule: with the job gone from squeue the edit lands
    MP="$JP/nonpre.json"; mkpre "$MP" 0 "[$(printf "$LIVE_Q" 1)]"
    helper escalate --manifest "$MP" --id exp_000
    echo "$hout" | grep -q '^RESULT=ok$' && report PASS "jt32: non-preemptible escalate, job gone from squeue -> ok" || report FAIL "jt32: non-preemptible escalate refused" "$hout"

    # jt32b: in every sweep escalate/fail refuse a queued/running entry while squeue lists its job
    # (a later reset would submit a second one); squeue without an answer refuses too.
    NEVER_Q='{"status": "queued", "slurm_jobid": "900001", "slurm_array_jobid": "900001", "attempts": [{"slurm_jobid": "900001", "slurm_array_jobid": "900001", "slurm_array_taskid": 0, "status": "queued", "started": null, "ended": null}]}'
    for pre in 0 1; do
        MP="$JP/listed$pre.json"; mkpre "$MP" "$pre" "[$NEVER_Q]"
        squeue_lists 900001_0 900001_1 777
        for verb in escalate fail; do
            helper "$verb" --manifest "$MP" --id exp_000 --note x
            { echo "$hout" | grep -q '^REASON=live_slurm_job$' && echo "$hout" | grep -q '^JOBID=900001_0$' && echo "$hout" | grep -q '^RESULT=refused$' && [ "$(tf "$MP" 'e0["status"]')" = "queued" ]; } && report PASS "jt32b: $verb refuses a queued entry squeue still lists (preemptible=$pre)" || report FAIL "jt32b: $verb on a listed job (preemptible=$pre)" "$hout / $(tf "$MP" 'e0["status"]')"
        done
        squeue_lists 900001_1 777   # another element of the array and a foreign job: ours is gone
        helper escalate --manifest "$MP" --id exp_000 --note re-point
        { echo "$hout" | grep -q '^RESULT=ok$' && [ "$(tf "$MP" 'e0["status"]')" = "escalated" ]; } && report PASS "jt32b: job gone from squeue -> escalate lands (preemptible=$pre)" || report FAIL "jt32b: escalate of a gone job (preemptible=$pre)" "$hout"
    done
    MP="$JP/sqfail.json"; mkpre "$MP" 0 "[$NEVER_Q]"
    squeue_lists; echo 1 > "$STUB/squeue_rc"
    helper escalate --manifest "$MP" --id exp_000
    { echo "$hout" | grep -q '^REASON=squeue_failed$' && echo "$hout" | grep -q '^RESULT=refused$' && [ "$(tf "$MP" 'e0["status"]')" = "queued" ]; } && report PASS "jt32b: squeue fails -> refused (squeue_failed), entry untouched" || report FAIL "jt32b: squeue failure" "$hout"
    # a crashed entry needs no squeue read (the supervisor escalates those every pass)
    MP="$JP/crashedq.json"; mkpre "$MP" 0 '[{"status": "crashed", "slurm_jobid": "900001", "attempts": [{"slurm_jobid": "900001", "status": "crashed"}]}]'
    : > "$STUB/squeue_calls"
    helper escalate --manifest "$MP" --id exp_000
    { echo "$hout" | grep -q '^RESULT=ok$' && [ ! -s "$STUB/squeue_calls" ]; } && report PASS "jt32b: a crashed entry escalates without a squeue read" || report FAIL "jt32b: crashed entry" "$hout / $(cat "$STUB/squeue_calls")"
    squeue_lists

    # jt33: a preemptible command needs --resume_checkpoint_minutes >= 0, either spelling (tick + reset);
    # 0 (= save at every eval) is valid, a missing flag or a negative / non-numeric value is refused
    MP="$JP/flag.json"; mkpre "$MP" 1 '[{"status": "pending", "command": "x --resume_checkpoint_minutes 0"}, {"status": "pending", "command": "x --resume-checkpoint-minutes -5"}, {"status": "pending", "command": "x --seed 0"}]'
    rm -f "$STUB/submit_calls"; def_submit; run_tick "$MP"
    { echo "$out" | grep -q '^CRASHED=exp_001 .*reason=submit_failed .*submit_error=".*lacks --resume_checkpoint_minutes' && echo "$out" | grep -q '^CRASHED=exp_002 .*reason=submit_failed' && [ "$(tf "$MP" 'E[0]["status"]')" = "queued" ] && grep -q -- "--array-spec 0%2" "$STUB/submit_calls" 2>/dev/null && ! echo "$out" | grep -q '^DRIFT='; } && report PASS "jt33: tick submits the value-0 entry alone, crashes the negative-value and flagless ones" || report FAIL "jt33: tick resume-flag check" "$out / call: $(cat "$STUB/submit_calls" 2>/dev/null)"
    MP="$JP/flagreset.json"; mkpre "$MP" 1 '[{"status": "crashed", "command": "x --seed 0"}, {"status": "crashed", "command": "x --resume-checkpoint-minutes=15"}, {"status": "crashed", "command": "x --resume_checkpoint_minutes=0"}, {"status": "crashed", "command": "x --resume_checkpoint_minutes -1"}, {"status": "crashed", "command": "x --resume-checkpoint-minutes --seed 0"}]'
    for eid in exp_000 exp_003 exp_004; do
        helper reset --manifest "$MP" --id "$eid" --sbatch "$JP_SOLO" --error-type x --fix x
        { echo "$hout" | grep -q '^REASON=resume_flag_missing$' && [ "$(tf "$MP" "[e for e in E if e['id'] == '$eid'][0]['status']")" = "crashed" ]; } && report PASS "jt33: reset refuses a preemptible $eid (missing / negative / valueless flag)" || report FAIL "jt33: reset resume-flag check ($eid)" "$hout"
    done
    for eid in exp_001 exp_002; do
        helper reset --manifest "$MP" --id "$eid" --sbatch "$JP_SOLO" --error-type x --fix x
        echo "$hout" | grep -q '^RESULT=reset$' && report PASS "jt33: reset accepts $eid (=15 dashes, =0 underscores)" || report FAIL "jt33: reset refused a flagged command ($eid)" "$hout"
    done

    # jt34: the entry's restarts is the SUM over attempts (a reset starts a new job id at 0)
    MP="$JP/restarts.json"; mkpre "$MP" 1 '[{"status": "running", "slurm_jobid": "900001", "slurm_array_jobid": "900001", "restarts": 2, "attempts": [{"slurm_jobid": "800001", "status": "crashed", "ended": "2026-09-28T09:00:00+02:00", "restarts": 2}, {"slurm_jobid": "900001", "slurm_array_jobid": "900001", "slurm_array_taskid": 0, "status": "running", "started": "2026-09-28T10:00:00+02:00", "ended": null}]}]'
    printf 'JOBID=900001_0\nSTATE=PENDING\nREASON=BeginTime\nNODE=\nRESTARTS=1\nVERDICT_900001_0=queued\n----\nVERDICT=ok\n' > "$STUB/inspect_out.txt"
    run_tick_args "$MP" --no-submit
    { [ "$(tf "$MP" 'e0["restarts"]')" = "3" ] && [ "$(tf "$MP" 'e0["attempts"][-1]["restarts"]')" = "1" ] && [ "$(tf "$MP" 'e0["status"]')" = "queued" ]; } && report PASS "jt34: requeue -> attempt restarts 1, entry restarts 2+1=3" || report FAIL "jt34: restarts sum" "$(tf "$MP" '(e0["status"], e0.get("restarts"), e0["attempts"][-1].get("restarts"))')"

    # jt35: a crash records the node it died on and the all-segment runtime
    MP="$JP/crashnode.json"; mk1 "$MP" running ""
    python3 - "$MP" <<'PY'
import sys, json
m = json.load(open(sys.argv[1])); m["experiments"][0]["node"] = "gpu01"; json.dump(m, open(sys.argv[1], "w"))
PY
    printf 'JOBID=900001_0\nSTATE=NODE_FAIL\nEXIT_CODE=0:0\nELAPSED_S=60\nELAPSED_TOTAL_S=600\nEND=2026-09-28T11:00:00\nNODE=gpu07\nRESTARTS=2\nVERDICT_900001_0=node_failed\n----\nVERDICT=ok\n' > "$STUB/inspect_out.txt"
    run_tick "$MP"
    { [ "$(tf "$MP" 'e0["node"]')" = "gpu07" ] && [ "$(tf "$MP" 'e0["runtime_total_min"]')" = "10.0" ] && [ "$(tf "$MP" 'e0["runtime_min"]')" = "1.0" ]; } && report PASS "jt35: crash branch refreshes node (gpu07) + runtime_total_min from ELAPSED_TOTAL_S" || report FAIL "jt35: crash node / runtime_total_min" "$(tf "$MP" '(e0.get("node"), e0.get("runtime_total_min"), e0.get("runtime_min"))')"

    # jt36: held states stay watched: REQUEUE_HOLD/REQUEUE_FED -> queued (reason kept), SPECIAL_EXIT parks
    { [ "$(slurm_state_to_verdict REQUEUE_HOLD)" = "queued" ] && [ "$(slurm_state_to_verdict REQUEUE_FED)" = "queued" ] && [ "$(slurm_state_to_verdict SPECIAL_EXIT)" = "contradictory" ]; } && report PASS "jt36: REQUEUE_HOLD/REQUEUE_FED -> queued, SPECIAL_EXIT -> contradictory" || report FAIL "jt36: held-state verdicts" "$(slurm_state_to_verdict REQUEUE_HOLD) $(slurm_state_to_verdict REQUEUE_FED) $(slurm_state_to_verdict SPECIAL_EXIT)"
    MP="$JP/held.json"; mk1 "$MP" running ""
    printf 'JOBID=900001_0\nSTATE=REQUEUE_HOLD\nREASON=JobHeldAdmin\nNODE=\nRESTARTS=5\nVERDICT_900001_0=queued\n----\nVERDICT=ok\n' > "$STUB/inspect_out.txt"
    run_tick_args "$MP" --no-submit
    { [ "$(tf "$MP" 'e0["status"]')" = "queued" ] && [ "$(tf "$MP" 'e0["queue_reason"]')" = "JobHeldAdmin" ] && [ "$rc" = "0" ]; } && report PASS "jt36: REQUEUE_HOLD running entry -> queued, queue_reason kept, no flag" || report FAIL "jt36: held entry" "$out / $(tf "$MP" '(e0["status"], e0.get("queue_reason"))')"
    : > "$STUB/inspect_out.txt"

    # jt37: inspect.sh itself — a requeued job's sacct -D rows: newest wins, Elapsed summed, RESTARTS counted
    IB="$TMP_DIR/ib"; mkdir -p "$IB"
    cat > "$IB/squeue" <<'EOF'
#!/usr/bin/env bash
cat "$(dirname "$0")/squeue_out" 2>/dev/null
exit 0
EOF
    cat > "$IB/sacct" <<'EOF'
#!/usr/bin/env bash
printf '900_1|PREEMPTED|0:15|00:10:00|2026-09-28T08:00:00|2026-09-28T08:01:00|2026-09-28T08:11:00|gpu01\n'
printf '900_1|COMPLETED|0:0|01:00:00|2026-09-28T09:00:00|2026-09-28T09:01:00|2026-09-28T10:01:00|gpu02\n'
printf '900_2|PREEMPTED|0:15|00:05:00|2026-09-28T08:00:00|2026-09-28T08:01:00|2026-09-28T08:06:00|gpu01\n'
EOF
    chmod +x "$IB/squeue" "$IB/sacct"
    printf '900_2|REQUEUE_HOLD|JobHeldAdmin|(null)\n' > "$IB/squeue_out"
    iout=$(PATH="$IB:$PATH" bash "$SCRIPT_DIR/inspect.sh" --jobid 900_1 --jobid 900_2) && irc=0 || irc=$?
    b1=$(echo "$iout" | awk '/^JOBID=900_1$/,/^----$/')
    b2=$(echo "$iout" | awk '/^JOBID=900_2$/,/^----$/')
    { echo "$b1" | grep -q '^VERDICT_900_1=completed$' && echo "$b1" | grep -q '^ELAPSED_S=3600$' && echo "$b1" | grep -q '^ELAPSED_TOTAL_S=4200$' && echo "$b1" | grep -q '^RESTARTS=1$' && echo "$b1" | grep -q '^NODE=gpu02$'; } && report PASS "jt37: inspect.sh -D rows -> newest row's verdict, ELAPSED_TOTAL_S summed (4200), RESTARTS=1" || report FAIL "jt37: inspect.sh requeued rows" "$b1 (rc=$irc)"
    { echo "$b2" | grep -q '^VERDICT_900_2=queued$' && echo "$b2" | grep -q '^REASON=JobHeldAdmin$'; } && report PASS "jt37: inspect.sh REQUEUE_HOLD in squeue over a PREEMPTED row -> queued, reason kept" || report FAIL "jt37: inspect.sh held job" "$b2 (rc=$irc)"

    # jt38: inspect.sh — a live squeue row beats a TERMINAL non-requeue sacct row (SLURM still holds
    # the job, so nothing may finalize it); once squeue drops the job, sacct's terminal row finalizes
    IB2="$TMP_DIR/ib2"; mkdir -p "$IB2"
    cp "$IB/squeue" "$IB2/squeue"
    cat > "$IB2/sacct" <<'EOF'
#!/usr/bin/env bash
cat "$(dirname "$0")/sacct_out" 2>/dev/null
exit 0
EOF
    chmod +x "$IB2/squeue" "$IB2/sacct"
    printf '910_0|FAILED|1:0|00:10:00|2026-09-28T08:00:00|2026-09-28T08:01:00|2026-09-28T08:11:00|gpu01\n910_1|FAILED|3:0|00:10:00|2026-09-28T08:00:00|2026-09-28T08:01:00|2026-09-28T08:11:00|gpu01\n910_2|COMPLETED|0:0|01:00:00|2026-09-28T08:00:00|2026-09-28T08:01:00|2026-09-28T09:01:00|gpu03\n910_3|FAILED|1:0|00:10:00|2026-09-28T08:00:00|2026-09-28T08:01:00|2026-09-28T08:11:00|gpu01\n' > "$IB2/sacct_out"
    printf '910_0|REQUEUE_HOLD|JobHeldAdmin|(null)\n910_1|SPECIAL_EXIT|JobHeldAdmin|(null)\n910_2|COMPLETING|None|gpu03\n' > "$IB2/squeue_out"
    iout=$(PATH="$IB2:$PATH" bash "$SCRIPT_DIR/inspect.sh" --jobid 910_0 --jobid 910_1 --jobid 910_2 --jobid 910_3) && irc=0 || irc=$?
    { echo "$iout" | grep -q '^VERDICT_910_0=queued$' && echo "$iout" | grep -q '^VERDICT_910_1=contradictory$' && echo "$iout" | grep -q '^VERDICT_910_2=running$' && echo "$iout" | grep -q '^VERDICT_910_3=failed$' && echo "$iout" | grep -q '^VERDICT=ok$'; } && report PASS "jt38: inspect.sh squeue over FAILED/COMPLETED: REQUEUE_HOLD -> queued, SPECIAL_EXIT -> contradictory, COMPLETING -> running; dropped from squeue -> failed" || report FAIL "jt38: inspect.sh live squeue vs terminal sacct" "$iout (rc=$irc)"

    # jt39: inspect.sh — a wrapped job-id counter: sacct -j -D also returns other users' old jobs with the same
    # id. The stub returns two such rows unless both -u and -S are passed.
    IB3="$TMP_DIR/ib3"; mkdir -p "$IB3"
    cp "$IB/squeue" "$IB3/squeue"
    : > "$IB3/squeue_out"
    cat > "$IB3/sacct" <<'EOF'
#!/usr/bin/env bash
echo "$*" > "$(dirname "$0")/sacct_args"
case " $* " in
    *" -u "*" -S "*|*" -S "*" -u "*) ;;
    *) printf '1000001|COMPLETED|0:0|00:54:20|2022-10-21T05:34:33|2022-10-21T05:35:01|2022-10-21T06:29:21|oldnode\n'
       printf '1000001|COMPLETED|0:0|04:52:45|2025-01-05T06:30:42|2025-01-05T06:31:02|2025-01-05T11:23:47|smallnode\n' ;;
esac
printf '1000001|COMPLETED|0:0|04:03:28|2026-10-23T16:25:03|2026-10-23T16:25:31|2026-10-23T20:28:59|bignode\n'
EOF
    chmod +x "$IB3/squeue" "$IB3/sacct"
    iout=$(PATH="$IB3:$PATH" bash "$SCRIPT_DIR/inspect.sh" --jobid 1000001) && irc=0 || irc=$?
    { echo "$iout" | grep -q '^VERDICT_1000001=completed$' && echo "$iout" | grep -q '^RESTARTS=0$' && echo "$iout" | grep -q '^ELAPSED_TOTAL_S=14608$' && grep -q -- "-u $(id -un) -S 20" "$IB3/sacct_args"; } && report PASS "jt39: inspect.sh bounds sacct by user and start time: a wrapped id reads RESTARTS=0, ELAPSED_TOTAL_S of this job only" || report FAIL "jt39: inspect.sh wrapped job id" "$iout / args: $(cat "$IB3/sacct_args" 2>/dev/null) (rc=$irc)"

    # jt40: inspect.sh reads squeue with -r (one row per array task) and %N. The fake squeue prints
    # like SLURM: without -r a pending array folds into one compact row (a :4 step the old range
    # parser could not read), and %R puts a pending job's reason where the node list goes.
    IB4="$TMP_DIR/ib4"; mkdir -p "$IB4"
    cat > "$IB4/squeue" <<'EOF'
#!/usr/bin/env bash
case " $* " in *%R*) last="(Priority)" ;; *) last="" ;; esac
case " $* " in
    *" -r "*) for t in 0 4 8; do printf '920_%s|PENDING|Priority|%s\n' "$t" "$last"; done ;;
    *) printf '920_[0-12:4]|PENDING|Priority|%s\n' "$last" ;;
esac
EOF
    cat > "$IB4/sacct" <<'EOF'
#!/usr/bin/env bash
printf '920_4|PENDING|0:0|00:00:00|2026-09-28T08:00:00|Unknown|Unknown|None assigned\n'
printf '920_8|COMPLETED|0:0|00:10:00|2026-09-28T08:00:00|2026-09-28T08:01:00|2026-09-28T08:11:00|gpu01\n'
EOF
    chmod +x "$IB4/squeue" "$IB4/sacct"
    iout=$(PATH="$IB4:$PATH" bash "$SCRIPT_DIR/inspect.sh" --jobid 920_4 --jobid 920_8) && irc=0 || irc=$?
    b1=$(echo "$iout" | awk '/^JOBID=920_4$/,/^----$/')
    b2=$(echo "$iout" | awk '/^JOBID=920_8$/,/^----$/')
    { echo "$b1" | grep -q '^VERDICT_920_4=queued$' && echo "$b1" | grep -q '^REASON=Priority$' && echo "$b1" | grep -q '^NODE=None assigned$'; } && report PASS "jt40: inspect.sh -r + %N: a pending task of a stepped array -> queued, reason kept, node not the reason" || report FAIL "jt40: inspect.sh pending array task" "$b1 (rc=$irc)"
    { echo "$b2" | grep -q '^VERDICT_920_8=contradictory$' && echo "$b2" | grep -q '^STATE=PENDING$' && echo "$b2" | grep -q '^SQ_STATE=PENDING$' && echo "$b2" | grep -q '^SA_STATE=COMPLETED$'; } && report PASS "jt40: inspect.sh emits SQ_STATE and SA_STATE beside STATE" || report FAIL "jt40: inspect.sh state keys" "$b2 (rc=$irc)"

    # jt41: #SBATCH directives are read from the header only, without inline comments, as sbatch reads
    # them: a comment naming --requeue is no requeue, and a `#SBATCH --array` in the job body (here a
    # heredoc) is no array. Both the tick and the helper's reset must accept this single-task file.
    JT_HDR="$TMP_DIR/jt/hdr__attempt2.sh"
    printf '#!/usr/bin/env bash\n#SBATCH --job-name=jt\n#SBATCH --no-requeue   # never --requeue here\n\necho hi\ncat > sub.sh <<EOF\n#SBATCH --array=0-99\nEOF\n' > "$JT_HDR"
    MH="$TMP_DIR/jthdr.json"; notask "$MH" pending "$JT_HDR"
    printf 'SBATCH_FILE=stub\nJOBID=900999\nARRAY_RANGE=\nSUBMITTED_AT=2026-05-30T11:00:00+02:00\nVERDICT=submitted\nSUBMIT_ERROR=\n' > "$STUB/submit_out.txt"
    rm -f "$STUB/submit_calls"; : > "$STUB/inspect_out.txt"; run_tick "$MH"
    { [ "$(tf "$MH" 'e0["status"]')" = "queued" ] && [ -f "$STUB/submit_calls" ] && ! grep -q -- "--array-spec" "$STUB/submit_calls"; } && report PASS "jt41: tick reads header directives only (inline comment, body #SBATCH ignored) -> submits" || report FAIL "jt41: tick read a comment or the body as a directive" "$out"
    def_submit
    MH2="$TMP_DIR/jthdr2.json"; notask "$MH2" crashed "$JT_SOLO"
    HOUT="$(python3 "$SCRIPT_DIR/manifest_helper.py" reset --manifest "$MH2" --id exp_001 --sbatch "$JT_HDR" --error-type x --fix x || true)"
    echo "$HOUT" | grep -q "^RESULT=reset$" && report PASS "jt41: helper reset reads header directives only -> lands the same file" || report FAIL "jt41: helper reset read a comment or the body as a directive" "$HOUT"

    # --- quota.sh itself: the three SUBMIT_* keys (real script, temp cluster YAML, fake squeue).
    # cluster_yaml_get needs pyyaml, without which the check cannot run at all. ---
    if ! python3 -c "import yaml" >/dev/null 2>&1; then
        echo "SKIP quota.sh submit-cap cases — python3 has no yaml module (cluster_yaml_get unusable)"
    else
        QS="$TMP_DIR/qs"; mkdir -p "$QS/scripts" "$QS/resources/clusters" "$QS/bin"
        cp "$SCRIPT_DIR/quota.sh" "$SCRIPT_DIR/dry_run.sh" "$SCRIPT_DIR/submit.sh" "$SCRIPT_DIR/lib.sh" "$QS/scripts/"
        # Both fixtures are written inline: the block asserts no cluster-specific value, and a copy
        # of a shipped YAML would tie it to whichever single cluster file push happens to deliver.
        printf 'name: captest\nquota_command: null\nmax_submit_jobs: 3\n' > "$QS/resources/clusters/captest.yaml"
        printf 'name: uncapped\nquota_command: null\nmax_submit_jobs: null\n' > "$QS/resources/clusters/uncapped.yaml"
        # Fake squeue: one line per live task. The count is per-case ($QS/bin/squeue_lines),
        # defaulting to the 2 the quota cases below expect; squeue_fail makes it exit non-zero.
        cat > "$QS/bin/squeue" <<'EOF'
#!/usr/bin/env bash
D="$(dirname "$0")"
echo "$@" >> "$D/squeue_calls"
[ -f "$D/squeue_fail" ] && exit 1
N=2
[ -f "$D/squeue_lines" ] && N="$(cat "$D/squeue_lines")"
I=0
while [ "$I" -lt "$N" ]; do printf '900001_%s R\n' "$I"; I=$((I+1)); done
EOF
        chmod +x "$QS/bin/squeue"
        # Fake sbatch: records its argv (so a case can assert which --array was tested) and
        # accepts everything, so VERDICT=valid isolates the clamp from real SLURM policy.
        cat > "$QS/bin/sbatch" <<'EOF'
#!/usr/bin/env bash
echo "$@" >> "$(dirname "$0")/sbatch_calls"
if [ -f "$(dirname "$0")/sbatch_reject" ]; then cat "$(dirname "$0")/sbatch_reject" >&2; exit 1; fi
exit 0
EOF
        chmod +x "$QS/bin/sbatch"
        qs_run() { out=$(PATH="$QS/bin:$PATH" bash "$QS/scripts/quota.sh" "$@") && rc=0 || rc=$?; }
        # jd_run <dry_run.sh argv...> ; jd_file <path> [array-spec] ; qs_lines <n live tasks>
        jd_run() { out=$(PATH="$QS/bin:$PATH" bash "$QS/scripts/dry_run.sh" "$@") && rc=0 || rc=$?; }
        jd_file() {
            printf '#!/bin/bash\n#SBATCH --job-name=jd\n#SBATCH --time=00:01:00\n' > "$1"
            if [ -n "${2:-}" ]; then printf '#SBATCH --array=%s\n' "$2" >> "$1"; fi
            printf 'echo ok\n' >> "$1"
        }
        qs_lines() { printf '%s\n' "$1" > "$QS/bin/squeue_lines"; }
        jd_reset() { rm -f "$QS/bin/squeue_calls" "$QS/bin/sbatch_calls" "$QS/bin/squeue_fail"; }

        rm -f "$QS/bin/squeue_calls" "$QS/bin/squeue_fail"; qs_run --cluster captest
        { echo "$out" | grep -q '^SUBMIT_CAP=3$' && echo "$out" | grep -q '^SUBMIT_LIVE=2$' && echo "$out" | grep -q '^SUBMIT_SLOTS=1$' && echo "$out" | grep -q '^VERDICT=ok$' && [ "$rc" = "0" ]; } && report PASS "quota: max_submit_jobs -> CAP/LIVE/SLOTS counted from squeue -r" || report FAIL "quota: submit-cap keys" "$out (rc=$rc)"

        : > "$QS/bin/squeue_fail"; qs_run --cluster captest
        { echo "$out" | grep -q '^SUBMIT_CAP=3$' && echo "$out" | grep -q '^SUBMIT_LIVE=$' && echo "$out" | grep -q '^SUBMIT_SLOTS=$' && echo "$out" | grep -q '^VERDICT=ok$' && [ "$rc" = "0" ]; } && report PASS "quota: failing squeue -> LIVE/SLOTS blank, full block still printed, exit 0" || report FAIL "quota: squeue failure must not kill the block" "$out (rc=$rc)"
        rm -f "$QS/bin/squeue_fail"

        rm -f "$QS/bin/squeue_calls"; qs_run --cluster uncapped
        { echo "$out" | grep -q '^SUBMIT_CAP=$' && echo "$out" | grep -q '^SUBMIT_LIVE=$' && echo "$out" | grep -q '^SUBMIT_SLOTS=$'; } && report PASS "quota: uncapped cluster emits all three keys blank" || report FAIL "quota: uncapped keys" "$out"
        [ ! -f "$QS/bin/squeue_calls" ] && report PASS "quota: uncapped cluster runs ZERO extra cluster commands" || report FAIL "quota: uncapped cluster ran squeue" "$(cat "$QS/bin/squeue_calls" 2>/dev/null)"

        # --- qsr1-3: a `<site>_sreport_billing` parser with no wrapper of its own goes to the generic
        # sreport parser: marker <SITE>_SREPORT_OK, grant under allocation_<quota_unit>.<account>, and
        # the YAML named in the reason text. The fake quota command prints sreport rows (account row,
        # then a per-user row that must not be counted) and, unless sreport_nomarker exists, the marker.
        cat > "$QS/bin/fake-sreport-borealis" <<'EOF'
#!/usr/bin/env bash
printf 'synth-dev-2026a01-042||12.5\nsynth-dev-2026a01-042|user1|12.5\n'
[ -f "$(dirname "$0")/sreport_nomarker" ] || echo BOREALIS_SREPORT_OK
EOF
        chmod +x "$QS/bin/fake-sreport-borealis"
        printf 'name: borealis\nquota_command: fake-sreport-borealis\nquota_parser: borealis_sreport_billing\nquota_unit: gpu-hours\nmax_submit_jobs: null\nallocation_gpu_hours:\n  synth-dev-2026a01-042: 100\nbilling:\n  core_hours_per_unit: 2\n' > "$QS/resources/clusters/borealis.yaml"
        qs_run --cluster borealis --account synth-dev-2026a01-042 --estimate-node-hours 10
        { echo "$out" | grep -q '^USED_NODE_HOURS=25.0$' && echo "$out" | grep -q '^REMAINING_NODE_HOURS=75.0$' && echo "$out" | grep -q '^QUOTA_UNIT=gpu-hours$' && echo "$out" | grep -q '^NOTE=estimated 10 <= remaining 75.0 gpu-hours$' && echo "$out" | grep -q '^VERDICT=ok$' && [ "$rc" = "0" ]; } && report PASS "qsr1: borealis_sreport_billing -> generic sreport parser (12.5 billing-h x 2 = 25 used of 100)" || report FAIL "qsr1: generic sreport parser" "$out (rc=$rc)"
        : > "$QS/bin/sreport_nomarker"; qs_run --cluster borealis --account synth-dev-2026a01-042
        rm -f "$QS/bin/sreport_nomarker"
        { echo "$out" | grep -q '^VERDICT=unknown$' && echo "$out" | grep -q 'no BOREALIS_SREPORT_OK marker'; } && report PASS "qsr2: marker derived from the parser name; its absence -> VERDICT=unknown" || report FAIL "qsr2: derived marker" "$out"
        qs_run --cluster borealis --account synth-dev-2026a01-999
        { echo "$out" | grep -q '^VERDICT=unknown$' && echo "$out" | grep -q 'fill borealis.yaml allocation_gpu_hours.synth-dev-2026a01-999'; } && report PASS "qsr3: grant key derived from quota_unit; a missing grant names the YAML key to fill" || report FAIL "qsr3: derived grant key" "$out"
        # qsr4: the estimate reaches python as an argument, never as source text; anything that is not a
        # finite number reads `over`, like the GPU-hour estimate.
        for est in nan abc "0') and 0 or print('INJECTED') or float('0"; do
            qs_run --cluster borealis --account synth-dev-2026a01-042 --estimate-node-hours "$est"
            { echo "$out" | grep -q '^VERDICT=over$' && ! echo "$out" | grep -qx INJECTED && [ "$rc" = "0" ]; } && report PASS "qsr4: estimate '$est' -> VERDICT=over, never run as code" || report FAIL "qsr4: estimate '$est'" "$out (rc=$rc)"
        done

        # --- qsm1-3: a quota check that cannot be read still prints a full block with VERDICT=unknown and
        # the reason in NOTE (before, the reason text was `.`-sourced as shell code, or a parser traceback
        # killed the script, and the tick saw an empty block). melutest runs the Meluxina parser on what
        # fake-myquota prints from $QS/bin/myquota_out. ---
        printf '#!/usr/bin/env bash\ncat "$(dirname "$0")/myquota_out"\n' > "$QS/bin/fake-myquota"; chmod +x "$QS/bin/fake-myquota"
        printf 'name: melutest\nquota_command: fake-myquota\nquota_parser: meluxina_myquota\nmax_submit_jobs: null\n' > "$QS/resources/clusters/melutest.yaml"
        printf 'Too many requests, retry later\n' > "$QS/bin/myquota_out"
        qs_run --cluster melutest --account q900100 --estimate-node-hours 4
        { echo "$out" | grep -q '^QUOTA_APPLICABLE=1$' && echo "$out" | grep -q '^NOTE=quota parse failed: myquota output empty/unrecognized (rate-limited or rich-wrapped?)$' && echo "$out" | grep -q '^VERDICT=unknown$' && [ "$rc" = "0" ]; } && report PASS "qsm1: unreadable myquota output -> full block, VERDICT=unknown, reason (with parentheses) in NOTE" || report FAIL "qsm1: unreadable myquota output" "$out (rc=$rc)"
        printf '      CPU node-hours     FPGA node-hours    GPU node-hours\n  Account   Used   Max   Used   Max\nq900100   1   2   3   4\n' > "$QS/bin/myquota_out"
        qs_run --cluster melutest --account q900100
        { echo "$out" | grep -q '^NOTE=quota parse failed: fewer Used columns than node-hour categories$' && echo "$out" | grep -q '^VERDICT=unknown$' && [ "$rc" = "0" ]; } && report PASS "qsm2: myquota table with fewer Used columns than categories -> VERDICT=unknown, no IndexError" || report FAIL "qsm2: Meluxina column bounds" "$out (rc=$rc)"
        # A parser that raises: a copy of the scripts whose lib.sh overrides meluxina_myquota with a traceback.
        mkdir -p "$QS/raise"; cp "$QS/scripts/quota.sh" "$QS/scripts/lib.sh" "$QS/raise/"
        printf '%s\n' "meluxina_myquota() { python3 -c 'raise RuntimeError(\"boom\")'; }" >> "$QS/raise/lib.sh"
        out=$(PATH="$QS/bin:$PATH" bash "$QS/raise/quota.sh" --cluster melutest --account q900100 2>/dev/null) && rc=0 || rc=$?
        { echo "$out" | grep -q '^NOTE=quota parse failed: quota parser meluxina_myquota exited 1; decode RAW_OUTPUT$' && echo "$out" | grep -q '^VERDICT=unknown$' && [ "$rc" = "0" ]; } && report PASS "qsm3: a parser that raises -> VERDICT=unknown naming the parser, not a dead script" || report FAIL "qsm3: raising parser" "$out (rc=$rc)"

        # qsm4-6: parser robustness, called directly (selftest sources lib.sh): a Deucalion row with only the
        # account token, a Discoverer banner with braces/brackets before the JSON, and an sreport marker that
        # only appears inside another line (a shell error quoting the command) instead of on its own line.
        pout=$(printf 'eehpc-dev-1\n' | deucalion_billing eehpc-dev-1) && prc=0 || prc=$?
        { echo "$pout" | grep -q '^QUOTA_PARSE_OK=0$' && [ "$prc" = "0" ]; } && report PASS "qsm4: deucalion row with only the account token -> PARSE_OK=0, no IndexError" || report FAIL "qsm4: deucalion bounds" "$pout (rc=$prc)"
        pout=$(printf '[INFO] Welcome {user}\n{"account": "acc1", "used_resources": {"billing": {"value": 10}}}\n' | discoverer_accountcheck acc1 100 "") && prc=0 || prc=$?
        { echo "$pout" | grep -q '^QUOTA_PARSE_OK=1$' && echo "$pout" | grep -q '^QUOTA_REMAINING_NODE_HOURS=90.0$'; } && report PASS "qsm5: discoverer JSON found after a banner holding [ and {...}" || report FAIL "qsm5: discoverer banner" "$pout (rc=$prc)"
        pout=$(printf 'bash: sreport: command not found; then echo VEGA_SREPORT_OK\n' | sreport_billing VEGA_SREPORT_OK acc1 100 1 "vega.yaml allocation_gpu_core_hours") && prc=0 || prc=$?
        { echo "$pout" | grep -q '^QUOTA_PARSE_OK=0$' && echo "$pout" | grep -q 'no VEGA_SREPORT_OK marker'; } && report PASS "qsm6: sreport marker inside another line is no marker -> PARSE_OK=0" || report FAIL "qsm6: sreport marker" "$pout (rc=$prc)"

        # qsy1-2: a cluster YAML python3 cannot read -> VERDICT=unknown naming the cause, not a silent death.
        printf 'name: [unclosed\n' > "$QS/resources/clusters/broken.yaml"
        qs_run --cluster broken 2>/dev/null
        { echo "$out" | grep -q '^NOTE=cannot read cluster YAML .*broken.yaml: python3 failed to parse it' && echo "$out" | grep -q '^VERDICT=unknown$' && [ "$rc" = "0" ]; } && report PASS "qsy1: unparsable cluster YAML -> VERDICT=unknown with the cause" || report FAIL "qsy1: unparsable cluster YAML" "$out (rc=$rc)"
        mkdir -p "$QS/noyaml"; printf 'raise ImportError("hidden for the test")\n' > "$QS/noyaml/yaml.py"
        out=$(PYTHONPATH="$QS/noyaml" PATH="$QS/bin:$PATH" bash "$QS/scripts/quota.sh" --cluster captest) && rc=0 || rc=$?
        { echo "$out" | grep -q '^NOTE=cannot read cluster YAML .*captest.yaml: python3 has no yaml module (install pyyaml)$' && echo "$out" | grep -q '^VERDICT=unknown$' && [ "$rc" = "0" ]; } && report PASS "qsy2: python3 without pyyaml -> VERDICT=unknown naming pyyaml" || report FAIL "qsy2: no pyyaml" "$out (rc=$rc)"

        # qse1-2: the tick through the real quota.sh. Unreadable myquota output and a raising parser hold the
        # group (NOTE=quota_unknown, entries pending, no sbatch); quota_override submits. The tick's scripts
        # dir holds the real quota.sh + lib.sh beside the stub submit.sh/inspect.sh.
        for v in scripts raise; do
            TD="$QS/tick_$v"; mkdir -p "$TD"
            cp "$QS/$v/quota.sh" "$QS/$v/lib.sh" "$STUB/submit.sh" "$STUB/inspect.sh" "$TD/"
            cp "$STUB/submit_out.txt" "$TD/"
        done
        printf 'Too many requests, retry later\n' > "$QS/bin/myquota_out"
        for v in scripts raise; do
            for ov in false true; do
                ME="$QS/tick_$v/m_$ov.json"; mk1 "$ME" pending ""
                python3 -c 'import sys, json; p = sys.argv[1]; m = json.load(open(p)); m.update(cluster="melutest", account="q900100", quota_override=sys.argv[2] == "true"); json.dump(m, open(p, "w"))' "$ME" "$ov"
                rm -f "$QS/tick_$v/submit_calls"
                out=$(PATH="$QS/bin:$PATH" RX_SLURM_SCRIPTS_DIR="$QS/tick_$v" python3 "$TICK_BIN" --manifest "$ME" 2>/dev/null) && rc=0 || rc=$?
                if [ "$ov" = false ]; then
                    { echo "$out" | grep -qx "NOTE=quota_unknown" && [ "$rc" = "0" ] && [ ! -f "$QS/tick_$v/submit_calls" ] && [ "$(tf "$ME" 'e0["status"]')" = "pending" ]; } && report PASS "qse: tick + real quota.sh ($v) -> held, NOTE=quota_unknown" || report FAIL "qse: tick + real quota.sh ($v) not held" "$out (rc=$rc)"
                else
                    { [ -f "$QS/tick_$v/submit_calls" ] && [ "$(tf "$ME" 'e0["status"]')" = "queued" ]; } && report PASS "qse: tick + real quota.sh ($v) + quota_override -> submits" || report FAIL "qse: tick + real quota.sh ($v) + quota_override" "$out (rc=$rc)"
                fi
            done
        done

        # --- dc1-7: lib.sh detect_cluster priority 3, the cluster YAMLs' detect_command / detect_dir /
        # detect_dir_absent (every key a YAML sets must hold). Invented cluster files, stub commands on
        # PATH and stub directories under $DC/fs; no YAML sets login_nodes_regex and SLURM_CLUSTER_NAME is
        # unset, so priorities 1-2 never answer. ---
        DC="$TMP_DIR/dc"; mkdir -p "$DC/clusters" "$DC/plain" "$DC/bin" "$DC/path"
        printf '#!/usr/bin/env bash\nexit 0\n' > "$DC/bin/rxdc-quota-mesa"
        printf '#!/usr/bin/env bash\nexit 0\n' > "$DC/bin/rxdc-quota-tundra"
        chmod +x "$DC/bin/rxdc-quota-mesa" "$DC/bin/rxdc-quota-tundra"
        # `$USER` stays literal in the YAML (single-quoted format string): detect_cluster expands it.
        printf 'name: mesa\ndetect_command: rxdc-quota-mesa\ndetect_dir: %s/fs/project\n' "$DC" > "$DC/clusters/mesa.yaml"
        printf 'name: caldera\ndetect_dir: %s/fs/home/$USER\ndetect_dir_absent: %s/fs/project\n' "$DC" "$DC" > "$DC/clusters/caldera.yaml"
        printf 'name: tundra\ndetect_command: rxdc-quota-tundra\ndetect_dir: %s/fs/projects\n' "$DC" > "$DC/clusters/tundra.yaml"
        printf 'name: borealis\ndetect_dir: %s/fs/scratch-borealis\n' "$DC" > "$DC/clusters/borealis.yaml"
        printf 'name: plain\nquota_command: null\n' > "$DC/clusters/plain.yaml"
        cp "$DC/clusters/plain.yaml" "$DC/plain/plain.yaml"
        # dc_run <clusters dir> <stub commands on PATH: none|mesa|tundra|both> <USER> [dir under $DC/fs ...]
        dc_run() {
            local dir="$1" tools="$2" user="$3" d
            shift 3
            rm -rf "$DC/fs"; mkdir -p "$DC/fs"; rm -f "$DC/path/rxdc-quota-mesa" "$DC/path/rxdc-quota-tundra"
            case "$tools" in mesa|both) cp "$DC/bin/rxdc-quota-mesa" "$DC/path/" ;; esac
            case "$tools" in tundra|both) cp "$DC/bin/rxdc-quota-tundra" "$DC/path/" ;; esac
            for d in "$@"; do mkdir -p "$DC/fs/$d"; done
            out=$(unset SLURM_CLUSTER_NAME; export USER="$user" PATH="$DC/path:$PATH"; detect_cluster "$dir" 2>/dev/null || true)
        }
        dc_run "$DC/clusters" mesa user1 project
        [ "$out" = "mesa" ] && report PASS "dc1: detect_command on PATH + detect_dir present -> mesa" || report FAIL "dc1: command+dir" "got '$out'"
        dc_run "$DC/clusters" none user1 project home/user1
        [ "$out" = "unknown" ] && report PASS "dc2: detect_command missing from PATH, detect_dir_absent present -> unknown" || report FAIL "dc2: command missing / absent-dir present" "got '$out'"
        dc_run "$DC/clusters" none user1 home/user1
        [ "$out" = "caldera" ] && report PASS "dc3: detect_dir with \$USER present + detect_dir_absent absent -> caldera" || report FAIL "dc3: dir+absent" "got '$out'"
        dc_run "$DC/clusters" none user2 home/user1
        [ "$out" = "unknown" ] && report PASS "dc4: \$USER is expanded (another user's home does not match)" || report FAIL "dc4: \$USER expansion" "got '$out'"
        dc_run "$DC/clusters" tundra user1
        a="$out"; dc_run "$DC/clusters" tundra user1 projects
        { [ "$a" = "unknown" ] && [ "$out" = "tundra" ]; } && report PASS "dc5: detect_command alone is not enough; with its detect_dir -> tundra" || report FAIL "dc5: command needs dir" "got '$a' then '$out'"
        dc_run "$DC/clusters" none user1 scratch-borealis
        [ "$out" = "borealis" ] && report PASS "dc6: a YAML with only detect_dir -> borealis" || report FAIL "dc6: dir only" "got '$out'"
        dc_run "$DC/plain" both user1 project projects home/user1 scratch-borealis
        [ "$out" = "unknown" ] && report PASS "dc7: a YAML with no detect keys never matches at priority 3" || report FAIL "dc7: no keys" "got '$out'"

        # --- jd1-8: dry_run.sh's submit-cap array clamp (same harness: captest caps at 3). ---
        JD="$QS/jd.sh"

        # jd1: no --cluster -> the file's own directive is tested, nothing is asked of SLURM.
        jd_file "$JD" "0-11%4"; jd_reset; jd_run --sbatch-file "$JD"
        { echo "$out" | grep -q '^CLAMPED=0$' && echo "$out" | grep -q '^SUBMIT_SLOTS=$' && echo "$out" | grep -q '^VERDICT=valid$' && [ ! -f "$QS/bin/squeue_calls" ] && [ -f "$QS/bin/sbatch_calls" ] && ! grep -q -- '--array' "$QS/bin/sbatch_calls"; } && report PASS "jd1: no --cluster -> file's array tested unclamped, ZERO extra commands" || report FAIL "jd1: no --cluster" "$out / call: $(cat "$QS/bin/sbatch_calls" 2>/dev/null)"

        # jd2: 1 live task of a cap of 3 -> 2 slots; 12-task range clamped to the first 2, %4 kept.
        qs_lines 1; jd_reset; jd_file "$JD" "0-11%4"; jd_run --sbatch-file "$JD" --cluster captest
        { echo "$out" | grep -q '^CLAMPED=1$' && echo "$out" | grep -q '^ARRAY_SPEC=0-1%4$' && echo "$out" | grep -q '^SUBMIT_SLOTS=2$' && echo "$out" | grep -q '^VERDICT=valid$' && grep -q -- '--array=0-1%4' "$QS/bin/sbatch_calls"; } && report PASS "jd2: 0-11%4 with 2 free slots -> tested as 0-1%4 (throttle kept)" || report FAIL "jd2: range clamp" "$out / call: $(cat "$QS/bin/sbatch_calls" 2>/dev/null)"

        # jd3: slots >= tasks -> the range already fits; no clamp, no --array override.
        qs_lines 0; jd_reset; jd_file "$JD" "0-1"; jd_run --sbatch-file "$JD" --cluster captest
        { echo "$out" | grep -q '^CLAMPED=0$' && echo "$out" | grep -q '^ARRAY_SPEC=$' && echo "$out" | grep -q '^SUBMIT_SLOTS=3$' && echo "$out" | grep -q '^VERDICT=valid$' && ! grep -q -- '--array' "$QS/bin/sbatch_calls"; } && report PASS "jd3: slots >= tasks -> no clamp, file's directive tested" || report FAIL "jd3: no-clamp case" "$out / call: $(cat "$QS/bin/sbatch_calls" 2>/dev/null)"

        # jd4: cap full -> sbatch is never called (its rejection would say nothing about the file).
        qs_lines 3; jd_reset; jd_file "$JD" "0-11%4"; jd_run --sbatch-file "$JD" --cluster captest
        { echo "$out" | grep -q '^VERDICT=unsupported$' && echo "$out" | grep -q '^REJECT_REASON=submit cap full ' && echo "$out" | grep -q '^SUBMIT_SLOTS=0$' && echo "$out" | grep -q '^DRY_RUN_OK=0$' && [ ! -f "$QS/bin/sbatch_calls" ] && [ "$rc" = "0" ]; } && report PASS "jd4: slots=0 -> no sbatch call, VERDICT=unsupported (submit cap full)" || report FAIL "jd4: cap full" "$out (rc=$rc, sbatch=$([ -f "$QS/bin/sbatch_calls" ] && echo yes || echo no))"

        # jd5: an explicit --array-spec is the caller's decision: used as is, and no squeue runs.
        qs_lines 1; jd_reset; jd_file "$JD" "0-11%4"; jd_run --sbatch-file "$JD" --cluster captest --array-spec '0,1%2'
        { echo "$out" | grep -q '^CLAMPED=0$' && echo "$out" | grep -q '^ARRAY_SPEC=0,1%2$' && grep -q -- '--array=0,1%2' "$QS/bin/sbatch_calls" && [ ! -f "$QS/bin/squeue_calls" ]; } && report PASS "jd5: explicit --array-spec wins over the clamp (no squeue)" || report FAIL "jd5: explicit spec" "$out / call: $(cat "$QS/bin/sbatch_calls" 2>/dev/null)"

        # jd6: the live count failed -> run unclamped rather than guess a wave size.
        qs_lines 1; jd_reset; : > "$QS/bin/squeue_fail"; jd_file "$JD" "0-11%4"; jd_run --sbatch-file "$JD" --cluster captest
        { echo "$out" | grep -q '^CLAMPED=0$' && echo "$out" | grep -q '^SUBMIT_SLOTS=$' && echo "$out" | grep -q '^VERDICT=valid$' && ! grep -q -- '--array' "$QS/bin/sbatch_calls"; } && report PASS "jd6: failing squeue -> unclamped, SUBMIT_SLOTS blank" || report FAIL "jd6: squeue failure" "$out / call: $(cat "$QS/bin/sbatch_calls" 2>/dev/null)"
        rm -f "$QS/bin/squeue_fail"

        # jd7: an uncapped cluster YAML must cost nothing (same contract as quota.sh's).
        jd_reset; jd_file "$JD" "0-11%4"; jd_run --sbatch-file "$JD" --cluster uncapped
        { echo "$out" | grep -q '^CLAMPED=0$' && echo "$out" | grep -q '^SUBMIT_SLOTS=$' && [ ! -f "$QS/bin/squeue_calls" ]; } && report PASS "jd7: --cluster uncapped -> no clamp, ZERO extra commands" || report FAIL "jd7: uncapped cluster" "$out / squeue: $(cat "$QS/bin/squeue_calls" 2>/dev/null)"

        # jd8: list-form directives clamp by taking the first slots ids, throttle kept.
        qs_lines 1; jd_reset; jd_file "$JD" "0,3,5,7%2"; jd_run --sbatch-file "$JD" --cluster captest
        { echo "$out" | grep -q '^CLAMPED=1$' && echo "$out" | grep -q '^ARRAY_SPEC=0,3%2$' && grep -q -- '--array=0,3%2' "$QS/bin/sbatch_calls"; } && report PASS "jd8: 0,3,5,7%2 with 2 free slots -> tested as 0,3%2" || report FAIL "jd8: list clamp" "$out / call: $(cat "$QS/bin/sbatch_calls" 2>/dev/null)"

        # jd8b: `--array <spec>` and `-a <spec>` are array directives too, and only the header counts.
        for form in '--array 0-11%4' '-a 0-11%4'; do
            qs_lines 1; jd_reset; printf '#!/bin/bash\n#SBATCH --job-name=jd\n#SBATCH %s\necho ok\n' "$form" > "$JD"
            jd_run --sbatch-file "$JD" --cluster captest
            { echo "$out" | grep -q '^CLAMPED=1$' && echo "$out" | grep -q '^ARRAY_SPEC=0-1%4$'; } && report PASS "jd8b: '#SBATCH $form' with 2 free slots -> tested as 0-1%4" || report FAIL "jd8b: '#SBATCH $form' not clamped" "$out"
        done

        # js1: submit.sh's ARRAY_RANGE is the spec itself, not an inline comment or the next option.
        for line in '--array=0-3%2 # see -a docs' '--array=0-3 --partition=gpu-a --time=1:00:00'; do
            printf '#!/bin/bash\n#SBATCH --job-name=js\n#SBATCH %s\necho ok\n' "$line" > "$JD"
            sub_out=$(PATH="$QS/bin:$PATH" bash "$QS/scripts/submit.sh" --sbatch-file "$JD" || true)
            echo "$sub_out" | grep -q '^ARRAY_RANGE=0-3$' && report PASS "js1: '#SBATCH $line' -> ARRAY_RANGE=0-3" || report FAIL "js1: '#SBATCH $line'" "$sub_out"
        done

        # jd9: a site filter's "error: setting ..." lines precede the real cause; the "allocation failure:" line wins in both scripts.
        printf 'sbatch: error: Memory: A specific memory setting was requested but gpu partitions only support full node/half node memory via gpu count.\nsbatch: error: setting --ntasks=1\nallocation failure: Requested node configuration is not available\n' > "$QS/bin/sbatch_reject"
        jd_reset; jd_file "$JD" ""; jd_run --sbatch-file "$JD"
        sub_out=$(PATH="$QS/bin:$PATH" bash "$QS/scripts/submit.sh" --sbatch-file "$JD" || true)
        rm -f "$QS/bin/sbatch_reject"
        { echo "$out" | grep -q '^REJECT_REASON=allocation failure: Requested node configuration is not available$' && echo "$sub_out" | grep -q '^SUBMIT_ERROR=allocation failure: Requested node configuration is not available$'; } && report PASS "jd9: allocation failure line beats earlier error lines (dry_run REJECT_REASON, submit SUBMIT_ERROR)" || report FAIL "jd9: reject reason masking" "$out / $sub_out"
    fi

    if [ "$HERMETIC_ONLY" -eq 0 ]; then  # section 9 needs a real cluster
    # =======================================================================
    # 9. slurm_tick.py — live array end-to-end (real cluster, through the operator).
    # =======================================================================
    LJOB="$LIVE_DIR/live"; mkdir -p "$LJOB"
    LSB="$LJOB/batch1__attempt1.sh"
    cat > "$LSB" <<EOF
#!/bin/bash
#SBATCH --job-name=sttick
#SBATCH --account=$ACCOUNT
#SBATCH --time=00:05:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --array=0-1%2
#SBATCH --output=$LJOB/%x_%A_%a.out
#SBATCH --error=$LJOB/%x_%A_%a.err
echo "task \$SLURM_ARRAY_TASK_ID start \$(date -Iseconds)"
sleep 30
echo "task \$SLURM_ARRAY_TASK_ID end \$(date -Iseconds)"
EOF
    LM="$LJOB/manifest.json"
    python3 - "$LM" "$LSB" "$CLUSTER" "$ACCOUNT" <<'PY'
import sys, json
mp, sb, cl, ac = sys.argv[1:5]
e = lambda i: {"id": f"exp_{i:03d}", "batch": 1, "command": "sleep 30", "log": None, "err": None,
               "slurm_jobid": None, "slurm_array_jobid": None,
               "slurm_array_taskid": i, "submission_script_path": sb, "status": "pending", "attempts": []}
json.dump({"schema_version": 1, "experiment_name": "sttick", "cluster": cl, "account": ac,
           "sbatch_template_summary": {"time": "00:05:00"}, "experiments": [e(0), e(1)]}, open(mp, "w"), indent=2)
PY

    # tick 1 — submit through slurm_tick.py (not raw submit.sh)
    out=$(python3 "$TICK_BIN" --manifest "$LM") && rc=0 || rc=$?
    echo "$out" | grep -q "^TICK ok .*queued=2" && report PASS "live: slurm_tick submits array (queued=2)" || report FAIL "live: array submit" "$out"
    [ "$(tf "$LM" 'len({e["slurm_array_jobid"] for e in E})')" = "1" ] && report PASS "live: one shared array jobid ($(tf "$LM" 'sorted({e["slurm_array_jobid"] for e in E})'))" || report FAIL "live: array dedupe" "$(tf "$LM" '[(e.get("slurm_array_jobid"),e["slurm_array_taskid"]) for e in E]')"

    # tick 2 — immediately: sacct lags -> array is unknown -> must NOT false-finalize
    out=$(python3 "$TICK_BIN" --manifest "$LM") && rc=0 || rc=$?
    if echo "$out" | grep -qE "completed=[1-9]"; then
        report FAIL "live: sacct-lag false-finalize" "finalized while sacct lagging: $out"
    else
        report PASS "live: no false-finalize during sacct lag (unknown -> wait)"
    fi

    # poll to completion (5-min ceiling)
    DEADLINE=$(( $(date +%s) + 300 )); LIVE_DONE=0
    while [ "$(date +%s)" -lt "$DEADLINE" ]; do
        out=$(python3 "$TICK_BIN" --manifest "$LM") && rc=0 || rc=$?
        echo "$out" | grep -q "^TICK done .*completed=2" && { LIVE_DONE=1; break; }
        if echo "$out" | grep -qE "crashed=[1-9]|failed=[1-9]"; then
            report FAIL "live: array task crashed unexpectedly" "$out"; break
        fi
        sleep 8
    done
    if [ "$LIVE_DONE" = "1" ]; then
        report PASS "live: queued->running->completed -> TICK done"
        [ "$(tf "$LM" 'all(e.get("runtime_min") is not None for e in E)')" = "True" ] && report PASS "live: runtime_min from sacct ELAPSED" || report FAIL "live: runtime_min" "$(tf "$LM" '[e.get("runtime_min") for e in E]')"
    elif [ "$(date +%s)" -ge "$DEADLINE" ]; then
        AJID="$(tf "$LM" 'next((e["slurm_array_jobid"] for e in E if e.get("slurm_array_jobid")), "")')"
        [ -n "$AJID" ] && bash "$SCRIPT_DIR/cancel.sh" --jobid "$AJID" >/dev/null 2>&1 || true
        report FAIL "live: poll" "5-min budget elapsed without TICK done"
    fi
    fi  # HERMETIC_ONLY section 9 guard
fi  # slurm_tick.py cases

# ===========================================================================
# 8b. env_build_login.sh — hermetic (a fake `ssh` on PATH runs the remote command locally; nothing is reached).
#     Injection through a repository value is refused before ssh runs, the build script arrives on stdin with
#     the values as arguments, the limit runs remotely, and the exit status is mapped.
#     The script runs on the laptop and is not part of the runner upload, so on the cluster (the first-use
#     self-test runs from the uploaded runner, which has no SKILL.md above scripts/) this section is skipped
#     and says so; in the skill tree a missing script still fails.
# ===========================================================================
if [ -n "$TMP_DIR" ] && [ ! -f "$SCRIPT_DIR/env_build_login.sh" ] && [ ! -f "$SCRIPT_DIR/../SKILL.md" ]; then
    echo "SKIP env_build_login.sh cases — a laptop-side script, not in this tree (the runner upload leaves it out)"
elif [ -n "$TMP_DIR" ]; then
    EB="$SCRIPT_DIR/env_build_login.sh"
    EBD="$TMP_DIR/envbuild"; mkdir -p "$EBD/bin" "$EBD/root" "$EBD/other"
    cat > "$EBD/bin/ssh" <<'EOF'
#!/usr/bin/env bash
# fake ssh: log the argv, skip options up to `--`, take the host, run the command string locally (stdin passes).
printf '%s\n' "$*" >> "$EBD_LOG"
while [ "$1" != "--" ]; do shift; done; shift; shift
exec bash -c "$1"
EOF
    chmod +x "$EBD/bin/ssh"
    export EBD_LOG="$EBD/ssh.log"
    cat > "$EBD/uv" <<'EOF'
#!/usr/bin/env bash
mkdir -p .venv/bin; printf '#!/bin/sh\necho fake-jax\n' > .venv/bin/python; chmod +x .venv/bin/python
echo "uv $*"
EOF
    chmod +x "$EBD/uv"
    eb() { PATH="$EBD/bin:$PATH" bash "$EB" --cluster deucalion --ssh-host deucalion "$@" 2>"$EBD/err" >"$EBD/out" && EBRC=0 || EBRC=$?; }

    : > "$EBD_LOG"; rm -f "$EBD/pwned"
    eb --root "$EBD/root" --pyver "3.12; touch $EBD/pwned" --uv "$EBD/uv"
    if [ "$EBRC" = 2 ] && [ ! -s "$EBD_LOG" ] && [ ! -e "$EBD/pwned" ]; then report PASS "env_build_login: a shell-metacharacter .python-version is refused before ssh runs"
    else report FAIL "env_build_login: pyver injection" "rc=$EBRC ssh=$(cat "$EBD_LOG") $(cat "$EBD/err")"; fi
    bad=0
    for r in "/a b" '/a$(touch x)' "/a;b" "rel/path" "/a/../b" '/a`x`'; do
        eb --root "$r" --pyver 3.12 --uv "$EBD/uv"; [ "$EBRC" = 2 ] || bad=1
    done
    eb --root "$EBD/root" --pyver 3.12 --uv "$EBD/uv" --uv-cache '/c;d'; [ "$EBRC" = 2 ] || bad=1
    eb --root "$EBD/root" --pyver 3.12 --uv "$EBD/uv" --ssh-host 'x;y'; [ "$EBRC" = 2 ] || bad=1
    if [ "$bad" = 0 ] && [ ! -s "$EBD_LOG" ]; then report PASS "env_build_login: unsafe paths, hosts and extra options are refused"
    else report FAIL "env_build_login: unsafe values" "bad=$bad"; fi

    : > "$EBD_LOG"
    eb --root "$EBD/root" --pyver 3.12.4 --uv "$EBD/uv" --uv-cache "$EBD/cache"
    if [ "$EBRC" = 0 ] && grep -q "^VERDICT=built" "$EBD/out" && [ -x "$EBD/root/.venv/bin/python" ] && grep -q "bash -s --" "$EBD_LOG"; then
        report PASS "env_build_login: builds through bash -s with the values as arguments"
    else report FAIL "env_build_login: build" "rc=$EBRC $(cat "$EBD/out" "$EBD/err")"; fi

    cat > "$EBD/slow_uv" <<'EOF'
#!/usr/bin/env bash
echo $$ > "$EBD_PID"; exec sleep 30
EOF
    chmod +x "$EBD/slow_uv"; export EBD_PID="$EBD/slow.pid"
    t0=$(date +%s)
    ENV_BUILD_TIMEOUT=1s eb --root "$EBD/root" --pyver 3.12 --uv "$EBD/slow_uv"
    el=$(( $(date +%s) - t0 ))
    if [ "$EBRC" = 124 ] && grep -q "^VERDICT=timeout" "$EBD/out" && [ "$el" -lt 20 ] && ! kill -0 "$(cat "$EBD_PID")" 2>/dev/null; then
        report PASS "env_build_login: the limit runs remotely and ends the remote build (exit 124)"
    else report FAIL "env_build_login: timeout" "rc=$EBRC elapsed=${el}s $(cat "$EBD/out" "$EBD/err")"; fi

    printf '#!/bin/sh\necho aarch64\n' > "$EBD/bin/uname"; chmod +x "$EBD/bin/uname"
    eb --root "$EBD/root" --pyver 3.12 --uv "$EBD/uv"
    if [ "$EBRC" = 3 ] && grep -q "^VERDICT=arch_mismatch" "$EBD/out"; then report PASS "env_build_login: a login node that is not x86_64 stops the build (exit 3)"
    else report FAIL "env_build_login: arch" "rc=$EBRC $(cat "$EBD/out")"; fi
    rm -f "$EBD/bin/uname"

    mkdir -p "$EBD/uvbin"; cp "$EBD/uv" "$EBD/uvbin/uv"
    PATH="$EBD/uvbin:$PATH" eb --root "$EBD/root" --pyver 3.12
    if [ "$EBRC" = 0 ] && grep -q "^UV=.*/uvbin/uv$" "$EBD/out"; then report PASS "env_build_login: without --uv the remote login shell resolves uv and the path is printed"
    else report FAIL "env_build_login: uv resolution" "rc=$EBRC $(cat "$EBD/out" "$EBD/err")"; fi

    cp "$SCRIPT_DIR/../resources/clusters/deucalion.yaml" "$EBD/other/plain.yaml"; sed -i '/^env_build:/d' "$EBD/other/plain.yaml"
    ENV_BUILD_CLUSTERS_DIR="$EBD/other" PATH="$EBD/bin:$PATH" bash "$EB" --cluster plain --ssh-host h --root "$EBD/root" --pyver 3.12 --uv "$EBD/uv" >/dev/null 2>&1 && rc=0 || rc=$?
    if [ "$rc" = 2 ]; then report PASS "env_build_login: a cluster without env_build: login is refused"; else report FAIL "env_build_login: cluster guard" "rc=$rc"; fi
fi

# ---------------------------------------------------------------------------
# Summary.
# ---------------------------------------------------------------------------
echo "----"
echo "PASS=$PASS FAIL=$FAIL"
[ "$FAIL" -eq 0 ]
