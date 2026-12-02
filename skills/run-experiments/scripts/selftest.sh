#!/usr/bin/env bash
# selftest.sh — validate the launch/check primitives on THIS machine before
# trusting an unattended sweep here. Run once per new box. Prints PASS/FAIL.
#
# Exercises the no-GPU path too: on a box without nvidia-smi the GPU signal
# abstains and verdicts fall back to proc+log (2-signal), which must still work.

set -u
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
. "$SCRIPT_DIR/lib.sh"

# Tight thresholds so the round-trip is fast.
export RX_LAUNCH_WAIT_MAX=5
export RX_IDLE_THRESHOLD_S=3

pass=0 ; fail=0
ok()  { echo "PASS: $1"; pass=$((pass+1)); }
bad() { echo "FAIL: $1"; fail=$((fail+1)); }
get() { printf '%s\n' "$1" | grep -E "^$2=" | head -1 | cut -d= -f2-; }

tmp=$(mktemp -d)
# claude_hold goes FIRST: a held stub check-in exits on its own once the file is gone.
# Every worker token carries -$$- after its kind. The sweeping kills below ask for it, so a second
# self-test running at the same time (another worktree, another session) keeps its workers.
own="-$$-"
trap 'rm -f "$tmp/claude_hold"; pkill -f "rxselftest[^ ]*$own" 2>/dev/null; pkill -f "$tmp/stub_claude.sh" 2>/dev/null; rm -rf "$tmp"' EXIT
token="rxselftest-$$-$RANDOM"
log="$tmp/dummy.log"

# Check-in seam (`RX_CLAUDE_BIN`, v2's one seam), exported HERE and for the whole run, so that
# nothing this selftest starts can reach a real `claude`. Nothing left in this file should reach a
# model — the stub is what stands between a future edit and a real `claude` run.
export RX_CLAUDE_BIN="$tmp/stub_claude.sh"
cat > "$RX_CLAUDE_BIN" <<'STUBCLAUDE'
#!/usr/bin/env bash
# selftest stub for `claude -p`: records argv and the CLAUDE_*/ANTHROPIC_* env it was handed, waits
# WHILE a hold file exists (polling — the test controls the run's length, never a fixed sleep),
# then prints one canned single-result JSON.
CTL="$(dirname "$0")"
printf '%s\n' "$*" >> "$CTL/claude_calls"
printf 'CLAUDECODE=%s CLAUDE_EFFORT=%s PWD=%s CLAUDE_VARS=%s RX_LOCAL_CHECKIN=%s\n' "${CLAUDECODE-}" \
  "${CLAUDE_EFFORT-}" "$PWD" \
  "$(env | grep -cE '^(CLAUDECODE|CLAUDE_CODE_|CLAUDE_EFFORT|CLAUDE_PID|ANTHROPIC_)=' || true)" \
  "${RX_LOCAL_CHECKIN-}" >> "$CTL/claude_env"
while [ -e "$CTL/claude_hold" ]; do sleep 0.1; done
cat <<'JSON'
{"type":"result","subtype":"success","is_error":false,"session_id":"stub-sess-0001","num_turns":2,
"duration_ms":1234,"total_cost_usd":0.012,"result":"stub note: nothing needed.",
"usage":{"input_tokens":11,"output_tokens":22,"cache_read_input_tokens":33,"cache_creation_input_tokens":44},
"modelUsage":{"claude-opus-5":{"inputTokens":11,"outputTokens":22}}}
JSON
STUBCLAUDE
chmod +x "$RX_CLAUDE_BIN"

echo "=== environment ==="
if preflight; then
  echo "preflight: OK  (HAVE_NVSMI=$HAVE_NVSMI, mtime=$RX_MTIME_MODE)"; ok "preflight"
  [ "$HAVE_NVSMI" = "0" ] && echo "  note: no nvidia-smi here -> GPU signal abstains (expected on a non-GPU box)"
else
  bad "preflight (missing core tools) — cannot continue"; echo "RESULT: FAIL"; exit 1
fi

echo "=== launch (alive) ==="
out=$(bash "$SCRIPT_DIR/launch.sh" --gpu 0 --log "$log" --match "$token" \
        -- bash -c 'for i in $(seq 1 60); do echo "step $i"; sleep 1; done' "$token")
echo "$out"
[ "$(get "$out" VERDICT)" = "launched" ] && ok "launch VERDICT=launched" || bad "launch VERDICT"
wpid=$(get "$out" WORKER_PID)
[ -n "$wpid" ] && ok "launch resolved WORKER_PID=$wpid" || bad "launch WORKER_PID empty"

sleep 1
echo "=== check (expect alive) ==="
out=$(bash "$SCRIPT_DIR/check.sh" --match "$token" --log "$log" --pid "$wpid" --gpu 0)
echo "$out"
[ "$(get "$out" VERDICT)" = "alive" ] && ok "check VERDICT=alive" || bad "check VERDICT (expected alive)"
[ "$(get "$out" PROC)" = "found" ] && ok "check PROC=found" || bad "check PROC (expected found)"

echo "=== kill + check (expect dead) ==="
pkill -f "$token" 2>/dev/null
kill "$wpid" 2>/dev/null
sleep $((RX_IDLE_THRESHOLD_S + 2))   # let proc clear AND log go idle past threshold
out=$(bash "$SCRIPT_DIR/check.sh" --match "$token" --log "$log" --pid "$wpid" --gpu 0)
echo "$out"
# The dead transition is ALSO the self-exclusion proof: if check.sh matched itself,
# PROC would never go gone and the verdict would never flip to dead.
[ "$(get "$out" VERDICT)" = "dead" ] && ok "check VERDICT=dead (and self-exclusion holds)" || bad "check VERDICT (expected dead)"
[ "$(get "$out" PROC)" = "gone" ] && ok "check PROC=gone" || bad "check PROC (expected gone)"

echo "=== self-exclusion without the absolute scripts dir (relative path, bash -c parent) ==="
# The caller's own subshells carry its argv, and a parent shell can carry the token. When the call
# names the scripts by a relative path or through a variable, neither argv holds the absolute scripts
# dir, so only the argv and ancestor rules keep them out of WORKERS.
sparent=$(dirname "$SCRIPT_DIR"); sname=$(basename "$SCRIPT_DIR")
out=$(cd "$sparent" && bash "$sname/check.sh" --match "$token" --log "$log" --pid "$wpid" --gpu 0)
{ [ "$(get "$out" VERDICT)" = "dead" ] && [ -z "$(get "$out" WORKERS)" ]; } && ok "relative-path check -> dead, WORKERS empty" || bad "relative-path check (got $(get "$out" VERDICT), WORKERS=$(get "$out" WORKERS))"
out=$(RXCHK="$SCRIPT_DIR/check.sh" RXLOG="$log" bash -c "bash \"\$RXCHK\" --match $token --log \"\$RXLOG\" --pid $wpid --gpu 0; true")
{ [ "$(get "$out" VERDICT)" = "dead" ] && [ -z "$(get "$out" WORKERS)" ]; } && ok "check under a bash -c parent carrying the token -> dead, WORKERS empty" || bad "bash -c parent check (got $(get "$out" VERDICT), WORKERS=$(get "$out" WORKERS))"
rftoken="rxselftest-relfail-$$-$RANDOM"
out=$(cd "$sparent" && bash "$sname/launch.sh" --gpu 0 --log "$tmp/relfail.log" --match "$rftoken" -- bash -c 'exit 3' "$rftoken")
[ "$(get "$out" VERDICT)" = "launch_failed" ] && ok "relative-path launch of an instant crash -> launch_failed" || bad "relative-path instant crash (got $(get "$out" VERDICT))"
rtoken="rxselftest-rel-$$-$RANDOM"
out=$(cd "$sparent" && bash "$sname/launch.sh" --gpu 0 --log "$tmp/rel.log" --match "$rtoken" \
        -- bash -c 'for i in $(seq 1 30); do echo "step $i"; sleep 1; done' "$rtoken")
rwpid=$(get "$out" WORKER_PID)
kill -0 "$rwpid" 2>/dev/null && ok "relative-path launch resolves a live WORKER_PID ($rwpid)" || bad "relative-path launch WORKER_PID=$rwpid is not running (a launch.sh subshell?)"
out=$(cd "$sparent" && bash "$sname/check.sh" --match "$rtoken" --log "$tmp/rel.log" --gpu 0)
[ "$(get "$out" VERDICT)" = "alive" ] && ok "relative-path check of a live worker -> alive" || bad "relative-path live check (got $(get "$out" VERDICT))"

echo "=== narrow COLUMNS: token at the end of a long command line ==="
# ps cuts args= to COLUMNS when that is in the environment; the scan must read the full argv.
wtoken="rxselftest-cols-$$-$RANDOM"; pad=$(printf 'x%.0s' $(seq 1 200))
bash "$SCRIPT_DIR/launch.sh" --gpu 0 --log "$tmp/cols.log" --match "$wtoken" \
  -- bash -c 'for i in $(seq 1 30); do echo "step $i"; sleep 1; done' "$pad" "$wtoken" >/dev/null
out=$(COLUMNS=40 bash "$SCRIPT_DIR/check.sh" --match "$wtoken" --log "$tmp/cols.log" --gpu 0)
[ "$(get "$out" VERDICT)" = "alive" ] && ok "COLUMNS=40, token after 200 chars -> alive" || bad "COLUMNS=40 long argv (got $(get "$out" VERDICT); argv cut?)"

echo "=== nvidia-smi: one compute-pid query per check.sh call ==="
# Each query may wait out its 10 s timeout on a wedged driver, so one query per worker would add up.
# A stub on PATH logs every call and reports the relative-path worker as holding GPU memory.
mkdir -p "$tmp/fakebin"
cat > "$tmp/fakebin/nvidia-smi" <<'FAKENVSMI'
#!/usr/bin/env bash
d=$(dirname "$0"); echo "$*" >> "$d/calls"
case "$*" in *query-compute-apps*) cat "$d/pids" ;; *query-gpu*) echo 0 ;; esac
FAKENVSMI
chmod +x "$tmp/fakebin/nvidia-smi"; printf '%s\n' "$rwpid" > "$tmp/fakebin/pids"
out=$(PATH="$tmp/fakebin:$PATH" bash "$SCRIPT_DIR/check.sh" --match "$rtoken" --log "$tmp/rel.log" --pid "$rwpid" --gpu 0)
nq=$(grep -c query-compute-apps "$tmp/fakebin/calls")
[ "$nq" = "1" ] && ok "one compute-pid query for $(get "$out" WORKERS | tr ',' '\n' | grep -c .) workers" || bad "compute-pid queries: $nq (expected 1)"
[ "$(get "$out" GPU)" = "held" ] && ok "worker found in the one compute-pid list -> GPU=held" || bad "fake GPU list (got GPU=$(get "$out" GPU), expected held)"
pkill -f "rxselftest[^ ]*$own" 2>/dev/null

echo "=== clean-exit fresh-log (proc gone + GPU released + fresh log) ==="
# Regression for the verdict reorder: a clean exit writes its finish lines microseconds
# before exiting, so PROC=gone while the log is still fresh. With nvidia-smi, GPU=released
# corroborates death -> dead (the old log-first logic wrongly said contradictory on EVERY
# clean completion). Without nvidia-smi nothing corroborates the fresh log -> contradictory (safe).
ctoken="rxselftest-clean-$$-$RANDOM"
clog="$tmp/clean.log"
bash "$SCRIPT_DIR/launch.sh" --gpu 0 --log "$clog" --match "$ctoken" \
  -- bash -c 'for i in $(seq 1 30); do echo "step $i"; sleep 1; done' "$ctoken" >/dev/null
sleep 1
pkill -f "$ctoken" 2>/dev/null          # kill leaves a FRESH log (last write ~1s ago)
sleep 2                                  # let the proc clear; log stays well inside the idle window
# Large --idle-threshold so the log still counts as "fresh" despite a couple seconds of clearing lag.
out=$(bash "$SCRIPT_DIR/check.sh" --match "$ctoken" --log "$clog" --gpu 0 --idle-threshold 60)
echo "$out"
if [ "$HAVE_NVSMI" = "1" ]; then
  [ "$(get "$out" VERDICT)" = "dead" ] && ok "clean-exit fresh-log -> dead (GPU released corroborates)" || bad "clean-exit fresh-log VERDICT (expected dead with nvidia-smi)"
else
  [ "$(get "$out" VERDICT)" = "contradictory" ] && ok "clean-exit fresh-log -> contradictory (no GPU signal; safe)" || bad "clean-exit fresh-log VERDICT (expected contradictory without nvidia-smi)"
fi

echo "=== launch (instant crash -> launch_failed) ==="
ftoken="rxselftest-fail-$$-$RANDOM"
out=$(bash "$SCRIPT_DIR/launch.sh" --gpu 0 --log "$tmp/fail.log" --match "$ftoken" \
        -- bash -c 'exit 3' "$ftoken")
echo "$out"
[ "$(get "$out" VERDICT)" = "launch_failed" ] && ok "launch VERDICT=launch_failed" || bad "launch_failed detection"

echo "=== regex-metachar token (regression: token must match LITERALLY, not as a regex) ==="
mtoken="rxselftest.v1+meta-$$-$RANDOM"   # '.' and '+' break a regex matcher (pgrep -f / grep -E)
mlog="$tmp/meta.log"
bash "$SCRIPT_DIR/launch.sh" --gpu 0 --log "$mlog" --match "$mtoken" \
  -- bash -c 'for i in $(seq 1 30); do echo "step $i"; sleep 1; done' "$mtoken" >/dev/null
sleep 1
out=$(bash "$SCRIPT_DIR/check.sh" --match "$mtoken" --log "$mlog" --gpu 0)
echo "$out"
[ "$(get "$out" VERDICT)" = "alive" ] && ok "metachar token resolves alive (literal match)" || bad "metachar token VERDICT (expected alive — regex leak?)"
pkill -f "rxselftest[^ ]*$own" 2>/dev/null

echo "=== last_step (progress parsing: keyword-adjacent, deep tail) ==="
# Regression for two old failure modes: (1) returning the LAST integer on the line so a
# trailing "eval_length=578.4" resolved to 4; (2) a tail window too small to see the most
# recent progress line under log noise. NOTE: a COMPLETED log masks both (a trailing wandb
# summary line ends in the step by luck), so these fixtures reproduce the MID-RUN state —
# this is the discriminating check the per-run-log verification cannot provide.
pslog="$tmp/progress.log"
printf '[step 60000] train_return=-20.69 | eval_return=-21.00 | eval_length=578.4\n' > "$pslog"
v=$(last_step "$pslog")
[ "$v" = "60000" ] && ok "last_step reads keyword-adjacent int ($v, not the trailing 4)" || bad "last_step keyword-adjacent (got '$v', expected 60000)"

# Headline permuted/random-label benchmarks print progress as "Task N" (not step/epoch) — must be tracked.
tklog="$tmp/task.log"
printf '  Task  12 | train_loss=0.1340 train_acc=0.9608 | srank=5 dead=0.0400\n' > "$tklog"
v=$(last_step "$tklog")
[ "$v" = "12" ] && ok "last_step reads Task-N progress ($v)" || bad "last_step Task-N (got '$v', expected 12)"

# Most-recent [step N] buried 40 lines deep by autotuner noise: a 25-line window misses it.
nslog="$tmp/noisy.log"
printf '[step 60000] eval_return=715.00\n' > "$nslog"
for _ in $(seq 1 40); do printf 'E0527 xtile_compiler.cc:42] gemm fusion autotuning tile=128 split=4 ok\n' >> "$nslog"; done
v=$(last_step "$nslog")
[ "$v" = "60000" ] && ok "last_step finds progress line buried under 40 noise lines ($v)" || bad "last_step deep-tail (got '$v', expected 60000)"

echo "=== one local pass at a time (local.poll, local.launch, local.digest through the test driver) ==="
# Each tick case below runs ONE pass of the local backend, the code the supervisor runs every interval:
# poll, launch and digest under tick.lock. `rx.py tick` refuses a local sweep (only its supervisor
# advances one), so the pass runs through scripts/rx/tests/local_pass.py, a driver that exists only for
# the tests. It prints the pass's TICK line and flag lines, returns its exit codes (0 ok, 10 attention,
# 4 unreadable manifest, 5 tick.lock busy, 2 usage), and refuses a folder that holds state.json.
LOCALPASS=$(cd "$SCRIPT_DIR/../../.." && pwd)/scripts/rx/tests/local_pass.py
tickpass() { python3 "$LOCALPASS" "$@"; }
if ! command -v python3 >/dev/null 2>&1; then
  echo "  note: python3 absent -> skipping the tick cases (the pass driver requires python3)"
else
  # mk1 <manifest> <id> <status> <log> <token> <command> — write a 1-experiment manifest.
  mk1() {
    python3 - "$@" <<'PYW'
import sys, json
mp, eid, status, log, token, command = sys.argv[1:7]
json.dump({"schema_version":1,"experiment_name":"selftest","gpus":[0],"max_per_gpu":1,"env":{},
  "experiments":[{"id":eid,"swept_values":{},"batch":1,"gpu":0,"log":log,
    "match_token":token,"command":command,"status":status,"attempts":[]}]},
  open(mp,"w"), indent=2)
PYW
  }
  # field <manifest> <python-expr over m/e0> — read back a manifest field for assertions.
  field() {
    python3 - "$1" "$2" <<'PYR'
import sys, json
m = json.load(open(sys.argv[1])); e0 = m["experiments"][0]
print(eval(sys.argv[2]))
PYR
  }

  ttoken="rxselftest-tick-$$-$RANDOM"; tlog="$tmp/tick.log"; tman="$tmp/tick.json"
  tcmd="bash -c 'for i in \$(seq 1 120); do echo step \$i; sleep 1; done' $ttoken"
  mk1 "$tman" exp_001 pending "$tlog" "$ttoken" "$tcmd"

  echo "--- tick 1: launch the pending experiment ---"
  out=$(tickpass --manifest "$tman"); rc=$?
  echo "$out"
  echo "$out" | grep -q "^TICK ok .*running=1" && ok "tick launches pending (running=1)" || bad "tick launch (expected 'TICK ok ... running=1')"
  [ "$rc" = "0" ] && ok "tick exit 0 on steady pass" || bad "tick exit ($rc, expected 0)"
  [ "$(field "$tman" 'e0["status"]')" = "running" ] && ok "manifest status -> running" || bad "manifest status (expected running)"
  [ "$(field "$tman" 'e0.get("pid") is not None')" = "True" ] && ok "manifest worker pid recorded" || bad "manifest pid not set"
  [ "$(field "$tman" 'len(e0["attempts"])')" = "1" ] && ok "one attempt appended" || bad "attempts count (expected 1)"

  echo "--- tick 2: idempotent re-tick (alive, no double-launch) ---"
  out=$(tickpass --manifest "$tman"); echo "$out"
  echo "$out" | grep -q "^TICK ok .*running=1" && ok "re-tick steady alive (running=1)" || bad "re-tick (expected running=1)"
  [ "$(field "$tman" 'len(e0["attempts"])')" = "1" ] && ok "no duplicate attempt on re-tick" || bad "re-tick duplicated an attempt"

  echo "--- tick 3: SIGKILL of wrapper + worker -> dead, log opened by RX_WRAPPER, NO exit-code line -> crashed reason=killed ---"
  # SIGKILL silences the rx_wrap wrapper too (it can never echo RX_EXIT_CODE) — what a reboot or a
  # process-group kill does. Its first line says an exit line was owed, so the negative test must NOT
  # finalize it clean.
  [ "$(head -n 1 "$tlog")" = "RX_WRAPPER=1" ] && ok "launch.sh opens the log with RX_WRAPPER=1" || bad "log's first line (expected RX_WRAPPER=1)"
  pkill -9 -f "$ttoken" 2>/dev/null
  sleep $((RX_IDLE_THRESHOLD_S + 2))   # GPU box: GPU released -> dead; no-GPU box: log idle past floor -> dead
  out=$(tickpass --manifest "$tman"); echo "$out"
  echo "$out" | grep -q "^CRASHED=exp_001 .*reason=killed" && ok "SIGKILLed wrapped run -> CRASHED reason=killed" || bad "SIGKILLed wrapped run (expected CRASHED reason=killed — finalized clean?)"
  [ "$(field "$tman" 'e0["status"]')" = "crashed" ] && ok "manifest status -> crashed" || bad "manifest status (expected crashed)"
  [ "$(field "$tman" 'e0.get("runtime_min") is not None')" = "True" ] && ok "runtime_min recorded (from attempt started)" || bad "runtime_min missing"
  [ "$(field "$tman" 'e0["attempts"][0]["status"]')" = "crashed" ] && ok "attempt closed as crashed" || bad "attempt not closed"

  echo "--- tick: legacy log (no RX_WRAPPER line), dead, NO exit-code line, no marker -> completed (legacy negative test) ---"
  # A log written before launch.sh opened every log with RX_WRAPPER=1: the negative test still decides.
  lgtoken="rxselftest-ticklegacy-$$-$RANDOM"; lgman="$tmp/ticklegacy.json"; lglog="$tmp/ticklegacy.log"
  mk1 "$lgman" exp_001 running "$lglog" "$lgtoken" "true"
  printf 'step 1\nstep 2\n' > "$lglog"
  python3 -c 'import os, sys, time; t = time.time() - 30; os.utime(sys.argv[1], (t, t))' "$lglog"   # idle past the floor
  out=$(tickpass --manifest "$lgman"); echo "$out"
  echo "$out" | grep -q "completed=1" && ok "legacy log finalizes clean (completed=1)" || bad "legacy completion (expected completed=1)"
  [ "$(field "$lgman" 'e0["status"]')" = "completed" ] && ok "legacy: manifest status -> completed" || bad "legacy status (expected completed)"

  echo "--- tick: natural exit 0 -> RX_EXIT_CODE=0 -> completed, even with crash-like noise in the log ---"
  # Ground-truth regression: the log contains "RuntimeError:" (a handled, printed exception), which
  # the marker table alone would finalize as crashed. The recorded exit code must win.
  netoken="rxselftest-tickexit0-$$-$RANDOM"; neman="$tmp/tickexit0.json"; nelog="$tmp/tickexit0.log"
  necmd="bash -c 'echo step 1; echo RuntimeError: handled and ignored; for i in 1 2 3; do echo step \$i; sleep 1; done' $netoken"
  mk1 "$neman" exp_001 pending "$nelog" "$netoken" "$necmd"
  tickpass --manifest "$neman" >/dev/null            # launch -> running
  sleep $((RX_IDLE_THRESHOLD_S + 5))                        # natural exit 0 + log idle past floor
  out=$(tickpass --manifest "$neman"); echo "$out"
  [ "$(field "$neman" 'e0["status"]')" = "completed" ] && ok "exit-code 0 overrides crash-like log noise -> completed" || bad "exit-0 status (expected completed — exit code not trusted?)"
  [ "$(field "$neman" 'e0["attempts"][0].get("exit_code")')" = "0" ] && ok "attempt records exit_code=0" || bad "attempt exit_code (expected 0)"

  echo "--- tick: natural exit 7, NO crash marker -> crashed reason=exit (silent-completion class killed) ---"
  # The old negative test finalized a markerless non-zero exit as "completed" unless a regex knew the
  # framework's farewell line (tyro nearly shipped that way). RX_EXIT_CODE retires the whole class.
  nztoken="rxselftest-tickexit7-$$-$RANDOM"; nzman="$tmp/tickexit7.json"; nzlog="$tmp/tickexit7.log"
  nzcmd="bash -c 'echo step 1; sleep 2; exit 7' $nztoken"
  mk1 "$nzman" exp_001 pending "$nzlog" "$nztoken" "$nzcmd"
  tickpass --manifest "$nzman" >/dev/null            # launch -> running
  sleep $((RX_IDLE_THRESHOLD_S + 4))
  out=$(tickpass --manifest "$nzman"); echo "$out"
  [ "$(field "$nzman" 'e0["status"]')" = "crashed" ] && ok "markerless exit 7 -> crashed (NOT silently completed)" || bad "exit-7 status (expected crashed — SILENT-COMPLETION REGRESSION)"
  echo "$out" | grep -q "^CRASHED=exp_001 .*reason=exit" && ok "markerless exit 7 classified reason=exit" || bad "exit-7 reason (expected exit)"
  [ "$(field "$nzman" 'e0["attempts"][0].get("exit_code")')" = "7" ] && ok "attempt records exit_code=7" || bad "attempt exit_code (expected 7)"

  echo "--- tick: worker killed externally (TERM) -> RX_EXIT_CODE>128 -> crashed reason=killed ---"
  # A co-tenant kill / oom-killer death now surfaces for triage instead of finalizing clean.
  kltoken="rxselftest-tickkilled-$$-$RANDOM"; klman="$tmp/tickkilled.json"; kllog="$tmp/tickkilled.log"
  klcmd="bash -c 'for i in \$(seq 1 120); do echo step \$i; sleep 1; done' $kltoken"
  mk1 "$klman" exp_001 pending "$kllog" "$kltoken" "$klcmd"
  tickpass --manifest "$klman" >/dev/null            # launch -> running
  sleep 1
  kill "$(field "$klman" 'e0["pid"]')" 2>/dev/null          # TERM the worker; rx_wrap records 143
  sleep $((RX_IDLE_THRESHOLD_S + 2))
  out=$(tickpass --manifest "$klman"); echo "$out"
  [ "$(field "$klman" 'e0["status"]')" = "crashed" ] && ok "external TERM -> crashed (surfaced, not completed)" || bad "killed-case status (expected crashed)"
  echo "$out" | grep -q "^CRASHED=exp_001 .*reason=killed" && ok "external TERM classified reason=killed" || bad "killed-case reason (expected killed)"

  echo "--- tick: instant crash -> flagged CRASHED, status crashed, exit 10 (NOT auto-resolved) ---"
  ctoken="rxselftest-tickcrash-$$-$RANDOM"; cman="$tmp/tickcrash.json"
  ccmd="bash -c 'echo Traceback; echo RuntimeError: boom; exit 1' $ctoken"
  mk1 "$cman" exp_001 pending "$tmp/tickcrash.log" "$ctoken" "$ccmd"
  out=$(tickpass --manifest "$cman"); rc=$?
  echo "$out"
  echo "$out" | grep -q "^TICK attention" && ok "crash -> 'TICK attention'" || bad "crash attention line"
  echo "$out" | grep -q "^CRASHED=exp_001 " && ok "crash emits CRASHED flag" || bad "CRASHED flag missing"
  [ "$rc" = "10" ] && ok "tick exit 10 on flagged anomaly" || bad "tick crash exit ($rc, expected 10)"
  [ "$(field "$cman" 'e0["status"]')" = "crashed" ] && ok "manifest status -> crashed (LLM owns the fix)" || bad "crash status (expected crashed)"

  echo "--- tick: corrupt manifest (exit 4, file untouched) ---"
  printf '{bad json' > "$tmp/corrupt.json"; before=$(cat "$tmp/corrupt.json")
  tickpass --manifest "$tmp/corrupt.json" >/dev/null 2>&1; rc=$?
  [ "$rc" = "4" ] && ok "corrupt manifest -> exit 4" || bad "corrupt exit ($rc, expected 4)"
  [ "$(cat "$tmp/corrupt.json")" = "$before" ] && ok "corrupt manifest left byte-untouched" || bad "corrupt manifest was modified"

  echo "--- tick: an already-crashed entry RE-SURFACES (missed-wakeup self-heal) ---"
  rman="$tmp/tickresurface.json"
  mk1 "$rman" exp_001 crashed "$tmp/none.log" "rxselftest-resurface-$$-$RANDOM" "true"
  out=$(tickpass --manifest "$rman"); rc=$?
  echo "$out"
  echo "$out" | grep -q "^CRASHED=exp_001 " && ok "crashed entry re-surfaces as CRASHED" || bad "crashed re-surface flag"
  [ "$rc" = "10" ] && ok "re-surface exit 10" || bad "re-surface exit ($rc, expected 10)"
  [ "$(field "$rman" 'e0["status"]')" = "crashed" ] && ok "re-surface keeps status crashed (no relaunch)" || bad "re-surface status (expected crashed)"

  echo "--- tick: running -> dead WITH a crash marker -> finalized crashed (pass-1 dead path) ---"
  dtoken="rxselftest-tickdie-$$-$RANDOM"; dman="$tmp/tickdie.json"; dlog="$tmp/tickdie.log"
  dcmd="bash -c 'echo step 1; sleep 2; echo \"Traceback (most recent call last)\"; echo \"RuntimeError: boom\"; exit 1' $dtoken"
  mk1 "$dman" exp_001 pending "$dlog" "$dtoken" "$dcmd"
  tickpass --manifest "$dman" >/dev/null            # launch -> running
  [ "$(field "$dman" 'e0["status"]')" = "running" ] && ok "die-case: launched to running" || bad "die-case: not running after launch"
  sleep $((RX_IDLE_THRESHOLD_S + 4))                        # let it crash and the log go idle past the floor
  out=$(tickpass --manifest "$dman"); rc=$?
  echo "$out"
  echo "$out" | grep -q "^CRASHED=exp_001 " && ok "die-case: dead+marker -> CRASHED flag" || bad "die-case CRASHED flag"
  [ "$(field "$dman" 'e0["status"]')" = "crashed" ] && ok "die-case: status -> crashed (not completed)" || bad "die-case status (expected crashed)"
  [ "$(field "$dman" 'e0["attempts"][0]["status"]')" = "crashed" ] && ok "die-case: attempt closed crashed" || bad "die-case attempt close"
  [ "$rc" = "10" ] && ok "die-case exit 10" || bad "die-case exit ($rc, expected 10)"

  echo "--- tick: running -> dead with log DELETED -> crashed/log_unreadable (never silently completed) ---"
  # A clean exit ALWAYS leaves a log, so a dead run with no readable log is an anomaly, not a completion.
  # Regression for the old tail()->[] path that mis-finalized such a run as "completed".
  utoken="rxselftest-ticknolog-$$-$RANDOM"; uman="$tmp/ticknolog.json"; ulog="$tmp/ticknolog.log"
  ucmd="bash -c 'for i in \$(seq 1 120); do echo step \$i; sleep 1; done' $utoken"
  mk1 "$uman" exp_001 pending "$ulog" "$utoken" "$ucmd"
  tickpass --manifest "$uman" >/dev/null            # launch -> running
  [ "$(field "$uman" 'e0["status"]')" = "running" ] && ok "nolog-case: launched to running" || bad "nolog-case: not running after launch"
  pkill -f "$utoken" 2>/dev/null                            # stop the run
  rm -f "$ulog"                                             # and remove its log: dead, but nothing to read
  sleep $((RX_IDLE_THRESHOLD_S + 2))                        # let proc clear + (no-GPU box) log idle past floor
  out=$(tickpass --manifest "$uman"); rc=$?
  echo "$out"
  echo "$out" | grep -q "^CRASHED=exp_001 .*reason=log_unreadable" && ok "nolog-case: dead+no-log -> reason=log_unreadable" || bad "nolog-case reason (expected log_unreadable)"
  [ "$(field "$uman" 'e0["status"]')" = "crashed" ] && ok "nolog-case: status -> crashed (NOT silently completed)" || bad "nolog-case status (expected crashed)"
  [ "$rc" = "10" ] && ok "nolog-case exit 10" || bad "nolog-case exit ($rc, expected 10)"

  # Regex pins for the two GPU-gate fixes (the local backend's CRASH table). Both reproduce a REAL
  # crash log on the running->dead path so a future regex edit that drops the marker is caught here.
  echo "--- tick: JAX/XLA OOM -> reason=oom (not mis-hinted 'exit'; gate fix) ---"
  otoken="rxselftest-tickoom-$$-$RANDOM"; oman="$tmp/tickoom.json"; olog="$tmp/tickoom.log"
  # XLA OOM says "RESOURCE_EXHAUSTED" (underscore) — the old "Resource exhausted" (space) missed it,
  # so the XlaRuntimeError wrapper matched the generic "exit" pattern -> reason=exit (wrong hint).
  ocmd="bash -c 'echo step 1; sleep 2; echo \"jaxlib.xla_extension.XlaRuntimeError: RESOURCE_EXHAUSTED: Out of memory while trying to allocate 8589934592 bytes\"; exit 1' $otoken"
  mk1 "$oman" exp_001 pending "$olog" "$otoken" "$ocmd"
  tickpass --manifest "$oman" >/dev/null            # launch -> running
  sleep $((RX_IDLE_THRESHOLD_S + 4))                        # crash + log idle -> dead
  out=$(tickpass --manifest "$oman"); echo "$out"
  echo "$out" | grep -q "^CRASHED=exp_001 .*reason=oom" && ok "JAX OOM classified reason=oom" || bad "JAX OOM reason (expected oom — regex regressed?)"
  [ "$(field "$oman" 'e0["status"]')" = "crashed" ] && ok "JAX OOM -> status crashed" || bad "JAX OOM status (expected crashed)"

  echo "--- tick: tyro typo -> reason=tyro, NOT silently completed (cardinal-sin gate fix) ---"
  ytoken="rxselftest-ticktyro-$$-$RANDOM"; yman="$tmp/ticktyro.json"; ylog="$tmp/ticktyro.log"
  # tyro's rich box says "Unrecognized options" and exits sys.exit(2) with NO traceback/Error token.
  # The old regex missed it -> crash_reason None -> a typo'd run was SILENTLY finalized "completed".
  ycmd="bash -c 'echo step 1; sleep 2; echo \"Unrecognized options: --lr-rate\"; exit 2' $ytoken"
  mk1 "$yman" exp_001 pending "$ylog" "$ytoken" "$ycmd"
  tickpass --manifest "$yman" >/dev/null            # launch -> running
  sleep $((RX_IDLE_THRESHOLD_S + 4))                        # crash + log idle -> dead
  out=$(tickpass --manifest "$yman"); echo "$out"
  [ "$(field "$yman" 'e0["status"]')" = "crashed" ] && ok "tyro typo -> status crashed (NOT silently completed)" || bad "tyro typo status (expected crashed — SILENT-COMPLETION REGRESSION)"
  echo "$out" | grep -q "^CRASHED=exp_001 .*reason=tyro" && ok "tyro typo classified reason=tyro" || bad "tyro typo reason (expected tyro — regex regressed?)"

  echo "--- tick: free-slot scheduling (2 pending, max_per_gpu=1 -> launch 1, backfill next tick) ---"
  bman="$tmp/tickbatch.json"
  b1="rxselftest-batch1-$$-$RANDOM"; b2="rxselftest-batch2-$$-$RANDOM"
  python3 - "$bman" "$b1" "$b2" "$tmp/b1.log" "$tmp/b2.log" <<'PYW'
import sys, json
mp, t1, t2, l1, l2 = sys.argv[1:6]
loop = "bash -c 'for i in $(seq 1 90); do echo step $i; sleep 1; done'"
json.dump({"schema_version":1,"experiment_name":"selftest","gpus":[0],"max_per_gpu":1,"env":{},
  "experiments":[
    {"id":"exp_001","swept_values":{},"batch":1,"gpu":0,"log":l1,"match_token":t1,"command":f"{loop} {t1}","status":"pending","attempts":[]},
    {"id":"exp_002","swept_values":{},"batch":1,"gpu":0,"log":l2,"match_token":t2,"command":f"{loop} {t2}","status":"pending","attempts":[]}]},
  open(mp,"w"), indent=2)
PYW
  out=$(tickpass --manifest "$bman"); echo "$out"
  nrun=$(field "$bman" 'sum(1 for e in m["experiments"] if e["status"]=="running")')
  npend=$(field "$bman" 'sum(1 for e in m["experiments"] if e["status"]=="pending")')
  [ "$nrun" = "1" ] && ok "free-slot: launches 1 of 2 (max_per_gpu=1)" || bad "free-slot launched $nrun (expected 1)"
  [ "$npend" = "1" ] && ok "free-slot: 1 stays pending (slot full)" || bad "free-slot pending $npend (expected 1)"
  pkill -f "$b1" 2>/dev/null                               # free the running slot
  # Wait on the CONDITION the finalizing tick keys on, never a clock: check.sh calls the run dead once
  # no token-bearing proc is left (PROC=gone) and — on a GPU-less box, where the GPU signal abstains —
  # the log is idle past the floor. Re-signal each round: pkill's single ps snapshot can miss a worker
  # rx_wrap forks just after it. Bounded at 3x the floor; past that the asserts below fail loud.
  waited=0
  while [ "$waited" -lt $((RX_IDLE_THRESHOLD_S * 15)) ]; do
    sleep 0.2; waited=$((waited + 1))
    [ -n "$(worker_pids_for_match "$b1")" ] && { pkill -f "$b1" 2>/dev/null; continue; }
    [ $(( $(now_epoch) - $(log_mtime_epoch "$tmp/b1.log") )) -ge "$RX_IDLE_THRESHOLD_S" ] && break
  done
  out=$(tickpass --manifest "$bman"); echo "$out"   # finalize freed run AND backfill pending, same tick
  # pkill TERMs the rx_wrap wrapper too (it carries the token), so the freed run is an external kill:
  # no RX_EXIT_CODE line (or 143 when the worker died first) -> crashed reason=killed, never completed.
  nkill=$(field "$bman" 'sum(1 for e in m["experiments"] if e["status"]=="crashed" and e.get("error_type")=="killed")')
  nrun=$(field "$bman" 'sum(1 for e in m["experiments"] if e["status"]=="running")')
  [ "$nkill" = "1" ] && ok "free-slot: freed (killed) run finalized crashed reason=killed" || bad "free-slot killed $nkill (expected 1)"
  [ "$nrun" = "1" ] && ok "free-slot: backfilled the freed slot same tick" || bad "free-slot backfill running $nrun (expected 1)"
  pkill -f "rxselftest-batch[^ ]*$own" 2>/dev/null

  echo "--- tick: missing gpus -> exit 4, manifest untouched (F4 fail-loud) ---"
  gman="$tmp/ticknogpu.json"
  python3 - "$gman" <<'PYW'
import sys, json
json.dump({"schema_version":1,"experiment_name":"selftest","max_per_gpu":1,"env":{},
  "experiments":[{"id":"exp_001","swept_values":{},"batch":1,"log":"x.log","match_token":"t","command":"true","status":"pending","attempts":[]}]},
  open(sys.argv[1],"w"), indent=2)
PYW
  gbefore=$(cat "$gman")
  tickpass --manifest "$gman" >/dev/null 2>&1; rc=$?
  [ "$rc" = "4" ] && ok "missing gpus -> exit 4 (fail loud, not silent GPU 0)" || bad "missing gpus exit ($rc, expected 4)"
  [ "$(cat "$gman")" = "$gbefore" ] && ok "missing gpus: manifest untouched" || bad "missing gpus manifest modified"

  echo "--- tick: pending with empty command -> CONTRADICTORY (verifies flag format) ---"
  ncman="$tmp/ticknocmd.json"
  mk1 "$ncman" exp_001 pending "$tmp/nocmd.log" "rxselftest-nocmd-$$-$RANDOM" ""
  out=$(tickpass --manifest "$ncman"); rc=$?
  echo "$out"
  echo "$out" | grep -q "^CONTRADICTORY=exp_001 " && ok "empty command -> CONTRADICTORY flag" || bad "no-command CONTRADICTORY flag"
  [ "$rc" = "10" ] && ok "no-command exit 10" || bad "no-command exit ($rc, expected 10)"

  echo "--- tick: alive but log frozen > stall_idle_s -> STALLED flag (hang detection) ---"
  # check.sh says alive (PROC found) while the log is silent; the pass must flag STALLED past stall_idle_s.
  stoken="rxselftest-tickstall-$$-$RANDOM"; sman="$tmp/tickstall.json"; slog="$tmp/tickstall.log"
  # One log line, then a SILENT compound loop: keeps the token-bearing bash alive (a `for` loop isn't
  # exec-optimized away the way a trailing `sleep` would be — which drops the token) while the log freezes.
  scmd="bash -c 'echo step 1; for i in \$(seq 1 120); do sleep 1; done' $stoken"
  python3 - "$sman" "$stoken" "$slog" "$scmd" <<'PYW'
import sys, json
mp, token, log, command = sys.argv[1:5]
json.dump({"schema_version":1,"experiment_name":"selftest","gpus":[0],"max_per_gpu":1,"env":{},
  "stall_idle_s":2,
  "experiments":[{"id":"exp_001","swept_values":{},"batch":1,"gpu":0,"log":log,
    "match_token":token,"command":command,"status":"pending","attempts":[]}]},
  open(mp,"w"), indent=2)
PYW
  tickpass --manifest "$sman" >/dev/null     # launch -> running (writes "step 1")
  [ "$(field "$sman" 'e0["status"]')" = "running" ] && ok "stall-case: launched to running" || bad "stall-case: not running after launch"
  sleep 4                                            # log now idle > stall_idle_s=2, process still alive
  out=$(tickpass --manifest "$sman"); rc=$?
  echo "$out"
  echo "$out" | grep -q "^STALLED=exp_001 " && ok "frozen log -> STALLED flag" || bad "STALLED flag missing (hang undetected)"
  [ "$rc" = "10" ] && ok "stall-case exit 10" || bad "stall-case exit ($rc, expected 10)"
  [ "$(field "$sman" 'e0["status"]')" = "running" ] && ok "stall-case: entry STAYS running (may be alive)" || bad "stall-case status (expected running, not finalized)"
  pkill -f "$stoken" 2>/dev/null

  echo "--- tick: stall_autokill (opt-in) — confirmed hang killed + relaunched once, parked crashed on repeat ---"
  # RX_FAKE_GPU_UTIL=0 stands in for nvidia-smi's util readout (lib.sh seam): the auto-kill requires a
  # CONFIRMED hang — util~0 AND step frozen across >=2 passes. Without the seam (no GPU box) util is
  # empty and the path conservatively degrades to the STALLED flag (covered by the stall case above).
  aktoken="rxselftest-tickak-$$-$RANDOM"; akman="$tmp/tickak.json"; aklog="$tmp/tickak.log"
  akcmd="bash -c 'echo step 1; for i in \$(seq 1 120); do sleep 1; done' $aktoken"
  python3 - "$akman" "$aktoken" "$aklog" "$akcmd" <<'PYW'
import sys, json
mp, token, log, command = sys.argv[1:5]
json.dump({"schema_version":1,"experiment_name":"selftest","gpus":[0],"max_per_gpu":1,"env":{},
  "stall_idle_s":2,"stall_autokill":True,
  "experiments":[{"id":"exp_001","swept_values":{},"batch":1,"gpu":0,"log":log,
    "match_token":token,"command":command,"status":"pending","attempts":[]}]},
  open(mp,"w"), indent=2)
PYW
  RX_FAKE_GPU_UTIL=0 tickpass --manifest "$akman" >/dev/null     # launch -> running (logs step 1, freezes)
  sleep 4
  out=$(RX_FAKE_GPU_UTIL=0 tickpass --manifest "$akman")         # stalled, but first sight of step=1 only
  echo "$out" | grep -q "^STALLED=exp_001 " && ok "autokill: baseline pass still flags (2-pass confirmation)" || bad "autokill killed on a single stalled pass"
  RX_FAKE_GPU_UTIL=0 tickpass --manifest "$akman" >/dev/null     # frozen pass 1 of 2
  out=$(RX_FAKE_GPU_UTIL=0 tickpass --manifest "$akman")         # frozen pass 2: confirmed -> kill + relaunch
  echo "$out"
  [ "$(field "$akman" 'e0["status"]')" = "running" ] && ok "autokill: hang killed and relaunched in the same tick" || bad "autokill relaunch (status $(field "$akman" 'e0["status"]'), expected running)"
  [ "$(field "$akman" 'len(e0["attempts"])')" = "2" ] && ok "autokill: second attempt opened" || bad "autokill attempts (expected 2)"
  [ "$(field "$akman" 'e0["attempts"][0]["error_type"]')" = "stall" ] && ok "autokill: first attempt closed as stall" || bad "autokill attempt error_type (expected stall)"
  grep -q '"by": "tick"' "$tmp/fix_log.json" && ok "autokill: fix_log.json records the auto-fix" || bad "autokill fix_log.json missing tick entry"
  sleep 4
  RX_FAKE_GPU_UTIL=0 tickpass --manifest "$akman" >/dev/null     # relaunched run freezes again: pass 1
  out=$(RX_FAKE_GPU_UTIL=0 tickpass --manifest "$akman")         # pass 2: second confirmed hang -> park
  echo "$out"
  echo "$out" | grep -q "^CRASHED=exp_001 .*reason=stall" && ok "autokill: repeat hang parked crashed reason=stall" || bad "autokill repeat-hang flag (expected CRASHED reason=stall)"
  [ "$(field "$akman" 'e0["status"]')" = "crashed" ] && ok "autokill: repeat hang -> status crashed (budget 1 relaunch)" || bad "autokill repeat status (expected crashed)"
  [ -z "$(worker_pids_for_match "$aktoken")" ] && ok "autokill: no surviving workers after park" || bad "autokill left workers alive"
  pkill -f "$aktoken" 2>/dev/null

  echo "--- tick: consecutive instant launch failures -> LAUNCH_STORM, draining halted ---"
  # A launch_failed takes no slot -> one systemic fault would drain ALL pending; must halt at 3 + flag.
  lman="$tmp/tickstorm.json"
  python3 - "$lman" "$$-$RANDOM" "$tmp" <<'PYW'
import sys, json
mp, salt, tmp = sys.argv[1:4]
fail = "bash -c 'exit 3'"   # instant exit -> launch_failed
json.dump({"schema_version":1,"experiment_name":"selftest","gpus":[0],"max_per_gpu":1,"env":{},
  "experiments":[
    {"id":f"exp_00{i}","swept_values":{},"batch":1,"gpu":0,"log":f"{tmp}/storm_{salt}_{i}.log",
     "match_token":f"rxselftest-storm-{salt}-{i}","command":f"{fail} rxselftest-storm-{salt}-{i}",
     "status":"pending","attempts":[]} for i in range(1,5)]},
  open(mp,"w"), indent=2)
PYW
  out=$(tickpass --manifest "$lman"); rc=$?
  echo "$out"
  echo "$out" | grep -q "^LAUNCH_STORM " && ok "storm: emits LAUNCH_STORM flag" || bad "LAUNCH_STORM flag missing"
  ncr=$(field "$lman" 'sum(1 for e in m["experiments"] if e["status"]=="crashed")')
  npd=$(field "$lman" 'sum(1 for e in m["experiments"] if e["status"]=="pending")')
  [ "$ncr" = "3" ] && ok "storm: halts after 3 failures (3 crashed)" || bad "storm crashed=$ncr (expected 3)"
  [ "$npd" = "1" ] && ok "storm: remaining pending NOT drained (1 pending)" || bad "storm pending=$npd (expected 1 — drained the whole list?)"
  [ "$rc" = "10" ] && ok "storm exit 10" || bad "storm exit ($rc, expected 10)"

  echo "--- tick: storm latches launch_hold — an UNATTENDED re-tick must NOT retry (daemon queue-burn guard) ---"
  # The supervisor runs a pass every interval with nobody watching, so a halt that lasted only one
  # pass would burn 3 fresh entries per pass all night: the latch must hold until someone clears it.
  [ "$(field "$lman" 'm.get("launch_hold", {}).get("reason")')" = "launch_storm" ] && ok "storm persisted launch_hold latch" || bad "launch_hold latch missing after storm"
  out=$(tickpass --manifest "$lman"); echo "$out"
  echo "$out" | grep -q "^LAUNCH_HOLD reason=launch_storm" && ok "latched re-tick emits LAUNCH_HOLD" || bad "LAUNCH_HOLD flag missing on latched re-tick"
  ncr=$(field "$lman" 'sum(1 for e in m["experiments"] if e["status"]=="crashed")')
  npd=$(field "$lman" 'sum(1 for e in m["experiments"] if e["status"]=="pending")')
  [ "$ncr" = "3" ] && ok "latch: no new launches attempted (still 3 crashed)" || bad "latch leaked a launch (crashed=$ncr, expected 3)"
  [ "$npd" = "1" ] && ok "latch: pending preserved for triage (1 pending)" || bad "latch pending=$npd (expected 1)"

  echo "--- tick: first-wave hold (>=3 crashed before ANY completion -> stop launching; self-clears on triage) ---"
  fwman="$tmp/tickfirstwave.json"; fwtoken="rxselftest-fw-$$-$RANDOM"
  python3 - "$fwman" "$fwtoken" "$tmp/fw.log" <<'PYW'
import sys, json
mp, token, log = sys.argv[1:4]
loop = "bash -c 'for i in $(seq 1 90); do echo step $i; sleep 1; done'"
exps = [{"id":f"exp_00{i}","swept_values":{},"batch":1,"gpu":0,"log":f"{log}.{i}","match_token":f"{token}-x{i}",
         "command":"true","status":"crashed","attempts":[]} for i in range(1,4)]
exps.append({"id":"exp_004","swept_values":{},"batch":1,"gpu":0,"log":log,"match_token":token,
             "command":f"{loop} {token}","status":"pending","attempts":[]})
json.dump({"schema_version":1,"experiment_name":"selftest","gpus":[0],"max_per_gpu":1,"env":{},
           "experiments":exps}, open(mp,"w"), indent=2)
PYW
  out=$(tickpass --manifest "$fwman"); echo "$out"
  echo "$out" | grep -q "^LAUNCH_HOLD reason=first_wave" && ok "first-wave hold flagged (3 crashed, 0 completed)" || bad "first-wave LAUNCH_HOLD missing"
  [ "$(field "$fwman" 'm["experiments"][3]["status"]')" = "pending" ] && ok "first-wave hold: pending NOT launched" || bad "first-wave hold leaked a launch"
  python3 - "$fwman" <<'PYW'
import sys, json
m = json.load(open(sys.argv[1]))
for e in m["experiments"][:3]: e["status"] = "failed"   # agent triage outcome: crashed -> failed
json.dump(m, open(sys.argv[1], "w"), indent=2)
PYW
  out=$(tickpass --manifest "$fwman"); echo "$out"
  [ "$(field "$fwman" 'm["experiments"][3]["status"]')" = "running" ] && ok "first-wave hold self-clears after triage (pending launched)" || bad "first-wave hold did not clear after triage"
  pkill -f "$fwtoken" 2>/dev/null

  echo "--- tick: project_root makes a relative command resolve regardless of the pass's cwd ---"
  # project_root pins the launch cwd (uv/relative paths). Prove it: a command that resolves ONLY from there.
  prdir="$tmp/proj"; mkdir -p "$prdir"
  printf 'for i in $(seq 1 120); do echo step $i; sleep 1; done\n' > "$prdir/marker.sh"
  prtoken="rxselftest-tickroot-$$-$RANDOM"; prman="$tmp/tickroot.json"; prlog="$tmp/tickroot.log"
  python3 - "$prman" "$prtoken" "$prlog" "$prdir" <<'PYW'
import sys, json
mp, token, log, root = sys.argv[1:5]
json.dump({"schema_version":1,"experiment_name":"selftest","gpus":[0],"max_per_gpu":1,"env":{},
  "project_root":root,
  "experiments":[{"id":"exp_001","swept_values":{},"batch":1,"gpu":0,"log":log,
    "match_token":token,"command":f"bash marker.sh {token}","status":"pending","attempts":[]}]},
  open(mp,"w"), indent=2)
PYW
  out=$( cd "$tmp" && tickpass --manifest "$prman" ); echo "$out"   # cwd=$tmp has NO marker.sh
  [ "$(field "$prman" 'e0["status"]')" = "running" ] && ok "project_root: relative command launched from foreign cwd" || bad "project_root: command did not resolve (cwd fix regressed?)"
  pkill -f "$prtoken" 2>/dev/null

  echo "--- L12: scripts/rx/checkin_guard.py --rules local | slurm ---"
  GUARDDIR="$SCRIPT_DIR/../../../scripts/rx"
  if [ -f "$GUARDDIR/checkin_guard.py" ]; then
    GUARDPY=$(cd "$GUARDDIR" && pwd)/checkin_guard.py
    guardrun() {  # guardrun <rules> <command> — the hook's stdout (empty = allowed)
      python3 - "$1" "$2" "$GUARDPY" <<'PYG'
import json, subprocess, sys
rules, command, guard = sys.argv[1:4]
proc = subprocess.run(["python3", guard, "--rules", rules], text=True, capture_output=True,
                      input=json.dumps({"tool_name": "Bash", "tool_input": {"command": command}}))
print(proc.stdout.strip())
PYG
    }
    dmiss=""
    for c in "kill -TERM 123" "pkill -f train" "git push origin"; do
      case "$(guardrun local "$c")" in *"check-in bounds"*) ;; *) dmiss="$dmiss [$c]" ;; esac
    done
    [ -z "$dmiss" ] && ok "L12 local rules deny kill/pkill/git push, citing the check-in bounds" || bad "L12 local rules let through:$dmiss"
    amiss=""
    for c in "echo killed" "grep stall_autokill x" "git log"; do
      [ -z "$(guardrun local "$c")" ] || amiss="$amiss [$c]"
    done
    [ -z "$amiss" ] && ok "L12 local rules allow killed/stall_autokill/git log" || bad "L12 local rules denied:$amiss"
    case "$(guardrun slurm "scancel 1")" in *"Invariant 14"*) ok "L12 slurm rules still deny scancel (no regression)" ;;
                                            *) bad "L12 slurm rules stopped denying scancel" ;; esac
    gout=$(printf 'not json at all' | python3 "$GUARDPY" --rules local); grc=$?
    { [ "$grc" = "0" ] && [ -z "$gout" ]; } && ok "L12 guard fails open on unparseable stdin" || bad "L12 guard did not fail open (rc=$grc out=$gout)"
  else
    echo "  note: scripts/rx/checkin_guard.py absent -> skipping L12"
  fi

  rm -f "$tmp/claude_hold"
  pkill -f "rxselftest-tick[^ ]*$own" 2>/dev/null
  pkill -f "rxselftest-batch[^ ]*$own" 2>/dev/null
  pkill -f "rxselftest-storm$own" 2>/dev/null
fi  # tick cases

echo
echo "RESULT: $pass passed, $fail failed"
[ "$fail" -eq 0 ] && echo "OVERALL: PASS" || echo "OVERALL: FAIL"
exit "$fail"
