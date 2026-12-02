#!/usr/bin/env bash
# lib.sh — shared helpers for run-experiments launch/check scripts.
#
# Sourced by launch.sh, check.sh, selftest.sh. Targets local direct-launch on
# Linux + NVIDIA. SLURM/cluster/remote is a SEPARATE skill (out of scope here);
# a future skill can supply launch_slurm.sh/check_slurm.sh satisfying the same
# I/O contracts documented in launch.sh / check.sh.
#
# Tunables — fixed DEFAULTS/FLOORS, not per-run policy. The multi-signal verdict doesn't
# need them tuned; --idle-threshold exists only as an escape hatch for a pathologically
# slow-logging run.
#   RX_IDLE_THRESHOLD_S  log-idle floor (s) before a token-absent process is called dead;
#                        consulted ONLY when nvidia-smi is unavailable (else the GPU signal
#                        decides) (default 120; override via check.sh --idle-threshold)
#   RX_LAUNCH_WAIT_MAX   cap (s) on polling for the worker to appear after launch (default 10;
#                        launch.sh returns as soon as the worker shows up, so this is just a ceiling)

: "${RX_IDLE_THRESHOLD_S:=120}"
: "${RX_LAUNCH_WAIT_MAX:=10}"
# Prefix for nvidia-smi calls; preflight sets it to "timeout 10" when `timeout` exists, so a wedged
# driver can't hang a verdict (and with it the supervisor's whole pass). Empty default = bare call (unchanged behavior).
: "${RX_NVSMI_TIMEOUT:=}"

# preflight: assert the CORE primitives exist; detect optional nvidia-smi and the
# stat/mtime flavor. On a missing core primitive, print an unsupported verdict to
# stderr and return 1 — the caller emits VERDICT=unsupported and the agent escalates
# (we fail loud rather than silently misclassify on an unknown machine).
#
# Sets: HAVE_NVSMI (0/1), RX_MTIME_MODE (stat_c | date_r)
preflight() {
  local missing=""
  local c
  for c in ps awk date; do
    command -v "$c" >/dev/null 2>&1 || missing="$missing $c"
  done
  if [ -n "$missing" ]; then
    echo "preflight: missing core tools:$missing" >&2
    return 1
  fi

  # mtime flavor: GNU `stat -c %Y` preferred, else BSD-ish `date -r`.
  if stat -c %Y "$0" >/dev/null 2>&1; then
    RX_MTIME_MODE="stat_c"
  elif date -r "$0" +%s >/dev/null 2>&1; then
    RX_MTIME_MODE="date_r"
  else
    echo "preflight: no usable mtime tool (stat -c / date -r)" >&2
    return 1
  fi

  if command -v nvidia-smi >/dev/null 2>&1; then HAVE_NVSMI=1; else HAVE_NVSMI=0; fi
  # Bound nvidia-smi so a hung driver can't stall a verdict. Only when `timeout` exists — without it we
  # keep the bare call (prepending nothing) rather than risk the GPU signal silently abstaining.
  if command -v timeout >/dev/null 2>&1; then RX_NVSMI_TIMEOUT="timeout 10"; fi
  return 0
}

now_epoch() { date +%s; }

# log_mtime_epoch <path> -> epoch seconds, or 0 if the file is missing.
log_mtime_epoch() {
  local f="$1"
  [ -f "$f" ] || { echo 0; return; }
  if [ "${RX_MTIME_MODE:-stat_c}" = "date_r" ]; then
    date -r "$f" +%s 2>/dev/null || echo 0
  else
    stat -c %Y "$f" 2>/dev/null || echo 0
  fi
}

# worker_pids_for_match <token> -> newline-separated PIDs of REAL processes whose
# command line contains <token>, excluding our own monitoring machinery.
#
# This is the core robustness primitive. We scan `ps -e` and match the token
# as a LITERAL substring (a quoted `case` pattern — NOT a regex). The token is a slice
# of a user command and routinely carries `.`/`+`/`*`/`=` (e.g. `lr=1e+4`, `radius=2.0`),
# which a regex engine (`pgrep -f`, `grep -E`) would mis-handle: `.` matches a decoy run
# (false alive), `+`/`*` fail to match the real one (false dead -> relaunch collision).
# We then drop the caller's own processes, leaving the actual experiment process(es):
#   - the calling script ($$) and every process with exactly its argv: the subshells it forks for
#     `$(...)` and pipelines carry the caller's argv, whatever form its path took (relative, ~, /abs);
#   - every ancestor of $$ (a `bash -c "check.sh --match <token> ...; true"` parent carries the token);
#   - any argv that holds this scripts dir followed by a .sh (our launch/check/lib/selftest).
# Descendants of $$ are NOT dropped: launch.sh's own worker is one. One `ps -ww` snapshot (full argv
# even with a narrow COLUMNS in the environment, or a token at the end of a long line goes unseen).
# The token reaches awk through the environment, not `-v`, so awk's own argv never carries it.
# Liveness is thus a property of the EXPERIMENT (its token), never a single stored PID that can go
# stale (SE2/SE7/uv-launcher).
worker_pids_for_match() {
  ps -eww -o pid= -o ppid= -o args= 2>/dev/null \
    | RX_TOKEN="$1" RX_SELF="$$" RX_DIR="$SCRIPT_DIR/" awk '
        { a = $0; sub(/^ *[0-9]+ +[0-9]+ /, "", a); n++; pid[n] = $1; parent[$1] = $2; args[$1] = a }
        END {
          self = ENVIRON["RX_SELF"]; tok = ENVIRON["RX_TOKEN"]; dir = ENVIRON["RX_DIR"]
          for (p = parent[self]; p > 1; p = parent[p]) up[p] = 1
          for (i = 1; i <= n; i++) {
            p = pid[i]; a = args[p]
            if (p == self || a == args[self] || (p in up)) continue
            if (!index(a, tok)) continue                       # literal substring, no regex
            j = index(a, dir)
            if (j && index(substr(a, j + length(dir)), ".sh")) continue
            print p
          }
        }'
}

# gpu_compute_pids -> newline-separated PIDs currently holding GPU compute memory
# (empty if nvidia-smi is unavailable — the GPU signal then abstains).
gpu_compute_pids() {
  [ "${HAVE_NVSMI:-0}" = "1" ] || return 0
  $RX_NVSMI_TIMEOUT nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null \
    | awk 'NF{gsub(/ /,"");print}'
}

# pid_holds_gpu <pid> <compute-pids> -> 0 if the pid appears in the list gpu_compute_pids printed,
# else 1. The caller queries nvidia-smi once and tests every pid against that one list.
pid_holds_gpu() {
  local target="$1" p
  while IFS= read -r p; do [ "$p" = "$target" ] && return 0; done <<< "$2"
  return 1
}

# gpu_util <gpu_index> -> integer % utilization, or empty if nvidia-smi unavailable.
# RX_FAKE_GPU_UTIL: selftest seam — overrides the readout so the stall_autokill path (which
# requires a *confirmed* util~0 hang) is testable on a GPU-less box. Never set in production.
gpu_util() {
  [ -n "${RX_FAKE_GPU_UTIL:-}" ] && { echo "$RX_FAKE_GPU_UTIL"; return 0; }
  [ "${HAVE_NVSMI:-0}" = "1" ] || return 0
  $RX_NVSMI_TIMEOUT nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -i "$1" 2>/dev/null \
    | awk 'NF{gsub(/ /,"");print;exit}'
}

# last_step <log> -> best-effort latest progress integer (for cross-iteration stall
# detection), or empty. Uses grep -a (force text) so wandb ANSI/emoji don't mask it.
# Extracts the number ADJACENT to the keyword ("step 60000", "[step 60000]", "step=60000",
# "epoch 5") via -o, NOT the last integer on the line — a trailing "eval_length=578.4"
# would otherwise resolve to 4. Scans a generous tail because noisy logs (XLA autotuner
# dumps, wandb run-summary blocks) can bury the most recent progress line hundreds of lines
# above EOF, beyond a small window. Best-effort ONLY: liveness is decided by check.sh's
# multi-signal verdict, never by this; an occasional stray match (e.g. an autotuner
# "iteration N" before the first real step) is tolerable and GPU_UTIL guards the stall call.
last_step() {
  local f="$1"
  [ -f "$f" ] || return 0
  tail -n 2000 "$f" 2>/dev/null \
    | grep -aoiE '(step|epoch|iter[a-z]*|task)[^0-9]{0,3}[0-9]+' \
    | tail -n 1 \
    | grep -aoE '[0-9]+' \
    | tail -n 1
}
