#!/usr/bin/env bash
# launch.sh — deterministic local launch of one experiment (nohup, background).
#
# CONTRACT
#   In : --gpu <index>     GPU to pin via CUDA_VISIBLE_DEVICES (the ONLY GPU selector)
#        --log <path>      stdout+stderr destination
#        --match <token>   unique substring of the command (used to resolve the worker)
#        [--env "K=V;..."] extra env vars, ';'-separated (values may contain '=')
#        [--max-wait <s>]  ceiling (s) on polling for the worker to appear (default RX_LAUNCH_WAIT_MAX)
#        -- <command...>   the training command (argv, no shell metachars)
#   Out: KEY=VALUE lines —
#        WRAPPER_PID=<pid>  WORKER_PID=<pid>  PLACEMENT_OK=1|pending|unknown
#        VERDICT=launched|launch_failed|unsupported
#   Exit: 0 launched, 1 launch_failed (instant crash — read the log), 3 unsupported.
#   Side effect: the log's FIRST line is `RX_WRAPPER=1` and its LAST line on process exit is
#   `RX_EXIT_CODE=<rc>`, both written by the exit-code wrapper below — the advance pass finalizes dead
#   runs from this ground truth instead of inferring clean-vs-crash from crash-marker absence. A log
#   that opens with RX_WRAPPER=1 but has no RX_EXIT_CODE line lost its wrapper together with the run
#   (a reboot, a SIGKILL of the process group): the pass finalizes it crashed, reason=killed. A log
#   without the first line predates it and keeps the old negative test.
#
# Why a script: env-vars whose value ends in '=' (e.g. XLA_FLAGS=--xla_gpu_enable_command_buffer=)
# mis-parse as inline `VAR=val cmd`; `export "VAR=val"` splits on the FIRST '=' and is correct.
# And the worker is resolved by TOKEN (robust to bash-wrapper / `uv run` launcher PID indirection),
# not by trusting `$!`.

set -u
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=lib.sh
. "$SCRIPT_DIR/lib.sh"

GPU_IDX="" ; LOG="" ; MATCH="" ; ENV_STR="" ; WAIT_MAX="$RX_LAUNCH_WAIT_MAX" ; CMD=()
while [ $# -gt 0 ]; do
  case "$1" in
    --gpu) GPU_IDX="$2"; shift 2 ;;
    --log) LOG="$2"; shift 2 ;;
    --match) MATCH="$2"; shift 2 ;;
    --env) ENV_STR="$2"; shift 2 ;;
    --max-wait) WAIT_MAX="$2"; shift 2 ;;
    --) shift; CMD=("$@"); break ;;
    *) echo "launch.sh: unknown arg: $1" >&2; exit 2 ;;
  esac
done
if [ -z "$GPU_IDX" ] || [ -z "$LOG" ] || [ -z "$MATCH" ] || [ "${#CMD[@]}" -eq 0 ]; then
  echo "launch.sh: --gpu, --log, --match and '-- <command>' are required" >&2; exit 2
fi

if ! preflight; then echo "VERDICT=unsupported"; exit 3; fi

mkdir -p "$(dirname "$LOG")"

export CUDA_VISIBLE_DEVICES="$GPU_IDX"
export PYTHONUNBUFFERED=1
# Pin JAX GPU-first: cuda = default device, but cpu MUST stay listed or host callbacks
# (jax.debug.callback etc.) crash with "failed to find a local CPU device". Before the --env
# loop so --env can override; no-op for non-JAX. (Dead GPU silently falls back to CPU; add
# assert jax.default_backend()=="gpu" in the entrypoint to fail fast.)
case "$GPU_IDX" in ''|*[!0-9]*) : ;; *) export JAX_PLATFORMS=cuda,cpu ;; esac
if [ -n "$ENV_STR" ]; then
  oldifs="$IFS"; IFS=';'
  for pair in $ENV_STR; do
    [ -n "$pair" ] && export "${pair?}"
  done
  IFS="$oldifs"
fi

# Exit-code recording: nohup discards $?, so a clean-vs-crashed verdict would otherwise rest on
# log-content inference (a pattern list that needs a new entry per framework quirk — tyro's
# markerless sys.exit(2) nearly shipped as "completed" once). The wrapper opens the log with
# RX_WRAPPER=1 (the pass's proof that an RX_EXIT_CODE line is owed) and appends RX_EXIT_CODE=<rc>;
# argv passes through '"$@"' untouched, so shell metachars in args stay inert. The log is emptied
# first and then opened for APPEND: a trainer that also appends to this path through a handle of its
# own (a logging FileHandler, `tee -a`) would otherwise leave the wrapper's file offset behind the
# end of the file, and RX_EXIT_CODE would land in the middle of the log instead of at its end.
: > "$LOG"
nohup bash -c 'echo "RX_WRAPPER=1"; "$@"; rc=$?; echo "RX_EXIT_CODE=$rc"; exit "$rc"' rx_wrap "${CMD[@]}" >> "$LOG" 2>&1 &
WRAPPER_PID=$!

# Poll for the worker to appear (adapts to the real start time) up to WAIT_MAX seconds —
# return as soon as it shows up, or bail early if the spawned process already died.
workers=""
waited=0
while [ "$waited" -lt "$WAIT_MAX" ]; do
  sleep 1; waited=$((waited + 1))
  workers=$(worker_pids_for_match "$MATCH")
  [ -n "$workers" ] && break
  kill -0 "$WRAPPER_PID" 2>/dev/null || break
done

# Instant-crash detection: nothing matches the token AND the spawned pid is already gone.
if [ -z "$workers" ] && ! kill -0 "$WRAPPER_PID" 2>/dev/null; then
  echo "WRAPPER_PID=$WRAPPER_PID"
  echo "WORKER_PID="
  echo "PLACEMENT_OK=unknown"
  echo "VERDICT=launch_failed"
  exit 1
fi

# Resolve the worker by token. A `uv run python …` launcher ALSO carries "python" in its
# argv, at a LOWER pid than the trainer it forks — so prefer the NEWEST python match (the
# forked trainer), not the first; else the newest matching pid; else the spawned pid.
# (The rx_wrap exit-code wrapper above is one more token-bearing ancestor, again at a lower
# pid than anything it forks — the same newest-pid rule sees through it.)
# Assumes a forking launcher and monotonic PIDs (holds on Linux). This pid is only a record and
# the stop-kill target — liveness never trusts it: check.sh re-resolves workers by token every
# pass (worker_pids_for_match), so a mis-resolved pid here can't cause a false dead/alive verdict.
WORKER_PID=""
if [ -n "$workers" ]; then
  while IFS= read -r wp; do
    a=$(ps -ww -p "$wp" -o args= 2>/dev/null) || continue
    case "$a" in *python*) WORKER_PID="$wp" ;; esac          # no break: keep the last (newest) python
  done < <(printf '%s\n' "$workers" | sort -n)
  [ -z "$WORKER_PID" ] && WORKER_PID=$(printf '%s\n' "$workers" | sort -n | tail -n 1)
fi
[ -z "$WORKER_PID" ] && WORKER_PID="$WRAPPER_PID"

# Placement: best-effort. JAX grabs the GPU only after JIT, so "pending" is normal early on.
PLACEMENT_OK="unknown"
if [ "${HAVE_NVSMI:-0}" = "1" ]; then
  if pid_holds_gpu "$WORKER_PID" "$(gpu_compute_pids)"; then PLACEMENT_OK="1"; else PLACEMENT_OK="pending"; fi
fi

echo "WRAPPER_PID=$WRAPPER_PID"
echo "WORKER_PID=$WORKER_PID"
echo "PLACEMENT_OK=$PLACEMENT_OK"
echo "VERDICT=launched"
exit 0
