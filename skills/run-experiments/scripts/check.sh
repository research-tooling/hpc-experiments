#!/usr/bin/env bash
# check.sh — deterministic liveness/terminal verdict for one experiment.
#
# CONTRACT
#   In : --match <token>   unique substring of the launch command (the durable handle)
#        --log <path>      the experiment's log file
#        [--pid <pid>]     last-known worker pid (corroboration only; never trusted alone)
#        [--gpu <index>]   assigned GPU (for utilization readout)
#        [--idle-threshold <s>] override the log-idle floor (s); consulted ONLY when
#                          nvidia-smi is unavailable (otherwise the GPU signal decides) —
#                          a fixed escape hatch for a pathologically slow-logging run on a
#                          GPU-less box; normally unset (default 120).
#   Out: KEY=VALUE lines on stdout —
#        VERDICT=alive|dead|contradictory|unsupported
#        PROC=found|gone   GPU=held|released|unknown   LOG_IDLE_S=<int>
#        GPU_UTIL=<int|>   LAST_STEP=<int|>   LOG_MTIME=<epoch>   WORKERS=<pids csv|>
#   Exit: 0 for alive/dead/contradictory, 3 for unsupported.
#
# Verdict precedence: the process TOKEN is the primary signal; GPU and log corroborate.
#   PROC found                -> alive
#   PROC gone + GPU held      -> contradictory (a live run we missed by token, or a GPU leak)
#   PROC gone + GPU released  -> dead (two independent signals agree; a fresh log mtime is
#                                just the clean-exit / wandb-finish write, NOT a sign of life)
#   PROC gone + no nvidia-smi -> fall back to log idle: fresh -> contradictory, idle past floor -> dead
# This preserves the Rule-12 / SE7 guard (never mark a live run dead): a live run holds its
# GPU (-> held -> contradictory), or on a GPU-less box keeps logging (-> fresh -> contradictory).
# The agent escalates on contradictory rather than guessing; log content is progress only.

set -u
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=lib.sh
. "$SCRIPT_DIR/lib.sh"

PID="" ; MATCH="" ; GPU_IDX="" ; LOG=""
while [ $# -gt 0 ]; do
  case "$1" in
    --pid) PID="$2"; shift 2 ;;
    --match) MATCH="$2"; shift 2 ;;
    --gpu) GPU_IDX="$2"; shift 2 ;;
    --log) LOG="$2"; shift 2 ;;
    --idle-threshold) RX_IDLE_THRESHOLD_S="$2"; shift 2 ;;
    *) echo "check.sh: unknown arg: $1" >&2; exit 2 ;;
  esac
done
if [ -z "$MATCH" ] || [ -z "$LOG" ]; then
  echo "check.sh: --match and --log are required" >&2; exit 2
fi

if ! preflight; then echo "VERDICT=unsupported"; exit 3; fi

# ---- proc signal (token-based, excludes our own machinery) ----
workers=$(worker_pids_for_match "$MATCH")
workers_csv=$(printf '%s' "$workers" | awk 'NF{a=a sep $0; sep=","} END{print a}')
if [ -n "$workers" ]; then PROC="found"; else PROC="gone"; fi

# ---- log signal ----
log_mtime=$(log_mtime_epoch "$LOG")
now=$(now_epoch)
if [ "$log_mtime" -gt 0 ] 2>/dev/null; then idle=$(( now - log_mtime )); else idle=999999; fi

# ---- gpu signal (abstains to "unknown" when nvidia-smi is unavailable) ----
GPU_STATE="unknown"
if [ "${HAVE_NVSMI:-0}" = "1" ]; then
  GPU_STATE="released"
  gpu_pids=$(gpu_compute_pids)   # one query per call: each query can wait out the 10 s timeout
  if [ -n "$workers" ]; then
    while IFS= read -r wp; do pid_holds_gpu "$wp" "$gpu_pids" && GPU_STATE="held"; done <<< "$workers"
  fi
  if [ "$GPU_STATE" = "released" ] && [ -n "$PID" ]; then
    pid_holds_gpu "$PID" "$gpu_pids" && GPU_STATE="held"   # stored pid may still hold memory (cleanup lag)
  fi
fi

util=""
if [ -n "$GPU_IDX" ]; then util=$(gpu_util "$GPU_IDX"); fi   # gpu_util abstains itself (or honors the selftest seam)

step=$(last_step "$LOG")

# ---- verdict ----
# Precedence (table in header): PROC+GPU outrank log mtime when nvidia-smi is available.
# A clean exit's fresh log must not veto a death PROC+GPU agree on — the old log-first
# order misfired as `contradictory` on every clean completion.
if [ "$PROC" = "found" ]; then
  VERDICT="alive"
elif [ "$GPU_STATE" = "held" ]; then
  VERDICT="contradictory"            # gone by token but GPU still computing -> live-but-unmatched, or a leak
elif [ "$GPU_STATE" = "released" ]; then
  VERDICT="dead"                     # gone AND GPU released: two signals agree; fresh log is the exit write
else                                 # nvidia-smi unavailable -> can't corroborate; fall back to log idle
  if [ "$idle" -lt "$RX_IDLE_THRESHOLD_S" ]; then
    VERDICT="contradictory"          # process gone but log written recently
  else
    VERDICT="dead"                   # proc gone + log idle past floor (no GPU signal to corroborate)
  fi
fi

echo "VERDICT=$VERDICT"
echo "PROC=$PROC"
echo "GPU=$GPU_STATE"
echo "LOG_IDLE_S=$idle"
echo "GPU_UTIL=$util"
echo "LAST_STEP=$step"
echo "LOG_MTIME=$log_mtime"
echo "WORKERS=$workers_csv"
exit 0
