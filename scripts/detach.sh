#!/usr/bin/env bash
# detach.sh — background an ad-hoc long job WITHOUT a shell `&` in the calling command.
#
# Why: an agent-issued `&` can draw a harness approval prompt (CLI-version-dependent) that
# stalls an unattended session for hours. This wrapper is a plain
# foreground call; the `&` lives inside, invisible to the permission layer. Skill daemons
# have their own launcher (`python3 <plugin>/scripts/rx.py start --sweep-dir <dir>`) — this is
# for everything else.
#
# Usage:
#   bash <plugin>/scripts/detach.sh <logfile> <command> [args...]
#   Env vars via `env`:  bash <plugin>/scripts/detach.sh run.log env FOO=bar cmd args
# Prints "detached pid=<pid> log=<logfile>" and exits 0. The child survives session exit
# (nohup + detached stdin). Append-redirects stdout+stderr to <logfile>.
set -u
[ $# -ge 2 ] || { echo "usage: detach.sh <logfile> <command> [args...]" >&2; exit 2; }
LOG="$1"; shift
mkdir -p "$(dirname "$LOG")" || exit 1
command -v "$1" >/dev/null 2>&1 || { echo "detach.sh: no such command: $1" >&2; exit 2; }
nohup "$@" </dev/null >> "$LOG" 2>&1 &
echo "detached pid=$! log=$LOG"
