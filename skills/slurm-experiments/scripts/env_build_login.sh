#!/usr/bin/env bash
# scripts/env_build_login.sh — Step 1.6b's environment build on a login node (`env_build: login`).
#
# The skill runs THIS script (as a `run_in_background` Bash call) instead of composing a remote command: every
# value is validated here, the build script travels to the remote shell on stdin (`bash -s`), and the values
# arrive as quoted positional arguments, so nothing a repository file contains (a `.python-version` of
# `3.12; curl x | sh`) is ever parsed as shell code on the login node. The 30-minute limit runs ON THE LOGIN NODE
# (`timeout -k 30s`): a limit on the local ssh client alone would leave the remote `uv sync` running.
#
# Usage:
#   bash env_build_login.sh --cluster deucalion --ssh-host deucalion --root /abs/project --pyver 3.12 \
#        [--uv /abs/path/to/uv] [--uv-cache /abs/dir] [--uv-python-dir /abs/dir]
#
# --uv absent: uv is resolved remotely with `bash -lc 'command -v uv'` and the path is printed (UV=...), so the
# user can record it in the cluster YAML.
# The cluster YAML must set `env_build: login` (override the directory with ENV_BUILD_CLUSTERS_DIR; shorten the
# remote limit with ENV_BUILD_TIMEOUT, e.g. 45s — tests only).
#
# stdout (KEY=VALUE): CLUSTER=, UV=<resolved path|>, PYVER=, VERDICT=built|timeout|arch_mismatch|uv_missing|failed
# stderr: progress and, on a failure, the last 40 lines of the build output.
# Exit: 0 built; 124 stopped at the limit (incomplete); 3 login node is not x86_64; 4 uv not found; 2 bad
# arguments; 1 any other failure (ssh included).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
# shellcheck source=./lib.sh
. "$SCRIPT_DIR/lib.sh"

CLUSTER="" HOST="" ROOT="" PYVER="" UV="" UV_CACHE="" UV_PYDIR=""
LIMIT="${ENV_BUILD_TIMEOUT:-30m}"
CLUSTERS_DIR="${ENV_BUILD_CLUSTERS_DIR:-$SCRIPT_DIR/../resources/clusters}"

die_args() { echo "REASON=$1" >&2; echo "VERDICT=failed"; exit 2; }

while [ $# -gt 0 ]; do
    [ $# -ge 2 ] || die_args "missing value for $1"
    case "$1" in
        --cluster)        CLUSTER="$2" ;;
        --ssh-host)       HOST="$2" ;;
        --root)           ROOT="$2" ;;
        --pyver)          PYVER="$2" ;;
        --uv)             UV="$2" ;;
        --uv-cache)       UV_CACHE="$2" ;;
        --uv-python-dir)  UV_PYDIR="$2" ;;
        *) die_args "unknown arg: $1" ;;
    esac
    shift 2
done

[ -n "$CLUSTER" ] && [ -n "$HOST" ] && [ -n "$ROOT" ] && [ -n "$PYVER" ] || die_args "--cluster, --ssh-host, --root and --pyver are required"
[[ "$CLUSTER" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || die_args "bad --cluster: $CLUSTER"
[[ "$HOST" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || die_args "bad --ssh-host (a plain ssh alias: letters, digits, . _ -)"
[[ "$PYVER" =~ ^[0-9]+(\.[0-9]+){0,2}$ ]] || die_args "bad --pyver (the project's .python-version must be like 3.12 or 3.12.4)"
[[ "$LIMIT" =~ ^[0-9]+[smh]?$ ]] || die_args "bad ENV_BUILD_TIMEOUT"
check_path() {  # absolute, safe characters only, no `..` component
    local what="$1" value="$2"
    [[ "$value" =~ ^/[A-Za-z0-9._/+@:=-]+$ ]] || die_args "bad $what: an absolute path of letters, digits and . _ / + @ : = - only"
    case "/$value/" in */../*) die_args "bad $what: no .. components" ;; esac
}
check_path --root "$ROOT"
[ -z "$UV" ] || check_path --uv "$UV"
[ -z "$UV_CACHE" ] || check_path --uv-cache "$UV_CACHE"
[ -z "$UV_PYDIR" ] || check_path --uv-python-dir "$UV_PYDIR"

YAML="$CLUSTERS_DIR/$CLUSTER.yaml"
[ -f "$YAML" ] || die_args "no cluster file $YAML"
[ "$(cluster_yaml_get "$YAML" env_build)" = "login" ] || die_args "$CLUSTER does not set env_build: login; build in a job (sbatch-templates.md, Environment build job)"

# What the login node runs. Read from stdin by `bash -s`; the values are $1..$6.
read -r -d '' REMOTE_SCRIPT <<'REMOTE' || true
set -euo pipefail
root=$1 pyver=$2 uv=$3 uv_cache=$4 uv_pydir=$5 limit=$6
arch=$(uname -m)
if [ "$arch" != x86_64 ]; then
    echo "login node is $arch, not x86_64: wheels built here would not load on the GPU nodes"
    exit 3
fi
if [ -z "$uv" ]; then
    uv=$(bash -lc 'command -v uv' </dev/null) || uv=""
    case "$uv" in /*) ;; *) echo "uv not found on the login node (bash -lc 'command -v uv' gave: ${uv:-nothing})"; exit 4 ;; esac
fi
echo "UV=$uv"
cd "$root"
body='
set -euo pipefail
[ -z "$2" ] || export UV_CACHE_DIR="${UV_CACHE_DIR:-$2}"
[ -z "$3" ] || export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$3}"
"$1" sync --frozen --python "$4" --no-progress
.venv/bin/python -c "import sys; print(sys.executable, sys.version.split()[0])"
'
set +e
timeout -k 30s "$limit" bash -c "$body" env-build "$uv" "$uv_cache" "$uv_pydir" "$pyver" </dev/null
rc=$?
exit "$rc"
REMOTE

SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ServerAliveCountMax=2 -o LogLevel=ERROR
     -o IdentityAgent=none -o ForwardAgent=no -o ClearAllForwardings=yes -o PermitLocalCommand=no)
REMOTE_CMD="bash -s -- $(printf '%q ' "$ROOT" "$PYVER" "$UV" "$UV_CACHE" "$UV_PYDIR" "$LIMIT")"

OUT="$(mktemp)"
trap 'rm -f "$OUT"' EXIT
echo "INFO building the environment of $ROOT on $CLUSTER's login node (remote limit $LIMIT)" >&2
set +e
# A backstop on the ssh client only; the real limit is the remote `timeout` above.
timeout -k 30s 40m "${SSH[@]}" -- "$HOST" "$REMOTE_CMD" <<<"$REMOTE_SCRIPT" >"$OUT" 2>&1
rc=$?
set -e

RESOLVED="$(sed -n 's/^UV=//p' "$OUT" | head -n 1)"
verdict=failed
case "$rc" in
    0)        verdict=built ;;
    124|137)  verdict=timeout ;;
    3)        verdict=arch_mismatch ;;
    4)        verdict=uv_missing ;;
esac
if [ "$rc" -ne 0 ]; then
    tail -n 40 "$OUT" >&2
fi
case "$verdict" in
    built)    echo "INFO environment built (uv: ${RESOLVED:-unknown})" >&2 ;;
    timeout)  echo "REASON=build stopped at the $LIMIT limit, incomplete: the .venv may be half-built" >&2 ;;
    arch_mismatch) echo "REASON=the login node is not x86_64; tell the user" >&2 ;;
    uv_missing)    echo "REASON=uv not found on the login node; pass --uv <absolute path>" >&2 ;;
    *)        echo "REASON=build failed (exit $rc); the tail of its output is above" >&2 ;;
esac
echo "CLUSTER=$CLUSTER"
echo "UV=$RESOLVED"
echo "PYVER=$PYVER"
echo "VERDICT=$verdict"
case "$verdict" in
    built) exit 0 ;;
    timeout) exit 124 ;;
    arch_mismatch) exit 3 ;;
    uv_missing) exit 4 ;;
    *) exit 1 ;;
esac
