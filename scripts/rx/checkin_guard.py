#!/usr/bin/env python3
"""PreToolUse hook for a headless check-in: deny the Bash commands a check-in may not run, and its
file writes outside the sweep folder or onto the runner's own files in it.

One engine, two rule sets, selected by ``--rules``:

``slurm`` (the default, so already-generated settings files keep working) is the slurm-experiments
set — the verbs Invariant 14 (SKILL.md) puts outside a check-in's reach. ``local`` is the
run-experiments set — the things the check-in bounds keep out of a local check-in's hands
(killing workers or the daemon, freeing or resetting a GPU, publishing commits). The slurm set
denies killing processes and freeing or resetting a GPU too: a SLURM check-in also runs on the
user's own machine, beside the supervisor.

Contract
--------
argv   : ``--rules slurm|local``; anything unrecognized falls back to the slurm set (see main).
         ``--allow-dir D``: the sweep folder; a file-writing tool whose target is outside it, or is one
         of the runner's own files in it (RUNNER_FILES, RUNNER_DIRS), is denied.
stdin  : one JSON object; fields used are ``tool_name``, ``tool_input.command`` (Bash),
         ``tool_input.file_path``/``tool_input.notebook_path`` (the write tools) and ``cwd``.
stdout : on a match, ``{"hookSpecificOutput": {"hookEventName": "PreToolUse",
         "permissionDecision": "deny", "permissionDecisionReason": "..."}}`` with exit 0.
         No match, another tool, a write with no ``--allow-dir``, or any error at all: nothing on
         stdout, exit 0.

Fail-open by construction: every path is wrapped so a crash in the guard can never block a tool
call. A guard that dies must be invisible, not fatal.

Matching runs on the RAW command string — deliberately NO quote-stripping and NO segmentation. A
check-in's forbidden verbs run on the CLUSTER, i.e. inside
``ssh <host> "... scancel 123 ..."``, and a sanitizing pass blanks that quoted span and sees an
innocent `ssh`. The price is that a literal mention inside a quoted note ("do not scancel") is
denied too; for these verbs that trade goes the right way round.

The write check (``--allow-dir``) covers the file-writing tools, because the per-spawn allow list
does not confine them: the user's own settings.json allows Edit under other paths too. Target and
folder both go through ``os.path.realpath``, so a symlink inside the folder that points out of it is
outside; a relative target is taken from the hook input's ``cwd``. Inside the folder, the runner's own
files (the manifest, state.json, the stop and lock files, `attention/`, ...) are denied as well, each
with the `rx.py` verb that changes it: only `rx.py` may change them, so its refusals under the
check-in marker cannot be undone with Edit. A Bash command that writes a file is not seen by this check.

`rx.py checkin` generates the per-run settings file that loads this hook, both backends alike
(write_settings), so the bounds ride along with every spawn instead of living only in the prompt.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

# ---------------------------------------------------------------- deny reasons

R_SCANCEL = (
    "`scancel` is denied in a headless check-in: cancelling jobs is a user-session decision "
    "(Invariant 14). Write the need — which jobs and why — into your note; a user session applies it."
)
R_SCONTROL = (
    "`scontrol` is denied in a headless check-in — even read-only forms are outside the whitelist "
    "(Invariant 14). Note what you wanted to inspect; the whitelisted remote reads are "
    "`rx.py remote tail`, `rx.py remote squeue` and `rx.py remote throttle`, whose "
    "ArrayTaskThrottle lines a user session runs."
)
R_HELPER_FAIL = (
    "`manifest_helper.py fail` is denied in a headless check-in: marking a run permanently failed "
    "is a user-session decision (Invariant 14). The whitelisted helper verbs are reset, escalate, "
    "adopt — anything beyond them goes into your note."
)
R_GIT_PUSH = (
    "`git push` is denied in a headless check-in (Invariant 14): a check-in never publishes commits. "
    "Put the diff and the need into your note; a user session pushes it."
)
R_OVERRIDE = (
    "`override-*` keywords approve launch gates, and a headless check-in never approves one "
    "(Invariant 14). Note the gate and what it would take to clear it, for the user."
)
R_KILL = (
    "killing workers or daemons is a user-session decision (check-in bounds in run-experiments "
    "SKILL.md, Invariant 14 in slurm-experiments SKILL.md); report the PID in the note instead."
)
R_LOCAL_PUSH = "a check-in never publishes commits (check-in bounds). Put the diff and the need into your note."
R_RAW_REMOTE = (
    "a raw ssh/scp/rsync command: remote reads go through `rx.py remote tail|squeue|throttle`, `rx.py fetch`, "
    "`rx.py push` (Invariant 14)."
)
R_DEVICE = (
    "freeing or resetting a GPU (`fuser -k`, `nvidia-smi --gpu-reset`/`-r`) is a user-session action (check-in "
    "bounds in run-experiments SKILL.md; resources/crash.md; Invariant 14 in slurm-experiments SKILL.md); name the "
    "GPU, the PID and the action needed in the note."
)
R_WRITE_OUTSIDE = (
    "`{tool}` on {path} is denied in a headless check-in: a check-in's writes stay under the sweep folder "
    "{root}. Anything else (the change and why) goes into your note; a user session applies it."
)
R_RUNNER_FILE = (
    "`{tool}` on {path} is denied in a headless check-in: {what} belongs to the runner, and only `rx.py` changes "
    "it — {verb}. Use that verb where your bounds allow it; otherwise put the change and why into your note, and "
    "a user session applies it."
)

R_MARKER = (
    "the check-in markers `RX_SLURM_CHECKIN` / `RX_LOCAL_CHECKIN` are what make `rx.py` refuse a check-in's "
    "forbidden verbs, and `RX_TEST_SEAMS` switches on test-only overrides; a command that names them, or clears the environment around `rx.py` (`env -i`, `env -u`, "
    "`exec -c`), is denied in a headless check-in. Put the need into your note; a user session runs it."
)

# ---------------------------------------------------------------- patterns

# The refusals key on the marker, and `rx.py` reads it from its own environment and from the exec-time environment of
# every ancestor process (`supervisor.checkin_caller`; `checkin.run_claude` makes `claude` a child subreaper, so a
# double fork or `setsid` stays below it). On Linux an empty or rebuilt environment (`env -u RX_SLURM_CHECKIN rx.py
# stop`, `RX_SLURM_CHECKIN= rx.py ...`, `env={}` in a script) therefore no longer lifts a refusal. These rules still
# deny any command that names a marker, and any `env` that clears or unsets variables (`env -i`, `env -u X`, `env -S`,
# `env -`, `--ignore-environment`, `--unset`) or `exec -c`: they close the same door early, and without `/proc`
# (macOS) the marker in the environment is all there is. What remains is asking a process outside the check-in's
# process tree to run the command (ssh to localhost, `systemd-run --user`, `at`, an already running tmux server).
# Literal mentions in a quoted note are denied too, the same trade as the other raw-string rules. A command that
# builds the name from pieces is not caught: the hook's bound is the rule set plus the settings file, not a sandbox.
RE_MARKER = re.compile(r"RX_(?:SLURM|LOCAL)_CHECKIN|RX_TEST_SEAMS")  # RX_TEST_SEAMS switches on the pointer `ssh_base` test seam
RE_ENV_CLEAR = re.compile(
    r"(?<![\w.-])env(?![\w.-])(?:\s+(?:-\S+|[A-Za-z_]\w*=\S*))*?\s+"
    r"(?:-[A-Za-z]*[iuS][A-Za-z]*|--ignore-environment|--unset\S*|--split-string\S*|-)(?![\w-])"
    r"|(?<![\w.-])exec\s+(?:-\w+\s+)*-[A-Za-z]*c[A-Za-z]*(?![\w-])"
)

# The `git push` shape: `git push`, `git -C <dir> push`, `git -c k=v push`, `git --git-dir <dir> push`,
# `git --work-tree <dir> push`, `git --no-pager push` — option words (with the values of those four)
# only between the two. A non-option word breaks the match, so `git log --grep push` and
# `git stash push` stay allowed, and so does a `push` that belongs to another tool (`rx.py push`).
# `git` is a word of its own or a path's last part (`/usr/bin/git`), never the tail of `.git`.
RE_GIT_PUSH = re.compile(r"(?<![\w.-])git(?![\w.-])(?:\s+(?:-[Cc]\s+\S+|--(?:git-dir|work-tree)\s+\S+|-\S+))*\s+push(?![\w-])")

# The kill verbs, segment-agnostic like the cluster verbs above: `kill`/`pkill`/`killall` as a
# whole word, so `autokill`, `killed` and `stall_autokill` (a manifest key a check-in legitimately
# reads and writes) stay allowed, while `ssh box "pkill -f train"` is caught inside the quoting.
RE_KILL = re.compile(r"(?<![\w-])(kill|pkill|killall)(?![\w-])")

# Freeing or resetting a GPU, segment-agnostic like the kill verbs, so `ssh box "nvidia-smi -r"` is caught
# inside the quoting: the program as a whole word, then the option as a whole word later in the same
# command (up to the next `|`, `;`, `&` or newline). CATCHES `nvidia-smi -r -i 0`, `sudo nvidia-smi
# --gpu-reset -i 1`, `fuser -k /dev/nvidia0`, `fuser -vk 8080/tcp`, `fuser --kill x`. Does NOT catch
# `nvidia-smi -rac` (application clocks), `nvidia-smi -q | grep -r x` (that `-r` is grep's), or
# `fuser -v /dev/nvidia0` (a read).
RE_GPU_RESET = re.compile(r"(?<![\w-])nvidia-smi(?![\w-])[^|;&\n]*?(?<![\w-])(?:--gpu-reset|-r)(?![\w-])")
RE_FUSER_KILL = re.compile(r"(?<![\w-])fuser(?![\w-])[^|;&\n]*?(?<![\w-])(?:--kill|-[A-Za-z]*k[A-Za-z]*)(?![\w-])")

# The remote-transport verbs, matched only as a COMMAND WORD — unlike the cluster verbs above, whose
# whole point is to be caught inside someone else's quoting. A command word here is: the start of the
# string, or just after `&&`/`||`/`;`/`|`/`&`/newline/`$(`/a backtick, with
# these prefixes stepped over: `sudo`, `command`, `time`, `nohup`, `exec`, `nice`, `setsid` (with their
# options), `env` (with options and assignments, or bare), a leading `VAR=value`, `timeout [opts] <n>`,
# `stdbuf <opts>`. The verb may be spelled as a path (`/usr/bin/ssh`, `./ssh`) or behind a backslash
# (`\ssh`). CATCHES `ssh h ls`, `rsync -az h:/a /b`, `cd x && ssh h ls`, `env -i ssh h`, `timeout 5 ssh h`,
# `scp`/`sftp` the same way. Does NOT catch: a mention inside a quoted note
# (`echo "use rsync later"`, `--fix "unreachable (ssh rc 255)"`) — the word is not in command position;
# an option (`--ssh-host h`); a longer word or path component (`sshfs`, `/opt/rsync-tools/x`); a `( … )`
# or `{ …; }` group, which reads the same as a parenthesis in a note; nor a command string run by another
# shell (`bash -c "ssh h"`, `eval ssh h`), which a rule on the raw string cannot tell from a note.
RE_RAW_REMOTE = re.compile(
    r"(?:^|[\n;|&]|\$\(|`)\s*"
    r"(?:(?:sudo|command|time|nohup|exec|nice|setsid)(?:\s+-[anu]\s+\S+|\s+-\S+)*\s+"
    r"|env(?:\s+-[uC]\s+\S+|\s+-\S+|\s+[A-Za-z_]\w*=\S*)*\s+"
    r"|[A-Za-z_]\w*=\S*\s+"
    r"|timeout(?:\s+-[sk]\s+\S+|\s+-\S+)*\s+\S+\s+"
    r"|stdbuf(?:\s+-[ioe]\s+\S+|\s+-\S+)*\s+"
    r"|(?:if|then|elif|else|do|while|until)\s+|[!{(]\s*)*"
    r"(?:\S*/)?\\?(?:ssh|scp|sftp|rsync)(?![\w./-])"
)

R_RESPAWN = (
    "starting a command outside this check-in's environment (`tmux`, `screen`, `systemd-run`, `crontab`, `at`, `batch`, "
    "`nohup`, `setsid`, `disown`, `daemonize`, and the namespace and sandbox launchers `unshare`, `nsenter`, `bwrap`, `chroot`, `firejail`, `systemd-nspawn`, `proot`, which hide the check-in's ancestors) is denied in a headless check-in: the new process would run without the "
    "check-in marker, and every `rx.py` refusal would lift with it. Put the need into your note; a user session runs it."
)

# The re-spawn verbs, matched as a COMMAND WORD in the same positions as RE_RAW_REMOTE (start, after `&&`/`||`/`;`/`|`/
# newline/`$(`/a backtick, behind `sudo`/`env`/`VAR=v`/`timeout`/... prefixes, as a path or behind a backslash), and
# also as the first word of the string a shell runs (`bash -c "tmux new -d ..."`, `eval "nohup ..."`). A mention inside
# a quoted note (`echo "use at 5pm"`, `--fix "at the node"`) is not in command position and stays allowed.
RE_RESPAWN = re.compile(
    r"(?:^|[\n;|&]|\$\(|`|(?:^|[\s;|&])(?:ba|z|da|k|a)?sh\s+-\w*c\s+[\"']|(?:^|[\s;|&])eval\s+[\"']?)\s*"
    r"(?:(?:sudo|command|time|exec|nice)(?:\s+-[anu]\s+\S+|\s+-\S+)*\s+"
    r"|env(?:\s+-[uC]\s+\S+|\s+-\S+|\s+[A-Za-z_]\w*=\S*)*\s+"
    r"|[A-Za-z_]\w*=\S*\s+"
    r"|timeout(?:\s+-[sk]\s+\S+|\s+-\S+)*\s+\S+\s+"
    r"|stdbuf(?:\s+-[ioe]\s+\S+|\s+-\S+)*\s+"
    r"|(?:if|then|elif|else|do|while|until)\s+|[!{(]\s*)*"
    r"(?:\S*/)?\\?(?:tmux|screen|systemd-run|systemd-nspawn|crontab|at|batch|nohup|setsid|disown|daemonize|unshare|nsenter|bwrap|chroot|firejail|proot)(?![\w./-])"
)

CHECKS = {
    "slurm": (
        (re.compile(r"(?<![\w-])scancel(?![\w-])"), R_SCANCEL),
        (re.compile(r"(?<![\w-])scontrol(?![\w-])"), R_SCONTROL),
        # `fail` as the action word of `rx.py edit`: after `edit` come only options with their values
        # (`--sweep-dir /m`), so `fail` inside a `--fix` text or an `--id` value is not the action.
        (
            re.compile(
                r"manifest_helper\.py\s+fail(?![\w-])"
                r"|rx\.py\s+edit(?:\s+--?[\w-]+(?:=\S+|\s+\S+))*\s+fail(?![\w-])"
            ),
            R_HELPER_FAIL,
        ),
        (RE_GIT_PUSH, R_GIT_PUSH),
        (re.compile(r"(?<![\w-])override-\w+"), R_OVERRIDE),
        (RE_RAW_REMOTE, R_RAW_REMOTE),
        (RE_RESPAWN, R_RESPAWN),
        (RE_KILL, R_KILL),
        (RE_GPU_RESET, R_DEVICE),
        (RE_FUSER_KILL, R_DEVICE),
        (RE_MARKER, R_MARKER),  # last: a more specific reason (an `env -i ssh h` is a raw remote) wins
        (RE_ENV_CLEAR, R_MARKER),
    ),
    "local": (
        (RE_KILL, R_KILL),
        (RE_GPU_RESET, R_DEVICE),
        (RE_FUSER_KILL, R_DEVICE),
        (RE_GIT_PUSH, R_LOCAL_PUSH),
        (RE_RAW_REMOTE, R_RAW_REMOTE),  # the local runner has no remote at all: no ssh/scp/rsync either
        (RE_RESPAWN, R_RESPAWN),
        (RE_MARKER, R_MARKER),
        (RE_ENV_CLEAR, R_MARKER),
    ),
}


def find_violation(command, rules="slurm"):
    """Return a deny reason, or None. Checks run in order; first match wins."""
    for pattern, reason in CHECKS.get(rules) or CHECKS["slurm"]:
        if pattern.search(command):
            return reason
    return None


# The file-writing tools and the input field that names each one's target: the installed Claude Code's
# own list (Write, Edit, MultiEdit, NotebookEdit; 2.1.322). `rx.checkin` builds the hook's matcher from it.
WRITE_TOOLS = {"Edit": "file_path", "MultiEdit": "file_path", "Write": "file_path", "NotebookEdit": "notebook_path"}

# The runner's own files in the sweep folder, each with the `rx.py` verb that changes it. The write tools
# may create anything else there (`diagnosis_<id>.md`, `report.md`, notes under `checkins/`, a new
# attempt's sbatch under `stage/sbatch/`), never these: an Edit that drops `launch_hold` from the manifest,
# sets `sweep_status` or creates the stop file would undo what `rx.py` refuses under the check-in marker.
# The names are the literals the runner code uses (rx.checkin's SETTINGS_NAME and LOCK_NAME are its only
# constants among them); test_checkin pins this table against every file name in that code, so a new
# runner file cannot go unlisted. Written out rather than imported: the hook runs on every tool call of a
# check-in and must stay stdlib-only and fail open.
RUNNER_FILES = {
    "manifest.json": "`rx.py edit` (`rx.py checkin --enable/--disable` for its check-in block)",
    "pointer.json": "`rx.py register` (`rx.py checkin --enable/--disable` for its check-in block)",
    "state.json": "the supervisor writes it; `rx.py stop`, `rx.py resume` and `rx.py start` set `sweep_status`",
    "remote_manifest.json": "`rx.py fetch --what manifest`",
    "fix_log.json": "`rx.py edit` appends to it on a local sweep, `rx.py fetch --what fixlog` copies it on a mirror",
    "checkins.jsonl": "the check-in wrapper records this run itself when it ends",
    "events.jsonl": "every `rx.py` verb appends its own events",
    "checkin.settings.json": "`rx.py checkin` rewrites it at every spawn",
    "supervisor.stop": "`rx.py stop`",
    "supervisor.lock": "the supervisor holds it while it runs; no verb writes it",
    "tick.lock": "a supervisor pass, `rx.py edit` or `rx.py status --refresh` holds it; no verb writes it",
    "checkin.lock": "the check-in wrapper holds it while a check-in runs; no verb writes it",
    "heartbeat": "the supervisor beats it; `rx.py start` starts one",
    "supervisor.log": "the supervisor writes it",
}
# Directories of the sweep folder that belong to the runner as a whole, everything under them included.
RUNNER_DIRS = {"attention": "`rx.py resolve` closes an item, `rx.py edit` acts on one, the supervisor parks them"}


# Files a later Claude Code session loads as instructions or settings, and the files a push sends to the cluster as
# code or manifest. Matched by shape: `CLAUDE.md`/`CLAUDE.local.md` at any depth, anything under a `.claude/`
# folder, `stage/runner/**` and `stage/manifest.json`.
CLAUDE_LOADED = {"CLAUDE.md", "CLAUDE.local.md"}
PUSHED_CODE_DIRS = {("stage", "runner"): "`stage/runner/` is the code a push sends to the cluster"}
PUSHED_CODE_FILES = {("stage", "manifest.json"): "`stage/manifest.json` is the manifest a push sends to the cluster"}
R_PUSHED = "`rx.py push` sends it to the cluster, so a check-in's edit would run there unreviewed"
R_LOADED = "Claude Code loads it into later sessions as instructions, so a check-in's edit would steer them"


def runner_file(target: str, root: str) -> tuple[str, str] | None:
    """(what the reason calls the runner's file, the verb that changes it) when `target` is one of the runner's
    own files in the sweep folder `root`, else None. Both paths are resolved, and `target` lies under `root`."""
    parts = os.path.relpath(target, root).split(os.sep)
    if parts[0] in RUNNER_DIRS:
        return f"everything under `{parts[0]}/`", RUNNER_DIRS[parts[0]]
    if len(parts) == 1 and parts[0] in RUNNER_FILES:
        return f"`{parts[0]}`", RUNNER_FILES[parts[0]]
    if parts[-1] in CLAUDE_LOADED or ".claude" in parts:
        return f"`{'/'.join(parts)}`", R_LOADED
    if tuple(parts[:2]) in PUSHED_CODE_DIRS and len(parts) > 2:
        return f"everything under `{'/'.join(parts[:2])}/`", R_PUSHED
    if tuple(parts) in PUSHED_CODE_FILES:
        return f"`{'/'.join(parts)}`", R_PUSHED
    return None


def write_violation(tool_name: str, tool_input: dict, cwd, allow_dir: str | None) -> str | None:
    """Return a deny reason for a write whose target is outside `allow_dir` or is one of the runner's own
    files in it (RUNNER_FILES, RUNNER_DIRS), or None.

    No `allow_dir`, a tool that is not a write tool, or no target path: None (no opinion; the tool
    itself rejects a call without a path). `~` is expanded before the path is resolved."""
    if not allow_dir or tool_name not in WRITE_TOOLS:
        return None
    path = tool_input.get(WRITE_TOOLS[tool_name])
    if not isinstance(path, str) or not path.strip():
        return None
    path = os.path.expanduser(path)
    if not os.path.isabs(path):
        path = os.path.join(cwd if isinstance(cwd, str) and cwd else os.getcwd(), path)
    target = os.path.realpath(path)
    root = os.path.realpath(allow_dir)
    if os.path.commonpath([target, root]) != root:
        return R_WRITE_OUTSIDE.format(tool=tool_name, path=target, root=root)
    owned = runner_file(target, root)
    if owned is None:
        return None
    return R_RUNNER_FILE.format(tool=tool_name, path=target, what=owned[0], verb=owned[1])


def violation(payload: dict, rules: str, allow_dir: str | None) -> str | None:
    """The deny reason for one hook input, or None: the write check for a file-writing tool, the
    command rules for Bash, nothing for any other tool."""
    tool_name = payload.get("tool_name")
    tool_input = payload.get("tool_input") or {}
    if tool_name in WRITE_TOOLS:
        return write_violation(tool_name, tool_input, payload.get("cwd"), allow_dir)
    if tool_name != "Bash":
        return None
    command = tool_input.get("command")
    if not isinstance(command, str) or not command.strip():
        return None
    return find_violation(command, rules)


def main():
    # Argument parsing is inside the fail-open wrapper on purpose: an argv this build does not
    # know must degrade to the slurm set, never to a crash that blocks the run's Bash call.
    rules = "slurm"
    try:
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--rules", choices=sorted(CHECKS), default="slurm")
        known, _ = parser.parse_known_args()
        rules = known.rules
    except (Exception, SystemExit):
        rules = "slurm"
    # `--allow-dir` has its own parser, so a `--rules` value this build rejects does not also drop the
    # write check; a failure here leaves it None, which is no write check at all (fail open).
    allow_dir = None
    try:
        dir_parser = argparse.ArgumentParser(add_help=False)
        dir_parser.add_argument("--allow-dir", default=None)
        allow_dir = dir_parser.parse_known_args()[0].allow_dir
    except (Exception, SystemExit):
        allow_dir = None
    try:
        payload = json.loads(sys.stdin.read())
        reason = violation(payload, rules, allow_dir)
        if reason is None:
            return
        sys.stdout.write(
            json.dumps(
                {
                    "hookSpecificOutput": {
                        "hookEventName": "PreToolUse",
                        "permissionDecision": "deny",
                        "permissionDecisionReason": reason,
                    }
                }
            )
        )
    except Exception:
        return  # fail open: a broken guard must never block a Bash call


if __name__ == "__main__":
    try:
        main()
    except Exception:
        pass
    sys.exit(0)
