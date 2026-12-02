"""Where the runner stack lives and where its state goes: the one module that spells those paths.

Two directories, and they are not the same thing:

  ROOT        the tree that holds `scripts/` and `skills/` — this file is ROOT/scripts/rx/paths.py, so
              ROOT is derived from it, unless $RX_HOME names another one. Installed into the Claude config
              directory, that is for example ~/.claude; in a clone it is wherever the clone sits.
  CONFIG_DIR  the Claude config directory: $CLAUDE_CONFIG_DIR, else ~/.claude. Machine state
              (STATE_DIR: the sweep registry, the survey's files) and the harness's session registry
              (SESSIONS_DIR) live here, never under ROOT — in the public layout ROOT is a git clone,
              and a clone is no place for machine state.

Every command line the stack prints or injects (prompts, operator hints, hook messages, the cron
line) is built from RX_CMD and friends, which spell the path with the user's home collapsed to `~`.
With the stack at ~/.claude that is exactly `python3 ~/.claude/scripts/rx.py`, the string every
prompt carried before this module existed.

SKILL_NS is the prefix of a skill's slash command. Empty in a tree without a plugin manifest; in a
plugin (ROOT/.claude-plugin/plugin.json) it is the manifest's `name` and a colon, because the harness
names a plugin's skills `/<plugin>:<skill>`.

`layout(root, home, config_dir, plugin_name)` computes every derived value from its arguments and
touches no file, so a test can pin the strings for any layout; the module constants are that
function applied to this process. Stdlib only, and no import of any rx sibling: the hooks and
sweep_owner.py import this file too.
"""

from __future__ import annotations

import dataclasses
import json
import os
import shlex

PLUGIN_MANIFEST = os.path.join(".claude-plugin", "plugin.json")


def display(path: str, home: str | None = None) -> str:
    """`path` with `home` (default: this user's home) collapsed to `~`, only at a path boundary; any
    other path unchanged."""
    home = (HOME if home is None else home).rstrip(os.sep) or os.sep
    if path == home:
        return "~"
    if home != os.sep and path.startswith(home + os.sep):
        return "~" + path[len(home) :]
    return path


def shell_display(path: str, home: str | None = None) -> str:
    """`display(path)` quoted for a shell (and for cron, where `%` ends the command): the `~/` prefix stays
    outside the quotes so the shell still expands it, the rest goes through shlex.quote. A safe path is unchanged."""
    shown = display(path, home)
    head, rest = ("~/", shown[2:]) if shown.startswith("~/") else ("", shown)
    return (head + shlex.quote(rest)).replace("%", "\\%")


@dataclasses.dataclass(frozen=True)
class Layout:
    root: str
    home: str
    config_dir: str
    scripts_dir: str
    rx_py: str
    sweep_owner_py: str
    detach_sh: str
    run_experiments_scripts: str
    slurm_experiments_scripts: str
    clusters_dir: str
    state_dir: str
    sessions_dir: str
    skill_ns: str
    rx_cmd: str
    sweep_owner_cmd: str
    cron_line: str
    install_hint: str


def layout(root: str, home: str, config_dir: str | None = None, plugin_name: str | None = None) -> Layout:
    """Every derived path and command string for a stack at `root`, a user whose home is `home`, and a
    Claude config directory `config_dir` (default `<home>/.claude`). `plugin_name` is the name in
    ROOT's plugin manifest, or None when there is none (`read_plugin_name` reads it)."""
    config_dir = config_dir or os.path.join(home, ".claude")
    scripts_dir = os.path.join(root, "scripts")
    rx_py = os.path.join(scripts_dir, "rx.py")
    sweep_owner_py = os.path.join(scripts_dir, "sweep_owner.py")
    state_dir = os.path.join(config_dir, "state")
    rx_cmd = "python3 " + display(rx_py, home)
    return Layout(
        root=root,
        home=home,
        config_dir=config_dir,
        scripts_dir=scripts_dir,
        rx_py=rx_py,
        sweep_owner_py=sweep_owner_py,
        detach_sh=os.path.join(scripts_dir, "detach.sh"),
        run_experiments_scripts=os.path.join(root, "skills", "run-experiments", "scripts"),
        slurm_experiments_scripts=os.path.join(root, "skills", "slurm-experiments", "scripts"),
        clusters_dir=os.path.join(root, "skills", "slurm-experiments", "resources", "clusters"),
        state_dir=state_dir,
        sessions_dir=os.path.join(config_dir, "sessions"),
        skill_ns=f"{plugin_name}:" if plugin_name else "",
        rx_cmd=rx_cmd,
        sweep_owner_cmd="python3 " + display(sweep_owner_py, home),
        # `~` rather than an expanded path where the home allows it: the same line is installed on
        # every machine that shares this home, and cron's shell expands it per user.
        cron_line=(
            f"*/15 * * * * python3 {shell_display(rx_py, home)} survey >> "
            f"{shell_display(os.path.join(state_dir, 'survey.log'), home)} 2>&1"
        ),
        install_hint=rx_cmd + " watchdog-install",
    )


def read_plugin_name(root: str) -> str | None:
    """The `name` in ROOT/.claude-plugin/plugin.json, or None when there is no readable manifest."""
    try:
        with open(os.path.join(root, PLUGIN_MANIFEST), encoding="utf-8") as f:
            name = json.load(f).get("name")
    except (OSError, ValueError, AttributeError):
        return None
    return name if isinstance(name, str) and name else None


def _package_root() -> str:
    """ROOT from this file's own location: ROOT/scripts/rx/paths.py."""
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


HOME = os.path.expanduser("~")
ROOT = os.path.abspath(os.environ.get("RX_HOME") or _package_root())
CONFIG_DIR = os.environ.get("CLAUDE_CONFIG_DIR") or os.path.join(HOME, ".claude")
LAYOUT = layout(ROOT, HOME, CONFIG_DIR, read_plugin_name(ROOT))

SCRIPTS_DIR = LAYOUT.scripts_dir
RX_PY = LAYOUT.rx_py
RUN_EXPERIMENTS_SCRIPTS = LAYOUT.run_experiments_scripts
SLURM_EXPERIMENTS_SCRIPTS = LAYOUT.slurm_experiments_scripts
CLUSTERS_DIR = LAYOUT.clusters_dir
STATE_DIR = LAYOUT.state_dir
SESSIONS_DIR = LAYOUT.sessions_dir
SKILL_NS = LAYOUT.skill_ns
RX_CMD = LAYOUT.rx_cmd
SWEEP_OWNER_CMD = LAYOUT.sweep_owner_cmd
CRON_LINE = LAYOUT.cron_line
INSTALL_HINT = LAYOUT.install_hint
