"""rx.paths: the one module that spells where the stack lives and where its state goes.

The ~/.claude layout is pinned to the literals every prompt, hint, hook message and cron line carried
before the module existed: the owner's live setup must print exactly those bytes. The clone layout pins
what changes (the command path, the skill namespace) and what must not (state stays in the config dir).
"""

import json
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from rx import cli, paths  # noqa: E402


class PrivateLayoutTests(unittest.TestCase):
    """The stack at ~/.claude, no plugin manifest: today's strings, byte for byte."""

    def setUp(self):
        self.lay = paths.layout("/home/x/.claude", "/home/x", "/home/x/.claude", paths.read_plugin_name("/nonexistent"))

    def test_rx_command_is_the_historical_literal(self):
        self.assertEqual("python3 ~/.claude/scripts/rx.py", self.lay.rx_cmd)
        self.assertEqual("python3 ~/.claude/scripts/sweep_owner.py", self.lay.sweep_owner_cmd)

    def test_cron_line_and_install_hint_are_the_historical_literals(self):
        self.assertEqual(
            "*/15 * * * * python3 ~/.claude/scripts/rx.py survey >> ~/.claude/state/survey.log 2>&1", self.lay.cron_line
        )
        self.assertEqual("python3 ~/.claude/scripts/rx.py watchdog-install", self.lay.install_hint)

    def test_state_and_sessions_dirs_are_the_historical_ones(self):
        self.assertEqual("/home/x/.claude/state", self.lay.state_dir)
        self.assertEqual("/home/x/.claude/sessions", self.lay.sessions_dir)

    def test_no_plugin_manifest_means_no_skill_namespace(self):
        self.assertEqual("", self.lay.skill_ns)

    def test_files_sit_under_root(self):
        self.assertEqual("/home/x/.claude/scripts/rx.py", self.lay.rx_py)
        self.assertEqual("/home/x/.claude/scripts/detach.sh", self.lay.detach_sh)
        self.assertEqual("/home/x/.claude/skills/run-experiments/scripts", self.lay.run_experiments_scripts)
        self.assertEqual("/home/x/.claude/skills/slurm-experiments/scripts", self.lay.slurm_experiments_scripts)
        self.assertEqual("/home/x/.claude/skills/slurm-experiments/resources/clusters", self.lay.clusters_dir)

    def test_config_dir_defaults_to_home_dot_claude(self):
        self.assertEqual(self.lay, paths.layout("/home/x/.claude", "/home/x", None, None))


class CloneLayoutTests(unittest.TestCase):
    """A public clone with a plugin manifest: the command follows the clone, state stays in the config dir."""

    def setUp(self):
        self.lay = paths.layout("/home/x/src/hpc-experiments", "/home/x", "/home/x/.claude", "hpc-experiments")

    def test_rx_command_names_the_clone(self):
        self.assertEqual("python3 ~/src/hpc-experiments/scripts/rx.py", self.lay.rx_cmd)
        self.assertEqual(
            "*/15 * * * * python3 ~/src/hpc-experiments/scripts/rx.py survey >> ~/.claude/state/survey.log 2>&1",
            self.lay.cron_line,
        )

    def test_state_and_sessions_stay_in_the_config_dir(self):
        self.assertEqual("/home/x/.claude/state", self.lay.state_dir)
        self.assertEqual("/home/x/.claude/sessions", self.lay.sessions_dir)

    def test_skill_namespace_is_the_plugin_name(self):
        self.assertEqual("hpc-experiments:", self.lay.skill_ns)

    def test_plugin_name_is_read_from_the_manifest(self):
        with tempfile.TemporaryDirectory(prefix="rx-paths-") as root:
            self.assertIsNone(paths.read_plugin_name(root))
            os.makedirs(os.path.join(root, ".claude-plugin"))
            with open(os.path.join(root, ".claude-plugin", "plugin.json"), "w") as f:
                json.dump({"name": "hpc-experiments", "version": "0.1.0"}, f)
            self.assertEqual("hpc-experiments", paths.read_plugin_name(root))
            with open(os.path.join(root, ".claude-plugin", "plugin.json"), "w") as f:
                f.write("{not json")
            self.assertIsNone(paths.read_plugin_name(root), "a garbled manifest reads as no namespace")

    def test_a_custom_config_dir_carries_the_state(self):
        lay = paths.layout("/home/x/src/hpc-experiments", "/home/x", "/data/claude-config", None)
        self.assertEqual("/data/claude-config/state", lay.state_dir)
        self.assertEqual("/data/claude-config/sessions", lay.sessions_dir)
        self.assertEqual(
            "*/15 * * * * python3 ~/src/hpc-experiments/scripts/rx.py survey >> /data/claude-config/state/survey.log 2>&1",
            lay.cron_line,
        )


class CronLineQuotingTests(unittest.TestCase):
    def test_a_repo_path_with_a_space_or_percent_is_quoted_and_the_tilde_still_expands(self):
        lay = paths.layout("/home/x/my src/a%b", "/home/x", "/home/x/.claude", None)
        self.assertEqual(
            "*/15 * * * * python3 ~/'my src/a\\%b/scripts/rx.py' survey >> ~/.claude/state/survey.log 2>&1", lay.cron_line
        )
        outside = paths.layout("/opt/my src", "/home/x", "/home/x/.claude", None)
        self.assertIn("python3 '/opt/my src/scripts/rx.py' survey", outside.cron_line)


class DisplayTests(unittest.TestCase):
    def test_home_collapses_only_at_a_path_boundary(self):
        self.assertEqual("~/.claude", paths.display("/home/x/.claude", "/home/x"))
        self.assertEqual("~", paths.display("/home/x", "/home/x/"))
        self.assertEqual("/srv/xy/.claude", paths.display("/srv/xy/.claude", "/srv/x"))
        self.assertEqual("/opt/stack", paths.display("/opt/stack", "/home/x"))


class ModuleConstantsTests(unittest.TestCase):
    """The module constants are layout() applied to this process: ROOT is the tree this file is in."""

    def test_root_is_the_tree_holding_this_package(self):
        here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        if not os.environ.get("RX_HOME"):
            self.assertEqual(here, paths.ROOT)
        self.assertTrue(os.path.isfile(paths.RX_PY), paths.RX_PY)
        self.assertEqual("python3 " + paths.display(paths.RX_PY), paths.RX_CMD)


class MeasureAbsentTests(unittest.TestCase):
    """A distribution without scripts/rx/measure.py: the verb says so in one line and exits 2."""

    def test_measure_verb_without_its_module(self):
        import contextlib
        import io

        err, out = io.StringIO(), io.StringIO()
        # None in sys.modules makes the import fail exactly as an absent file does (ModuleNotFoundError
        # naming rx.measure), without touching the real file.
        with mock.patch.dict(sys.modules, {"rx.measure": None}):
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(out):
                rc = cli.main(["measure"])
        self.assertEqual(2, rc)
        self.assertEqual("", out.getvalue())
        self.assertEqual(["rx measure: the measure verb is not included in this distribution"], err.getvalue().splitlines())


if __name__ == "__main__":
    unittest.main()
