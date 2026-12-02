#!/usr/bin/env python3
"""One pass of the local backend, for the tests only: `local.poll`, `local.launch` and `local.digest` under
`tick.lock`, the way the supervisor runs them, with the pass's lines printed and its exit code returned.

It exists because `rx.py tick` refuses a local sweep (only its supervisor advances one), while the bash
selftest (skills/run-experiments/scripts/selftest.sh) and test_local_backend.py still drive the shared pass
code one pass at a time with real processes and assert its stdout, exit codes and manifest fields. It is no
`rx.py` verb, and nothing outside the tests calls it. It refuses a folder that holds `state.json`: a
supervisor has run there, and a second writer of the manifest must never run beside one on a real sweep.

    python3 scripts/rx/tests/local_pass.py (--manifest M | --sweep-dir D)

stdout: the TICK line (`backends.tick_line`), then one line per flag (`local.flag_lines`).
exit:   0 ok/done · 10 attention · 2 usage · 3 refused (state.json) · 4 manifest unreadable (never written) ·
        5 tick.lock held past local.TICK_LOCK_SECS.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from rx import backends, common  # noqa: E402
from rx.backends import ManifestUnreadable, local  # noqa: E402

USAGE = "usage: local_pass.py (--manifest <path> | --sweep-dir <dir>)"


def main(argv) -> int:
    parser = argparse.ArgumentParser(prog="local_pass.py", add_help=False)
    parser.add_argument("--manifest")
    parser.add_argument("--sweep-dir")
    args, rest = parser.parse_known_args(argv)
    if rest or bool(args.manifest) == bool(args.sweep_dir):
        print(USAGE, file=sys.stderr)
        return 2
    manifest = os.path.abspath(args.manifest) if args.manifest else None
    sweep_dir = os.path.dirname(manifest) if manifest else os.path.abspath(args.sweep_dir)
    if os.path.exists(os.path.join(sweep_dir, "state.json")):
        print(
            f"local_pass.py: refused: {sweep_dir} holds state.json, so a supervisor has run there. This test driver "
            "never runs a pass in a supervisor's folder; give the case a folder of its own.",
            file=sys.stderr,
        )
        return 3
    try:
        sw = local.load(sweep_dir, manifest=manifest)
    except ManifestUnreadable as exc:
        print(f"TICK error {exc.detail}")
        return 4
    try:
        with sw.lock("tick.lock", local.TICK_LOCK_SECS):
            obs = local.poll(sw)
            launch_flags = local.launch(sw)
            verdict, line = local.digest(sw)
    except common.LockBusy:
        print(f"TICK error lock_timeout tick.lock held >{local.TICK_LOCK_SECS}s")
        return 5
    except ManifestUnreadable as exc:
        print(f"TICK error {exc.detail}")
        return 4
    flags = list(obs.flags) + list(launch_flags)
    print(backends.tick_line(verdict, line, flags))
    for flag_line in local.flag_lines(flags):
        print(flag_line)
    return 10 if flags else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
