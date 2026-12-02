#!/usr/bin/env python3
"""The test suites' stand-in for `claude -p` — the Python port of selftest.sh's stub (every test sets
`RX_CLAUDE_BIN` to this file; the real binary is never run from a test).

Control files live in `RX_STUB_DIR` (set by the test; this file's own directory otherwise):
    claude_calls     one JSON line per call: pid, argv, cwd, the whole env      (written by the stub)
    claude_signals   one line per signal the stub received (`TERM`)              (written by the stub)
    claude_resolves  one line per `rx.py resolve` the stub ran and its rc        (written by the stub)
    claude_hold      while it exists the stub blocks, polling — the test controls the run's length
    claude_result    the `result` text of the canned JSON (default: v1's "stub note: nothing needed.")
    claude_json      a whole stdout to print instead of the canned JSON (garbled/is_error cases)
    claude_rc        the exit code to return (default 0)
    claude_resolve   when present the stub closes every item the prompt lists, through `rx.py resolve`
                     with the env it was handed (the headless marker makes that `by=model`)
    claude_report    when present the stub writes its contents to <sweep_dir>/report.md before the
                     resolve loop — an empty file means a short report with no SLOT lines in it

SIGTERM is trapped and recorded, then the stub exits 143 — that is how a test proves the wrapper
sent TERM and nothing else.
"""

import json
import os
import re
import signal
import subprocess
import sys
import time

RX_PY = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "rx.py")

CANNED = {
    "type": "result",
    "subtype": "success",
    "is_error": False,
    "session_id": "stub-sess-0001",
    "num_turns": 2,
    "duration_ms": 1234,
    "total_cost_usd": 0.012,
    "result": "stub note: nothing needed.",
    "usage": {"input_tokens": 11, "output_tokens": 22, "cache_read_input_tokens": 33, "cache_creation_input_tokens": 44},
    "modelUsage": {"claude-opus-5": {"inputTokens": 11, "outputTokens": 22}},
}


def append(path: str, line: str) -> None:
    with open(path, "a") as f:
        f.write(line + "\n")


def read(path: str):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return None


def prompt_of(argv: list) -> str:
    return argv[argv.index("-p") + 1] if "-p" in argv and argv.index("-p") + 1 < len(argv) else ""


def sweep_dir_of(prompt: str) -> str | None:
    """The sweep dir named by the prompt's own resolve command — the only dir the stub ever writes to."""
    match = re.search(r"rx\.py resolve --sweep-dir (\S+) --item KEY", prompt)
    return match.group(1) if match else None


def write_report(ctl: str, prompt: str) -> None:
    """`claude_report`: the report.md a real run writes before it closes `done`."""
    sweep_dir = sweep_dir_of(prompt)
    if sweep_dir is None:
        return
    text = read(os.path.join(ctl, "claude_report")) or "# Report\n\nstub report: the sweep finished.\n"
    with open(os.path.join(sweep_dir, "report.md"), "w") as f:
        f.write(text)


def resolve_items(ctl: str, prompt: str) -> None:
    """Close every `KEY [Rn]` item the prompt lists, the way a real run would: `rx.py resolve`."""
    sweep_dir = sweep_dir_of(prompt)
    if sweep_dir is None:
        append(os.path.join(ctl, "claude_resolves"), "no resolve command in the prompt")
        return
    for key, _kind in re.findall(r"(\S+) \[(R\d)\]", prompt):
        proc = subprocess.run(
            [sys.executable, RX_PY, "resolve", "--sweep-dir", sweep_dir, "--item", key],
            capture_output=True,
            text=True,
            check=False,
        )
        append(os.path.join(ctl, "claude_resolves"), f"{key} rc={proc.returncode} {(proc.stdout + proc.stderr).strip()}")


def main() -> int:
    ctl = os.environ.get("RX_STUB_DIR") or os.path.dirname(os.path.abspath(__file__))
    argv = sys.argv[1:]
    append(
        os.path.join(ctl, "claude_calls"),
        json.dumps({"pid": os.getpid(), "argv": argv, "cwd": os.getcwd(), "env": dict(os.environ)}),
    )

    def on_term(_signum, _frame) -> None:
        append(os.path.join(ctl, "claude_signals"), "TERM")
        sys.exit(143)

    signal.signal(signal.SIGTERM, on_term)
    hold = os.path.join(ctl, "claude_hold")
    while os.path.exists(hold):
        time.sleep(0.1)
    if os.path.exists(os.path.join(ctl, "claude_report")):
        write_report(ctl, prompt_of(argv))
    if os.path.exists(os.path.join(ctl, "claude_resolve")):
        resolve_items(ctl, prompt_of(argv))
    canned_override = read(os.path.join(ctl, "claude_json"))
    if canned_override is not None:
        sys.stdout.write(canned_override)
    else:
        result = read(os.path.join(ctl, "claude_result"))
        sys.stdout.write(json.dumps({**CANNED, "result": CANNED["result"] if result is None else result}) + "\n")
    sys.stdout.flush()
    rc = read(os.path.join(ctl, "claude_rc"))
    return int(rc.strip()) if rc and rc.strip().isdigit() else 0


if __name__ == "__main__":
    sys.exit(main())
