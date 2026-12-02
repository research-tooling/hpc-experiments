#!/usr/bin/env python3
"""Backends: what a sweep IS on the box it runs on, behind one interface.

A backend is a MODULE (`rx.backends.local`, `rx.backends.slurm`) exposing this surface:
`name`, `supervisable`, `load`, `poll`, `launch`, `apply`, `breakers`, `start_argv`,
`report_skeleton`, `terminal`, `digest`, `flag_lines`. A module rather than a class because a
backend has no per-instance state: everything it knows is on disk in the sweep dir, and the
`Sweep` handle carries the paths.

Two of those carry arguments the supervisor relies on:
    apply(sw, plan, by="tick", locked=False) -> (ok, detail)
        `plan` is a `rx.triage.Plan` (decision "act": `action` from the backend's closed list, `params`
        with `experiment_id`, `error_type`, `fix`, ...). `by` names the fix_log writer (`tick` from the
        pass, `user`/`checkin` from `rx.py edit`). `locked=True` means the caller holds `tick.lock`
        already — the pass does, and `common.lock` is per open-file-description, so a nested take would
        wait out its deadline against the caller. Refusals are (False, why), never an exception; a
        `plan.action` outside the list is refused the same way.
        THREE states, not two: `ok` is True (landed), False (refused or did not land — the
        supervisor marks the item R2 "did not land"), or None (a SLURM burst that did not connect —
        rc 255, or the remote lock busy): nothing landed and nothing is known, so the supervisor leaves
        the item UNMARKED (no `triage=`, no `acted`), writes one `triage` event, and the next pass
        re-plans it; the pass's one burst is still spent. Local `apply` never returns None.
    report_skeleton(sw) -> str | None
        Both write the SLOT skeleton of `report.md` once (absent -> written, its path returned). SLURM
        fetches the manifest and fix log first and returns None, writing nothing, when a fetch fails or an
        entry is unfinished (P24: the `done` item then asks for the report). The supervisor derives the
        `done` item's kind from the return value plus the file's content.

Optional hooks a backend MAY expose (the supervisor asks with getattr; local has only `refusal`):
    bind_state(sw, state)   bind the backend's between-pass facts to `state.json["backend"]` (slurm)
    refusal(sw) -> str|None  why `rx.py start` may not spawn a clock for THIS sweep (courier mode; a
                             local manifest from before the supervisor)
    snapshot(sw) -> dict     what `status --refresh` shows instead of a poll (a read-only remote look)
    FLAG_KIND_WORDS          the category -> word map the `flags` alert names the new items with

This file holds only what the supervisor and the CLI need WITHOUT knowing which backend they talk
to: the exception a pass raises when the bookkeeping file cannot be read, the shape of one poll,
the grammar of the one status line, and the choice of backend for a directory.
"""

from __future__ import annotations

import dataclasses
import os


class ManifestUnreadable(Exception):
    """The sweep's bookkeeping file cannot be read, or names no GPU: nothing may be written.

    `detail` is exactly v1's text after `TICK error ` (`manifest_unreadable JSONDecodeError`,
    `no_gpus_in_manifest`), so the tests' pass driver (`tests/local_pass.py`) prints v1's `TICK error`
    line and the supervisor's `manifest_corrupt` item carries the same words. `reason` is its first token.
    """

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail
        self.reason = detail.split()[0] if detail.split() else "manifest_unreadable"


@dataclasses.dataclass
class Observation:
    """What one `poll` saw. `verdict` is about the OBSERVATION, not the sweep:

        ok         the backend observed and finalized; `flags` is what needs a decision
        transport  nothing is known (ssh 255 / timeout): the pass must not touch the outbox
        busy       nothing is known either — the remote tick.lock was held (flock -E 75): another
                   session mid-tick. Equally soft, but NOT a transport failure: the streak is untouched
        error      the tick itself failed (rc 1/2/4 remotely): the supervisor halts on it

    Whether the sweep is DONE is `digest`'s verdict, asked after `launch` — locally the launch loop
    changes the counts the answer depends on. `detail` carries the transport/error text.
    """

    verdict: str = "ok"
    flags: list = dataclasses.field(default_factory=list)
    detail: str = ""


def tick_line(verdict: str, line: str, flags) -> str:
    """v1's one rule for the summary head: any flag at all turns `TICK ok|done …` into `TICK attention …`.

    `line` is what `digest` returned (`TICK <verdict> pending=… …`); the counts tail is kept verbatim.
    """
    if not flags:
        return line
    head, _verdict, tail = line.split(" ", 2)
    return f"{head} attention {tail}"


def for_dir(sweep_dir: str):
    """The backend module for a sweep dir: a `pointer.json` is a SLURM mirror, else local.

    Imported lazily: the backend modules import this file for the two classes above.
    """
    if os.path.isfile(os.path.join(sweep_dir, "pointer.json")):
        from rx.backends import slurm  # noqa: PLC0415 — see docstring

        return slurm
    from rx.backends import local  # noqa: PLC0415 — see docstring

    return local
