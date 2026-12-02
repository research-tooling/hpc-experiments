"""What `rx.py status` tells its reader to do: the `next:`, `in flight:`, `holds:` and `waiting fixes:` lines.

A session used to derive these from the status fields with a table in the skill text. The table lives here
now, so the reader gets one line per question, and the wording follows who asks: a headless check-in is told
the step it may take, a user session the step it may take.

    next            the step for the state of the sweep's clock (alive, hanging, dead, stopped, halted,
                    crashed, done, never started, a cluster with no supervisor by design)
    in flight       the open items a check-in run holds right now: another session leaves them alone
    holds           the open items the supervisor waits on by itself (a full GPU, an exit it cannot tell
                    from a live run yet): nobody has to act on them while it is alive
    waiting fixes   entries `escalated` with a written diagnosis that no open item covers any more

Read-only: nothing here writes, locks or runs a command.
"""

from __future__ import annotations

import glob
import os
import time

from rx import common, registry

# A check-in's child takes `checkin.lock` within a second of the hand-out. For this long after a hand-out an
# item with no record counts as held even when the lock is free: the child has not reached the lock yet.
SPAWN_START_SECS = 60.0

DIAGNOSIS_GLOB = "diagnosis_*.md"


def stale_after(sw) -> float:
    """Seconds of supervisor silence that mean a dead or hanging clock on this sweep (`common.stale_secs`)."""
    return common.stale_secs(sw.backend, getattr(sw, "poll_secs", None))


def in_flight(sw, items, now: float | None = None) -> dict | None:
    """The open items a check-in run holds now, or None: {"ids", "stamp", "age_s", "wait_s"}.

    An item is held when its hand-out stamp has no record in `checkins.jsonl`, the hand-out is younger than
    the longest a run may take (`timeout_secs` + grace, `outbox.handed`'s bound), and a check-in is running
    (`checkin.lock` is held) or the hand-out is seconds old. The lock is what makes this hold after the
    supervisor exited: the run outlives a `done`, a halt or a stop. A run that died without a record
    releases the lock, so its items stop reading as held without waiting out the bound.
    """
    now = time.time() if now is None else now
    recorded = {r.get("stamp") for r in sw.records() if isinstance(r, dict)}
    bound = float(sw.limits.get("timeout_secs") or common.DEFAULT_CHECKIN_LIMITS["timeout_secs"]) + common.HANDED_GRACE_SECS
    running = bool(registry.checkin_running(sw.dir))
    held = []
    for item in items:
        stamp = item.get("handed_stamp")
        handed_at = common._epoch(item.get("handed_at"))
        if not stamp or stamp in recorded or handed_at is None:
            continue
        age = now - handed_at
        if age < bound and (running or age < SPAWN_START_SECS):
            held.append((handed_at, str(stamp), str(item.get("id"))))
    if not held:
        return None
    newest_at, newest_stamp, _key = max(held)
    return {
        "ids": sorted(key for _at, _stamp, key in held),
        "stamp": newest_stamp,
        "age_s": round(now - newest_at),
        "wait_s": max(0, round(bound - (now - newest_at))),
    }


def supervisor_holds(items, now: float | None = None) -> list:
    """The open items the supervisor waits on by itself: [{"id", "why", "held_s"}].

    A hold is the pass's own wait (`triage.verdict == "hold"` and no kind): a full GPU under the memory gate,
    a memory wait a session handed over with `rx.py edit wait-memory`, a contradiction younger than the idle
    floor. Each pass looks again and acts once the reason is gone, and a hold that does not end gets a kind
    and becomes a question (`triage._hold_or_residue`). The item list alone shows `kind=None`, which a reader
    takes for an item nobody has looked at.
    """
    now = time.time() if now is None else now
    held = []
    for item in items:
        triage = item.get("triage") if isinstance(item.get("triage"), dict) else {}
        if item.get("kind") or triage.get("verdict") != "hold":
            continue
        since = common._epoch(triage.get("since"))
        held.append(
            {
                "id": str(item.get("id")),
                "why": str(triage.get("why") or "no reason recorded"),
                "held_s": None if since is None else max(0, round(now - since)),
            }
        )
    return sorted(held, key=lambda h: h["id"])


def waiting_fixes(sw, items, now: float | None = None) -> dict:
    """Entries a user session still owes a fix: {"ids", "unknown", "manifest_age_s"}.

    `ids` are the entries whose status is `escalated`, whose `diagnosis_<id>.md` is in the sweep dir, and
    which no open item names. A headless check-in stops at that write-up, so these entries are otherwise
    visible nowhere: the item was closed by the escalate. Local reads the sweep's manifest; a mirror reads
    its fetched `remote_manifest.json`, and without one the ids go to `unknown` (the status is not on this
    machine). `manifest_age_s` is that copy's age on a mirror, None locally.
    """
    now = time.time() if now is None else now
    prefix, suffix = DIAGNOSIS_GLOB.split("*")
    diagnosed = sorted(
        os.path.basename(path)[len(prefix) : -len(suffix)] for path in glob.glob(os.path.join(sw.dir, DIAGNOSIS_GLOB))
    )
    out = {"ids": [], "unknown": [], "manifest_age_s": None}
    if not diagnosed:
        return out
    covered = {str(item.get("experiment_id")) for item in items if item.get("experiment_id") is not None}
    diagnosed = [exp_id for exp_id in diagnosed if exp_id not in covered]
    if sw.backend == "local":
        path = getattr(sw, "manifest", None) or sw.path("manifest.json")
    else:
        path = sw.path("remote_manifest.json")
        try:
            out["manifest_age_s"] = round(now - os.path.getmtime(path))
        except OSError:
            out["unknown"] = diagnosed
            return out
    doc = common.read_json(path)
    entries = doc.get("experiments") if isinstance(doc, dict) else None
    if not isinstance(entries, list):
        out["unknown"] = diagnosed
        return out
    status = {str(e.get("id")): e.get("status") for e in entries if isinstance(e, dict)}
    out["ids"] = [exp_id for exp_id in diagnosed if status.get(exp_id) == "escalated"]
    return out


def _keys(items, test) -> list:
    return sorted(str(item.get("id")) for item in items if test(str(item.get("id") or ""), str(item.get("category") or "")))


def _never_started(sw, backend, headless: bool) -> str:
    """The step for a sweep dir with no `state.json`: no supervisor has ever run on it."""
    d = sw.dir
    if sw.backend == "slurm":
        if os.path.isfile(sw.path("stage", "manifest.json")):
            return (
                "never approved: stage/manifest.json is still staged and nothing was pushed. Rerun the remote "
                "gates and the plan table (setup.md Steps 3.6-3.7)."
            )
        if os.path.isfile(sw.path("stage", "manifest.pushed.json")):
            if headless:
                return "approved and pushed, never started. Report it: starting a sweep is a user session's."
            return f"approved and pushed, never started: `rx.py tick --sweep-dir {d}`, then `rx.py start --sweep-dir {d}`."
        if headless:
            return "no supervisor has run on this mirror. Report it: starting one is a user session's."
        return (
            "no supervisor has run on this mirror and nothing is staged (a mirror registered for a sweep that "
            f"exists on the cluster): `rx.py resume --sweep-dir {d}` starts its supervisor."
        )
    refusal = getattr(backend, "refusal", None)
    why = refusal(sw) if callable(refusal) else None
    if isinstance(why, str) and why:
        return f"not continued, and `rx.py start` refuses it: {why} Report what the folder shows and leave it as it is."
    doc = common.read_json(getattr(sw, "manifest", None) or sw.path("manifest.json"))
    entries = doc.get("experiments") if isinstance(doc, dict) else None
    unfinished = [e for e in entries or [] if isinstance(e, dict) and e.get("status") not in common.TERMINAL_LOCAL]
    if not unfinished:
        return "every experiment is terminal and no supervisor ever ran: nothing to start."
    if headless:
        return "no supervisor was ever started. Report it: starting a sweep is a user session's."
    return (
        f"no supervisor was ever started: `rx.py start --sweep-dir {d}` starts it on the manifest as it is "
        "(no rediscovery, no new manifest)."
    )


def next_step(
    sw,
    backend,
    state: dict,
    alive: bool,
    beat: dict | None,
    beat_age,
    items,
    *,
    headless: bool,
    has_state: bool,
    courier: bool,
    foreign_host: str | None,
    held=(),
) -> str:
    """One instruction for the state of this sweep's clock. Pure: every fact comes in as an argument.

    `held` are the item ids a running check-in holds (`in_flight`). A user session's step for a halted or
    crashed sweep works on the item that names the cause, so it waits for that run's note when the run has it.
    """
    wait = "After the note of the check-in that holds it now (the `in flight:` line): "
    d = sw.dir
    if courier:
        return (
            "no supervisor by design (courier cluster): never start, resume or --refresh. Status is the last TICK "
            "line the user pasted, else the newest remote_manifest.json in the mirror with its age."
        )
    if not has_state:
        return _never_started(sw, backend, headless)
    status = state.get("sweep_status")
    there = f" On host {foreign_host}: this machine may not start or resume it." if foreign_host else ""
    if status == "done":
        return (
            "finished. The supervisor exited by design, so a dead heartbeat is normal. Never resume, except after "
            "a diagnosed fix reset entries."
        )
    if status == "stopped":
        if headless:
            return "stopped on purpose. Report it and restart nothing."
        return f"stopped on purpose. Report it; `rx.py resume --sweep-dir {d}` only when the user asks.{there}"
    if status == "halted":
        causes = _keys(items, lambda key, category: category.endswith("_halt") or category == "tick_error")
        named = f"halted by {', '.join(causes)}" if causes else "halted, and no open item names the cause (read events.jsonl)"
        if headless:
            return f"{named}. Do what that item's instruction says and leave it open. Never resume: that is a user session's."
        return (
            f"{named}. {wait if set(causes) & set(held) else ''}Fix the cause its instruction names "
            f"(`rx.py attention`), then `rx.py resume --sweep-dir {d} --acknowledge-halt`, which closes the item. "
            f"Do not ask first, unless the fix needs clearly more compute than the approved plan.{there}"
        )
    if status == "crashed":
        causes = _keys(items, lambda key, category: key == "supervisor_error-pass" or category == "manifest_corrupt")
        named = (
            f"the supervisor gave up: {', '.join(causes)}"
            if causes
            else "the supervisor gave up, and no open item names the cause (read supervisor.log)"
        )
        if headless:
            return f"{named}. Report it and restart nothing: a user session fixes the cause and resumes."
        others = [k for k in _keys(items, lambda key, category: category == "supervisor_error") if k not in causes]
        rest = f" The resume leaves {', '.join(others)} open: each is closed by its own instruction." if others else ""
        return (
            f"{named}. {wait if set(causes) & set(held) else ''}Fix what that item's excerpt names, then "
            f"`rx.py resume --sweep-dir {d}`, which closes it, without asking.{rest}{there}"
        )
    # sweep_status is `running`
    if foreign_host:
        return (
            f"this sweep's supervisor runs on host {foreign_host}: its process cannot be seen from this machine, so "
            "`alive=no` here says nothing. Read the heartbeat age, and run status on that host before any restart."
        )
    limit = stale_after(sw)
    pid = (beat or {}).get("pid")
    stale_items = _keys(items, lambda key, category: category == "supervisor_dead")
    if alive and beat_age is not None and float(beat_age) <= limit:
        line = f"none for the clock: the supervisor (pid {pid}) owns it."
        if stale_items:
            line += (
                f" The open {', '.join(stale_items)} is stale (the survey restarted the supervisor): "
                f"`rx.py resolve --sweep-dir {d} --item {stale_items[0]}`."
            )
        return line
    if alive:
        return (
            f"the supervisor hangs: pid {pid} is alive, but its heartbeat is {common.age_text(beat_age)} old "
            f"(limit {int(limit)}s). Report the pid and leave an open supervisor_dead item open. Ending the process "
            "is a kill, which only a user session does."
        )
    verb = "resume" if sw.backend == "slurm" else "start"
    return (
        f"the supervisor is dead on a running sweep: `rx.py {verb} --sweep-dir {d}` restarts it (run it alone, in a "
        "foreground call). `refused: already running` means the survey restarted it first: read status again."
    )


def unreadable(sweep_dir: str, headless: bool) -> str:
    """The step when the sweep's own bookkeeping file cannot be loaded, so `status` has no facts to print."""
    name = "pointer.json" if os.path.isfile(os.path.join(sweep_dir, "pointer.json")) else "manifest.json"
    if headless:
        return f"{name} cannot be read. Report it with the error above: the repair is a user session's."
    return (
        f"{name} cannot be read, so nothing else about this sweep is known. While no supervisor is alive, repair "
        f"the JSON by hand, never replacing the file with a new one, then `rx.py resume --sweep-dir {sweep_dir}`."
    )


def lines(facts: dict, headless: bool) -> list:
    """The lines as `rx.py status` prints them, from the facts `status_facts` computed."""
    out = [f"next: {facts['next']}"]
    held = facts.get("in_flight")
    if held:
        ids = ", ".join(held["ids"])
        if headless:
            out.append(
                f"in flight: {ids} — handed to the check-in that is running now. A headless run is that check-in: "
                "these are its items."
            )
        else:
            out.append(
                f"in flight: {ids} — a check-in started {held['age_s']}s ago holds them and has written no record "
                f"yet (at most {held['wait_s']}s more). Report them and leave them to that run until its note: "
                "do not triage them in parallel."
            )
    holds = facts.get("supervisor_holds") or []
    if holds and facts.get("alive"):
        listed = "; ".join(
            f"{h['id']} ({h['why']}" + ("" if h["held_s"] is None else f", for {common.age_text(h['held_s'])}") + ")"
            for h in holds
        )
        out.append(
            f"holds: {listed} — the supervisor waits on these by itself: it looks again each pass and acts once "
            "the reason is gone. Nobody has to act on them now. A hold that does not end comes back as a "
            f"question (a full GPU: after {common.HOLD_MAX_SECS // 3600} h)."
        )
    fixes = facts.get("waiting_fixes") or {}
    if fixes.get("ids"):
        age = fixes.get("manifest_age_s")
        source = "" if age is None else f" (remote_manifest.json fetched {age}s ago)"
        out.append(
            f"waiting fixes: {', '.join(fixes['ids'])} — escalated with a written diagnosis (diagnosis_<id>.md) and "
            f"no open item{source}. A user session takes each up (crash.md, Escalation (Tier-2+)); a headless "
            "check-in applies no fix."
        )
    if fixes.get("unknown"):
        out.append(
            f"waiting fixes: status unknown for {', '.join(fixes['unknown'])} — a diagnosis is written, but the "
            "mirror holds no readable remote_manifest.json (`rx.py fetch --what manifest`)."
        )
    return out
