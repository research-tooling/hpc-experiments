#!/usr/bin/env python3
"""The outbox: `attention/<key>.json`, the durable residue of a sweep.

WHY this file is the heart of v2: in v1 the residue of a pass lived in a per-spawn message (the
brief). A run that was capped, killed or reaped took its residue with it, and the next pass saw a
sweep whose state had already changed and said nothing. Here the residue is a FILE. It is written
by the pass that derived it, it survives every death, and it is removed only by an explicit
`resolve` — so a killed run costs a run, never a finding.

The rules are all here, one function each, named in its docstring. The keys themselves are DERIVED
by the backend from what it observed (`crashed-<id>-a<N>`), never generated here: the same condition
observed twice must land on the same file, which is what makes the upsert a deduplicator.

Two clocks live in an item and they answer different questions:
  `last_seen`   the condition is still true (moves every pass; never re-triages anything)
  `changed_at`  the CONTENT changed (a new reason, attempt, log or excerpt) -> re-triage, and the
                bound on a model run's authority to close the item it was handed. The supervisor
                also moves it when a memory wait a session asked for (`rx.py edit wait-memory`)
                ends with the item a judgment again: that is news for the next run, not for the
                run that asked.
"""

from __future__ import annotations

import dataclasses
import os
import re
import time

from rx import common

# The full item schema. Every field is written on creation, nulls explicit, so no reader anywhere
# has to tell "absent" from "not yet set" — and `rx.py attention` can print a table without .get().
ITEM_FIELDS = (
    "id",
    "category",
    "severity",
    "experiment_id",
    "reason",
    "attempt",
    "log",
    "excerpt",
    "count",
    "created_at",
    "last_seen",
    "changed_at",
    "kind",
    "guard",
    "triage",
    "hold_until",
    "handed_stamp",
    "handed_at",
    "hands",
    "exhausted_at",
    "resolved_at",
    "resolved_by",
)

# The four fields whose change means the condition is NEWS again rather than the same condition
# still standing. A different attempt or a different traceback is a different thing to think about.
CONTENT_FIELDS = ("reason", "attempt", "log", "excerpt")

RESOLVERS = ("supervisor", "model", "user")

DEFAULT_EXCERPT_CHARS = 800

# What `due` writes onto an item that three runs failed to close. It is a description, not a
# question: nothing will re-diagnose it, so the run that carries it only has to tell the human.
EXHAUSTED_GUARD = "handed 3 times without resolution — describe only; a human decides"


class StaleItem(Exception):
    """A model run tried to close an item whose content moved after it was handed out."""


class ReportMissing(Exception):
    """A model run tried to close `done` while report.md is absent or still carries SLOT lines."""


@dataclasses.dataclass
class Flag:
    """One condition a backend observed this pass. The supervisor parks it; nothing else builds one.

    `key` is the backend's derived identity for the condition (local adopts the attempt number:
    `crashed-<id>-a<N>`), `extra` carries backend-specific fields that ride along on the item.
    `quiet` names content fields whose change is stored on the item but is not news: a withheld quota
    batch's excerpt holds figures that move on every pass while the condition stays the same one.
    """

    category: str
    key: str
    experiment_id: str | None = None
    reason: str | None = None
    attempt: int | None = None
    log: str | None = None
    excerpt: str = ""
    severity: str = "error"
    extra: dict = dataclasses.field(default_factory=dict)
    quiet: tuple = ()

    def __post_init__(self):
        self.key = safe_key(self.key)  # keys carry experiment ids from the manifest: never a path


# ---------------------------------------------------------------- paths and io


def _dir(sw) -> str:
    return sw.path("attention")


_KEY_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def valid_key(key) -> bool:
    """An item key is one plain file name: no separator, not `.`/`..`, no `..` anywhere."""
    return isinstance(key, str) and bool(_KEY_RE.match(key)) and key not in (".", "..") and ".." not in key


def safe_key(key) -> str:
    """The key with every character outside `[A-Za-z0-9._-]` replaced by `_` and `..` collapsed, for keys
    built from manifest data (an experiment id) that nothing guarantees to be a file name."""
    text = re.sub(r"[^A-Za-z0-9._-]", "_", str(key))
    while ".." in text:
        text = text.replace("..", "._")
    return text if text not in ("", ".") else "_"


def _path(sw, key: str) -> str:
    if not valid_key(key):
        raise ValueError(f"invalid item key {key!r}: expected [A-Za-z0-9._-]+ without '..'")
    base = os.path.realpath(_dir(sw))
    path = os.path.realpath(sw.path("attention", f"{key}.json"))
    if os.path.dirname(path) != base:
        raise ValueError(f"item key {key!r} resolves outside attention/")
    return sw.path("attention", f"{key}.json")


def _load(sw, key: str) -> dict | None:
    """The item as it is on disk right now, or None when it is gone (resolved), unreadable or not a key."""
    if not valid_key(key):
        return None
    item = common.read_json(_path(sw, key))
    return item if isinstance(item, dict) else None


def _store(sw, item: dict) -> dict:
    os.makedirs(_dir(sw), exist_ok=True)
    common.atomic_write_json(_path(sw, item["id"]), item)
    return item


def _excerpt_chars(sw) -> int:
    """The excerpt bound: the sweep's own `excerpt_chars` when it sets one (SLURM does), else 800."""
    try:
        return int(sw.limits["excerpt_chars"])
    except (KeyError, TypeError, ValueError):
        return DEFAULT_EXCERPT_CHARS


# ---------------------------------------------------------------- the rules


def park(sw, flag: Flag, now: float | None = None) -> tuple[dict, bool]:
    """RULE: derived keys + upsert — the same condition twice is one item, never two.

    Returns (item, created). A new item is written with the whole schema and one `attention` event.
    An existing item gets `last_seen` and `count` bumped — that alone is NOT news, so `changed_at`
    stays put and the supervisor does not re-triage. Only a changed reason, attempt, log or excerpt
    moves `changed_at`, which is exactly what re-triage tests (`triage is None or
    triage["at"] < changed_at`) and what bounds a handed run's authority to close the item. A field
    the flag lists in `quiet` is stored when it changes and moves nothing.
    """
    now = time.time() if now is None else now
    excerpt = (flag.excerpt or "")[-_excerpt_chars(sw) :]
    existing = _load(sw, flag.key)
    if existing is None:
        item = {
            "id": flag.key,
            "category": flag.category,
            "severity": flag.severity,
            "experiment_id": flag.experiment_id,
            "reason": flag.reason,
            "attempt": flag.attempt,
            "log": flag.log,
            "excerpt": excerpt,
            "count": 1,
            "created_at": now,
            "last_seen": now,
            "changed_at": now,
            "kind": None,
            "guard": None,
            "triage": None,
            "hold_until": None,
            "handed_stamp": None,
            "handed_at": None,
            "hands": 0,
            "exhausted_at": None,
            "resolved_at": None,
            "resolved_by": None,
        }
        item.update(flag.extra or {})
        _store(sw, item)
        sw.event("attention", f"{flag.severity}:{flag.category} key={flag.key}")
        return item, True

    item = dict(existing)
    item["last_seen"] = now
    item["count"] = int(item.get("count") or 0) + 1
    incoming = {"reason": flag.reason, "attempt": flag.attempt, "log": flag.log, "excerpt": excerpt}
    quiet = set(flag.quiet or ())
    if any(item.get(field) != incoming[field] for field in CONTENT_FIELDS if field not in quiet):
        item.update(incoming)
        item["changed_at"] = now
    else:
        item.update({field: incoming[field] for field in CONTENT_FIELDS if field in quiet})
    # Backend extras ride along on every park but never count as news: they are annotations
    # (jobid, node, cap) whose change does not make the condition a different thing to think about.
    item.update(flag.extra or {})
    return _store(sw, item), False


def mark(sw, item: dict, **fields) -> dict:
    """Write supervisor decisions onto an item: kind, guard, triage, hold_until, acted, ...

    Reads the file first, so a field written here never clobbers a resolution that landed in
    between; an item already resolved is left alone and the caller's copy comes back unchanged.
    `triage` always carries `at` (that is what re-triage compares), and `acted=(...)` APPENDS to
    `triage["acted"]` rather than replacing the history of what the supervisor already did.
    """
    now = fields.pop("at", None) or time.time()
    stored = _load(sw, item["id"])
    if stored is None:
        return item  # resolved out from under us — the resolution wins, and nothing is recreated
    acted = fields.pop("acted", None)
    triage = fields.pop("triage", None)
    if triage is not None:
        triage = dict(triage)
        triage.setdefault("at", now)
        stored["triage"] = triage
    if acted is not None:
        current = stored.get("triage")
        if not isinstance(current, dict):
            current = {"at": now}
        entry = dict(acted) if isinstance(acted, dict) else {"detail": acted}
        entry.setdefault("at", now)
        current["acted"] = list(current.get("acted") or []) + [entry]
        stored["triage"] = current
    stored.update(fields)
    _store(sw, stored)
    item.update(stored)  # keep the caller's handle current: the supervisor holds it for the pass
    return item


def item_question(item: dict) -> str:
    """What the item asks of whoever takes it: the guard the triage wrote, else the reason, else the
    category. One wording for the check-in prompt (`checkin.item_line`) and for `rx.py attention`."""
    return str(item.get("guard") or item.get("reason") or item.get("category") or "see the item")


def item_file(sw, item: dict) -> str:
    """The item's own file, which holds its excerpt."""
    return _path(sw, str(item.get("id")))


def hold(sw, item: dict, until: float) -> dict:
    """RULE: the memory gate — an item under a hold is not due, and the hold is re-decided each pass."""
    return mark(sw, item, hold_until=until)


def hand(sw, items, stamp: str, now: float) -> list[dict]:
    """Stamp the items one model run was given. `hands` is bumped HERE, on the hand-out.

    A run that resolves nothing therefore still costs the item a hand, which is what makes
    `HANDS_MAX` a real bound on re-diagnosis rather than a count of successes.
    """
    handed_items = []
    for item in items:
        handed_items.append(mark(sw, item, handed_stamp=stamp, handed_at=now, hands=int(item.get("hands") or 0) + 1))
    return handed_items


def handed(item: dict, records, now: float, limits: dict) -> bool:
    """THE dedup rule for notes. True = a run already has this item; do not hand it again.

    The ladder, first hit wins:
      no `handed_stamp`                  -> False   never handed
      content changed after the hand     -> False   the run answers an older condition (the mirror
                                                    of `resolve`'s StaleItem): hand the news again
      no record for the stamp            -> in flight iff now - handed_at < timeout + grace
      record outcome != "ok"             -> False   the run died, errored or timed out: hand again
      record delivery.ok is False        -> True only for REALERT_SECS: the finding is done but
                                                    nobody got it, so re-announce it once a while
      otherwise                          -> True    a run finished and said it delivered
    """
    stamp = item.get("handed_stamp")
    if not stamp:
        return False
    handed_at = common._epoch(item.get("handed_at"))
    changed_at = common._epoch(item.get("changed_at")) or 0.0
    if handed_at is not None and changed_at > handed_at:
        return False
    record = None
    for rec in records or []:
        if isinstance(rec, dict) and rec.get("stamp") == stamp:
            record = rec  # the last record wins: a stamp is written once, but a retry appends
    if record is None:
        if handed_at is None:
            return False
        timeout = float(limits.get("timeout_secs") or common.DEFAULT_CHECKIN_LIMITS["timeout_secs"])
        return (now - handed_at) < timeout + common.HANDED_GRACE_SECS
    if str(record.get("outcome") or "") != "ok":
        return False
    delivery = record.get("delivery")
    if isinstance(delivery, dict) and delivery.get("ok") is False:
        finished = common._epoch(record.get("finished_at")) or 0.0
        return (now - finished) < common.REALERT_SECS
    return True


def _exhaust(sw, item: dict, now: float) -> dict:
    """RULE: no fourth hand — three runs had it and none closed it, so the human is told instead."""
    item = mark(sw, item, kind="R4", guard=EXHAUSTED_GUARD, exhausted_at=now)
    sw.event("alert", common.alert_body("hands_exhausted", item=item["id"]))
    return item


def due(sw, now: float, records=None) -> list[dict]:
    """The items a model run should be handed right now, newest first.

    Open, classified (`kind` set — a null kind is mechanical and never handed), not held, not
    already with a run, and not exhausted. The first sighting of an item at HANDS_MAX rewrites it
    R4 with one alert and it is never due again; it stays open in `attention/` until a human
    resolves it, and shows up in the hook rows' `open_items` and in `rx.py attention` until then.
    """
    records = sw.records() if records is None else records
    out = []
    for item in open_items(sw):
        if not item.get("kind"):
            continue
        hold_until = common._epoch(item.get("hold_until"))
        if hold_until is not None and now < hold_until:
            continue
        # `handed` is asked BEFORE the hands bound: while the third run is still in flight the item
        # is not exhausted yet — only a run that finished without resolving it exhausts it.
        if handed(item, records, now, sw.limits):
            continue
        if int(item.get("hands") or 0) >= common.HANDS_MAX:
            if not item.get("exhausted_at"):
                _exhaust(sw, item, now)
            continue
        out.append(item)
    return out


def resolve(sw, key: str, by: str, now: float | None = None) -> bool:
    """RULE: an item is closed EXPLICITLY, by a named responder — supervisor, model or user.

    `by` is never inferred: the CLI passes "user" or "model" from its own marker, the supervisor
    passes "supervisor". A model run may only close an item whose content has not moved since it
    was handed the item — `changed_at > handed_at` means it is answering an older condition, so it
    is refused with StaleItem (the plan says "refuses if `last_seen` moved"; `last_seen` moves every
    pass a condition persists, so the test that means what the plan meant is on `changed_at`).
    A run that was never handed the item is refused the same way.

    A model run is also refused the `done` item while `report.md` is absent or still carries SLOT
    lines (ReportMissing): the report is the deliverable that item stands for, so it is written
    first and only then closed. A user resolve is never refused for that reason.

    The item moves to `attention/resolved/<key>.<epoch>.json`, never overwriting an earlier
    resolution of the same key: a condition that recurs and is closed twice keeps both records.
    Returns False for a key that is already gone — closing twice is not an error.
    """
    if by not in RESOLVERS:
        raise ValueError(f"resolved_by must be one of {RESOLVERS}, got {by!r}")
    item = _load(sw, key)
    if item is None:
        return False
    now = time.time() if now is None else now
    is_done = item.get("category") == "done"
    state = common.report_state(sw.path("report.md")) if is_done else ""
    if by == "model":
        handed_at = common._epoch(item.get("handed_at"))
        changed_at = common._epoch(item.get("changed_at")) or 0.0
        if handed_at is None:
            raise StaleItem(f"{key}: never handed to a run")
        if changed_at > handed_at:
            raise StaleItem(f"{key}: changed at {changed_at} after it was handed out at {handed_at}")
        if is_done and state != "written":
            if state == "slots":
                raise ReportMissing(f"{key}: report.md still has unfilled SLOT lines — fill them, then resolve")
            raise ReportMissing(
                f"{key}: no report.md in {sw.dir} — write it per the skill's resources/report.md, then resolve"
            )
    item["resolved_at"] = now
    item["resolved_by"] = by
    resolved_dir = sw.path("attention", "resolved")
    os.makedirs(resolved_dir, exist_ok=True)
    dest = os.path.join(resolved_dir, f"{key}.{int(now)}.json")
    suffix = 1
    while os.path.exists(dest):  # two resolutions inside one second still keep both files
        dest = os.path.join(resolved_dir, f"{key}.{int(now)}-{suffix}.json")
        suffix += 1
    common.atomic_write_json(dest, item)  # written before the source is dropped: never lose an item
    try:
        os.remove(_path(sw, key))
    except OSError:
        pass
    detail = f"{key} by={by}"
    if is_done:  # the report's state at close is part of the record, however the item was closed
        detail += f" report={state}"
    sw.event("attention_resolved", detail)
    return True


def open_items(sw, newest_first: bool = True) -> list[dict]:
    """Every unresolved item, newest `last_seen` first (the order the check-in prompt lists them).

    Unreadable files are skipped rather than fatal: one torn write may not blind the supervisor to
    the rest of the outbox.
    """
    items = []
    try:
        names = sorted(os.listdir(_dir(sw)))
    except OSError:
        return items
    for name in names:
        if not name.endswith(".json"):
            continue  # `resolved/` and any tmp file
        item = common.read_json(os.path.join(_dir(sw), name))
        if isinstance(item, dict) and valid_key(item.get("id")):
            items.append(item)
    if newest_first:
        items.sort(key=lambda i: (-(common._epoch(i.get("last_seen")) or 0.0), str(i.get("id"))))
    return items


def closed_by_run(sw, stamp: str) -> list[str]:
    """The items THIS hand-out closed: resolved, `by` the model, carrying the run's stamp.

    Read from `attention/resolved/`, so it answers after the item file is gone — which is the point:
    the lost-note guard (checkin) asks it about a run whose note never arrived, to say what the run
    had already done before it died.
    """
    keys = set()
    directory = sw.path("attention", "resolved")
    try:
        names = sorted(os.listdir(directory))
    except OSError:
        return []
    for name in names:
        if not name.endswith(".json"):
            continue
        item = common.read_json(os.path.join(directory, name))
        if not isinstance(item, dict):
            continue
        if item.get("resolved_by") == "model" and item.get("handed_stamp") == stamp and item.get("id"):
            keys.add(str(item["id"]))
    return sorted(keys)


def auto_resolve(sw, seen_keys, terminal, now: float | None = None) -> list[str]:
    """RULE: no stale items — a condition nobody re-derived this pass closes itself.

    `seen_keys` is what the pass parked; `terminal(experiment_id)` is the backend's answer to "is
    that entry finished". Transient categories describe a moment, so their absence IS the
    resolution, whatever their kind. A `crashed` item closes only while it is still MECHANICAL
    (`kind` null) AND its entry actually reached a terminal state: the supervisor's own
    escalate-with-residue leaves the entry `escalated` (terminal) and the key unseen next pass, and
    that R1/R4 item must survive for the run that will describe it; and a crash that merely stopped
    being reported (a manifest rewrite, a rerun) keeps its finding too. Everything else stays open
    for a human.
    """
    now = time.time() if now is None else now
    seen = set(seen_keys or ())
    closed = []
    for item in open_items(sw):
        key = item["id"]
        if key in seen:
            continue
        category = item.get("category")
        if category in common.TRANSIENT_CATEGORIES:
            pass
        elif category == "crashed" and item.get("kind") is None and terminal(item.get("experiment_id")):
            pass
        else:
            continue
        if resolve(sw, key, by="supervisor", now=now):
            closed.append(key)
    return closed


def overflow(sw) -> bool:
    """RULE: the only size bound — more than OVERFLOW_MAX open ERROR items is itself the news.

    Warnings (transport blips, tick notes) never count: they are noise that clears itself, and a
    sweep may not be halted by noise.
    """
    return sum(1 for item in open_items(sw) if item.get("severity") == "error") > common.OVERFLOW_MAX
