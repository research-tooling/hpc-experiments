"""rx.outbox: the durable residue. One case per rule of the outbox, named for the guarantee.

The audit's two holes that live here are pinned by name: `cap_delays_never_drops` (V3 — a delayed
run may not lose a finding) and `kill_preserves_items` (V4 — a killed run may not take one with it).
"""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from rx import common, outbox  # noqa: E402


class OutboxCase(unittest.TestCase):
    """A sweep dir with nothing in it. Time is passed in explicitly: no case sleeps."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="rx-outbox-")
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name
        self.sw = common.Sweep(dir=self.dir, backend="local", name="sw", limits={"timeout_secs": 100})
        self.t0 = 1_700_000_000.0

    # -- fixtures ---------------------------------------------------------

    def flag(self, key="crashed-e1-a1", **kw):
        fields = {
            "category": "crashed",
            "key": key,
            "experiment_id": "e1",
            "reason": "oom",
            "attempt": 1,
            "log": "/logs/e1.log",
            "excerpt": "CUDA out of memory",
        }
        fields.update(kw)
        return outbox.Flag(**fields)

    def add_record(self, **rec):
        with open(os.path.join(self.dir, "checkins.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")

    def item_path(self, key):
        return os.path.join(self.dir, "attention", f"{key}.json")

    def resolved_files(self, key=None):
        directory = os.path.join(self.dir, "attention", "resolved")
        if not os.path.isdir(directory):
            return []
        return sorted(n for n in os.listdir(directory) if key is None or n.startswith(f"{key}."))

    def events(self, kind):
        path = os.path.join(self.dir, "events.jsonl")
        if not os.path.isfile(path):
            return []
        with open(path) as f:
            return [json.loads(line) for line in f if line.strip() and json.loads(line).get("kind") == kind]


class LifecycleTests(OutboxCase):
    def test_lifecycle(self):
        """park -> re-park -> content change -> triage -> hand -> resolve, and a recurrence after."""
        item, created = outbox.park(self.sw, self.flag(), now=self.t0)
        self.assertTrue(created)
        self.assertEqual(set(outbox.ITEM_FIELDS), set(item))
        self.assertEqual(
            (1, self.t0, self.t0, self.t0, None, None, None, None, None, 0, None, None, None),
            (
                item["count"],
                item["created_at"],
                item["last_seen"],
                item["changed_at"],
                item["kind"],
                item["guard"],
                item["triage"],
                item["hold_until"],
                item["handed_stamp"],
                item["hands"],
                item["exhausted_at"],
                item["resolved_at"],
                item["resolved_by"],
            ),
        )
        self.assertEqual(["error:crashed key=crashed-e1-a1"], [e["detail"] for e in self.events("attention")])

        # the same condition again: seen, counted, but NOT news
        item, created = outbox.park(self.sw, self.flag(), now=self.t0 + 10)
        self.assertFalse(created)
        self.assertEqual((2, self.t0 + 10, self.t0), (item["count"], item["last_seen"], item["changed_at"]))

        # a different excerpt IS news: changed_at moves, which is what re-triages it
        item, _ = outbox.park(self.sw, self.flag(excerpt="ValueError: shapes"), now=self.t0 + 20)
        self.assertEqual(self.t0 + 20, item["changed_at"])
        self.assertEqual("ValueError: shapes", item["excerpt"])

        item = outbox.mark(self.sw, item, kind="R1", guard="root-cause it", triage={"row": "novel", "verdict": "residue"})
        self.assertEqual(self.t0 + 20, outbox._load(self.sw, item["id"])["changed_at"])
        self.assertIn("at", item["triage"])
        item = outbox.mark(self.sw, item, acted={"action": "reset", "ok": True, "detail": "attempt 2"})
        self.assertEqual(1, len(item["triage"]["acted"]))
        self.assertIn("at", item["triage"]["acted"][0])

        outbox.hand(self.sw, [item], "20260902-120000", self.t0 + 30)
        stored = outbox._load(self.sw, item["id"])
        self.assertEqual(("20260902-120000", self.t0 + 30, 1), (stored["handed_stamp"], stored["handed_at"], stored["hands"]))

        self.assertTrue(outbox.resolve(self.sw, item["id"], by="user", now=self.t0 + 40))
        self.assertFalse(os.path.exists(self.item_path(item["id"])))
        self.assertEqual([f"crashed-e1-a1.{int(self.t0 + 40)}.json"], self.resolved_files())
        with open(os.path.join(self.dir, "attention", "resolved", self.resolved_files()[0])) as f:
            done = json.load(f)
        self.assertEqual(("user", self.t0 + 40, "R1"), (done["resolved_by"], done["resolved_at"], done["kind"]))
        self.assertEqual(["crashed-e1-a1 by=user"], [e["detail"] for e in self.events("attention_resolved")])

        # the same key recurs later: a fresh item, and its own resolution file
        item, created = outbox.park(self.sw, self.flag(), now=self.t0 + 100)
        self.assertTrue(created)
        self.assertEqual(1, item["count"])
        outbox.resolve(self.sw, item["id"], by="supervisor", now=self.t0 + 110)
        self.assertEqual(
            [f"crashed-e1-a1.{int(self.t0 + 40)}.json", f"crashed-e1-a1.{int(self.t0 + 110)}.json"],
            self.resolved_files(),
        )

    def test_resolving_a_missing_key_is_not_an_error(self):
        self.assertFalse(outbox.resolve(self.sw, "never-parked", by="user"))

    def test_open_items_newest_first(self):
        outbox.park(self.sw, self.flag(key="a"), now=self.t0)
        outbox.park(self.sw, self.flag(key="b"), now=self.t0 + 5)
        outbox.park(self.sw, self.flag(key="c"), now=self.t0 + 2)
        self.assertEqual(["b", "c", "a"], [i["id"] for i in outbox.open_items(self.sw)])
        self.assertEqual(["a", "b", "c"], [i["id"] for i in outbox.open_items(self.sw, newest_first=False)])


class DedupTests(OutboxCase):
    def test_kill_preserves_items(self):
        """V4: a run that dies takes nothing with it — the item is due again once the run cannot be alive."""
        item, _ = outbox.park(self.sw, self.flag(), now=self.t0)
        item = outbox.mark(self.sw, item, kind="R1")
        outbox.hand(self.sw, [item], "S1", self.t0)

        # in flight: timeout_secs 100 + HANDED_GRACE_SECS 90
        self.assertEqual([], outbox.due(self.sw, self.t0 + 100))
        self.assertTrue(os.path.exists(self.item_path(item["id"])))
        due = outbox.due(self.sw, self.t0 + 200)
        self.assertEqual(["crashed-e1-a1"], [i["id"] for i in due])
        self.assertEqual(1, due[0]["hands"])

        outbox.hand(self.sw, due, "S2", self.t0 + 200)
        self.assertEqual(2, outbox._load(self.sw, item["id"])["hands"])

        self.add_record(stamp="S2", outcome="lost:wrapper-died", finished_at=self.t0 + 210)
        self.assertEqual(["crashed-e1-a1"], [i["id"] for i in outbox.due(self.sw, self.t0 + 220)])

        # a record that says the run finished and delivered ends the hand-outs
        self.add_record(stamp="S2", outcome="ok", finished_at=self.t0 + 230, delivery={"mode": "sendmessage", "ok": True})
        self.assertEqual([], outbox.due(self.sw, self.t0 + 240))
        self.assertTrue(os.path.exists(self.item_path(item["id"])))

    def test_delivery_failed_realerts(self):
        """A finished run nobody heard from holds the item only for REALERT_SECS."""
        item, _ = outbox.park(self.sw, self.flag(), now=self.t0)
        item = outbox.mark(self.sw, item, kind="R3")
        outbox.hand(self.sw, [item], "S1", self.t0)
        self.add_record(stamp="S1", outcome="ok", finished_at=self.t0 + 60, delivery={"mode": "push", "ok": False})
        self.assertEqual([], outbox.due(self.sw, self.t0 + 120))
        self.assertEqual(["crashed-e1-a1"], [i["id"] for i in outbox.due(self.sw, self.t0 + 60 + common.REALERT_SECS + 1)])

    def test_hands_exhausted(self):
        """No fourth hand: the item becomes R4 with one alert and is never due again."""
        item, _ = outbox.park(self.sw, self.flag(), now=self.t0)
        item = outbox.mark(self.sw, item, kind="R1", guard="root-cause it")
        now = self.t0
        for attempt in range(common.HANDS_MAX):
            due = outbox.due(self.sw, now)
            self.assertEqual(["crashed-e1-a1"], [i["id"] for i in due], f"hand {attempt + 1}")
            outbox.hand(self.sw, due, f"S{attempt}", now)
            self.add_record(stamp=f"S{attempt}", outcome="error:budget", finished_at=now + 10)
            now += 100
        self.assertEqual([], outbox.due(self.sw, now))
        stored = outbox._load(self.sw, "crashed-e1-a1")
        self.assertEqual(("R4", outbox.EXHAUSTED_GUARD, common.HANDS_MAX), (stored["kind"], stored["guard"], stored["hands"]))
        self.assertEqual(now, stored["exhausted_at"])
        for _ in range(10):
            self.assertEqual([], outbox.due(self.sw, now + 1000))
        alerts = [e for e in self.events("alert") if "three check-in runs" in e["detail"]]
        self.assertEqual(1, len(alerts))
        self.assertIn(common.CTA, alerts[0]["detail"])
        self.assertTrue(os.path.exists(self.item_path("crashed-e1-a1")))

    def test_handed_is_false_without_a_stamp(self):
        item, _ = outbox.park(self.sw, self.flag(), now=self.t0)
        self.assertFalse(outbox.handed(item, [], self.t0, self.sw.limits))


class ExplicitResolutionTests(OutboxCase):
    def test_resolve_is_explicit(self):
        """V4: nothing but resolve/auto_resolve moves an item out of attention/."""
        item, _ = outbox.park(self.sw, self.flag(), now=self.t0)
        path = self.item_path(item["id"])
        item = outbox.mark(self.sw, item, kind="R2", guard="is --batch-size the study's axis?")
        self.assertTrue(os.path.exists(path))
        item = outbox.hold(self.sw, item, self.t0 + 60)
        self.assertTrue(os.path.exists(path))
        outbox.park(self.sw, self.flag(), now=self.t0 + 5)
        outbox.hand(self.sw, [item], "S1", self.t0 + 70)
        outbox.handed(item, [], self.t0 + 80, self.sw.limits)
        outbox.due(self.sw, self.t0 + 80)
        outbox.overflow(self.sw)
        outbox.open_items(self.sw)
        self.assertTrue(os.path.exists(path))
        self.assertEqual([], self.resolved_files())
        self.assertTrue(outbox.resolve(self.sw, item["id"], by="supervisor", now=self.t0 + 90))
        self.assertFalse(os.path.exists(path))

    def test_model_resolve_refuses_stale(self):
        """A run may only close the content it was handed; a user never is refused."""
        item, _ = outbox.park(self.sw, self.flag(), now=self.t0)
        item = outbox.mark(self.sw, item, kind="R1")
        with self.assertRaises(outbox.StaleItem):  # never handed to anyone
            outbox.resolve(self.sw, item["id"], by="model", now=self.t0 + 1)
        outbox.hand(self.sw, [item], "S1", self.t0 + 10)
        outbox.park(self.sw, self.flag(excerpt="a different traceback"), now=self.t0 + 20)
        with self.assertRaises(outbox.StaleItem):
            outbox.resolve(self.sw, item["id"], by="model", now=self.t0 + 30)
        self.assertTrue(os.path.exists(self.item_path(item["id"])))
        self.assertTrue(outbox.resolve(self.sw, item["id"], by="user", now=self.t0 + 40))

    def test_model_resolve_accepts_unchanged_content(self):
        item, _ = outbox.park(self.sw, self.flag(), now=self.t0)
        item = outbox.mark(self.sw, item, kind="R1")
        outbox.hand(self.sw, [item], "S1", self.t0 + 10)
        outbox.park(self.sw, self.flag(), now=self.t0 + 20)  # same content: last_seen moves, changed_at does not
        self.assertTrue(outbox.resolve(self.sw, item["id"], by="model", now=self.t0 + 30))

    def test_content_change_rehands(self):
        """News after the hand-out makes the item due again — the mirror of the stale refusal."""
        item, _ = outbox.park(self.sw, self.flag(), now=self.t0)
        item = outbox.mark(self.sw, item, kind="R1")
        outbox.hand(self.sw, [item], "S1", self.t0 + 10)
        self.add_record(stamp="S1", outcome="ok", finished_at=self.t0 + 50, delivery={"ok": True})
        self.assertEqual(outbox.due(self.sw, self.t0 + 60), [])  # handed and delivered: not due
        outbox.park(self.sw, self.flag(excerpt="a different traceback"), now=self.t0 + 70)
        due = outbox.due(self.sw, self.t0 + 80)
        self.assertEqual([i["id"] for i in due], [item["id"]])
        self.assertEqual(due[0]["hands"], 1)  # the second hand-out, not `due`, bumps the count

    def test_closed_by_run_reads_the_resolved_dir(self):
        """What one hand-out closed, answerable AFTER the items are gone — only the model's own
        resolutions, only this stamp's. It is what the lost-note guard reports on a run that died."""
        self.assertEqual([], outbox.closed_by_run(self.sw, "S1"), "no resolved dir yet")
        mine, _ = outbox.park(self.sw, self.flag(), now=self.t0)
        outbox.mark(self.sw, mine, kind="R1")
        theirs, _ = outbox.park(self.sw, self.flag(key="crashed-e2-a1", experiment_id="e2"), now=self.t0)
        outbox.mark(self.sw, theirs, kind="R1")
        outbox.hand(self.sw, [mine], "S1", self.t0 + 10)
        outbox.hand(self.sw, [theirs], "S2", self.t0 + 10)
        outbox.resolve(self.sw, mine["id"], by="model", now=self.t0 + 20)
        outbox.resolve(self.sw, theirs["id"], by="model", now=self.t0 + 20)
        self.assertEqual(["crashed-e1-a1"], outbox.closed_by_run(self.sw, "S1"))
        self.assertEqual(["crashed-e2-a1"], outbox.closed_by_run(self.sw, "S2"))
        supervised, _ = outbox.park(self.sw, self.flag(key="crashed-e3-a1", experiment_id="e3"), now=self.t0)
        outbox.hand(self.sw, [supervised], "S1", self.t0 + 10)
        outbox.resolve(self.sw, supervised["id"], by="supervisor", now=self.t0 + 30)
        self.assertEqual(["crashed-e1-a1"], outbox.closed_by_run(self.sw, "S1"), "the supervisor's own close is not the run's")

    def test_resolved_by_must_be_named(self):
        outbox.park(self.sw, self.flag(), now=self.t0)
        with self.assertRaises(ValueError):
            outbox.resolve(self.sw, "crashed-e1-a1", by="probe")


class DoneReportGateTests(OutboxCase):
    """The `done` item is the report: a run may not close it while report.md is absent or unfilled."""

    def done_item(self, key="done"):
        """A `done` item handed to run S1 — without the hand, StaleItem would fire before the gate."""
        item, _ = outbox.park(
            self.sw,
            self.flag(key=key, category="done", severity="info", experiment_id=None, attempt=None, log=None),
            now=self.t0,
        )
        item = outbox.mark(self.sw, item, kind="R3", guard="fill the SLOT lines in report.md")
        outbox.hand(self.sw, [item], "S1", self.t0 + 10)
        return item

    def write_report(self, text):
        with open(os.path.join(self.dir, "report.md"), "w") as f:
            f.write(text)

    def test_model_refused_with_no_report(self):
        item = self.done_item()
        with self.assertRaises(outbox.ReportMissing) as caught:
            outbox.resolve(self.sw, item["id"], by="model", now=self.t0 + 20)
        self.assertIn("no report.md", str(caught.exception))
        self.assertTrue(os.path.exists(self.item_path(item["id"])), "a refused item stays open")
        self.assertEqual([], self.events("attention_resolved"))

    def test_model_refused_while_slots_remain(self):
        item = self.done_item()
        self.write_report("# Report\n\n<!-- SLOT: headline -->\n")
        with self.assertRaises(outbox.ReportMissing) as caught:
            outbox.resolve(self.sw, item["id"], by="model", now=self.t0 + 20)
        self.assertIn("SLOT", str(caught.exception))
        self.assertTrue(os.path.exists(self.item_path(item["id"])))
        self.assertEqual([], self.events("attention_resolved"))

    def test_model_resolves_once_the_report_is_written(self):
        item = self.done_item()
        self.write_report("# Report\n\nThe sweep finished; both arms matched.\n")
        self.assertTrue(outbox.resolve(self.sw, item["id"], by="model", now=self.t0 + 20))
        self.assertEqual(["done by=model report=written"], [e["detail"] for e in self.events("attention_resolved")])

    def test_user_resolve_is_never_refused_and_records_the_state(self):
        item = self.done_item()
        self.assertTrue(outbox.resolve(self.sw, item["id"], by="user", now=self.t0 + 20))
        self.assertEqual(["done by=user report=absent"], [e["detail"] for e in self.events("attention_resolved")])
        self.assertEqual([f"done.{int(self.t0 + 20)}.json"], self.resolved_files("done"))

    def test_a_non_done_item_keeps_the_old_detail(self):
        item, _ = outbox.park(self.sw, self.flag(), now=self.t0)
        item = outbox.mark(self.sw, item, kind="R1")
        outbox.hand(self.sw, [item], "S1", self.t0 + 10)
        self.assertTrue(outbox.resolve(self.sw, item["id"], by="model", now=self.t0 + 20))
        self.assertEqual(["crashed-e1-a1 by=model"], [e["detail"] for e in self.events("attention_resolved")])


class CapTests(OutboxCase):
    def test_cap_delays_never_drops(self):
        """V3: five capped passes lose nothing — the item stays open, due, and keeps its kind."""
        item, _ = outbox.park(self.sw, self.flag(), now=self.t0)
        item = outbox.mark(
            self.sw, item, kind="R1", guard="root-cause it", triage={"row": "novel", "verdict": "residue", "why": "no row"}
        )
        for pass_n in range(1, 6):
            now = self.t0 + pass_n * 60
            outbox.park(self.sw, self.flag(), now=now)  # the condition is still true
            due = outbox.due(self.sw, now)  # the supervisor is capped: it never hands them out
            self.assertEqual(["crashed-e1-a1"], [i["id"] for i in due], f"pass {pass_n}")
            self.assertEqual("R1", due[0]["kind"])
            self.assertEqual(0, due[0]["hands"])
        stored = outbox._load(self.sw, "crashed-e1-a1")
        self.assertEqual(6, stored["count"])
        self.assertEqual(self.t0, stored["changed_at"])

        # the cap lifts: one run gets it, and the root cause is still on the item it is handed
        due = outbox.due(self.sw, self.t0 + 400)
        outbox.hand(self.sw, due, "S1", self.t0 + 400)
        self.add_record(stamp="S1", outcome="ok", finished_at=self.t0 + 500, delivery={"mode": "sendmessage", "ok": True})
        self.assertTrue(outbox.resolve(self.sw, "crashed-e1-a1", by="model", now=self.t0 + 510))
        with open(os.path.join(self.dir, "attention", "resolved", self.resolved_files()[0])) as f:
            done = json.load(f)
        self.assertEqual(("R1", "root-cause it", "model"), (done["kind"], done["guard"], done["resolved_by"]))
        self.assertEqual("no row", done["triage"]["why"])

    def test_hold_gates_due(self):
        item, _ = outbox.park(self.sw, self.flag(), now=self.t0)
        item = outbox.mark(self.sw, item, kind="R2")
        outbox.hold(self.sw, item, self.t0 + 100)
        self.assertEqual([], outbox.due(self.sw, self.t0 + 50))
        self.assertEqual(["crashed-e1-a1"], [i["id"] for i in outbox.due(self.sw, self.t0 + 101)])

    def test_unclassified_items_are_never_due(self):
        outbox.park(self.sw, self.flag(), now=self.t0)
        self.assertEqual([], outbox.due(self.sw, self.t0 + 1))


class AutoResolveTests(OutboxCase):
    def test_auto_resolve_rules(self):
        """Transient conditions close themselves whatever their kind; a crash closes only while it is still
        mechanical (kind null) AND its entry is terminal; anything else (a `cancelled` warning here) stays open."""
        outbox.park(self.sw, self.flag(key="transport", category="transport", severity="warning"), now=self.t0)
        outbox.park(self.sw, self.flag(key="crashed-e1-a1", experiment_id="e1"), now=self.t0)
        outbox.park(self.sw, self.flag(key="crashed-e2-a1", experiment_id="e2"), now=self.t0)
        outbox.park(self.sw, self.flag(key="crashed-e3-a1", experiment_id="e3"), now=self.t0)
        outbox.park(self.sw, self.flag(key="quota-b2", category="quota"), now=self.t0)
        outbox.park(self.sw, self.flag(key="cancelled", category="cancelled", severity="warning"), now=self.t0)
        judged, _ = outbox.park(self.sw, self.flag(key="crashed-e4-a1", experiment_id="e4"), now=self.t0)
        outbox.mark(self.sw, judged, kind="R4")
        stalled, _ = outbox.park(self.sw, self.flag(key="stalled-e5-a1", category="stalled", experiment_id="e5"), now=self.t0)
        outbox.mark(self.sw, stalled, kind="R2")

        closed = outbox.auto_resolve(
            self.sw, seen_keys={"crashed-e2-a1"}, terminal=lambda exp: exp in {"e1", "e2", "e4"}, now=self.t0 + 10
        )
        self.assertEqual({"transport", "crashed-e1-a1", "quota-b2", "stalled-e5-a1"}, set(closed))
        self.assertEqual(
            {"crashed-e2-a1", "crashed-e3-a1", "crashed-e4-a1", "cancelled"}, {i["id"] for i in outbox.open_items(self.sw)}
        )
        with open(os.path.join(self.dir, "attention", "resolved", self.resolved_files("transport")[0])) as f:
            self.assertEqual("supervisor", json.load(f)["resolved_by"])

    def test_escalated_residue_survives_auto_resolve(self):
        """The supervisor's own escalate-with-residue: the entry is terminal and the key is unseen on every
        later pass, and the R1 item must still be there for the run that will root-cause it."""
        item, _ = outbox.park(self.sw, self.flag(), now=self.t0)
        outbox.mark(
            self.sw,
            item,
            acted={"action": "escalate", "ok": True, "detail": "e1 status=escalated"},
            kind="R1",
            guard="root-cause it",
            triage={"row": None, "verdict": "act", "why": "no Tier-1 row matched"},
        )
        for pass_n in range(1, 4):
            closed = outbox.auto_resolve(self.sw, seen_keys=set(), terminal=lambda exp: True, now=self.t0 + 60 * pass_n)
            self.assertEqual([], closed, f"pass {pass_n}")
        stored = outbox._load(self.sw, "crashed-e1-a1")
        self.assertEqual(("R1", "root-cause it", 1), (stored["kind"], stored["guard"], len(stored["triage"]["acted"])))
        self.assertEqual(["crashed-e1-a1"], [i["id"] for i in outbox.due(self.sw, self.t0 + 300)])
        # a crash never judged whose entry went terminal under someone else's hand still closes
        outbox.park(self.sw, self.flag(key="crashed-e2-a1", experiment_id="e2"), now=self.t0)
        self.assertEqual(
            ["crashed-e2-a1"],
            outbox.auto_resolve(self.sw, seen_keys=set(), terminal=lambda exp: exp == "e2", now=self.t0 + 400),
        )


class OverflowTests(OutboxCase):
    def test_overflow(self):
        for n in range(common.OVERFLOW_MAX):
            outbox.park(self.sw, self.flag(key=f"crashed-e{n}-a1"), now=self.t0)
        self.assertFalse(outbox.overflow(self.sw))
        for n in range(5):  # warnings are noise and may never halt a sweep
            outbox.park(self.sw, self.flag(key=f"note-{n}", category="tick_notes", severity="warning"), now=self.t0)
        self.assertFalse(outbox.overflow(self.sw))
        outbox.park(self.sw, self.flag(key="crashed-last-a1"), now=self.t0)
        self.assertTrue(outbox.overflow(self.sw))

    def test_item_key_is_one_file_name(self):
        """`resolve --item ../manifest` must not reach outside `attention/`: a key that is not one plain file
        name resolves nothing, and a key built from a manifest experiment id is made safe before it is a path."""
        manifest = os.path.join(self.dir, "manifest.json")
        with open(manifest, "w") as f:
            f.write("{}")
        self.assertFalse(outbox.resolve(self.sw, "../manifest", by="user"))
        self.assertTrue(os.path.exists(manifest))
        for bad in ("..", ".", "a/b", "a..b", "", "x y", "../manifest"):
            self.assertFalse(outbox.valid_key(bad), bad)
            self.assertFalse(outbox.resolve(self.sw, bad, by="user"), bad)
            with self.assertRaises(ValueError):
                outbox._path(self.sw, bad)
        self.assertTrue(outbox.valid_key("crashed-e1.x_2-a1"))
        item, _ = outbox.park(self.sw, self.flag(key="crashed-../../manifest-a1"))
        self.assertTrue(outbox.valid_key(item["id"]), item["id"])
        self.assertTrue(os.path.exists(manifest))
        self.assertTrue(os.path.exists(self.item_path(item["id"])))


if __name__ == "__main__":
    unittest.main()
