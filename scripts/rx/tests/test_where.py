"""rx/where.py — `rx.py where`, the table of facts for choosing a cluster.

The `hpc` document these cases read is `fixtures/hpc_info_v3.json`: a document the hpc-compute CLI really
writes (produced by its own JSON writer from an invented fleet, see that repository's
`logs/2026-12-02_where/make_runner_fixture.py`). Its servers match the invented cluster files in
`fixtures/clusters/`: `mesa` (two grants in node-hours), `caldera` (no budget, per-node occupancy),
`north-tundra` (named differently there than `tundra.yaml` here, sharing the ssh alias; login lapsed, its
grant shared with `south-tundra`) and the workstation `anvil`. A change in the document's shape fails
`test_every_field_read_is_in_the_document` here, not a sweep.

No case reaches a machine: `hpc` is a stub that answers from the fixture.
"""

import argparse
import contextlib
import copy
import datetime as dt
import io
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from rx import cli, where  # noqa: E402
from rx.backends import slurm  # noqa: E402
from rx.tests import support  # noqa: E402

FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "hpc_info_v3.json")
# The fixture's readings are stamped 10:00 UTC (north-tundra's budget: the day before, 09:00).
FRESH = dt.datetime(2026, 12, 2, 10, 10, tzinfo=dt.timezone.utc)
STALE = dt.datetime(2026, 12, 2, 11, 0, tzinfo=dt.timezone.utc)


def document() -> dict:
    with open(FIXTURE) as f:
        return json.load(f)


class Hpc:
    """A stand-in for the `hpc` binary: answers `info --cached --json` and `info --json`, records every call."""

    def __init__(self, cached=None, live=None):
        self.cached, self.live, self.calls = cached, live, []

    def which(self, name):
        return "/stub/hpc"

    def run(self, command, **_kwargs):
        self.calls.append(command[1:])
        answer = self.cached if "--cached" in command else self.live
        if isinstance(answer, BaseException):
            raise answer
        if answer is None:
            error = {"error": {"code": "no_cache", "message": "no stored snapshot"}}
            return types.SimpleNamespace(stdout=json.dumps(error), stderr="", returncode=1)
        return types.SimpleNamespace(stdout=json.dumps(answer), stderr="", returncode=0)


def args(**given) -> argparse.Namespace:
    return argparse.Namespace(
        **({"cluster": None, "gpu_hours": None, "min_vram": None, "hours": None, "days": None, "tasks": None, "json": False} | given)
    )


class WhereCase(unittest.TestCase):
    def setUp(self):
        clusters = mock.patch.object(slurm, "CLUSTERS_DIR", support.FIXTURE_CLUSTERS)
        clusters.start()
        self.addCleanup(clusters.stop)

    def rows(self, doc, now=FRESH, **options) -> dict:
        rows, self.notes = where.build_rows(where.cluster_facts(), doc, now=now, **options)
        self.order = [(r["cluster"], r["account"]) for r in rows]
        return {(r["cluster"], r["account"]): r for r in rows}


class DocumentTests(unittest.TestCase):
    def test_every_field_read_is_in_the_document(self):
        doc = document()
        self.assertEqual(where.SCHEMA_VERSION, doc["schema_version"])
        servers = doc["servers"]
        items = {
            "document": [doc],
            "server": servers,
            "capacity": [s["capacity"] for s in servers],
            "budget": [b for s in servers for b in s["budgets"]],
            "alert": [a for s in servers for a in s["alerts"]],
            "job": [j for s in servers for j in s["jobs"]],
            "node": [n for s in servers for n in s["nodes"]],
            "gpu": [g for s in servers for g in s["gpus"]],
            "proc": [p for s in servers for g in s["gpus"] for p in g["procs"]],
        }
        self.assertEqual(set(where.READS), set(items))
        for place, fields in where.READS.items():
            self.assertTrue(items[place], f"the fixture has no {place} to check")
            for item in items[place]:
                self.assertEqual([], [f for f in fields if f not in item], f"{place} lacks a field `where` reads")


class RowTests(WhereCase):
    def test_rows_put_the_cluster_files_and_the_snapshot_side_by_side(self):
        rows = self.rows(document())
        # Grants by end date, then the grant with no known end, then the cluster with no budget, then the workstation.
        self.assertEqual(
            [
                ("tundra", "tun-2026-01"),
                ("mesa", "q900100"),
                ("mesa", "q900200"),
                ("caldera", "cald-general"),
                ("anvil", None),
            ],
            self.order,
        )
        mesa = rows[("mesa", "q900100")]
        self.assertEqual([{"model": "A100", "vram_gb": 40.0}], mesa["gpu"])
        self.assertEqual(48.0, mesa["time_limit_h"])
        self.assertEqual(
            (True, 700.0, 1000.0, "node-h", 70.0), tuple(mesa[k] for k in ("metered", "left", "limit", "unit", "left_pct"))
        )
        self.assertEqual(2800.0, mesa["left_gpu_hours"])  # 700 node-h x budget_unit_gpu_hours: 4
        self.assertEqual(("2027-01-15", 44), (mesa["ends"], mesa["days_left"]))  # counted from the date passed in
        self.assertEqual(("ok", [], [], True), (mesa["login"], mesa["alerts"], mesa["marks"], mesa["default_account"]))
        self.assertIsNone(mesa["gpus_free"])  # no per-node probe on this cluster: unknown, not zero
        spent = rows[("mesa", "q900200")]
        self.assertEqual(
            (50.0, 200.0, None, False), (spent["left"], spent["left_gpu_hours"], spent["ends"], spent["default_account"])
        )
        self.assertEqual(["mesa: grant q900200 95% consumed"], spent["alerts"])  # the alert sits on its own grant's row only
        self.assertEqual((False, True), (mesa["monthly"], spent["monthly"]))  # q900200 is a quota refilled every month

    def test_a_cluster_without_a_budget_shows_free_gpus_by_type_and_the_other_users(self):
        caldera = self.rows(document())[("caldera", "cald-general")]
        self.assertIs(False, caldera["metered"])
        self.assertEqual((10, 17), (caldera["gpus_free"], caldera["gpus_total"]))
        self.assertEqual({"h100": [2, 9], "v100": [8, 8]}, caldera["free_by_type"])
        self.assertEqual(["alice", "bob"], caldera["others"])  # "me" owns the one job in the queue: left out
        self.assertEqual([{"model": "H100", "vram_gb": 80.0}, {"model": "V100", "vram_gb": 16.0}], caldera["gpu"])

    def test_a_server_named_differently_is_matched_by_ssh_alias_and_a_shared_grant_counts_every_site(self):
        tundra = self.rows(document())[("tundra", "tun-2026-01")]
        # north-tundra used 500 of 2000 gpu-h and south-tundra drew another 300 on the same grant.
        self.assertEqual((800.0, 1200.0, 60.0, True), tuple(tundra[k] for k in ("used", "left", "left_pct", "shared")))
        self.assertEqual(1200.0, tundra["left_gpu_hours"])  # the unit is gpu-h: no factor needed
        self.assertEqual(("2026-12-20", 18, "no login now"), (tundra["ends"], tundra["days_left"], tundra["login"]))
        self.assertEqual(72.0, tundra["time_limit_h"])  # the largest of wallclock_max_hours_by_qos
        self.assertEqual(["north-tundra: grant tun-2026-01 ends in 19d — plan renewal + migration"], tundra["alerts"])
        self.assertEqual(["budget read 25 h ago"], tundra["marks"])  # read the day before, 09:00
        self.assertEqual(["`hpc` servers with no cluster file here (not in the table): south-tundra"], self.notes)

    def test_a_workstation_row_comes_from_the_snapshot_alone(self):
        anvil = self.rows(document())[("anvil", None)]
        self.assertEqual(("workstation", False, 1, 2), tuple(anvil[k] for k in ("kind", "metered", "gpus_free", "gpus_total")))
        self.assertEqual([{"model": "RTX A6000", "vram_gb": 48}], anvil["gpu"])
        self.assertEqual(["alice"], anvil["others"])

    def test_a_sweep_that_does_not_fit_is_marked_not_hidden(self):
        rows = self.rows(document(), gpu_hours=3000.0, min_vram=80.0, hours=60.0, days=30.0)
        self.assertEqual(5, len(rows))
        self.assertEqual(
            [
                "no GPU with 80 GB",
                "time limit 48 h is below 60 h per task",
                "sweep needs 3000 GPU-h, more than is left",
            ],
            rows[("mesa", "q900100")]["marks"],
        )
        self.assertIn("sweep needs 3000 GPU-h, more than is left this month", rows[("mesa", "q900200")]["marks"])
        self.assertEqual([], rows[("caldera", "cald-general")]["marks"])  # an 80 GB card exists, no budget, no time limit set
        self.assertIn("grant ends in 18 d, before the 30 d this sweep may take", rows[("tundra", "tun-2026-01")]["marks"])
        self.assertEqual(250.0, rows[("tundra", "tun-2026-01")]["sweep_share_pct"])
        self.assertAlmostEqual(100 * 3000 / 2800, rows[("mesa", "q900100")]["sweep_share_pct"])
        self.assertEqual(["no GPU with 80 GB"], rows[("anvil", None)]["marks"])

    def test_the_submit_cap_is_marked_only_when_the_sweep_has_more_tasks_than_it(self):
        # mesa.yaml: max_submit_jobs: 100. A cap the sweep stays under is a plain pass and says nothing.
        self.assertEqual([], self.rows(document(), tasks=100.0)[("mesa", "q900100")]["marks"])
        self.assertEqual(
            ["101 tasks exceed the submit cap of 100: submitted in waves"],
            self.rows(document(), tasks=101.0)[("mesa", "q900100")]["marks"],
        )
        self.assertEqual([], self.rows(document(), tasks=5000.0)[("caldera", "cald-general")]["marks"])  # no cap set

    def test_a_retired_cluster_is_listed_after_the_others_and_carries_no_marks(self):
        doc = document()
        doc["servers"][0]["status"] = "disabled"
        rows = self.rows(doc, gpu_hours=3000.0, min_vram=80.0)
        self.assertEqual(
            ("retired", [], None), tuple(rows[("mesa", "q900100")][k] for k in ("login", "marks", "sweep_share_pct"))
        )
        self.assertEqual([("mesa", "q900100"), ("mesa", "q900200"), ("anvil", None)], self.order[-3:])

    def test_without_a_snapshot_the_rows_hold_what_the_cluster_files_say(self):
        rows = self.rows(None, gpu_hours=10.0, min_vram=80.0)
        self.assertEqual([("caldera", "cald-general"), ("mesa", "q900100"), ("tundra", "tun-2026-01")], self.order)
        mesa = rows[("mesa", "q900100")]
        self.assertEqual(
            (None, None, None, None, None), tuple(mesa[k] for k in ("metered", "left", "ends", "login", "others"))
        )
        self.assertEqual(
            ([{"model": "A100", "vram_gb": 40.0}], 48.0, ["no GPU with 80 GB"]),
            (mesa["gpu"], mesa["time_limit_h"], mesa["marks"]),
        )

    def test_a_cluster_file_can_retire_its_cluster_without_a_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("mesa", "caldera"):
                with open(os.path.join(support.FIXTURE_CLUSTERS, f"{name}.yaml")) as f:
                    text = f.read() + ("status: disabled\n" if name == "mesa" else "")
                with open(os.path.join(tmp, f"{name}.yaml"), "w") as f:
                    f.write(text)
            with mock.patch.object(slurm, "CLUSTERS_DIR", tmp):
                rows, _notes = where.build_rows(where.cluster_facts(), None, now=FRESH, gpu_hours=10.0, min_vram=80.0)
                with_hpc, _notes = where.build_rows(where.cluster_facts(), document(), now=FRESH)
        self.assertEqual([("caldera", None), ("mesa", "retired")], [(r["cluster"], r["login"]) for r in rows])
        self.assertEqual([], rows[1]["marks"])
        # The file's word stands when `hpc` reaches the cluster and does not call it retired.
        self.assertEqual({"retired"}, {r["login"] for r in with_hpc if r["cluster"] == "mesa"})

    def test_a_forecast_alert_loses_the_burn_rate_in_the_sites_own_unit(self):
        doc = document()
        doc["servers"][0]["alerts"].append(
            {
                "code": "budget_runs_out",
                "severity": "warn",
                "message": "mesa: grant q900100 runs out on 2026-12-30 at 25 node-h/day (7-day rate)",
            }
        )
        self.assertEqual(["mesa: grant q900100 runs out on 2026-12-30"], self.rows(doc)[("mesa", "q900100")]["alerts"])


class SnapshotTests(WhereCase):
    def test_no_hpc_on_path_gives_the_static_table_and_says_what_is_missing(self):
        hpc = Hpc(cached=document())
        rc, text = where.run(args(), now=FRESH, which=lambda _name: None, runner=hpc.run)
        self.assertEqual((0, []), (rc, hpc.calls))
        self.assertIn("note: " + where.NO_HPC, text)
        lines = text.splitlines()
        self.assertEqual(["CLUSTER", "caldera", "mesa", "tundra", "rows", "note:"], [line.split()[0] for line in lines])
        self.assertEqual(["CLUSTER", "ACCOUNT", "GPU", "TIME LIMIT"], lines[0].split("  ")[:1] + [c for c in where.HEADER[1:] if c in lines[0]])
        self.assertEqual("rows are not ranked", lines[4])  # no legend for columns that are not there

    def test_a_fresh_snapshot_is_read_without_asking_for_a_refresh(self):
        hpc = Hpc(cached=document())
        doc, notes = where.read_hpc(FRESH, which=hpc.which, run=hpc.run)
        self.assertEqual(([["info", "--cached", "--json"]], []), (hpc.calls, notes))
        self.assertEqual(5, len(doc["servers"]))

    def test_an_old_snapshot_is_refreshed_exactly_once(self):
        live = document()
        live["generated_at"] = "2026-12-02T11:00:00+00:00"
        hpc = Hpc(cached=document(), live=live)
        doc, notes = where.read_hpc(STALE, which=hpc.which, run=hpc.run)
        self.assertEqual([["info", "--cached", "--json"], ["info", "--json"]], hpc.calls)
        self.assertEqual(("2026-12-02T11:00:00+00:00", []), (doc["generated_at"], notes))

    def test_no_stored_snapshot_falls_back_to_a_live_read(self):
        hpc = Hpc(cached=None, live=document())
        doc, notes = where.read_hpc(FRESH, which=hpc.which, run=hpc.run)
        self.assertEqual((2, [], 5), (len(hpc.calls), notes, len(doc["servers"])))

    def test_a_failed_refresh_keeps_the_stored_snapshot_and_says_so(self):
        for failure in (None, subprocess.TimeoutExpired("hpc", 180), OSError("gone")):
            hpc = Hpc(cached=document(), live=failure)
            doc, notes = where.read_hpc(STALE, which=hpc.which, run=hpc.run)
            self.assertEqual(5, len(doc["servers"]))
            self.assertEqual(1, len(notes))
            self.assertIn("the stored snapshot is shown", notes[0])

    def test_no_snapshot_at_all_is_the_static_table_with_the_reason(self):
        hpc = Hpc(cached=None, live=None)
        doc, notes = where.read_hpc(FRESH, which=hpc.which, run=hpc.run)
        self.assertIsNone(doc)
        self.assertEqual([f"`hpc` gave no snapshot (no stored snapshot): {where.UNKNOWN}"], notes)

    def test_an_unknown_snapshot_format_is_not_read(self):
        newer = document() | {"schema_version": 4}
        hpc = Hpc(cached=newer)
        rc, text = where.run(args(), now=FRESH, which=hpc.which, runner=hpc.run)
        self.assertEqual((0, [["info", "--cached", "--json"]]), (rc, hpc.calls))
        self.assertIn("`hpc` writes snapshot format 4, this command reads format 3", text)
        self.assertNotIn("q900200", text)  # nothing from a document of unknown shape reaches the table


class CommandTests(WhereCase):
    def test_the_text_table_names_every_cluster_and_keeps_its_notes_last(self):
        hpc = Hpc(cached=document())
        rc, text = where.run(args(gpu_hours=140.0), now=FRESH, which=hpc.which, runner=hpc.run)
        lines = text.splitlines()
        self.assertEqual(0, rc)
        self.assertEqual(where.HEADER, lines[0].split("  ")[0:1] + [c for c in where.HEADER[1:] if c in lines[0]])
        self.assertEqual(["tundra", "mesa", "mesa", "caldera", "anvil"], [line.split()[0] for line in lines[1:6]])
        self.assertRegex(lines[1], r"72 h\s+60% of grant, shared\s+1,200\s+2026-12-20 \(18 d\)\s+12%")
        self.assertRegex(lines[2], r"q900100\s+A100 40G\s+48 h\s+70% of grant\s+2,800\s+2027-01-15 \(44 d\)\s+5%")
        self.assertRegex(lines[3], r"q900200 \*.*5% of this month's quota\s+200\s+unknown\s+70%.*grant q900200 95% consumed$")
        self.assertRegex(lines[4], r"H100 80G, V100 16G\s+no budget\s+h100 2/9, v100 8/8\s+2 \(alice, bob\)$")
        self.assertRegex(lines[5], r"anvil\s+RTX A6000 48G\s+no budget\s+1/2\s+1 \(alice\)$")
        self.assertEqual(
            "rows are not ranked; * = not the cluster's default account; SWEEP USES = this sweep's worst case as a share "
            "of GPU-H LEFT; FREE GPUS and OTHER USERS as of the last `hpc` reading",
            lines[6],
        )
        self.assertTrue(lines[7].startswith("note: `hpc` servers with no cluster file here"))
        # The user reads this table: compute is in GPU-hours and percent, never in a site's own unit.
        self.assertNotRegex(text, r"node-h|gpu-h\b|billing|tokens")

    def test_one_cluster_can_be_asked_for_by_either_of_its_names(self):
        for name in ("tundra", "north-tundra"):
            hpc = Hpc(cached=document())
            rc, text = where.run(args(cluster=name, json=True), now=FRESH, which=hpc.which, runner=hpc.run)
            out = json.loads(text)
            self.assertEqual((0, ["tundra"], []), (rc, [r["cluster"] for r in out["rows"]], out["notes"]))
        rc, text = where.run(args(cluster="nope"), now=FRESH, which=hpc.which, runner=hpc.run)
        self.assertEqual(2, rc)
        self.assertIn("no cluster named 'nope' (known: caldera, mesa, tundra, anvil, north-tundra, south-tundra)", text)

    def test_the_verb_prints_the_table_and_exits_zero_without_hpc(self):
        out = io.StringIO()
        with mock.patch.object(where.shutil, "which", lambda _name: None), contextlib.redirect_stdout(out):
            rc = cli.main(["where", "--json", "--hours", "60"])
        doc = json.loads(out.getvalue())
        self.assertEqual((0, False, 3), (rc, doc["hpc"], len(doc["rows"])))
        self.assertEqual([where.NO_HPC], doc["notes"])
        self.assertEqual(
            ["time limit 48 h is below 60 h per task"],
            next(r for r in doc["rows"] if r["cluster"] == "mesa")["marks"],
        )


class ClusterFileTests(unittest.TestCase):
    def test_node_types_are_read_line_by_line_with_absent_fields_as_none(self):
        text = (
            "name: x\ngpu_types_per_node:\n"
            "  # a comment line inside the block\n"
            '  big: {gpus: 8, model: H200, vram_gb: 141, owner: shared, nodes: 2, note: "dgx[1-2]; gpus: 99 is prose"}\n'
            "  odd: {gpus: 4, model: H100, vram_gb: null, nodes: 79}\n"
            "  bare: {gpus: 1}\n"
            "constraint_aliases: {}\n"
            "  late: {gpus: 2}\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "x.yaml")
            with open(path, "w") as f:
                f.write(text)
            self.assertEqual(
                [
                    {"name": "big", "gpus": 8, "model": "H200", "vram_gb": 141.0, "nodes": 2},
                    {"name": "odd", "gpus": 4, "model": "H100", "vram_gb": None, "nodes": 79},
                    {"name": "bare", "gpus": 1, "model": None, "vram_gb": None, "nodes": None},
                ],
                slurm.gpu_node_types(path),
            )
            self.assertIsNone(slurm._gpus_per_node(path))  # 8, 4 and 1: the types disagree
            self.assertEqual([], slurm.gpu_node_types(os.path.join(tmp, "absent.yaml")))

    def test_a_copy_of_the_document_is_never_changed_by_building_rows(self):
        doc = document()
        before = copy.deepcopy(doc)
        with mock.patch.object(slurm, "CLUSTERS_DIR", support.FIXTURE_CLUSTERS):
            where.build_rows(where.cluster_facts(), doc, now=FRESH, gpu_hours=1.0)
        self.assertEqual(before, doc)


if __name__ == "__main__":
    unittest.main()
