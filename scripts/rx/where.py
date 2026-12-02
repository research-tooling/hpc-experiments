"""rx/where.py — `rx.py where`: the facts for deciding where a sweep runs, one row per cluster and grant.

Choosing a cluster weighs things no sort order settles: how much of a grant is left, when it ends, whether
a scarce GPU is worth spending on this experiment, and who else is on the machines that cost nothing. This
command puts those facts side by side and decides nothing: the row order is fixed (grants by end date, then
grants with no known end, then clusters without a budget, then workstations) and is not a recommendation.

Two sources:

  the cluster files   (`slurm.CLUSTERS_DIR`) GPU model, GPU memory, time limit, default account. Always read.
  `hpc`               (the hpc-compute CLI, optional) budget, grant end, free GPUs, the users on each node,
                      login state, alerts: `hpc info --cached --json`, schema version 3. Read only when `hpc`
                      is on PATH. The fields taken from it are listed in READS and pinned by
                      tests/test_where.py against tests/fixtures/hpc_info_v3.json.

Without `hpc`, or with a snapshot format this file does not know, the table still prints, from the cluster
files alone, and a note says what is missing. This command sends no ssh itself; `hpc` does, when the stored
snapshot is older than STALE_AFTER_S and one refresh is asked for.

The figures are for comparing clusters. The quota gate (`quota.sh`, run on the login node) is the check
that decides whether a sweep may be submitted, and nothing here replaces it.
"""

from __future__ import annotations

import datetime as dt
import glob
import json
import os
import re
import shutil
import subprocess

from .backends import slurm

SCHEMA_VERSION = 3
#: The age at which `hpc` itself calls a budget reading stale.
STALE_AFTER_S = 1800
#: The table names the other users of a machine up to this many; past it only the count (--json has all).
NAMES_SHOWN = 5
CACHED_TIMEOUT_S = 30
REFRESH_TIMEOUT_S = 180

#: Every field of the `hpc` document this file reads, by where it sits.
READS = {
    "document": ("schema_version", "servers"),
    "server": ("name", "kind", "ssh", "reachable", "status", "capacity", "budgets", "jobs", "nodes", "gpus", "alerts"),
    "capacity": ("gpus_free", "gpus_total"),
    "budget": ("account", "grant", "kind", "used", "limit", "unit", "frac", "ends", "resets", "pool", "probed_at"),
    "alert": ("code", "message"),
    "job": ("user", "mine"),
    "node": ("gpu_type", "gpus_total", "gpus_used", "users"),
    "gpu": ("name", "mem_total_mib", "procs"),
    "proc": ("user", "mine"),
}

#: Alerts about one grant; `hpc` words them "<server>: grant <label> ...", which is how a row finds its own.
GRANT_ALERTS = ("grant_ended", "grant_expiring", "budget_high", "budget_runs_out")
#: Alerts about the whole server that bear on the choice. `unreachable` and `disabled` are the LOGIN column.
SERVER_ALERTS = ("budget_partial", "probe_error", "config")

#: What every "no snapshot" note ends with: an empty column is unknown, and no reason to go and read it over ssh.
UNKNOWN = (
    "budget, grant end, free GPUs and other users are not shown "
    "(the quota gate reads the chosen grant before anything is submitted)"
)
NO_HPC = f"`hpc` is not on PATH: {UNKNOWN}"


# ------------------------------------------------------------------------------------------ cluster files
def _number(text: str) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _block_numbers(path: str, parent: str) -> list[float]:
    """The numeric values one level under top-level `parent:` (`wallclock_max_hours_by_qos`)."""
    found: list[float] = []
    try:
        with open(path) as f:
            inside = False
            for line in f:
                if not inside:
                    inside = bool(re.match(rf"^{re.escape(parent)}:\s*(?:#.*)?$", line))
                    continue
                if line.strip() and not line[0].isspace() and not line.lstrip().startswith("#"):
                    break
                match = re.match(r"^\s+[^\s:#]+:\s*([0-9.]+)\s*(?:#.*)?$", line)
                if match and _number(match.group(1)) is not None:
                    found.append(float(match.group(1)))
    except OSError:
        pass
    return found


def cluster_facts(clusters_dir: str | None = None) -> list[dict]:
    """What each cluster file says, one dict per `*.yaml` in the directory, by name."""
    facts = []
    for path in sorted(glob.glob(os.path.join(clusters_dir or slurm.CLUSTERS_DIR, "*.yaml"))):
        stem = os.path.splitext(os.path.basename(path))[0]
        limit = _number(slurm.yaml_scalar(path, "wallclock_max_hours"))
        if limit is None:
            limit = max(_block_numbers(path, "wallclock_max_hours_by_qos"), default=None)
        facts.append(
            {
                "name": slurm.yaml_scalar(path, "name") or stem,
                "ssh_host": slurm.yaml_scalar(path, "ssh_host") or None,
                "account_default": slurm.yaml_scalar(path, "account_default") or None,
                "time_limit_h": limit,
                "node_types": slurm.gpu_node_types(path),
                # How many GPU-hours one unit of this cluster's budget buys, where the budget is not in GPU-hours.
                "budget_unit_gpu_hours": _number(slurm.yaml_scalar(path, "budget_unit_gpu_hours")),
                # `status: disabled` retires a cluster: listed last, never a candidate. `hpc` carries the same key.
                "retired": slurm.yaml_scalar(path, "status") == "disabled",
                "max_submit_jobs": _number(slurm.yaml_scalar(path, "max_submit_jobs")),
            }
        )
    return facts


# ------------------------------------------------------------------------------------------ the hpc snapshot
def _hpc_json(run, command: list[str], timeout: int) -> tuple[dict | None, str]:
    """One `hpc ... --json` call: (document, "") or (None, why). Under --json `hpc` reports a failure as
    `{"error": {"code", "message"}}` on stdout."""
    try:
        done = run(command, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, f"no answer within {timeout} s"
    except OSError as e:
        return None, str(e)
    try:
        doc = json.loads(done.stdout)
    except ValueError:
        return None, (done.stderr or done.stdout or f"exit {done.returncode}").strip().splitlines()[-1][:200]
    if not isinstance(doc, dict) or "servers" not in doc:
        error = doc.get("error") if isinstance(doc, dict) else None
        return None, str((error or {}).get("message") or "no `servers` in the document")[:200]
    return doc, ""


def _when(stamp) -> dt.datetime | None:
    try:
        parsed = dt.datetime.fromisoformat(stamp)
    except (TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=dt.timezone.utc)


def _newest_budget_reading(doc: dict) -> dt.datetime | None:
    stamps = [_when(b.get("probed_at")) for s in doc.get("servers") or [] for b in s.get("budgets") or []]
    return max((s for s in stamps if s is not None), default=None)


def read_hpc(now: dt.datetime, *, which=None, run=None) -> tuple[dict | None, list[str]]:
    """The `hpc` snapshot and the notes about it: (document, notes), or (None, [why]) when there is none to use.

    The stored snapshot is read first, with no ssh. When its newest budget reading is older than
    STALE_AFTER_S (or there is no stored snapshot), `hpc info --json` runs once; a server that still did not
    answer keeps its old reading, and its row shows the age.
    """
    which, run = which or shutil.which, run or subprocess.run
    exe = which("hpc")
    if not exe:
        return None, [NO_HPC]
    notes: list[str] = []
    doc, why = _hpc_json(run, [exe, "info", "--cached", "--json"], CACHED_TIMEOUT_S)
    if doc is not None and doc.get("schema_version") != SCHEMA_VERSION:
        return None, [_wrong_schema(doc)]
    newest = _newest_budget_reading(doc) if doc is not None else None
    if newest is None or (now - newest).total_seconds() > STALE_AFTER_S:
        fresh, why_fresh = _hpc_json(run, [exe, "info", "--json"], REFRESH_TIMEOUT_S)
        if fresh is not None and fresh.get("schema_version") != SCHEMA_VERSION:
            return None, [_wrong_schema(fresh)]
        if fresh is not None:
            doc = fresh
        elif doc is None:
            return None, [f"`hpc` gave no snapshot ({why_fresh or why}): {UNKNOWN}"]
        else:
            notes.append(f"`hpc info --json` failed ({why_fresh}); the stored snapshot is shown")
    return doc, notes


def _wrong_schema(doc: dict) -> str:
    return (
        f"`hpc` writes snapshot format {doc.get('schema_version')!r}, this command reads format {SCHEMA_VERSION}: "
        f"{UNKNOWN}; update scripts/rx/where.py to the new format"
    )


# ------------------------------------------------------------------------------------------ rows
def _gpu_types(node_types: list[dict]) -> list[dict]:
    """The distinct (model, memory) pairs of a cluster, in file order."""
    seen: list[dict] = []
    for row in node_types:
        pair = {"model": row["model"], "vram_gb": row["vram_gb"]}
        if pair not in seen:
            seen.append(pair)
    return seen


def _pool_used(servers: list[dict]) -> dict[tuple[str, str], float]:
    """Usage drawn on another server's grant: {(owning server, account): GPU-hours used by the other sites}."""
    used: dict[tuple[str, str], float] = {}
    for server in servers:
        for b in server.get("budgets") or []:
            if b.get("kind") == "pooled" and b.get("pool") and b.get("used") is not None:
                key = (b["pool"], b.get("account") or "")
                used[key] = used.get(key, 0.0) + float(b["used"])
    return used


def _budget_figures(server: dict, budget: dict, by_name: dict[str, dict], pooled: dict) -> dict:
    """Limit, usage and end date of the grant behind one budget row. A grant shared by several sites is one
    limit (on the server that owns it) and the usage of every site, so each site's row shows the same grant."""
    account = budget.get("account") or ""
    owner_name = budget.get("pool") if budget.get("kind") == "pooled" else server.get("name")
    owner_row = budget
    if budget.get("kind") == "pooled":
        owner = by_name.get(owner_name or "") or {}
        owner_row = next((b for b in owner.get("budgets") or [] if (b.get("account") or "") == account), {})
    others = pooled.get((owner_name or "", account), 0.0)
    used, limit = owner_row.get("used"), owner_row.get("limit")
    shared = budget.get("kind") == "pooled" or (owner_name or "", account) in pooled
    # A quota the site refills every month: used and limit are this month's, the end date is the grant's.
    monthly = owner_row.get("resets") == "monthly"
    if used is None or limit is None:
        return {
            "used": None,
            "limit": limit,
            "left": None,
            "left_pct": None,
            "shared": shared,
            "monthly": monthly,
            "ends": owner_row.get("ends"),
        }
    used = float(used) + others
    left = float(limit) - used
    return {
        "used": used,
        "limit": float(limit),
        "left": left,
        "left_pct": 100.0 * left / float(limit) if limit else None,
        "shared": shared,
        "monthly": monthly,
        "ends": owner_row.get("ends"),
    }


def _others_on_nodes(server: dict) -> list[str]:
    """Other people with jobs on this cluster's GPU nodes. The queue lists the user's own jobs, so their
    `user` is the name to leave out; with no job of one's own there, everybody on a node is somebody else."""
    me = {j.get("user") for j in server.get("jobs") or [] if j.get("mine")}
    users = {u for n in server.get("nodes") or [] if n.get("gpus_total") for u in n.get("users") or []}
    return sorted(users - me)


def _free_by_type(server: dict) -> dict[str, list[int]]:
    """{GPU type: [free, total]} over the nodes `hpc` lists, where it lists any."""
    free: dict[str, list[int]] = {}
    for node in server.get("nodes") or []:
        total = int(node.get("gpus_total") or 0)
        if not total:
            continue
        entry = free.setdefault(node.get("gpu_type") or "gpu", [0, 0])
        entry[0] += total - int(node.get("gpus_used") or 0)
        entry[1] += total
    return free


def _login(server: dict) -> str:
    if server.get("status") == "disabled":
        return "retired"
    return "ok" if server.get("reachable") else "no login now"


def _alerts(server: dict, grant: str | None, grants: list[str]) -> list[str]:
    """The alerts that belong on one row: those about its grant, those about a grant no row carries, and
    those about the whole server."""
    kept = []
    for alert in server.get("alerts") or []:
        code, message = alert.get("code"), alert.get("message") or ""
        if code in SERVER_ALERTS:
            kept.append(message or code)
        elif code in GRANT_ALERTS:
            named = [g for g in grants if f"grant {g} " in message + " "]
            if (grant in named) if named else True:
                # `budget_runs_out` ends "... at <rate> <site unit>/day (7-day rate)": the table shows no site unit.
                kept.append((message.split(" at ")[0] if code == "budget_runs_out" else message) or code)
    return kept


def _blank_row(cluster: dict) -> dict:
    return {
        "cluster": cluster["name"],
        "kind": "cluster",
        "account": cluster["account_default"],
        "default_account": True,
        "gpu": _gpu_types(cluster["node_types"]),
        "time_limit_h": cluster["time_limit_h"],
        "metered": None,
        "unit": None,
        "limit": None,
        "used": None,
        "left": None,
        "left_pct": None,
        "left_gpu_hours": None,
        "shared": False,
        "monthly": False,
        "ends": None,
        "days_left": None,
        "sweep_share_pct": None,
        "gpus_free": None,
        "gpus_total": None,
        "free_by_type": {},
        "others": None,
        "snapshot": False,  # whether `hpc` knows this machine: an empty live column then means "not read"
        "login": "retired" if cluster.get("retired") else None,
        "max_submit_jobs": cluster.get("max_submit_jobs"),
        "alerts": [],
        "reading_age_s": None,
        "marks": [],
    }


def _marks(row: dict, *, gpu_hours, min_vram, hours, days, tasks) -> list[str]:
    marks = []
    if row["login"] == "retired":
        return marks  # not a place to run: what the sweep would need there is beside the point
    if min_vram is not None and row["gpu"]:
        known = [g["vram_gb"] for g in row["gpu"] if g["vram_gb"] is not None]
        if len(known) < len(row["gpu"]) and not any(v >= min_vram for v in known):
            marks.append(f"GPU memory not recorded (need {min_vram:g} GB)")
        elif known and not any(v >= min_vram for v in known):
            marks.append(f"no GPU with {min_vram:g} GB")
    if hours is not None and row["time_limit_h"] is not None and row["time_limit_h"] < hours:
        marks.append(f"time limit {row['time_limit_h']:g} h is below {hours:g} h per task")
    if row["days_left"] is not None and row["days_left"] < 0:
        marks.append("grant has ended")
    elif days is not None and row["days_left"] is not None and row["days_left"] < days:
        marks.append(f"grant ends in {row['days_left']} d, before the {days:g} d this sweep may take")
    if gpu_hours is not None and row["left_gpu_hours"] is not None and gpu_hours > row["left_gpu_hours"]:
        marks.append(f"sweep needs {gpu_hours:g} GPU-h, more than is left" + (" this month" if row["monthly"] else ""))
    if tasks is not None and row["max_submit_jobs"] is not None and tasks > row["max_submit_jobs"]:
        marks.append(f"{tasks:g} tasks exceed the submit cap of {row['max_submit_jobs']:g}: submitted in waves")
    if row["reading_age_s"] is not None and row["reading_age_s"] > STALE_AFTER_S:
        marks.append(f"budget read {_age(row['reading_age_s'])} ago")
    return marks


def build_rows(
    clusters: list[dict],
    doc: dict | None,
    *,
    now: dt.datetime,
    gpu_hours: float | None = None,
    min_vram: float | None = None,
    hours: float | None = None,
    days: float | None = None,
    tasks: float | None = None,
) -> tuple[list[dict], list[str]]:
    """The table's rows, in display order, and notes about servers the table could not place."""
    servers = (doc or {}).get("servers") or []
    by_name = {s.get("name"): s for s in servers}
    by_alias = {s.get("ssh"): s for s in servers if s.get("ssh")}
    pooled = _pool_used(servers)
    today = now.astimezone(dt.timezone.utc).date()
    rows: list[dict] = []
    placed: set[str] = set()

    def finish(row: dict, server: dict | None, budget: dict | None, factor: float | None) -> None:
        if server is not None:
            capacity = server.get("capacity") or {}
            row["gpus_free"], row["gpus_total"] = capacity.get("gpus_free"), capacity.get("gpus_total")
            row["snapshot"] = True
            row["login"] = "retired" if row["login"] == "retired" else _login(server)
        if budget is not None:
            figures = _budget_figures(server, budget, by_name, pooled)
            row.update({k: figures[k] for k in ("used", "limit", "left", "left_pct", "shared", "monthly", "ends")})
            row["unit"] = budget.get("unit")
            if row["left"] is not None:
                per_unit = 1.0 if row["unit"] == "gpu-h" else factor
                row["left_gpu_hours"] = row["left"] * per_unit if per_unit is not None else None
            read = _when(budget.get("probed_at"))
            row["reading_age_s"] = int((now - read).total_seconds()) if read is not None else None
        try:
            row["days_left"] = (dt.date.fromisoformat(row["ends"]) - today).days if row["ends"] else None
        except ValueError:
            row["days_left"] = None
        if gpu_hours is not None and row["left_gpu_hours"] and row["login"] != "retired":
            row["sweep_share_pct"] = 100.0 * gpu_hours / row["left_gpu_hours"] if row["left_gpu_hours"] > 0 else None
        row["marks"] = _marks(row, gpu_hours=gpu_hours, min_vram=min_vram, hours=hours, days=days, tasks=tasks)
        rows.append(row)

    for cluster in clusters:
        server = by_alias.get(cluster["ssh_host"]) or by_name.get(cluster["name"])
        if server is None:
            finish(_blank_row(cluster), None, None, None)
            continue
        placed.add(server.get("name"))
        budgets = server.get("budgets") or []
        grants = [b.get("grant") or b.get("account") or "" for b in budgets]
        metered = [b for b in budgets if b.get("kind") in ("quota", "pooled")]
        shared_facts = {
            "free_by_type": _free_by_type(server),
            "others": _others_on_nodes(server) if server.get("nodes") else None,
        }
        for budget in metered:
            row = _blank_row(cluster) | shared_facts
            row["account"] = budget.get("account") or budget.get("grant")
            row["default_account"] = row["account"] == cluster["account_default"]
            row["metered"] = True
            row["alerts"] = _alerts(server, budget.get("grant") or budget.get("account"), grants)
            finish(row, server, budget, cluster["budget_unit_gpu_hours"])
        if not metered:
            row = _blank_row(cluster) | shared_facts
            # A fairshare row is a priority, not hours: the cluster has no budget. Any other kind was not read.
            row["metered"] = False if any(b.get("kind") == "fairshare" for b in budgets) else None
            row["alerts"] = _alerts(server, None, grants)
            finish(row, server, None, None)

    for server in servers:
        if server.get("name") in placed:
            continue
        if server.get("kind") != "box":
            continue
        cards = server.get("gpus") or []
        row = _blank_row({"name": server.get("name"), "account_default": None, "node_types": [], "time_limit_h": None})
        row["kind"] = "workstation"
        row["metered"] = False
        row["gpu"] = _gpu_types(
            [
                {
                    "model": c.get("name") or None,
                    "vram_gb": round(c["mem_total_mib"] / 1024) if c.get("mem_total_mib") else None,
                }
                for c in cards
            ]
        )
        row["others"] = sorted({p.get("user") or "?" for c in cards for p in c.get("procs") or [] if not p.get("mine")})
        finish(row, server, None, None)

    unplaced = sorted(s.get("name") or "?" for s in servers if s.get("name") not in placed and s.get("kind") != "box")
    notes = [f"`hpc` servers with no cluster file here (not in the table): {', '.join(unplaced)}"] if unplaced else []
    rows.sort(key=_order)
    return rows, notes


def _order(row: dict) -> tuple:
    if row["kind"] == "workstation":
        group = 5
    elif row["login"] == "retired":
        group = 4
    elif row["metered"] is False:
        group = 3
    elif row["metered"] is None:
        group = 2
    else:
        group = 0 if row["ends"] else 1
    return (group, row["ends"] if group == 0 else "", row["cluster"], not row["default_account"], row["account"] or "")


# ------------------------------------------------------------------------------------------ text
def _age(seconds: int) -> str:
    if seconds < 3600:
        return f"{seconds // 60} min"
    if seconds < 48 * 3600:
        return f"{seconds // 3600} h"
    return f"{seconds // 86400} d"


def _amount(value: float) -> str:
    return f"{value:,.0f}" if abs(value) >= 100 else f"{value:.3g}"


def _share(pct: float | None) -> str:
    if pct is None:
        return ""
    return ">100%" if pct > 100 else f"{pct:.0f}%"


def _cells(row: dict) -> list[str]:
    gpu = ", ".join(
        " ".join(part for part in (g["model"] or "", f"{g['vram_gb']:g}G" if g["vram_gb"] is not None else "") if part) or "?"
        for g in row["gpu"]
    )
    if row["metered"] is False:
        left = "no budget"
    elif not row["snapshot"]:
        left = ""  # nothing was read for this cluster: the note under the table says why
    elif row["left_pct"] is None:
        left = "not read"
    else:
        # Percent of the grant, never the site's own unit: units differ per cluster, and GPU-H LEFT is the amount.
        whole = "this month's quota" if row["monthly"] else "grant"
        left = f"{row['left_pct']:.0f}% of {whole}" + (", shared" if row["shared"] else "")
    if row["metered"] is False:
        ends = ""
    elif row["ends"]:
        ends = f"{row['ends']} ({row['days_left']} d)"
    else:
        ends = "unknown" if row["metered"] else ""
    if row["free_by_type"] and len(row["free_by_type"]) > 1:
        free = ", ".join(f"{name} {f}/{t}" for name, (f, t) in sorted(row["free_by_type"].items()))
    elif row["gpus_total"] is not None:
        free = f"{row['gpus_free'] if row['gpus_free'] is not None else '?'}/{row['gpus_total']}"
    else:
        free = "?" if row["snapshot"] else ""
    if row["others"] is None:
        others = ""
    else:
        named = 0 < len(row["others"]) <= NAMES_SHOWN
        others = f"{len(row['others'])}" + (f" ({', '.join(row['others'])})" if named else "")
    notes = ([row["login"]] if row["login"] not in (None, "ok") else []) + row["marks"] + row["alerts"]
    return [
        row["cluster"],
        (row["account"] or "") + ("" if row["default_account"] or not row["account"] else " *"),
        gpu,
        f"{row['time_limit_h']:g} h" if row["time_limit_h"] is not None else "",
        left,
        f"{_amount(row['left_gpu_hours'])}" if row["left_gpu_hours"] is not None else "",
        ends,
        _share(row["sweep_share_pct"]),
        free,
        others,
        "; ".join(notes),
    ]


HEADER = [
    "CLUSTER",
    "ACCOUNT",
    "GPU",
    "TIME LIMIT",
    "BUDGET LEFT",
    "GPU-H LEFT",
    "GRANT ENDS",
    "SWEEP USES",
    "FREE GPUS",
    "OTHER USERS",
    "NOTES",
]


#: What a column means, where its name does not say it; printed under the table for the columns that are there.
LEGEND = [
    ("*", "* = not the cluster's default account"),
    ("SWEEP USES", "SWEEP USES = this sweep's worst case as a share of GPU-H LEFT"),
    ("FREE GPUS", "FREE GPUS and OTHER USERS as of the last `hpc` reading"),
]


def render(rows: list[dict], notes: list[str]) -> str:
    """The table as text, readable without this file: compute appears in GPU-hours and percent only, and one
    line under the table explains each column that needs it and is present."""
    table = [HEADER] + [_cells(row) for row in rows]
    keep = [i for i in range(len(HEADER)) if i in (0, 1) or any(line[i] for line in table[1:])]
    widths = [max(len(line[i]) for line in table) for i in keep]
    lines = ["  ".join(line[i].ljust(w) for i, w in zip(keep[:-1], widths[:-1])) + "  " + line[keep[-1]] for line in table]
    shown = {HEADER[i] for i in keep}
    legend = [text for column, text in LEGEND if column in shown or (column == "*" and any(line[1].endswith(" *") for line in table))]
    legend = ["rows are not ranked" + "".join(f"; {text}" for text in legend)]
    return "\n".join(line.rstrip() for line in lines + legend + [f"note: {n}" for n in notes])


def run(args, *, now: dt.datetime | None = None, which=None, runner=None) -> tuple[int, str]:
    """`rx.py where`: (exit code, text to print)."""
    now = now or dt.datetime.now(dt.timezone.utc)
    clusters = cluster_facts()
    doc, notes = read_hpc(now, which=which, run=runner)
    rows, more = build_rows(
        clusters,
        doc,
        now=now,
        gpu_hours=args.gpu_hours,
        min_vram=args.min_vram,
        hours=args.hours,
        days=args.days,
        tasks=args.tasks,
    )
    notes += more
    if args.cluster:
        aliases = {c["name"]: c["ssh_host"] for c in clusters}
        hpc_names = {s.get("name"): s.get("ssh") for s in (doc or {}).get("servers") or []}
        wanted = {args.cluster}
        wanted |= {name for name, alias in aliases.items() if alias and alias == hpc_names.get(args.cluster)}
        rows = [r for r in rows if r["cluster"] in wanted]
        if not rows:
            known = ", ".join(sorted(aliases) + sorted(n for n, s in hpc_names.items() if n and n not in aliases))
            return 2, f"no cluster named {args.cluster!r} (known: {known})"
        notes = [n for n in notes if "no cluster file here" not in n]
    if args.json:
        return 0, json.dumps({"now": now.isoformat(), "hpc": doc is not None, "rows": rows, "notes": notes}, indent=2)
    return 0, render(rows, notes)
