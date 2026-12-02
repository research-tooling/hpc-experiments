"""The SLURM sweep's `done` report, rendered from data — the slurm-experiments skill's `resources/report.md`.

That file's Template and its fill rules are the specification: every number they derive (timings, sums over
attempts, GPU-hours, budget shares, the git note, the retry count) is computed here, and a value the data does
not hold is printed in the rules' own words ("not recorded", "(k of N attempts recorded)", "not computable (no
launch snapshot)", …), never estimated. What needs judgment stays a `<!-- SLOT: name — what to write -->` line
(`common.SLOT_MARK`), as in the local skeleton: the headline, an escalated entry's cause when a
`diagnosis_<id>.md` exists, and the log evidence only a tail read gives.

Pure: `render` reads no file and runs nothing. The SLURM backend gathers its inputs (`slurm.report_sources`,
`slurm.report_facts`, `slurm.closing_quota`) and owns every file and remote read.

Compute figures follow SKILL.md Invariant 16: GPU-hours, and budget shares as percentages computed in the quota
tool's unit — the native unit itself is never printed.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import os
import re

NOT_RECORDED = "not recorded"
NOT_READ = "not read ({})"
NOT_READ_PREFIX = "not read ("
HEADLESS_REASON = "headless check-in"
NO_SNAPSHOT = "not computable (no launch snapshot)"
SNAPSHOT_MISSING = "not recorded at launch"
FIXLOG_NOT_FETCHED = "not fetched (courier down-sync, alternate-modes.md Courier step 5)"
# The supervisor's auto-requeue, as manifest_helper.py writes it cluster-side and `local.log_fix` writes it into the
# mirror (`slurm._crashed_flag`): the same requeue, recorded once on each side.
AUTO_REQUEUE_FIX = "verbatim resubmit (supervisor auto-requeue)"
STATUS_EDITS = ("fail", "escalate")  # manifest_helper.py's status edits: listed, never counted as retries
UNFINISHED = ("pending", "queued", "running", "crashed")
NARRATED = ("escalated", "failed")  # the entries the Escalations section has a paragraph for
# The two budget lines a closing quota.sh read fills (`fill_budget`); each line starts with one of these.
BUDGET_PREFIXES = ("- Budget share:", "- Left after this sweep:")
APPROX_WINDOW_S = 3600  # a closing read within 1 h of the last task may miss its usage (Vega's sreport lag)


@dataclasses.dataclass
class Facts:
    """What the report needs besides the manifest and the fix log, read by the backend from the mirror, the
    pointer and the cluster YAML."""

    sweep_name: str = ""
    mirror: str = ""
    remote_log_dir: str = ""
    ssh_host: str = ""
    quota_applicable: bool | None = None  # the cluster YAML names a quota_command; None = no YAML was readable
    node_exclusive: bool = False  # the cluster YAML's node_exclusive: a job holds every GPU on its nodes
    gpus_per_node: int | None = None  # the YAML's gpu_types_per_node `gpus`, when every type agrees
    sbatch: dict = dataclasses.field(default_factory=dict)  # basename -> text, each file in <mirror>/stage/sbatch/
    pushed_manifest: dict | None = None  # <mirror>/stage/manifest.pushed.json: each entry's launch sbatch
    diagnoses: frozenset = frozenset()  # ids with a <mirror>/diagnosis_<id>.md
    rendered_at: str = ""


@dataclasses.dataclass
class Closing:
    """One closing quota.sh read (`parse_quota`): USED/REMAINING in the quota tool's own unit, never printed."""

    applicable: bool
    used: float | None
    remaining: float | None
    note: str = ""
    read_at: dt.datetime | None = None


# ---------------------------------------------------------------- small readers


def launch_snapshot(value) -> float | None:
    """The used node-hours recorded at launch: setup.md asks for quota.sh's USED_NODE_HOURS as a number, and a
    session may also record the whole reading as an object ({"used_node_hours": ..., ...}); both count."""
    if isinstance(value, dict):
        value = value.get("used_node_hours", value.get("USED_NODE_HOURS"))
    return _num(value)


def _num(value) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _int(value) -> int | None:
    number = _num(value)
    return int(number) if number is not None else None


def now() -> dt.datetime:
    """The time of a closing read, as `Closing.read_at` takes it."""
    return dt.datetime.now().astimezone()


def parse_ts(value) -> dt.datetime | None:
    """An ISO stamp as an aware datetime (a naive one is local time, as slurm_tick.py writes it); else None."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        stamp = dt.datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    return stamp if stamp.tzinfo is not None else stamp.astimezone()


def span_s(start, end) -> float | None:
    """Seconds from one stamp to the other; None when either is missing or the span runs backward."""
    begin, finish = parse_ts(start), parse_ts(end)
    if begin is None or finish is None or finish < begin:
        return None
    return (finish - begin).total_seconds()


def hms(seconds: float | None) -> str:
    """`[D-]HH:MM:SS`, the report's time format; None -> "not recorded"."""
    if seconds is None or seconds < 0:
        return NOT_RECORDED
    total = int(round(seconds))
    days, rest = divmod(total, 86400)
    hours, rest = divmod(rest, 3600)
    minutes, secs = divmod(rest, 60)
    clock = f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{days}-{clock}" if days else clock


def hms_to_hours(value) -> float | None:
    """A SLURM --time as hours — slurm_tick.hms_to_hours, kept in sync by hand (that file runs on import): a
    2-part value is MM:SS and a bare integer minutes; only a day prefix or 3 parts make the lead field hours.
    None when the value is absent or not a --time."""
    text = str(value or "").strip()
    if not re.fullmatch(r"(\d+-)?\d+(:\d+){0,2}", text):
        return None
    days = 0
    if "-" in text:
        day_text, text = text.split("-", 1)
        days = int(day_text)
    nums = [int(x) for x in text.split(":") if x != ""]
    if days or len(nums) == 3:
        hours, minutes, secs = (nums + [0, 0, 0])[:3]
    elif len(nums) == 2:
        hours, minutes, secs = 0, nums[0], nums[1]
    else:
        hours, minutes, secs = 0, (nums[0] if nums else 0), 0
    return days * 24 + hours + minutes / 60 + secs / 3600


def _cell(value) -> str:
    """One markdown table cell: no newline, no bare pipe."""
    return " ".join(str(value).split()).replace("|", "\\|")


def _pct(fraction: float) -> str:
    return f"{100 * fraction:.1f}%"


# ---------------------------------------------------------------- sbatch files


def sbatch_directives(text: str) -> list[str]:
    """The `#SBATCH` lines sbatch reads: the header only, up to the first line that is neither blank nor a comment."""
    lines = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if not line.startswith("#"):
            break
        if line.startswith("#SBATCH"):
            lines.append(line)
    return lines


def sbatch_value(lines: list[str], *names: str) -> str | None:
    """The value after `--name=` or `--name ` on the first matching directive (slurm_tick._directive's rule)."""
    for line in lines:
        for flag in names:
            match = re.search(rf"(?:^|\s){re.escape(flag)}[=\s]+(\S+)", line)
            if match:
                return match.group(1)
    return None


def gpus_held(text: str | None, node_exclusive: bool, gpus_per_node: int | None) -> int | None:
    """GPUs one task of this sbatch holds: its `--gres` count (gpu[:type][:N], a bare `gpu` is 1; else `--gpus`,
    as slurm_tick.per_task_gpu_hours reads it), or on a node_exclusive cluster every GPU on its nodes
    (`gpus_per_node` × `--nodes`, default 1). None when the file or the per-node count is unknown."""
    if text is None:
        return None
    lines = sbatch_directives(text)
    if node_exclusive:
        nodes = sbatch_value(lines, "--nodes", "-N") or "1"
        if gpus_per_node is None or not nodes.isdigit():
            return None
        return gpus_per_node * int(nodes)
    gpus = 0
    for item in (sbatch_value(lines, "--gres") or "").split(","):
        if item == "gpu" or item.startswith("gpu:"):
            count = item.rsplit(":", 1)[-1]
            gpus += int(count) if count.isdigit() else 1
    if not gpus:
        value = sbatch_value(lines, "--gpus", "-G") or ""
        count = value.rsplit(":", 1)[-1]
        gpus = int(count) if count.isdigit() else (1 if value else 0)
    return gpus


def sbatch_for(entry: dict, index: int, facts: Facts) -> str | None:
    """The basename of the sbatch attempt `index` (1-based) was submitted with, when the mirror holds it.

    A Tier-1 fix stages `<id>__attempt<N>.sh` for the attempt it creates (`slurm.stage_new_attempt`) and a verbatim
    requeue resubmits the file before it, so the newest staged per-attempt file at or below `index` is the one;
    before any, the entry's launch file — the pushed manifest's `submission_script_path`, else the current one
    while it is not itself a per-attempt file."""
    exp_id = str(entry.get("id") or "")
    for number in range(index, 0, -1):
        name = f"{exp_id}__attempt{number}.sh"
        if name in facts.sbatch:
            return name
    launch = None
    pushed = facts.pushed_manifest if isinstance(facts.pushed_manifest, dict) else {}
    for row in pushed.get("experiments") or []:
        if isinstance(row, dict) and str(row.get("id")) == exp_id and row.get("submission_script_path"):
            launch = os.path.basename(str(row["submission_script_path"]))
            break
    if launch is None:
        current = os.path.basename(str(entry.get("submission_script_path") or ""))
        if current and not re.fullmatch(rf"{re.escape(exp_id)}__attempt\d+\.sh", current):
            launch = current
    return launch if launch in facts.sbatch else None


def _attempt_gpus(entry: dict, index: int, facts: Facts) -> int | None:
    name = sbatch_for(entry, index, facts)
    return gpus_held(facts.sbatch.get(name) if name else None, facts.node_exclusive, facts.gpus_per_node)


# ---------------------------------------------------------------- the manifest's attempts


def experiments(manifest: dict) -> list[dict]:
    rows = manifest.get("experiments") if isinstance(manifest, dict) else None
    return [e for e in rows if isinstance(e, dict)] if isinstance(rows, list) else []


def unfinished(manifest: dict) -> list[str]:
    """Ids of the entries a report must wait for: still pending, queued, running or crashed."""
    return [str(e.get("id")) for e in experiments(manifest) if str(e.get("status") or "pending") in UNFINISHED]


def slurm_attempts(entry: dict) -> list[tuple[int, dict]]:
    """(1-based index, attempt) for each attempt SLURM held — the ones that carry a `slurm_jobid`."""
    attempts = entry.get("attempts") if isinstance(entry.get("attempts"), list) else []
    return [(i, a) for i, a in enumerate(attempts, 1) if isinstance(a, dict) and a.get("slurm_jobid")]


def job_id(attempt: dict) -> str:
    array, task = attempt.get("slurm_array_jobid"), attempt.get("slurm_array_taskid")
    if array and task is not None:
        return f"{array}_{task}"
    return str(attempt.get("slurm_jobid"))


def restarts(entry: dict) -> int:
    count = _int(entry.get("restarts"))
    return count if count is not None else 0


def final_run_s(entry: dict, attempt: dict, prefer_total: bool) -> float | None:
    """Run seconds of the entry's current job from sacct, never from the clock: `runtime_total_min` (every
    requeue segment) when `prefer_total`, else `runtime_min` (the last segment). Only for an attempt that both
    started and ended — the entry's runtime fields belong to the job that last closed, which is an earlier
    attempt's while this one never ran or is still open."""
    if not (attempt.get("started") and attempt.get("ended")):
        return None
    minutes = _num(entry.get("runtime_total_min")) if prefer_total else None
    if minutes is None:
        minutes = _num(entry.get("runtime_min"))
    return minutes * 60 if minutes is not None else None


@dataclasses.dataclass
class Row:
    """One entry's per-row timings, all from its final SLURM attempt."""

    entry: dict
    final: dict | None
    queue_s: float | None
    run_s: float | None
    total_s: float | None


def row_of(entry: dict) -> Row:
    held = slurm_attempts(entry)
    if not held:
        return Row(entry, None, None, None, None)
    final = held[-1][1]
    # The row's Run: runtime_min, or runtime_total_min when the entry has restarts (report.md fill rules).
    run = final_run_s(entry, final, prefer_total=restarts(entry) > 0)
    if restarts(entry) > 0 and _num(entry.get("runtime_total_min")) is None:
        run = None
    return Row(
        entry,
        final,
        span_s(final.get("submitted"), final.get("started")),
        run,
        span_s(final.get("submitted"), final.get("ended")),
    )


def _k_of_n(text: str, k: int, n: int) -> str:
    return text if k == n else f"{text} ({k} of {n} attempts recorded)"


def aggregates(entries: list[dict]) -> tuple[str, str, str]:
    """(queued, running, total) summed over every SLURM attempt's submitted/started/ended span. An attempt
    lacking one of the three is left out and the sums say "(k of N attempts recorded)"."""
    n, recorded = 0, []
    for entry in entries:
        for _index, attempt in slurm_attempts(entry):
            n += 1
            queue = span_s(attempt.get("submitted"), attempt.get("started"))
            run = span_s(attempt.get("started"), attempt.get("ended"))
            total = span_s(attempt.get("submitted"), attempt.get("ended"))
            if queue is not None and run is not None and total is not None:
                recorded.append((queue, run, total))
    if not n:
        none = "none (no attempt reached SLURM)"
        return none, none, none
    k = len(recorded)
    return tuple(_k_of_n(hms(sum(r[i] for r in recorded)), k, n) for i in range(3))


def gpu_hours(entries: list[dict], facts: Facts) -> str:
    """Σ over every attempt with a `slurm_jobid` of run hours × the GPUs it held. Run hours: the entry's
    `runtime_total_min` (else `runtime_min`) for its current job, the started→ended span for earlier attempts."""
    n, k, total = 0, 0, 0.0
    for entry in entries:
        held = slurm_attempts(entry)
        for position, (index, attempt) in enumerate(held):
            n += 1
            if position == len(held) - 1:
                run = final_run_s(entry, attempt, prefer_total=True)
            else:
                run = span_s(attempt.get("started"), attempt.get("ended"))
            gpus = _attempt_gpus(entry, index, facts)
            if run is None or gpus is None:
                continue
            k += 1
            total += run / 3600 * gpus
    if not n:
        return "0.00 GPU-h (no attempt reached SLURM)"
    return _k_of_n(f"{total:.2f} GPU-h", k, n)


def gpu_hours_estimate(manifest: dict, entries: list[dict], facts: Facts) -> str:
    """N × `sbatch_template_summary.time` × the GPUs each entry's launch sbatch holds."""
    hours = hms_to_hours((manifest.get("sbatch_template_summary") or {}).get("time"))
    if hours is None:
        return f"{NOT_RECORDED} (no sbatch_template_summary.time)"
    total = 0.0
    for entry in entries:
        gpus = _attempt_gpus(entry, 1, facts)
        if gpus is None:
            return f"{NOT_RECORDED} (the launch sbatch of {entry.get('id')} is not in the mirror's stage/sbatch/)"
        total += hours * gpus
    return f"{total:.2f} GPU-h"


# ---------------------------------------------------------------- provenance


def _attempt_label(entry: dict, index: int) -> str:
    return f"{entry.get('id')} attempt {index}"


def git_note(manifest: dict, entries: list[dict], log_dir: str) -> str:
    """`{GIT_DIRTY_NOTE}`: empty when every SLURM attempt ran at `git_hash` (prefix match) from a clean checkout;
    else " — " and each attempt that did not, grouped by what it ran. An attempt with no code-state fields falls
    back to the manifest's `git_dirty`."""
    want = str(manifest.get("git_hash") or "").strip().lower()
    groups: dict[str, list[str]] = {}
    for entry in entries:
        for index, attempt in slurm_attempts(entry):
            if "git_head" not in attempt and "git_dirty" not in attempt:
                launch_dirty = manifest.get("git_dirty")
                if launch_dirty is True:
                    what = "dirty at launch, diff not recorded"
                elif launch_dirty is None:
                    what = "code state not recorded"
                else:
                    continue
            else:
                head = str(attempt.get("git_head") or "").strip().lower()
                dirty = attempt.get("git_dirty")
                if dirty is None or not head or head == "unreadable":
                    what = "code state not recorded"
                else:
                    moved = not (want and head.startswith(want))
                    if not moved and dirty is not True:
                        continue
                    where = f"ran at {head[:12]}" if moved else f"ran at {want}"
                    if dirty is True:
                        patch = attempt.get("git_patch")
                        diff = f"diff `{log_dir}/{patch}`" if patch else "diff not written"
                        what = f"{where} from a dirty checkout, {diff}"
                    else:
                        what = f"{where} from a clean checkout"
            groups.setdefault(what, []).append(_attempt_label(entry, index))
    if not groups:
        return ""
    return " — " + "; ".join(f"{what}: {', '.join(labels)}" for what, labels in groups.items())


def _partition_qos(manifest: dict, entries: list[dict], facts: Facts) -> str:
    """` · partition X · QoS Y` from the entries' current sbatch files (the fill rules' source for resource
    settings); none readable -> the manifest's `partition`/`qos`."""
    partitions, qoses, read_any = [], [], False
    for entry in entries:
        name = os.path.basename(str(entry.get("submission_script_path") or ""))
        if name not in facts.sbatch:
            continue
        read_any = True
        lines = sbatch_directives(facts.sbatch[name])
        for value, bucket in (
            (sbatch_value(lines, "--partition", "-p"), partitions),
            (sbatch_value(lines, "--qos", "-q"), qoses),
        ):
            if value and value not in bucket:
                bucket.append(value)
    if not read_any:
        partitions = [str(manifest["partition"])] if manifest.get("partition") else []
        qoses = [str(manifest["qos"])] if manifest.get("qos") else []
    out = ""
    if partitions:
        out += f" · partition {', '.join(partitions)}"
    if qoses:
        out += f" · QoS {', '.join(qoses)}"
    return out


def finished_at(entries: list[dict]) -> str | None:
    """The latest entry `finished`, as written."""
    stamps = [(parse_ts(e.get("finished")), str(e.get("finished"))) for e in entries]
    stamps = [s for s in stamps if s[0] is not None]
    return max(stamps)[1] if stamps else None


def _swept(values) -> str:
    if isinstance(values, dict):
        return ", ".join(f"{k}={v}" for k, v in values.items()) or "—"
    if isinstance(values, list):
        return "; ".join(_swept(v) for v in values) or "—"
    return str(values) if values is not None else NOT_RECORDED


# ---------------------------------------------------------------- the fix log


def dedupe_fix_log(rows: list[dict]) -> list[dict]:
    """The fetched fix log with each supervisor auto-requeue once. The requeue is recorded on both sides: the
    cluster's manifest_helper.py row (no `by`, `attempt` = the new attempt) and the mirror's `local.log_fix` row
    (`by: tick`, `attempt` = the crashed one); `fetch` keeps both, and they are one retry."""
    cluster_rows = {
        (str(r.get("experiment_id")), str(r.get("error_type")), _int(r.get("attempt")))
        for r in rows
        if "by" not in r and r.get("fix") == AUTO_REQUEUE_FIX
    }
    out = []
    for row in rows:
        attempt = _int(row.get("attempt"))
        if (
            row.get("by") == "tick"
            and row.get("fix") == AUTO_REQUEUE_FIX
            and attempt is not None
            and (str(row.get("experiment_id")), str(row.get("error_type")), attempt + 1) in cluster_rows
        ):
            continue
        out.append(row)
    return out


def is_status_edit(row: dict) -> bool:
    return row.get("error_type") in STATUS_EDITS


def retries(rows: list[dict]) -> int:
    """`fix_log.json` rows whose `error_type` is neither `fail` nor `escalate` (auto-requeues included)."""
    return sum(1 for row in dedupe_fix_log(rows) if not is_status_edit(row))


def _fix_row(number: int, row: dict, entries_by_id: dict, facts: Facts) -> str:
    exp_id = str(row.get("experiment_id") or NOT_RECORDED)
    attempt = _int(row.get("attempt"))
    if is_status_edit(row):
        span = f"{attempt} (status edit)" if attempt is not None else f"{NOT_RECORDED} (status edit)"
        fix = f"status edit: {row.get('fix') or NOT_RECORDED}"
        new = "— (status edit)"
    else:
        # A mirror row (`by`, written by local.log_fix) records the attempt that crashed; a cluster row
        # (manifest_helper.py) the attempt the fix creates.
        to = (attempt + 1 if "by" in row else attempt) if attempt is not None else None
        span = f"{to - 1} → {to}" if to is not None else NOT_RECORDED
        fix = str(row.get("fix") or NOT_RECORDED)
        if row.get("fix") == AUTO_REQUEUE_FIX:
            new = "— (same sbatch)"
        else:
            name = f"{exp_id}__attempt{to}.sh"
            current = os.path.basename(str((entries_by_id.get(exp_id) or {}).get("submission_script_path") or ""))
            new = f"`…/sbatch/{name}`" if to is not None and (name in facts.sbatch or name == current) else NOT_RECORDED
    return f"| {number} | {_cell(exp_id)} | {span} | {_cell(row.get('error_type') or NOT_RECORDED)} | {_cell(fix)} | {new} |"


# ---------------------------------------------------------------- the budget


def parse_quota(text: str, read_at: dt.datetime | None = None) -> Closing:
    """quota.sh's KEY=VALUE output -> Closing. ValueError when it carries no QUOTA_APPLICABLE line (not a
    quota.sh answer at all)."""
    values = {}
    for line in str(text or "").splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and key and key not in values:
            values[key] = value.strip()
    if "QUOTA_APPLICABLE" not in values:
        raise ValueError("no QUOTA_APPLICABLE= line: not quota.sh output")
    return Closing(
        applicable=values["QUOTA_APPLICABLE"] == "1",
        used=_num(values.get("USED_NODE_HOURS") or None),
        remaining=_num(values.get("REMAINING_NODE_HOURS") or None),
        note=values.get("NOTE", ""),
        read_at=read_at,
    )


def _approximate(manifest: dict, last_task: str | None, read_at: dt.datetime | None) -> str:
    """The checkable reasons to label the actual share approximate: the closing read came within 1 h of the
    last task, or a month boundary (where a monthly reset would fall) lies between the launch and the read."""
    if read_at is None:
        return ""
    read_at = read_at if read_at.tzinfo is not None else read_at.astimezone()
    reasons = []
    last = parse_ts(last_task)
    if last is not None and (read_at - last).total_seconds() < APPROX_WINDOW_S:
        reasons.append("the closing read came within 1 h of the last task")
    launched = parse_ts(manifest.get("launched_at"))
    if launched is not None:
        a, b = launched.astimezone(), read_at.astimezone()
        if (a.year, a.month) != (b.year, b.month):
            reasons.append("a month boundary lies between the launch and the closing read")
    return f" — approximate: {'; '.join(reasons)}" if reasons else ""


def budget_lines(manifest: dict, entries: list[dict], facts: Facts, closing: Closing | str) -> list[str]:
    """The Compute section's budget lines. `closing` is the closing quota.sh read, or the reason none was made
    (rendered "not read (<reason>)"). Shares are computed in the quota tool's unit; only percentages print."""
    applicable = closing.applicable if isinstance(closing, Closing) else facts.quota_applicable
    cluster = manifest.get("cluster") or NOT_RECORDED
    if applicable is False:
        return [f"- Budget: n/a (no compute budget on {cluster})"]
    if applicable is None:
        return [f"- Budget: {NOT_RECORDED} (no cluster YAML for {cluster} and no closing quota.sh read)"]
    account = manifest.get("account") or NOT_RECORDED
    if not isinstance(closing, Closing):
        unread = NOT_READ.format(closing)
    elif closing.used is None or closing.remaining is None:
        unread = NOT_READ.format(
            "the closing quota.sh read returned no USED/REMAINING" + (f": {closing.note}" if closing.note else "")
        )
    else:
        unread = None
    snapshot = launch_snapshot(manifest.get("quota_snapshot_at_launch"))
    if snapshot is None:
        share = f"- Budget share: {NO_SNAPSHOT} (estimate: {NO_SNAPSHOT}); quota at launch: {SNAPSHOT_MISSING}"
    elif unread is not None:
        share = f"- Budget share: {unread}"
    else:
        share = None  # computed below, with the closing numbers
    if unread is not None:
        return [share, f"- Left after this sweep: {unread}"]
    grant = closing.used + closing.remaining
    left_pct = _pct(closing.remaining / grant) if grant > 0 else "not computable (the closing read shows no grant)"
    left = f"- Left after this sweep: {left_pct} of the grant  (closing quota.sh read)"
    if share is not None:
        return [share, left]
    left_at_launch = grant - snapshot
    if left_at_launch <= 0:
        return ["- Budget share: not computable (nothing was left at launch by the closing read's grant)", left]
    summary = manifest.get("sbatch_template_summary") or {}
    hours = hms_to_hours(summary.get("time"))
    rate = _num(summary.get("billing_units_per_task_hour"))
    rate = rate if rate is not None else 1.0
    estimate = (
        _pct(len(entries) * hours * rate / left_at_launch)
        if hours is not None
        else f"{NOT_RECORDED} (no sbatch_template_summary.time)"
    )
    actual = _pct((closing.used - snapshot) / left_at_launch)
    approx = _approximate(manifest, finished_at(entries), closing.read_at)
    return [f"- Budget share: {actual} of what {account} had left at launch (estimate {estimate}){approx}", left]


def fill_budget(existing: str, rendered: str) -> tuple[str, list[tuple[str, str]]]:
    """`existing` with each budget line that still reads "not read (…)" replaced by `rendered`'s line of the same
    kind, when that one is filled; every other line untouched. Returns (text, [(old, new), …])."""
    filled = {}
    for line in rendered.splitlines():
        for prefix in BUDGET_PREFIXES:
            if line.startswith(prefix) and NOT_READ_PREFIX not in line:
                filled[prefix] = line
    out, replaced = [], []
    for line in existing.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        prefix = next((p for p in BUDGET_PREFIXES if body.startswith(p)), None)
        if prefix and NOT_READ_PREFIX in body and prefix in filled:
            replaced.append((body, filled[prefix]))
            line = filled[prefix] + line[len(body) :]
        out.append(line)
    return "".join(out), replaced


# ---------------------------------------------------------------- the report


HEADLINE_SLOT = (
    "<!-- SLOT: headline — what this sweep set out to test (the manifest's design.question, else its name and swept "
    "axes), how it ended (completed, failed, escalated and cancelled out of {n}), and which runs ended escalated or "
    "failed and what each still needs -->"
)


def _escalation(entry: dict, facts: Facts) -> list[str]:
    exp_id, status = str(entry.get("id")), str(entry.get("status"))
    held = slurm_attempts(entry)
    final = held[-1][1] if held else {}
    error_type = entry.get("error_type") or final.get("error_type") or NOT_RECORDED
    log = entry.get("log") or ""
    err = entry.get("err") or ""
    read = err or log
    lines = [
        f"### {exp_id} — {status}",
        f"- Status: {status}   error_type: {error_type}   note: {entry.get('note') or NOT_RECORDED}",
    ]
    if exp_id in facts.diagnoses:
        lines.append(f"<!-- SLOT: cause {exp_id} — the cause in one line, from diagnosis_{exp_id}.md and nothing else -->")
    else:
        lines.append(f"- Cause: {status}, not yet diagnosed")
    log_line = f"- Log (remote): `{log}`" if log else f"- Log (remote): {NOT_RECORDED}"
    if err and err != log:
        log_line += f" · stderr `{err}`"
    lines.append(log_line)
    if read:
        lines += [
            f"<!-- SLOT: evidence {exp_id} — the last lines of one tail of `{read}` (`rx.py remote tail`), in a code "
            'block; no tail read in this check-in -> "tail not read in this check-in" -->',
            "- Suggested next step: ask for a root-cause diagnosis of the fetched log, or run the paste-able "
            f"`ssh {facts.ssh_host or '<alias>'} 'tail -n 200 {read}'`.",
        ]
    else:
        lines.append(f"- Evidence: {NOT_RECORDED} (no log path in the manifest)")
    return lines


def render(manifest: dict, fix_log: list | None, facts: Facts, closing: Closing | str = HEADLESS_REASON) -> str:
    """The whole report. `fix_log` None = no copy in the mirror (a courier sweep before its down-sync); `closing`
    = the closing quota.sh read, or the reason none was made."""
    entries = experiments(manifest)
    n = len(entries)
    log_dir = facts.remote_log_dir or NOT_RECORDED
    mirror = facts.mirror
    rows = [row_of(e) for e in entries]
    last = finished_at(entries)
    wall = span_s(manifest.get("launched_at"), last)
    counts = {s: sum(1 for e in entries if e.get("status") == s) for s in ("completed", "failed", "escalated", "cancelled")}

    results = []
    timings = []
    for number, row in enumerate(rows, 1):
        e = row.entry
        status = str(e.get("status") or NOT_RECORDED)
        node = _cell(e.get("node") or NOT_RECORDED)
        named = f"| {number} | {_cell(e.get('id'))} | {_cell(_swept(e.get('swept_values')))}"
        if row.final is None:
            results.append(f"{named} | — → — | {node} | {status} |")
            timings.append(f"| {number} | none (never submitted) | — | — | — | — | {restarts(e)} | {node} | — |")
            continue
        queue, run, total = hms(row.queue_s), hms(row.run_s), hms(row.total_s)
        results.append(f"{named} | {queue} → {run} | {node} | {status} |")
        state = row.final.get("state_at_close") or row.final.get("status") or NOT_RECORDED
        exit_code = row.final.get("exit_code") or NOT_RECORDED
        timings.append(
            f"| {number} | {job_id(row.final)} | {_cell(state)} | {queue} | {run} | {total} | {restarts(e)} | "
            f"{node} | {_cell(exit_code)} |"
        )
    agg_queue, agg_run, agg_total = aggregates(entries)

    arrays: list[str] = []
    for e in entries:
        for _index, attempt in slurm_attempts(e):
            array = attempt.get("slurm_array_jobid")
            if array and str(array) not in arrays:
                arrays.append(str(array))
    timed = [r for r in rows if r.run_s is not None]
    if timed:
        slow = max(timed, key=lambda r: r.run_s)
        fast = min(timed, key=lambda r: r.run_s)
        extremes = (
            f"- Slowest task: {slow.entry.get('id')} ({hms(slow.run_s)}). Fastest: {fast.entry.get('id')} ({hms(fast.run_s)})."
        )
    else:
        extremes = f"- Slowest task: {NOT_RECORDED}. Fastest: {NOT_RECORDED} (no run time recorded)."

    if fix_log is None:
        retry_text = FIXLOG_NOT_FETCHED
        fixes = [FIXLOG_NOT_FETCHED]
    else:
        kept = dedupe_fix_log(fix_log)
        retry_text = str(retries(fix_log))
        if kept:
            by_id = {str(e.get("id")): e for e in entries}
            fixes = ["| # | Experiment | Attempt | Error | Fix | New sbatch |", "|---|---|---|---|---|---|"]
            fixes += [_fix_row(i, row, by_id, facts) for i, row in enumerate(kept, 1)]
            fixes += [
                "",
                '(From the fetched `fix_log.json`, supervisor auto-requeues ("verbatim resubmit (supervisor '
                "auto-requeue)\") included, each once. Status edits (`error_type` `fail`/`escalate`, the operator's note "
                "as `fix`) are listed as status edits, not retries.)",
            ]
        else:
            fixes = ["None."]

    narrated = [e for e in entries if e.get("status") in NARRATED]
    escalations: list[str] = []
    for e in narrated:
        escalations += _escalation(e, facts) + [""]
    if not escalations:
        escalations = ["None.", ""]

    launched = manifest.get("launched_at") or NOT_RECORDED
    out = [
        f"# Experiment report — {manifest.get('experiment_name') or facts.sweep_name or NOT_RECORDED}",
        "",
        HEADLINE_SLOT.format(n=n),
        "",
        f"- **Cluster / account:** {manifest.get('cluster') or NOT_RECORDED} / {manifest.get('account') or NOT_RECORDED}"
        f"{_partition_qos(manifest, entries, facts)}",
        f"- **Submitted:** {launched}",
        f"- **Finished:** {last or NOT_RECORDED}",
        f"- **Total wall time:** {hms(wall)}",
        f"- **Git rev:** {manifest.get('git_hash') or NOT_RECORDED}{git_note(manifest, entries, log_dir)}",
        f"- **Manifest (remote):** `{log_dir}/manifest.json`  (fetched: `{mirror}/remote_manifest.json`)",
        f"- **Audit trail (sbatch files):** `{log_dir}/sbatch/`",
        "",
        "## Results",
        "",
        "| # | Experiment | Swept values | Wall (queue → run) | Node | Status |",
        "|---|---|---|---|---|---|",
        *results,
        "",
        "(One row per experiment. The manifest stores no metric values.",
        f"For final/best metrics: `python3 $RX fetch --what logs --sweep-dir {mirror}` — or",
        f"`--what path --path <remote wandb/metrics dir>`, which downloads to `{mirror}/fetched/` — then "
        "analyse the metrics in that directory.",
        f"**Offline sweep** (`internet.compute: false`): offline run dirs land under `{log_dir}/wandb/` —",
        f"`fetch --what path --path {log_dir}/wandb`, then `wandb sync <offline-run dir>` **from the",
        "laptop**, then analyse them.)",
        "",
        "## Per-task SLURM timings",
        "",
        "| # | JobID | State | Queue | Run | Total | Restarts | Node | Exit |",
        "|---|---|---|---|---|---|---|---|---|",
        *timings,
        "",
        f"- Aggregate wall (queued): {agg_queue}",
        f"- Aggregate wall (running): {agg_run}",
        f"- Aggregate wall (total): {agg_total}",
        "",
        "## Array summary",
        "",
        f"- Array job IDs: {', '.join(arrays) if arrays else 'none (no array submission)'}",
        f"- Tasks: {n} total; {counts['completed']} completed, {counts['failed']} failed, {counts['escalated']} "
        f"escalated, {counts['cancelled']} cancelled.",
        f"- Retries applied: {retry_text} — `fix_log.json` rows whose `error_type` is neither `fail` nor `escalate` "
        "(status edits are listed below, not counted; includes supervisor auto-requeues)",
        extremes,
        "",
        "## Fixes applied",
        "",
        *fixes,
        "",
        "## Compute",
        "",
        f"- GPU-hours: {gpu_hours(entries, facts)} used "
        f"(estimate {gpu_hours_estimate(manifest, entries, facts)} at full walltime)",
        *budget_lines(manifest, entries, facts, closing),
        "",
        "## Escalations",
        "",
        *escalations,
        "## Log references",
        "",
        f"- Remote log dir: `{log_dir}`  (per-task `<job>_<arrayjob>_<arraytask>.out|.err`)",
        f"- Fetched copies: `{mirror}/logs/` (after `fetch --what logs`)",
        f"- Fix log: `{log_dir}/fix_log.json` (fetched: `{mirror}/fix_log.json`)",
        f"- Supervisor audit: `{mirror}/events.jsonl`",
        "",
        "---",
        # No SLOT_MARK in this line: `common.report_state` reads any occurrence as an unfilled slot.
        f"Rendered by rx.py (`rx/slurm_report.py`) from the fetched manifest and fix_log.json at "
        f"{facts.rendered_at or NOT_RECORDED}; the narrative was written by the session that filled it in.",
        "",
    ]
    return "\n".join(out)
