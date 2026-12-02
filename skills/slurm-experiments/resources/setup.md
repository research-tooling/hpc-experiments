# Launch setup — discover, stage, gate, hand off

## Phase 1 — Discover (against the local checkout)

### Step 1.2 — Cluster + remote root: ask once per project and cluster

**Cluster not named** → `python3 $RX where` with the sizing flags you can fill (`--gpu-hours <worst>
--min-vram <GB> --hours <per task> --days <until done> --tasks <N>`). Show its table and recommend one row, weighing
hours about to expire, a scarce GPU against the experiment's importance, the throughput ledger's speedup
on it (no row → unknown) and colleagues' load where there is no budget; the user picks, an
unattended session takes the recommendation. The row's account is `--account`. Plan rows, named
cluster included: the marks and alerts of `where --cluster <c>` at Step 2.4's figures.

Per-project cache `~/.claude/state/slurm-experiments/projects.json`:
`{"<local root>": {"clusters": {"<cluster>": {"ssh_host", "remote_project_root", "note"}}}}`.

The chosen cluster's sub-entry is used as is; none → ask, unless that cluster's YAML has a
FIRST CLONE note to follow. Either way add it.

### Step 1.3 — Transport pre-flight (ssh burst)

`python3 $RX transport-check --ssh-host <alias> --cluster <c>` must print `VERDICT=ok`; otherwise
fix ssh with the user, or use Courier Mode (`alternate-modes.md`).

### Step 1.4 — Identify entry point + config system

Discovery: the `run-experiments` skill's `setup.md`, Phase 1, without its machine-local parts:
*Code version* (Step 1.6 owns it here) and the local selftest. Env vars go
into the sbatch's `{ENV_LINES}`: this manifest has no `env` map.

### Step 1.5 — Cluster sanity check (local YAML read)

Read `resources/clusters/<cluster>.yaml` in full, then the
`resources/cluster-variants.md` section of every field it sets.

### Step 1.6 — Drift gate: the code that runs is the code you tested (ssh burst)

First commit your uncommitted code on the current branch. If a sweep from that
checkout still has rows to submit (`rx.py registry`, plus courier mirrors:
`experiments/slurm-sweeps/*/pointer.json` on a courier cluster), add `--check-only` first: a pull makes those
rows run at the new HEAD, and stops a preemptible sweep.

```
python3 $RX code-sync --local-root <local_project> --ssh-host <alias> --remote-root <remote_project_root> [--ssh-use-agent]
```

Uncommitted code in the remote checkout runs with the cells: ask the user.

- `REASON=transport|remote_unreadable|squeue_failed` → fix the link or the path and re-run;
  `override-drift` never covers it.
- **`REASON=in_use`** → no
  mutation of `<remote_project_root>`: no stash or clean, no in-place `uv sync`, no Step
  1.6b build. A separate clone only after asking, naming its path (the YAML's filesystem rule)
  and the build job's cost. The clone is `<remote_project_root>` from then on; re-run this gate against it.
- **Relaunching the remainder of a partially-completed sweep, or extending its seeds:** add `--want <its git_hash>` — newer
  code confounds the rerun cells. `want_mismatch` → show `git diff
  --stat <git_hash> <REMOTE_HEAD>` over training source, `uv.lock` and `.python-version`; a non-training diff is approved with
  `override-drift`, and a separate clone checks out `<git_hash>`, not the branch tip.
- Any other `blocked` → the plan table shows `REASON` and both heads; fix it with the user, or
  approval requires the literal **`override-drift`**.

Every sweep records `git_hash` = `REMOTE_HEAD` and `git_dirty` = `REMOTE_DIRTY`.

### Step 1.6b — Environment rebuild (`env_strategy: uv`)

`ENV_CHANGED=1` on `pass`/`synced` → submit the *Environment build job* (`resources/sbatch-templates.md`) without a
separate ask; it gates Step 3.8's first tick. On `env_build: login` (`cluster-variants.md`) do not compose a
remote command: run `bash <plugin>/skills/slurm-experiments/scripts/env_build_login.sh --cluster <name>
--ssh-host <alias> --root {REMOTE_PROJECT_ROOT} --pyver <the .python-version value> [--uv {UV}] [--uv-cache
{UV_CACHE}] [--uv-python-dir {UV_PYTHON_DIR}]` as a `run_in_background` Bash call (a foreground call dies at 10
min). The script validates every value (the `.python-version` is repository content), sends the build to the
login node on stdin, checks `uname -m` = x86_64 there first (wheels built on another architecture do not load on
the GPU nodes), and runs `uv sync` under a `timeout` on the login node, so the 30-minute limit stops the build
itself and not just the ssh client. Exit 0 = built and gates the first tick; 124 = stopped at 30 minutes,
incomplete (the `.venv` may be half-built; tell the user); 3 = login node not x86_64 (tell the user); 4 = uv not
found (pass `--uv`); other = failed, with the output's tail on stderr. Without `--uv` the script resolves uv
remotely and prints `UV=<path>`: show it to the user so it can be recorded in the cluster YAML. The plan names
the build, its cost and its state.

### Step 1.7 — Changed-code smoke gate (local)

The run-experiments skill's *Changed-code smoke gate* (`setup.md`, Phase 2), on the local checkout
(CPU is fine); the last successful sweep's `git_hash` comes from the newest finished mirror's
`stage/manifest.pushed.json` under `experiments/slurm-sweeps/`, else one ssh `cat` of a prior
remote manifest.

---

## Phase 2 — Plan (sizing & cost, all local)

### Step 2.0 — Design gate

The run-experiments skill's `setup.md`, *Design gate*, before any calibration, sizing or push: the
control arm counts in N (Step 2.2; an archived control counts only its rerun seeds), and a new code flag as the Question passes its
*Flag-reaches-the-graph* gate on a compute node or a local box.

### Step 2.1 — Calibration

The project CLAUDE.md throughput ledger comes first (owner: the `run-experiments` skill's
`setup.md`, *Throughput ledger*). No same-trainer row, or a YAML note making it mandatory → the
plan opens with a ~15-min calibration cell inside the same plan gate: a 1-cell sweep through this flow at
`--time=00:15:00` (or the length a YAML note sets), low step limit, measuring SPS and peak VRAM.
Meanwhile the other cells' Time and Cost read `provisional (calibration pending)`, sized
from the nearest row, else `wallclock_default_hours`. Wait for the cell in this turn, then rerun Steps 3.1–3.6 for the rest at its SPS and launch them (Step 3.8);
re-gate only if the Quota verdict flips to `over` or the walltime fit fails. Flag parity and the JAX peak-VRAM measurement: the same owner, Phase 2.

### Step 2.2 — Array sizing

Inputs: total cells `N` (`resources/sbatch-templates.md`, *Enumerating the cells*), a
user-requested `max_concurrent`, YAML `soft_concurrent_gpu_max`.

```
MAX = min(N, the user's request, soft_concurrent_gpu_max)   # over the ones that are set
SBATCH_ARRAY_DIRECTIVE = "0-(N-1)%MAX"   # no request and a null cap ⇒ "0-(N-1)", no %
```

`max_submit_jobs` set → `resources/cluster-variants.md` → *max_submit_jobs*.

### Step 2.2b — Packing density (consult the hardware specs)

- **Default = one run per GPU** (`--gres=gpu:1`, `--ntasks=1`); `%MAX` ≤ `gpus × nodes`.
- **Co-locating `k` runs per GPU:** only if `k × peak_VRAM` (ledger or Step 2.1) leaves ~10–15%
  headroom under `vram_gb`; author it per `resources/sbatch-templates.md` → *Packing multiple runs
  per GPU*.
- `preemptible: true`: one run per task (a packed bundle's rc masks the trainer's exit 78).

### Step 2.3 — Node targeting (constraint / nodelist / exclude)

Defaults: YAML `default_exclude` (`preemptible: true`: `preemption.exclude` when set), no
`--constraint`, no `--nodelist`. A named node → `nodelist`, drop the exclude; a GPU type → its `constraint_aliases` entry, keep the exclude.

### Step 2.4 — Cost estimate

```
gpu_hours   = N × gpus_held_per_task × time_to_seconds(--time) / 3600   # worst case, shown (Invariant 16)
quota_units = N × time_to_seconds(--time) / 3600                        # worst case; a billing: block replaces it with cost_units; never shown
```

`N` = array tasks. `node_exclusive: true` → *node_exclusive* (`N` counts nodes); a `billing:`
block → *billing*, both in `resources/cluster-variants.md`.

Packed tasks: estimate `--time` at packed density — a `TIMEOUT` kills every run in the task.

**Walltime-fit gate (no-resume trainers).** Per-run wall-clock (`total_steps ÷ SPS`) must fit the
partition's `wallclock_max_hours` (or `wallclock_max_hours_by_qos[<qos>]` where the YAML has it). `--time` never exceeds `wallclock_max_hours`. Doesn't fit → ask: a split step budget changes the request. Resumable cells (`preemptible: true`) are exempt — row `exempt —
resumes from {run_dir}/resume/`; `--time` covers one uninterrupted run, capped at
`wallclock_max_hours`.

`preemptible: true` without SPS: `--time` = the YAML `wallclock_max_hours` on a no-quota cluster
(`quota_command: null`), else calibrate first — never `wallclock_default_hours`.

---

## Phase 3 — Stage, gate, hand off

### Step 3.1 — Names and paths (the shared-FS rule — remote paths)

- Mirror (laptop): `<local_project>/experiments/slurm-sweeps/<name>/`
- Remote log dir: `<remote_project_root>/logs/<YYYY-MM-DD_HH-MM>_<name>/`

`remote_log_dir` must be on the shared filesystem the YAML's FILESYSTEM note names. Refuse
`/tmp/`, `/var/tmp/`, `/dev/shm/`; ask about `/scratch/`.

**App-side output paths must be unique per cell** (Invariant 13): trainer checkpoint/render dirs
often default to a constant, and concurrent
cells on one path overwrite each other — last writer wins, no error. Give every command a unique
output arg from its swept values and verify the
resolved paths differ before the gate; `preemptible: true` makes it a **hard gate**. A second hard
gate, every cell's run dir absent, binds `preemptible: true` and every cell carrying
`--resume_checkpoint_minutes`: one
`ssh <alias> 'ls -d <each resolved run dir> …'` (relative to the job's chdir) answers `No such
file` for each.

### Step 3.2 — Register the sweep mirror

```
python3 $RX register --sweep-dir <mirror> --name <name> --cluster <cluster> \
    --ssh-host <alias> --remote-project-root <root> --remote-log-dir <log_dir> \
    --local-project-root <local_project>
```

### Step 3.3 — Author the staged artifacts (local writes only)

Render `assets/array.sbatch.template` (`node_exclusive: true` →
`assets/packed-node.sbatch.template`; rules: `resources/sbatch-templates.md`) to
`<mirror>/stage/sbatch/batch1__attempt1.sh` with `{LOG_DIR}` = the absolute remote log dir. Build
`<mirror>/stage/manifest.json` per *Manifest schema* below — every path in it absolute and remote,
including each entry's `submission_script_path` (`<log_dir>/sbatch/batch1__attempt1.sh`).

### Step 3.4 — Push the bundle + stage (before the plan gate)

```
python3 $RX push --sweep-dir <mirror>
```

### Step 3.5 — First-time selftest gate (per cluster, over ssh)

`~/.claude/state/slurm-experiments/selftest_passed.json` doesn't list `<cluster>` → run
`ssh <alias> 'cd <remote_project_root> && bash <log_dir>/runner/scripts/selftest.sh --cluster <c> --account <a> --accept-cost'`
and record a PASS in `selftest_passed.json`.

### Step 3.6 — Remote gates: dry-run + quota (ssh bursts)

```
ssh <alias> 'cd <root> && bash <log_dir>/runner/scripts/dry_run.sh --sbatch-file <log_dir>/sbatch/batch1__attempt1.sh --cluster <c>'
ssh <alias> 'cd <root> && bash <log_dir>/runner/scripts/quota.sh --cluster <c> --account <a> --estimate-node-hours <H>'
```

`DRY_RUN_OK=0`:
a rendering slip (a malformed directive, a wrong path) is fixed, re-run and named in the plan; a
reject that needs another account, partition, QOS, GPU type or `--time` goes to the user with its
reason, never changed silently (it bills another grant or changes the request).
Record `quota.sh`'s `USED_NODE_HOURS`, the bare number (null when it prints none), as the staged manifest's `quota_snapshot_at_launch`.

**Disk gate (every sweep)**, per filesystem the cells write to (the root and each app-output path,
a relative one resolved against the chdir). Free = limit − used from the YAML FILESYSTEM note's
disk-quota command for that filesystem, never `quota_command` (compute budget); none →
`df -P <path>`, row `(df, filesystem-wide)`. Size `need` yourself
(`sbatch-templates.md` *Checkpoint sizes*). PASS if `need` ≤ 50 % of free (our default, not a site limit); else
apply a fix and name it in the plan, asking only when none fits or the failing
filesystem holds a user-set output path. `need` > free
after every fix → never launch, even with approval.

**Quota verdict.** `over` → refuse unless the user types the literal **`override-quota`**.
`unknown` (tool output unparseable, or a YAML-prescribed quota input such as pool used or
committed hours unreadable) → refuse by default, require `override-quota` with acknowledgment.

### Step 3.6b — Observability gate (real runs only)

The run-experiments skill's `setup.md`, *Observability gate*, checked where the cells run (one
burst: `grep -q api.wandb.ai ~/.netrc`).

### Step 3.7 — Plan table & confirmation gate (Invariant 2)

Show only what the run-experiments skill's `setup.md`, *What the plan shows*, lists; commands are
full packed tasks.

<example>

```markdown
## Plan — <name> (<cluster>)

- Question: <the one variable under test>
- Control: <arm> in this sweep, differs only in <variable> | <arm>, differs only in <variable>: <n> archived seeds of the <date> sweep (`<sweep>`, commit <hash>), <k> rerun here, void if their mean is more than <value> from <archived mean> | n/a — <reason>
- Decision: <metric, window, test> · <outcome> → <next step>; <outcome> → <next step>
- Runs: <N> cells = <axes>, in <T> tasks (<k> per GPU)
- Time: ~<expected> per task, walltime <--time> · est. start <EST_START>
- Cost: ~<expected> GPU-h (worst <worst> GPU-h) = up to <p>% of <account>'s remaining budget | ~<expected> GPU-h (worst <worst> GPU-h), <M> of <G> GPUs at once, no budget
- Command (task 0): <root>/.venv/bin/python <root>/run_ppo.py --seed 0 --env bigfish
- <one line per row that is not a plain pass>
- Other checks pass: <names>

Reply **yes** to submit, or describe a change.
```

</example>

Quota `over` or `unknown`: the last line becomes "Reply **override-quota** to submit anyway (the run may be
cancelled mid-flight)"; unsynced drift: "Reply **override-drift** …". `preemptible: true` adds
`Mode: preemptible — --requeue, resume every <m> min; code frozen @ <hash> until done`; `--resume_checkpoint_minutes`
cells add `Cleanup: at close-out delete resume/ of failed/cancelled cells (ends their resume; drop this line to keep them)`;
row kept at approval → JSON `cleanup_resume: true` in every manifest the plan launches
(calibration and stage 2), dropped → `false` (`report.md` step 3).

### Step 3.8 — On approval: manifest → first tick → supervisor

A Step 1.6b build job not yet `COMPLETED`: push the manifest, then wait in this turn on
`ssh <alias> 'sacct -j <id> -u $(id -un) -n -X -o State'` (a Monitor until-loop, bursts ≥60 s apart).
`COMPLETED` (its `.out` holds one line, `<root>/.venv/bin/python <.python-version>`) → tick, then start. `FAILED`/`TIMEOUT`/
`CANCELLED` → show its `.err` tail and run no tick; a resubmit needs a new ask unless the YAML
calls the build's cost negligible.

```
python3 $RX push --sweep-dir <mirror> --with-manifest
python3 $RX tick --sweep-dir <mirror>                    # tick #1 submits; expect queued=N
python3 $RX start --sweep-dir <mirror>
```

**`start` failing after tick #1:** read `supervisor.log`, retry `start` once. Still no heartbeat →
the hand-off opens with it: the sweep is submitted but unsupervised, so nothing requeues, parks or
notifies until a `start` works.

---

## Responder — the delivery ladder (one spec, both runners)

The supervisor is verified by its heartbeat (Step 3.8's `start`, or the local *Hand off*), the
delivery of check-in notes by `python3 <plugin>/scripts/rx.py owner --sweep-dir <dir>`, which
prints one line:

```
ownership own|foreign|claim claim=<id|none> claim_alive=<yes|no|unknown> name=<name|none>
me=<id|none> responder=here|notes|none — <reason>; check-ins on|off
```

On a courier sweep the tail reads `; courier cluster, no clock` instead.

- `here` — a session gets the notes by name: this one when the verdict is `own` and a name is
  recorded, else the recorded owner, while its `claim_alive` reads `yes`.
- `notes` — check-ins are on with no session to reach, so notes are only written to
  `checkins/` (`rx.py checkin --log` lists them): no name is recorded, or
  `claim_alive=no|unknown` — the check-in still tries a
  recorded name and sends nothing when `ListAgents` does not list it.
- `none` — check-ins are off, or the cluster is courier-mode; `none` wins over `own`.

`name=none` → `/rename <topic>` in the owner session (the next Stop hook re-records it), or re-claim
with `python3 <plugin>/scripts/sweep_owner.py --sweep-dir <mirror> --claim --session-name <name>`.

---

## Manifest schema

`stage/manifest.json`, pushed once to `<log_dir>/manifest.json` (Invariant 3 from then on). Clone
`assets/manifest.template.json` and overwrite every top-level field and the entries. `design`
holds the approved Step 2.0 rows verbatim; a rerun of Step 3.7 reads them back from the staged
manifest.

`sbatch_template_summary` has two machine-read keys: `time` and
`billing_units_per_task_hour`, the TRES-weighted `B` floored — write `floor(B)`, never `B`
(`resources/cluster-variants.md` → *billing*); `null`/absent ⇒ `×1.0`.

`quota_override` is launch-time only: set in the staged manifest after the user types
`override-quota`, before `--with-manifest`.
