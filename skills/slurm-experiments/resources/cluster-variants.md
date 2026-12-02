# Cluster variants — procedures keyed on a YAML field

In a cluster YAML, `# [user]` marks a key tied to this user's account, grant or ssh setup
(re-verify it on any change); `# [our-default]` marks a default this setup chose, not a site limit.

## max_submit_jobs — per-user submit cap

`max_submit_jobs: K` caps how many jobs may be *submitted* at once (every array task counts, so an
over-cap array is rejected outright); `%MAX` (Step 2.2) caps only how many *run*. The directive
stays `0-(N-1)[%MAX]`: the tick overrides `--array` with the ids it submits.

**Step 3.6 — dry run.** A `maxsubmitjob` / `job submit limit` reject says nothing about the sbatch: re-run with
`--array-spec 0-0`; a reject even then means the cap is full, and the sweep is launchable.

**Step 3.8 and every check-in.** Tick #1 reports `queued=min(N, K − my live jobs) pending=<rest>`;
with a live supervisor `pending>0` is the steady state — later ticks submit the next wave.

## billing — TRES-weighted cost

Only a `billing:` block (e.g. Discoverer) puts a cluster here; `quota_command: billing` (Deucalion)
counts node-hours — leave `billing_units_per_task_hour` null (⇒ ×1.0). Cost is a per-minute weight
on the **sbatch request**, not wall-clock and not node capacity:

```
B = threads×per_thread + memGB×per_gb + gpus×per_gpu
cost_units = N × floor(B) × walltime_h
```

**MAX-form variant (`billing.form: max`, e.g. Vega):**
`B = MAX(threads×per_thread, memGB×per_gb, gpus×per_gpu)`, and every `floor(B)` here and below
becomes `floor(B) × core_hours_per_unit`.

Pass `cost_units` to `quota.sh --estimate-node-hours` (unit = `quota_unit`) and write `floor(B)`
into `stage/manifest.json` as `sbatch_template_summary.billing_units_per_task_hour` (Step 3.3).
SLURM floors the weighted sum per job (the YAML's BILLING note), so a task-hour costs exactly
`floor(B)`; a stray `×60` makes every later tick's quota gate read `over` with no mid-sweep
override. A `floor(B)` of 0 is a staging error — never write 0 or null: re-check the request (the
GPU term alone floors to ≥1 on every billed cluster here); really 0 → take it to the user.

**Cost inputs:**

- `--mem` = the YAML's `mem_default`; raise it only from a measured peak RSS — memory is the
  dominant weight.
- `quota.sh` returning `REMAINING_GPU_HOURS` besides `REMAINING_NODE_HOURS` (Discoverer) is a
  second counter that blocks submission on its own: pass `--estimate-gpu-hours` =
  `N × gpus_per_task × walltime_h` in the same call.

**Step 3.7 — Cost line.** Share = `cost_units` ÷ `REMAINING_NODE_HOURS`; with `REMAINING_GPU_HOURS`
too, the larger share, naming its counter. `form: max` with the CPU or memory term above the GPU
term adds `bills <r>× its GPU-h because of --mem|--cpus-per-task`, `r` = that term ÷ `gpus×per_gpu`
(both before `×core_hours_per_unit`). Several request shapes: sum `cost_units` per shape; the
manifest gets the largest `floor(B)`.

## node_exclusive — whole-node packing

`node_exclusive: true` (e.g. Meluxina): a `gpu:1` request bills the whole node, so pack it, one
run per GPU (`sbatch-templates.md` → *Whole-node packing*; `gpus_per_node` = the YAML's
`gpu_types_per_node`). Cost sizing (Step 2.4):
`N` is the task count, `N = ceil(runs / (gpus_per_node × k))`.

## internet.compute: false — offline compute

Compute nodes have no network at runtime:

- **Step 3.3:** render `{OFFLINE_ENV_LINES}` — the offline block on `false`, empty on `true`
  (`resources/sbatch-templates.md` → *Offline / air-gapped compute*).
- **Step 3.7:** add a plan row —
  `Network: compute nodes are offline; wandb logs to disk and is synced after the sweep`.

## env_build: login — rebuild on the login node

Only where the site allows installs on its login node, for compute nodes that cannot download
packages or for whole-node billing: Step 1.6b then builds there instead of in a job, by running
`scripts/env_build_login.sh` (the script validates the values, checks the architecture and applies the 30-minute
limit on the login node; the skill never composes the remote command itself). Unset: `job`.

## access.operating_mode: courier

`rx.py start`/`resume` refuse by design; **Courier Mode** (`resources/alternate-modes.md`) owns the
flow.

## preemption — resumable sweeps

A `preemption:` block with `requeue: true` in the cluster YAML permits the manifest field `"preemptible": true`.
Every cell command then carries
`--resume_checkpoint_minutes <m>` (m ≥ 0); `command` is fixed at push, so a cell without the
flag reruns in a new sweep. Launch gates: each `setup.md`
step's `preemptible: true` clause.
