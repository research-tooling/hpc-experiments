# sbatch templates

A sweep's or a retry's sbatch file is rendered from a complete asset under `assets/`, never
hand-assembled; the asset's header documents its `{}` placeholders.

## Array template (default)

### Enumerating the cells (before `setup.md` Step 2.2)

A sweep's cells are its search space made explicit: a grid, a seeded random sample of `N` draws,
or one axis with seed replicates, enumerated in `slurm_array_taskid` order
(`{TASK_COMMANDS_BLOCK}`'s comment owns the mapping). One array index = one SLURM task = one
manifest entry; on packed clusters an entry carries `gpus × k` cells, `N` is the task count
(`cluster-variants.md`, *node_exclusive*), and `swept_values` lists its cells.

A sampled space's draw seed and ranges go in the sbatch header comment.

A timing or regression sweep runs every arm of an A/B on one pinned node (`--nodelist`, or a
constraint resolving to one node): two nodes are not interchangeable for absolute-ms claims, even
with the same GPU model; an H100-vs-H200 comparison stays a labeled pair, never one number.

### Checkpoint sizes (`setup.md` Step 3.6 disk gate)

`need = N × F × final_bytes + ckpt_bytes × (N + MAX)`: `N` cells (runs, not array tasks or nodes:
unfinished cells keep their `resume/`), `F` checkpoint files per cell (final plus intermediate),
`MAX` runs that can save at once (a save's second copy: the array's `%MAX` × runs per task, no
`%MAX` → `N`, plus repair arrays' caps), and `ckpt_bytes` one
`resume/`, `max_replay_size × num_envs × (obs_dim + action_dim + 4) × 4` bytes, only for cells
carrying `--resume_checkpoint_minutes`. Estimate each term from the cell command, the trainer's
config and local runs of the same agent and run type (read from their `args.pkl`, never the
directory name). Never size off the log's `RESUME_CKPT_BYTES`: the compressed size at the first
save, while the buffer still fills. Nothing to estimate from → measure one cell (Step 2.1's
calibration cell or a short local run), else ask the user; the plan says which it is.

### Notes for the rendering agent

- `{CHDIR_LINE}` is `#SBATCH --chdir=<remote_project_root>` or empty (the tick submits from that
  root); a YAML `default_chdir` is the allocation home, never the job's working directory.

### Packing multiple runs per GPU

Co-locating `k` runs in one `gpu:1` task (setup.md Step 2.2b): each `TASK_COMMANDS` entry
backgrounds `k` runs and waits.

**Propagate exit codes and name the failed run.** A bare `wait` returns 0 even when every run
crashed, and SLURM records COMPLETED. Capture each pid, OR the failures, and print
`[run i] FAILED` plus at most 25 lines of its log to both stdout and stderr, as the packed-node
template's wait loop does.

```bash
TASK_COMMANDS=(
    'L0={LOG_DIR}/run_a_s0.log; L1={LOG_DIR}/run_a_s1.log; run0 > $L0 2>&1 & p0=$!; run1 > $L1 2>&1 & p1=$!; rc=0; for i in 0 1; do p=p$i; l=L$i; wait ${!p} && continue; rc=1; m="$(echo "[run $i] FAILED — tail of ${!l}:"; tail -n 25 "${!l}" 2>/dev/null || echo "(no run log)")"; printf "%s\n" "$m"; printf "%s\n" "$m" >&2; done; exit $rc'
)
```

**Retrying part of an entry** (packed-node bundles too; `crash.md` Tier-1 fix flow step 1).
Rerunning a completed run overwrites its output dir (and, outside packed-node bundles, truncates
its run log).
The failed runs are those with a `[run i] FAILED` or `[task <t> step <i>] FAILED` line in the
task's `.out`, or, when the task was killed before printing one (host OOM, timeout, node failure),
those whose own log shows no completion. Copy the submitted sbatch, keep every other index
byte-identical, and cut the entry's `slurm_array_taskid` slot down to the failed runs: a co-located
command (as above), or a shorter `TASK_COMMANDS_<taskid>` bundle, which keeps the per-GPU
`srun --exact` binding. `reset` accepts an array sbatch for an entry with a taskid, and the tick
submits it as `--array=<taskid>`.

**uv clusters (`env_strategy: uv`):** pre-build the venv with one `uv sync` before the array — N
concurrent first-wave `uv run` race-create the shared `.venv` and corrupt it.

### Environment build job (CPU-only, no `--gres`)

Cheap only under TRES-weighted billing: on `node_exclusive: true` clusters a CPU-only job
bills a whole node.

**Always set `--mem`.** Under `DefMemPerNode=UNLIMITED` on a memory-weighted biller an unset
`--mem` bills the node's whole RAM — two orders of magnitude on Discoverer.

```bash
#!/bin/bash -l
#SBATCH --job-name=uv_sync
#SBATCH --account={ACCOUNT}
#SBATCH --partition={PARTITION}
#SBATCH --qos={CPU_QOS}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --chdir={REMOTE_PROJECT_ROOT}
# logs/ must exist before sbatch: SLURM does not create the parent of --output
#SBATCH --output=logs/uv_sync_%j.out
#SBATCH --error=logs/uv_sync_%j.err
set -euo pipefail
export UV_CACHE_DIR="${UV_CACHE_DIR:-{UV_CACHE}}"   # the user's own setting wins; never $HOME
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-{UV_PYTHON_DIR}}"   # managed CPython stays off $HOME
{UV} sync --frozen --python {PYVER} --no-progress
.venv/bin/python -c "import sys; print(sys.executable, sys.version.split()[0])"   # the venv's interpreter starts
```

On `env_build: login` clusters this body is not rendered: `scripts/env_build_login.sh` carries the same
commands, with its values validated and passed as arguments (Step 1.6b).

`{UV}` is the YAML's absolute uv path (its `env_strategy` comment), `{PYVER}` the project's
`.python-version`, `{ACCOUNT}` required,
`{PARTITION}` the YAML's CPU partition where its notes name one, else `partition_default`,
`{CPU_QOS}` its CPU-only QOS (`qos_alternatives` and the QOS note; drop the line where the default QOS takes GPU-less jobs), `{REMOTE_PROJECT_ROOT}` the root being built,
and `{UV_CACHE}`/`{UV_PYTHON_DIR}` the paths recorded beside `env_strategy` (one not recorded → drop
its export line; a `$HOME` quota then needs the user's path first).

### Whole-node packing (exclusive nodes — `node_exclusive: true`)

Render `assets/packed-node.sbatch.template` (`cluster-variants.md`, *node_exclusive*); its header
documents the extra placeholders.

- Never pad a ragged last bundle with an unrequested cell.
- **Verify isolation on the first packed launch**: one
  `nvidia-smi --query-gpu=index,memory.used --format=csv,noheader` burst during the first wave must
  show N busy GPUs — `jax.devices()` cannot detect mis-binding (every step reports `id=0`).

### Offline / air-gapped compute (`{OFFLINE_ENV_LINES}`)

For `internet.compute: false` clusters, where a live `wandb` call or HF download
hangs until timeout, render `{OFFLINE_ENV_LINES}` (in every template) as:

```bash
export WANDB_MODE=offline
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export UV_OFFLINE=1               # env_strategy=uv: never reach the network at job start (pre-synced venv)
export WANDB_DIR={LOG_DIR}        # offline runs land at {LOG_DIR}/wandb/offline-run-* (shared FS → fetchable)
```
