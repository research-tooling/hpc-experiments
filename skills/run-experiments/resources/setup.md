# Run-Experiments — Fresh-Run Setup (Discover → Plan → Manifest)

Run Mode Phase 1 → Phase 3 steps 1–3. Done when the manifest is written; then `SKILL.md` *Hand off*.

## Phase 1: Discover

- **A machine with no earlier sweep of this project** (no `logs/*/manifest.json`): run
  `bash <plugin>/skills/run-experiments/scripts/selftest.sh` once.
- **GPU flags:** grep the training scripts for script-level `--gpu`/`--device` flags (`SKILL.md`
  Critical Rule 11); one found goes on the plan table.
- **Code version:** `python3 <plugin>/scripts/rx.py code-sync --local-root <project>` syncs the
  checkout with its upstream branch (push when ahead, `pull --ff-only` when behind and no sweep
  runs from it) → `git_hash` = `LOCAL_HEAD`, `git_dirty` = `LOCAL_DIRTY` (untracked files count).
  `blocked` launches as is, with `REASON` on the plan table. A rerun at an earlier sweep's
  `git_hash` (Design gate below) adds `--want <that git_hash>`; `want_mismatch` → run it from `git worktree add <path>
  <that git_hash>`, never by moving this checkout.
- **Canonical config from ground truth**, not CLI defaults or in-repo launch scripts
  (`scripts/train.sh` and the like are often stale). Take the values from prior `logs/*/manifest.json`, an existing run's `args.pkl`, or
  the project's notes; the arg shape from the config definition in source.

## Phase 2: Plan (confirmation gate)

**Design gate — before any compute, calibration included.** Fill the Design rows that open the plan
and the manifest's `design` block:
- `Question`: the variable under test; a factorial names each factor.
- `Control`, per compared arm: the arm that differs in that variable alone. Arms run in this
  sweep share one `git_hash` and one machine or cluster, seed-matched and interleaved across GPUs,
  waves and packed tasks (each packed task holds both arms), so neither load nor a node fault
  becomes a hidden treatment. Archived runs from this machine or cluster are the control when one
  seed, run briefly on CPU at their clean `git_hash` and at this one with new flags off, logs identical
  values (the one compute allowed before this gate is filled). The sweep then reruns two or three
  of their seeds, and the Control row says how far their mean may lie from the archived mean
  before the comparison is void. Otherwise the control runs here. A grid: the current default is its own cell. A new code
  flag: the *Flag-reaches-the-graph* gate below.
- `Decision`: the metric and window (a key the entry point logs), the test (n < 3 per arm →
  `none — descriptive`), and the next step for each plausible outcome. A value you cannot determine
  is `UNKNOWN`, never invented.

A Design that already exists is cited, not re-derived:
- a round of a staged search → the Design written when the search was planned;
- a rerun of approved cells, or a seed extension → the original sweep's Design, run at its
  `git_hash` and on its machine or cluster, with the new seeds going to every arm it compares;
- a liveness or smoke probe, calibration, or reproduction → `Control: n/a — <reason>`;

A control over
budget → offer the largest treatment-plus-control design
that fits (fewer seeds, both arms on one packed node); never drop the control to fit.

**Calibration run.** When the config has a step-limit flag (`total_timesteps`, `num_steps`,
`max_steps`, `epochs`), run the first experiment with a low limit; none → skip it and say so. It
runs outside `launch.sh`: pin it with `CUDA_VISIBLE_DEVICES=<free GPU>` (Critical Rule 11). The one
launch covers:

- **Flag parity**: build it from the same string as the real runs, every flag present, including
  every output/checkpoint flag. Only the step limit, the seed, tracking (off) and the output
  values (a `_calib` suffix, so no real run resumes from or collides with it) differ.
- **ETA**: span ≥1 eval/checkpoint cycle and extrapolate from total elapsed. Per-step SPS
  omits the eval and checkpoint overhead and undershoots.
- **Peak VRAM**: for JAX, `nvidia-smi` shows the preallocated cap (~75 % of the card), not the
  working set; measure with `XLA_PYTHON_CLIENT_PREALLOCATE=false` (or
  `memory_stats()['peak_bytes_in_use']`), which also keeps the smoke from hogging a shared card.

**Throughput ledger (project CLAUDE.md) — read before measuring, write after.** Rows key on
machine, benchmark and settings.

```markdown
## Throughput ledger
| machine (GPU) | benchmark | settings | SPS | peak VRAM | packing | date |
|---|---|---|---|---|---|---|

Notes: <scaling trends>
```

**Changed-code smoke gate.** `git diff --name-only <git_hash of the most recent completed
logs/*/manifest.json>` (against the working tree, which is what runs) plus `git status
--porcelain`'s untracked files, intersected with model/loss/training source (no prior manifest →
changed). Changed → the calibration run is required (1–5 steps suffice; with no step-limit flag, bound it
with `timeout` and read the first logged steps): check finite loss and grad norms where logged. New method code instead gets a few-minute run that shows the loss falling, read against the baseline arm; a run that is finite but
does not learn is fixed before the sweep. Its outcome is a plan-table row: `PASS` / `NaN at step N` / `not learning: <signal>` /
`skipped (no training-code drift)`.

**Flag-reaches-the-graph gate.** When a new code flag is the swept variable, the calibration run
proves it is wired: same-seed metric streams on vs off must differ.

**Observability gate (real runs only).** With tracking ON: `uv run wandb login --verify`; invalid →
WARN on the tracking row.

**What the plan shows** (both runners). The user approves decisions, so the plan shows only: the
Design rows, one line each; what runs (cell count and axes, a sampled space's drawn tuples,
packing when more than one run per GPU, one full command per distinct task shape); time and cost
against what is left; and one line per row that is not a plain pass — a blocked, failed or unknown
gate, a dirty tree (`git_dirty`, its files), a choice or fix you made and why, a pending step, a
yes/no row. Rows that passed with nothing to decide (transport, account, partition, dry-run, disk,
tracking, responder, alerting, paths, artifacts) are named on one `Other checks pass:` line. This
overrides any step's or YAML's "show in the plan". The last line names every literal a row needs
(`override-quota`, `override-drift`) and any user input a later stage waits on. Hiding a row never
skips its gate.

<example>

```
## Experiment Plan — <name>

- Question: <the one variable under test>
- Control: <arm> in this sweep, differs only in <variable> | <arm>, differs only in <variable>: <n> archived seeds of the <date> sweep (`<sweep>`, commit <hash>), <k> rerun here, void if their mean is more than <value> from <archived mean> | n/a — <reason>
- Decision: <metric, window, test> · <outcome> → <next step>; <outcome> → <next step>
- Runs: <N> = <axes> on GPUs [list], <k> per GPU · ~<X> h
- Command (run 1): uv run python train.py ...
- <one line per row that is not a plain pass>
- Other checks pass: <names>

Proceed?
```

</example>

## Phase 3: Execute (steps 1–3 — prepare & create the manifest)

1. Log directory: `logs/{YYYY-MM-DD_HH-MM}_{experiment_name}/`.
2. Per experiment (the pass launches, never the agent):
   - a stable `id` and `swept_values`;
   - a `match_token`: a substring of the command unique among concurrent runs (an explicit run
     name or output dir if the script has one, else the swept-value flags), matched literally by
     `launch.sh`/`check.sh`;
   - the full `uv run …` `command`, without `--gpu`/`--device`;
   - its own app-output path: checkpoint dirs, eval dumps and run dirs carry the varied values or
     a run id, so concurrent runs never write to one path.
3. Write `logs/.../manifest.json`.

   **Top-level fields:**

   | Field | Notes |
   |---|---|
   | `schema_version` (1), `experiment_name`, `launched_at`, `git_hash`, `git_dirty` (+opt. `git_dirty_note`) | provenance |
   | `owner_session_id`, `owner_session_name`, `owner_pid`, `owner_proc_start`, `owner_host`, `owner_recorded_at` | written only by the claim below |
   | `base_config`, `swept_params` | fully resolved non-swept fields; the sweep axes |
   | `design` | `{question, control, decision}`, the approved Design rows verbatim (*Design gate*) |
   | `gpus` **required** | indices of the cards no process outside this sweep holds (`hpc gpus --json`, else `nvidia-smi`'s process table) |
   | `max_per_gpu` | co-location cap; the pass picks the GPU per launch |
   | `env` | launch env vars: project ones, the JAX fraction when packing |
   | `project_root` **recommended** | absolute launch cwd, so `uv` and relative paths resolve from any cwd |
   | `stall_idle_s` (default 1800) | log-frozen seconds before `STALLED`; above the slowest expected gap, first XLA compile included |
   | `stall_autokill` (default false) | the pass may kill and relaunch once a confirmed hang (`resources/crash.md`); set true at creation for any sweep that will be handed off |
   | `checkin` (block; absent or no `enabled` key = OFF in this distribution) | Opt in with `"checkin": {"enabled": true}` (a check-in is a paid model run) |
   | `parallelization`, `estimated_duration_min`, `last_iteration_at`, `experiments[]` | note; ETA; pass-updated; the entries |

   Each entry is created as `id`, `swept_values`, `batch`, `gpu: null` (the pass picks it), `log`,
   `match_token`, `command`, `status: "pending"`, `attempts: []`.

   **Ownership:** claim with `python3 <plugin>/scripts/sweep_owner.py --sweep-dir <log dir>
   --claim`; a `/rename` needs no re-claim.
