# Run-Experiments — Report (Phase 4)

## Template

`<log_dir>/report.md` is the report. A session with no skeleton writes the same shape.

```
# Experiment Report — <sweep name>

<!-- SLOT: headline — what this sweep set out to test (the manifest's `design.question`, else its name and swept axes), how it ended, and which runs ended escalated or failed and what each still needs -->

## Results
| # | Config | Status | Runtime | GPU | Last step |
|---|--------|--------|---------|-----|-----------|
| exp_001 | uv run python train.py --env cartpole … | completed | 23 | 0 | 100000 |

(Metric *values* are intentionally not in the manifest — read them from the run logs under `<log_dir>`.)

## Log References
<!-- SLOT: log references — completed runs by path; escalated/failed runs with the 20-line tail -->

## Fixes Applied
(from `fix_log.json`)
- exp_002: oom -> max_per_gpu 3 -> 2 (tier 1, by user)

## Escalations
<!-- SLOT: escalations — one paragraph per escalated/failed entry: symptom, diagnosis, what is left to try -->

## Timing
<!-- SLOT: timing — average runtime of the successful runs, total wall time, GPUs used -->

---
Provenance: <n> completed, <n> failed/escalated, <n> recorded fixes.
Git <hash> · skeleton written by rx.py at <timestamp>.
```

A headless check-in fills the SLOT lines and nothing else. A report with no SLOT line left is finished: point at it, never regenerate it; only a fix that re-runs entries moves it aside (`crash.md`, *Applying the fix*).

If wandb was enabled, take the run URL from the log (`grep -a -m1 -o 'https://wandb.ai/\S*'
<log>`, permitted at a check-in on any entry's log); not found → "wandb URL not in the log", never
a reconstructed one.

**Fill rule — every slot, one source.** Write a slot from the manifest, `fix_log.json`, a
`diagnosis_<id>.md`, or the one log read this file names (the tail you already have, or the wandb
grep), and from nothing else. No source → say so: "not recorded" for a missing value, "escalated
by the pass, not yet diagnosed" for an escalated entry with no diagnosis, and the log path plus
"tail not read in this check-in" for an escalated/failed entry a headless check-in was not handed.
Never estimate a number, and never infer a cause from the flag's coarse `reason=` hint: this file
is the sweep's permanent record, and a plausible cause in it reads as a finding.

## Close-out (both runners)

- Refresh the project CLAUDE.md throughput-ledger rows from observed runtimes (effective SPS =
  steps ÷ elapsed, which includes the eval overhead calibration misses; format: `setup.md`
  *Throughput ledger*). Only completed runs get a row; no recorded step count → skip that run's
  row and say so. A column nothing records (peak VRAM, packing) reads "not recorded", never an
  estimate.
- Never delete the log dir, nor on a cluster the mirror or the remote log dir: it is the sweep's
  permanent provenance.
