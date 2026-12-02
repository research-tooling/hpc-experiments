"""Defaults a distribution of the runner stack may set differently. Stdlib only, imports nothing.

CHECKIN_ENABLED is whether a sweep with no `checkin` block, or a block without an `enabled` key, has
headless check-ins ON. Everything that decides that reads this one value: `common.DEFAULT_CHECKIN_LIMITS`
(the wrapper's merge), `registry.checkin_block_enabled` (the hooks, the survey and both backends'
limits) and `rx.py register` on a SLURM mirror. A sweep's explicit `enabled` always wins over it.
"""

# A headless check-in starts a model run (`claude -p`), which costs money, so in this distribution check-ins
# are opt-in per sweep: `rx.py checkin --enable --sweep-dir <dir>` on either runner.
CHECKIN_ENABLED = False
