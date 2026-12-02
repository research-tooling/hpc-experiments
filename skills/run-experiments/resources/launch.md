# Run-Experiments — Resuming a sweep

## Phase 0: Resume check

When the argument is an existing `logs/.../` directory with a `manifest.json`, or the user resumes an existing run:

1. Read the manifest.
2. It doesn't parse → the repair `rx.py status --sweep-dir <log dir>` names; never fall back to rediscovery or a new manifest.
3. Every experiment terminal → an entry still `escalated` with a `diagnosis_<id>.md` goes to `SKILL.md` *Check-in workflow* (its step 5); else read `report.md`, write the report, close out, stop.
4. **Whose sweep:** `python3 <plugin>/scripts/rx.py owner --sweep-dir <log dir>`. `foreign` → report what the manifest shows (no triage, no claim) and ask the user whether to take it over (`sweep_owner.py --sweep-dir <log dir> --takeover`). `claim` → `python3 <plugin>/scripts/sweep_owner.py --sweep-dir <log dir> --claim`. `own` → carry on.
5. **Whose clock:** a `state.json` in the log dir means a supervisor has run → `SKILL.md` *Check-in workflow*. No `state.json` → no supervisor was ever started: `SKILL.md` *Hand off* starts it, with no rediscovery, no replan and no new manifest.
