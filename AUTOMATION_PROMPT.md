# Autonomous Marathon & Weekly HR Schedule (Mission Spine II)

> **Single Source of Truth:** All operational laws live in [`AGENTS.md`](./AGENTS.md), [`.agents/skills/cosmic-research-loop/SKILL.md`](./.agents/skills/cosmic-research-loop/SKILL.md), and [`.agents/experts/PANEL_PROTOCOL.md`](./.agents/experts/PANEL_PROTOCOL.md). This file summarizes the exact active cron schedule so there are zero conflicting rule copies.

## Active Schedule (`America/New_York`)

| Schedule | Mode | Trigger Purpose |
| :--- | :--- | :--- |
| **Daily `9:00 AM` & `5:00 PM ET`** (`0 9 * * *`, `0 17 * * *`) | **Marathon + User Progress Brief** | Run a 55–75 min, 4+ sprint 4-core `PySCF`/`ASE` marathon via `cycle_graph.py` + disjoint-file-locked SMEs (`quantum_chemist`, `water_kinetics_physicist`, `prebiotic_tar_chemist`, `minimal_cell_biophysicist`, `safdi_blind_auditor`), dispatch `[SME-6] research_visuals_reporter` for the 4-part newcomer-first inline brief + `docs/report/index.html` mirror, and land directly on `main` via `bash scripts/push_and_verify.sh`. |
| **Daily `1:00 AM`, `5:00 AM`, `1:00 PM`, `9:00 PM ET`** (`0 1,5,13,21 * * *`) | **Silent Lab-Only Marathon** | Run the identical 55–75 min, 4+ sprint 4-core marathon with disjoint sprint plans & blind auditor gates, update `state/protocell_state.json`, `LAB_LOG.md`, `MISSION_SPINE.md`, `state/latest_briefing.md`, and land on `main` via `bash scripts/push_and_verify.sh`. Skip `[SME-6]` and post only a 1-line silent checkpoint. |
| **Weekly Sunday `7:00 PM ET`** (`0 19 * * 0`) | **RSI-Light HR & Rule Janitor Pass (`[SME-7]`)** | Read-and-tune pass by [`lab_hr_improver.md`](./.agents/experts/lab_hr_improver.md): audits the week's `expert_board/*safdi_blind_auditor*.json` bugs, compiles recurring failure modes into surgical 1-line SME card rules, prunes stale/conflicting instructions, checks `src/quantum_core.py` consolidation candidates, verifies via `bash scripts/push_and_verify.sh`, and logs a 5-line weekly health receipt to `LAB_LOG.md` (never alters Mission Spine II's scientific goal). |

## Mandatory Executable Gates (Every Run)

```bash
/home/antigravity/.venv-cosmo/bin/python .agents/skills/cosmic-research-loop/scripts/cycle_graph.py status
/home/antigravity/.venv-cosmo/bin/python .agents/skills/cosmic-research-loop/scripts/cycle_graph.py check-plan
/home/antigravity/.venv-cosmo/bin/python scripts/spine_guard.py check-drift
/home/antigravity/.venv-cosmo/bin/python scripts/spine_guard.py self-test
/home/antigravity/.venv-cosmo/bin/python scripts/spine_guard.py check-briefing state/latest_briefing.md
bash scripts/push_and_verify.sh
```
