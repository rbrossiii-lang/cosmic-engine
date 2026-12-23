# Honest Quantum Physics, Isolated-Context SMEs & Safdi Anti-Drift Gate

1. **100% Real Quantum & Nuclear Physics — "Domain Experts Propose; Only Schrödinger Decides":**
   - Every atomic orbital, molecular geometry, hydration energy, and reaction hilltop on **The Quantum Protocell Ladder** (`MISSION_SPINE.md`) must be computed by executing real Python code (`/home/antigravity/.venv-cosmo/bin/python`) using `PySCF`, `ASE`, `PRyMordial`, and `pynucastro`.
   - Domain SMEs (`.agents/experts/*.md`, including `minimal_cell_biophysicist` and `prebiotic_tar_chemist`) may propose physical constraints and compact candidate structures, **but zero biological facts, enzyme assumptions, empirical rate tables, or toy `A + B -> 2A` kinetics are ever accepted on authority**.
   - Verify stable molecules have `0` imaginary vibrational frequencies (`symmetry=False`, true quantum valleys) and transition states have `1` imaginary vibrational frequency (`< -50i cm^-1`, true quantum hilltops), conserving all atoms and charges.
2. **Safdi Pre-Locked Benchmarks & Blind Unasked-Assumption Audit:**
   - Lock falsifiable benchmark targets in `state/locked_rubric.json` *before* writing solver code (`cycle_graph.py` enforces SHA-256 immutability across sprints), cross-checking `DFT` against analytical limits, NIST references, or independent `MP2`/`CCSD(T)` wavefunctions.
   - Always spawn `[SME-5] safdi_blind_auditor` in a **fresh `self` subagent context that did NOT write the solver** to audit signs, units, Eyring clock-time math, tar side-hills, portable paths (zero hardcoded `/home/...` in `src/`), and **unasked environment assumptions** outside the Default Ambient Water Box (`298.15 K`, `1 atm`, `eps = 78.4`, `<= 1 M` feedstock, `pH 4..10`, `symmetry=False`).
3. **Mandatory Executable Gatekeeper (`scripts/spine_guard.py`):**
   - Before committing or replying on any scheduled run, `scripts/spine_guard.py check-drift`, `scripts/spine_guard.py self-test`, and `scripts/spine_guard.py check-briefing state/latest_briefing.md` must exit with code `0`.
