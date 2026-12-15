# Cosmic Origin Mission Spine (Active Autonomous Directive)

> **North Star:** Understand how the math behaves as we rewind the universe to $t = 0$, why the Big Bang singularity happens, and what real physics says could be "before" the Big Bang.

*Locked in by the user on December 14, 2026.*

---

## Guardrails (Non-Negotiable)
1. **Stay on the Spine:** Every autonomous run, simulation, and explanation must directly advance the current active stage below. Do **not** drift off into unrelated dark-energy parameter fitting or jargon-heavy side tangents unless explicitly tied to Stage 6.
2. **No Jargon Without a Toy:** Every stage must produce:
   - One crystal-clear, plain-English mental model (high-school physics level, zero unexplained jargon).
   - One **interactive HTML/JS or visual simulation ("toy")** built from real physics equations that the user can drag, tweak, and break themselves to *see* the math happen.
   - Real numerical verification in Python (100% honest physics, zero fabrication).
3. **Three Steering Buttons Only:** Never ask the user open-ended "where should we go next?" questions. End every briefing with just three clear options:
   - **Next** — Advance to the next stage on the Spine.
   - **Zoom In** — Explain or visualize the current stage a different way until it clicks.
   - **Side Quest** — Test a "what if?" idea, then snap right back to the Spine.
4. **Compound Progress:** At the end of each completed stage, record a 3-bullet **"What Clicked"** plain-English takeaway below so understanding compounds across sessions.

---

## The 6-Stage Linear Spine

- [x] **Stage 1 — Rewinding the Clock** *(COMPLETED 2026-12-15 — [`src/clock_rewind.py`](src/clock_rewind.py) · [`exp10`](experiments/exp10_rewinding_the_clock.py) · [Interactive Simulator](docs/toys/stage1_rewinding_clock.html))*
  - **Core Question:** How does the actual equation of cosmic expansion (the Friedmann equation) rewind time, and why does the "entire universe squeezed into a fingertip" picture break down?
  - **Deliverable:** A clean Python solver + interactive self-contained HTML simulator where the user can drag a time slider backward from today ($13.8\text{ Gyr}$) toward $t = 0$ and watch scale factor $a(t)$, density, temperature, and horizon size evolve—seeing clearly why space itself stretches rather than matter exploding into empty space.

- [x] **Stage 2 — Hitting the Singularity Wall** *(COMPLETED 2026-12-15 — [`src/singularity_wall.py`](src/singularity_wall.py) · [`exp11`](experiments/exp11_singularity_wall.py) · [Interactive Simulator](docs/toys/stage2_singularity_wall.html))*
  - **Core Question:** What exact physical quantities blow up to infinity as $t \to 0$, and why does quantum mechanics step in at the Planck wall ($t \approx 10^{-43}\text{ s}$) to say a literal zero-volume point cannot happen?
  - **Deliverable:** Interactive "Where the Math Breaks" explorer comparing General Relativity's singularity against the Planck length, Planck density, and Heisenberg uncertainty limit.

- [ ] **Stage 3 — Theory A: Hawking's "No-Boundary" (Time Without a Beginning)** *(ACTIVE — NEXT UP)*
  - **Core Question:** How does time mathematically rotate into a spatial dimension near the start (imaginary/Euclidean time), turning the beginning into a smooth "South Pole" with no edge and no "before"?
  - **Deliverable:** Interactive visual geometry explorer comparing a sharp singular cone vs. Hawking-Hartle's rounded Euclidean cap.

- [ ] **Stage 4 — Theory B: The Quantum Bounce (Loop Quantum Cosmology / Ekpyrotic)**
  - **Core Question:** How can gravity become effectively repulsive at extreme quantum density so a collapsing universe *before* ours rebounds into our Big Bang instead of crushing to zero?
  - **Deliverable:** Interactive Friedmann vs. Loop Quantum Cosmology modified-Friedmann simulator showing the bounce ($H^2 \propto \rho(1 - \rho/\rho_{\text{crit}})$) across $t < 0 \to t = 0 \to t > 0$.

- [ ] **Stage 5 — Theory C: Quantum Tunneling & Eternal Inflation**
  - **Core Question:** How can a universe emerge from a quantum vacuum state ("nothing" that isn't classical nothing) and inflate into a macroscopic cosmos with near-zero net energy?
  - **Deliverable:** Interactive quantum tunneling / slow-roll inflation sandbox showing positive matter energy vs. negative gravitational energy and quantum fluctuations.

- [ ] **Stage 6 — The Reality Check (Testing Against Real Telescope Data)**
  - **Core Question:** How do all three pre-Big-Bang models leave different observable fingerprints in the real Cosmic Microwave Background (Planck) and primordial gravitational waves ($n_s$, $r$, non-Gaussianity, large-scale anomalies)?
  - **Deliverable:** Unified side-by-side comparison arena testing Theories A, B, and C against real observational constraints in this repository.

---

## Progress & "What Clicked" Log
- **2026-12-14:** Pivoted Cosmic Engine autonomous runs onto the **Cosmic Origin Mission Spine**. Stage 1 (**Rewinding the Clock**) is queued for the next run.
- **2026-12-15 — Stage 1 Completed ([`src/clock_rewind.py`](src/clock_rewind.py) · [`exp10`](experiments/exp10_rewinding_the_clock.py) · [Interactive HTML Simulator](docs/toys/stage1_rewinding_clock.html) · [Online Lab](https://rbrossiii-lang.github.io/cosmic-engine/toys/stage1_rewinding_clock.html)):**
  - **Space stretches everywhere at once — there is no center or empty edge:** Rewinding our `46.16 Gly` observable sphere shrinks it proportionally with `a(t)` (`1 cm` fingertip at $t = 2.01\times 10^{-38}\text{ s}$; `2.81–6.81 μm` at the Planck Wall), yet `DESI2 + Planck + CC + Pantheon+` proves the whole cosmos is at least **`4,390×` larger in volume** ($95\%$ CL curvature limit, circumference `>= 30.7×` observable diameter) and breaks into **`5.70e80`** disconnected causal patches inside a fingertip.
  - **You need all 3 cosmic ingredients — cosmic age alone proves Dark Energy:** Dropping Dark Energy leaves `EdS_MatterOnly = 9.68 Gyr` and `Open_NoDE = 11.67 Gyr`, both younger than the oldest `13.5 Gyr` Milky Way stars (and even zero-CMB/zero-SN `DESI2 + 32 CC` crushes them: `\chi^2 = 26.90` vs `1600.57–2345.71`). Real multi-probe $\Lambda$CDM gives **$13.751^{+0.016}_{-0.014}\text{ Gyr}$** (`Planck18 = 13.7972 Gyr`, matching `CAMB` to **`0.0023%`**!).
  - **The "speed" paradox ($da/dt$ vs. $H$):** Today's fractional stretch rate `H_0 = 67.36` looks calm, yet because Dark Energy overcame Matter's braking at `z_acc = 0.624` (`0.663` in real data, `t ~ 7.7 Gyr`), actual expansion speed $\dot{a} = da/dt$ bottomed out and is now **speeding back up** — while rewinding past `T_QCD` (`156 MeV`) requires tracking $g_*(T) = 3.38 \to 106.75$ or textbook constant-$g_*$ overpredicts temperature by **`3.004×`**!
- **2026-12-15 — Stage 2 Completed ([`src/singularity_wall.py`](src/singularity_wall.py) · [`exp11`](experiments/exp11_singularity_wall.py) · [Interactive HTML Simulator](docs/toys/stage2_singularity_wall.html) · [Online Lab](https://rbrossiii-lang.github.io/cosmic-engine/toys/stage2_singularity_wall.html)):**
  - **Tidal spacetime curvature ($K \propto t^{-4}$) blows up even when Ricci trace nearly cancels:** Using `SymPy` from-scratch tensor algebra (`0` residual), pure radiation makes the Ricci trace $R \approx 0$ (except $e^\pm$ and QCD mass-threshold bumps), yet full tidal **Kretschmann curvature** $K$ shoots up `243` orders of magnitude to $K_{\rm P}$ at $t = 5.97\times 10^{-44}\text{ s}$ — shredding spacecraft tides at $66\text{ ms}$, atoms at $1.8\times 10^{-14}\text{ s}$, protons at $5.9\times 10^{-24}\text{ s}$, and spacetime cells at $2.7\times 10^{-44}\text{ s}$, while Raychaudhuri focusing ($1+3w > 0$) guarantees Hawking's crash.
  - **Quantum mechanics forbids a zero-volume point via a head-on Heisenberg collision:** As gravity shrinks the cosmic horizon $R_H = c/H$, quantum fuzziness $\lambda_C(M_H) = \hbar/(M_H c)$ grows in the opposite direction until they collide at $t = 3.81\times 10^{-44}\text{ s}$ ($R_H = \sqrt{2}\,\ell_{\rm P}$, only `9.06` holographic bits left, hitting `1.0` bit at $1.27\times 10^{-44}\text{ s}$). Dialing $\hbar \to 0$ erases the wall and restores the GR singularity, while `106.75` Standard-Model species lower the Dvali cutoff $10.3\times$ earlier to $t = 6.17\times 10^{-43}\text{ s}$!
  - **Real B-mode telescope data block the radiation crash 20 decades early — and closed geometry can't bounce:** Real `BK18 + Planck + ACT + SPT + DESI DR2` bounds ($r_{95} < 0.0349$) cap any pure thermal Big Bang at $H \le 4.63\times 10^{13}\text{ GeV}$ ($t_{\rm shield} \ge 7.11\times 10^{-39}\text{ s}$, `2.0e20×` lower curvature $K$ than the Planck Wall!), while `DESI2 + Planck`'s $95\%$ CL closed curvature limit ($\Omega_k \ge -0.0010$) falls short of a classical bounce by **`63.3` orders of magnitude** — proving Stage 3–5 pre-Bang physics is mandatory!
