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
  - **Spacetime curvature & tidal gravity really blow up — it's NOT a coordinate trick:** While the Ricci scalar $R$ drops toward zero in pure massless radiation, the true 4D Kretschmann curvature $K \propto t^{-4}$ shoots to $\ell_P^{-4}$ at $t = 5.97\times 10^{-44}\text{ s}$, bending spacetime tighter than a proton by $3.10\times 10^{-24}\text{ s}$ and ripping apart 1 m objects (`0.050 s`), chemical bonds (`1.66e-15 s`), and protons (`1.48e-23 s`) — whereas an empty Milne universe ($a \to 0, \rho = 0$) keeps $K \equiv 0$.
  - **Why nature forbids a zero-volume point (The Microscope Black-Hole Trap):** Zooming to $\Delta x \to 0$ requires higher probe energy $E \propto 1/\Delta x$, which swells a Schwarzschild event horizon $R_s \propto E$ until they collide at **`2 l_P = 3.23e-35 m`** ($E_* = E_P/2$). Right in the Planck Twilight Zone ($1.57\times 10^{-45}$ to $5.97\times 10^{-44}\text{ s}$), horizon quantum noise reaches **100%** ($3.81\times 10^{-44}\text{ s}$) and the entire causal Hubble patch shrinks to **`1.95` photons** at $t_P$!
  - **Real data brackets the wall — and lumpiness/extra particles can't stop it:** `BICEP/Keck BK18 + Planck + DESI2` (`r < 0.0352–0.0367`) caps smooth inflation `10^12x` below Planck density (`1.7–1.8e-12 rho_P`), while `BBN` (`> 2.2e10 kg/m^3`) and `LHC` (`8.9e36 kg/m^3`) lock the lower floor. Neither doubling particle species (`MSSM` shifts $\rho=\rho_P$ by `+0.0006%`), cosmic rotation (`omega/H -> 7.4e-38`), nor lumpy Bianchi-I shear (`a^-6` crashes *earlier* at `R_obs = 15–70 m`!) stops the Raychaudhuri theorem — forcing us into Stages 3, 4, and 5!
