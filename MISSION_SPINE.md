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

- [x] **Stage 2 — Hitting the Singularity Wall** *(COMPLETED 2026-12-16 — [`src/singularity_wall.py`](src/singularity_wall.py) · [`exp11`](experiments/exp11_singularity_wall.py) · [Interactive Simulator](docs/toys/stage2_singularity_wall.html) · [Live App](https://rbrossiii-lang.github.io/cosmic-engine/toys/stage2_singularity_wall.html))*
  - **Core Question:** What exact physical quantities blow up to infinity as $t \to 0$, and why does quantum mechanics step in at the Planck wall ($t \approx 10^{-43}\text{ s}$) to say a literal zero-volume point cannot happen?
  - **Deliverable:** Interactive "Where the Math Breaks" explorer comparing General Relativity's singularity against the Planck length, Planck density, and Heisenberg uncertainty limit.

- [x] **Stage 3 — Theory A: Hawking's "No-Boundary" (Time Without a Beginning)** *(COMPLETED 2026-12-17 — [`src/no_boundary.py`](src/no_boundary.py) · [`exp12`](experiments/exp12_hawking_no_boundary.py) · [Interactive Simulator](docs/toys/stage3_no_boundary.html) · [Live App](https://rbrossiii-lang.github.io/cosmic-engine/toys/stage3_no_boundary.html))*
  - **Core Question:** How does time mathematically rotate into a spatial dimension near the start (imaginary/Euclidean time), turning the beginning into a smooth "South Pole" with no edge and no "before"?
  - **Deliverable:** Interactive visual geometry explorer comparing a sharp singular cone vs. Hawking-Hartle's rounded Euclidean cap.

- [x] **Stage 4 — Theory B: The Quantum Bounce (Loop Quantum Cosmology / Ekpyrotic)** *(COMPLETED 2026-12-18 — [`src/quantum_bounce.py`](src/quantum_bounce.py) · [`exp13`](experiments/exp13_quantum_bounce.py) · [Interactive Simulator](docs/toys/stage4_quantum_bounce.html) · [Live App](https://rbrossiii-lang.github.io/cosmic-engine/toys/stage4_quantum_bounce.html))*
  - **Core Question:** How can gravity become effectively repulsive at extreme quantum density so a collapsing universe *before* ours rebounds into our Big Bang instead of crushing to zero?
  - **Deliverable:** Interactive Friedmann vs. Loop Quantum Cosmology modified-Friedmann simulator showing the bounce ($H^2 \propto \rho(1 - \rho/\rho_{\text{crit}})$) across $t < 0 \to t = 0 \to t > 0$.

- [ ] **Stage 5 — Theory C: Quantum Tunneling & Eternal Inflation** *(ACTIVE — NEXT UP)*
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
- **2026-12-16 — Stage 2 Completed ([`src/singularity_wall.py`](src/singularity_wall.py) · [`exp11`](experiments/exp11_singularity_wall.py) · [Interactive HTML Simulator](docs/toys/stage2_singularity_wall.html) · [Online Lab](https://rbrossiii-lang.github.io/cosmic-engine/toys/stage2_singularity_wall.html)):**
  - **$R = 0$ is a mirage, while tidal curvature $K$ explodes $5.73 \times 10^{245}\times$:** Pure radiation makes Ricci scalar $R \approx 0$ (`R^2/K = 2.89e-57`), yet brute-force 4D Christoffel-Riemann tensors (`9.56e-8` precision) prove true coordinate-independent tidal curvature $K$ explodes from `4.31e-104` to `2.47e+142 m^-4` (ripping protons at `2.43e72 m/s^2`), while flat Milne (`a = t`) gives `K = 0` (`8.31e-15`), separating coordinate illusions from real singularities.
  - **Lumpiness makes the Big Bang crunch *worse*, not better (`0` bounces):** Even though Dark Energy repels today (`z < 0.668` in `DESI2+Planck+CC+PP`), earlier radiation (`P = rho c^2/3`) doubles gravity's pull, and any primordial shear (`sigma^2 ~ a^-6`) accelerates collapse (`0.20` cuts `t_sing` by `-4.04 Gyr`; BBN-safe `1e-22` triggers `Weyl^2 = 1.16e139 m^-4` at `t_Planck`).
  - **Four quantum walls collide *before* $\rho_{\rm Planck}$ — unless `BK18` inflation stops you first:** The causal horizon shrinks below one photon wave (`4.62e-43 s`, `8.58 t_P`) **50× earlier** than Planck density (`9.31e-45 s`, only `0.375` holographic bits), bracketed by Action (`3.81e-44 s`) and Heisenberg-BH self-trapping (`2.29e-44 s` at $\sqrt{2}\,\ell_P$). Real `SPA+BK18+DESI2` bounds (`r < 0.0349`) cap hot thermal plasma at `1.74e-12 rho_Planck` (`t_re >= 7.06e-39 s`), yet the **BGV Theorem** (`<= 7.391` e-folds along Earth's CMB motion) proves inflation still hit a past origin boundary!
- **2026-12-17 — Stage 3 Completed ([`src/no_boundary.py`](src/no_boundary.py) · [`exp12`](experiments/exp12_hawking_no_boundary.py) · [Interactive HTML Simulator](docs/toys/stage3_no_boundary.html) · [Online Lab](https://rbrossiii-lang.github.io/cosmic-engine/toys/stage3_no_boundary.html)):**
  - **"Before the Big Bang" is like "South of the South Pole":** Rotating time into imaginary/Euclidean space ($t \to -i\tau$) bends the sharp Big Bang needle cone into a rounded 4-sphere bowl (`a(tau) = sin(H tau)/H`, turning smoothly 90° at the equator `a = 1/H` into real cosmic inflation). Our 4D Riemann audit (`2.54e-6` precision) proves **only** exact slope `da/dtau|_0 = 1.000` keeps tidal curvature finite (`K = 24 H^4`), whereas even a `1%` cone pinch (`0.99`) spikes curvature **`94.3×`** (`1,761,566×` at `0.50`).
  - **Tunneling across nothing flips signs — favoring calm plateaus (too calm!):** Exact `DOP853` Wheeler–DeWitt solutions across the forbidden barrier `0 < H*a < 1` match WKB to `3.8e-16` and confirm Hartle–Hawking scales as `exp(+S_dS)` (`10^+10.77` at `sigma=14`) vs. Vilenkin's `exp(-S_dS)` (`10^-13.53`). Normalized to real `SPA+BK18+DESI2` CMB data, `Starobinsky_R2` yields `S_dS = 2.115e12` (`r = 0.00355`) and `SYM0_Arctan2` yields `6.998e11` (`r = 0.01073`), **but** raw `exp(+S_dS)` suffers the Short-Inflation Paradox (`N -> 0`, violating `exp10`'s `DESI2` flatness requirement `N >= 63.85` e-folds unless conditioned by cosmic volume or observers).
  - **Complex fuzz turns classical — while Hawking regularity stops quantum-ripple chaos:** Solving the coupled complex ODEs (`Im(b)/|b| <= 4.85e-16`, `Friedmann err <= 7.79e-12`) turns tiny South-Pole imaginary fuzz (`chi0 = -0.0110`) into our real universe. In the 2017–2024 Picard–Lefschetz debate (`Cauchy diff = 1.47e-13`), naive Dirichlet contours pick `N_++` and unleash runaway gravitational-wave ripples (`+1.00` to `+11.93` at `ell=2..16`), whereas Hawking's smooth South Pole condition selects `N_+-` and locks in the calm Bunch–Davies vacuum (`-1.00` to `-11.93`).
- **2026-12-18 — Stage 4 Completed ([`src/quantum_bounce.py`](src/quantum_bounce.py) · [`exp13`](experiments/exp13_quantum_bounce.py) · [Interactive HTML Simulator](docs/toys/stage4_quantum_bounce.html) · [Online Lab](https://rbrossiii-lang.github.io/cosmic-engine/toys/stage4_quantum_bounce.html)):**
  - **Discrete space turns gravity into a trampoline at `0.409 rho_Planck`:** When Loop Quantum Cosmology discretizes area (`Delta = 5.17 l_P^2` for `gamma = 0.23753`), the Friedmann equation gains `(1 - rho/rho_crit)`, turning gravity **repulsive** above `0.40 rho_crit` and triggering **super-inflation** (`H' > 0`) above `0.50 rho_crit`. Our 4D Riemann audit (`2.92e-7` err, ODE `2.13e-12`) confirms tidal curvature peaks safely at `1,269 l_P^-4` (`1.86e142 m^-4`) instead of crashing to infinity!
  - **Two opposite cures for cosmic lumpiness (`Bianchi-I LQC` vs. `Ekpyrotic w >> 1`):** Exact 3-axis Bianchi-I LQC ODEs (`H_constr <= 7.4e-11`) prove even `50×` shear domination bounces cleanly with finite Weyl curvature (`146.7 l_P^-4`), swapping Kasner exponents asynchronously across `t = 0` while cutting peak matter density `56.8×` (`1.000 -> 0.0176 rho_crit`). Meanwhile, Ekpyrotic ultra-slow contraction (`w = 11` for `c_ek = 6`) crushes anisotropic shear by `10^-100` before the bounce—whereas ordinary radiation/matter collapse hits `1.000` BKL chaos!
  - **Real telescope fingerprints & the pre-bounce black-hole guillotine:** Exact Mukhanov–Sasaki bounce modes (`Wronskian 5.7e-10`) leave `k < k_B` ripples landing right inside Planck's low-$\ell$ window ($\ell = 7.5\text{–}33.6$) when `Starobinsky_R2` inflates for `N_inf = 67.5–69.0` e-folds (solving Stage 3's `N -> 0` paradox for `+vel phi_B >= -4`, though Bonga–Gupt `-vel` fails below `+16`), while single-field Ekpyrotic fails `SPA+BK18+DESI2` at `n_s = 3.11` without a 2nd field—and without pre-bounce smoothing, one `3 M_sun` black hole (`8.86 km`) would swallow our entire `8.08 μm` bounce sky `1.10e9×` over!

