# Cosmic Origins Curriculum: From High-School Physics to Existential Cosmology

A **100% free, video-first self-study curriculum** designed for someone with a high-school physics background who wants to understand reality from the smallest quantum ripples to the origin, structure, and ultimate fate of the entire cosmos — and actively steer our `cosmic-engine` research lab.

> 📱 **Interactive Mobile & iPad App:** Open **[rbrossiii-lang.github.io/cosmic-engine](https://rbrossiii-lang.github.io/cosmic-engine/)** on your phone or iPad to watch embedded episodes, track completion & study streaks, take local notes, search the glossary, and view live lab charts (*Share → Add to Home Screen* installs it as a standalone app).

---

## How to Use This Curriculum ("The Dual-Track Couch Method")

1. **Never let dry math block awe:** Watch the visual intuition videos first so you *see* what spacetime, quantum fields, and cosmic expansion are actually doing in your head.
2. **Learn math just in time:** You do **not** need a 4-year physics degree before tackling origin questions. Pick up the visual calculus, linear algebra, and Bayesian thinking right alongside the cosmology.
3. **Use `cosmic-engine` as your 1-on-1 Socratic lab:** Every stage below ties directly into real telescope data and Python experiments inside this repo. Whenever a video sparks a question, bring it back to chat ("I just watched Alan Guth talk about cosmic inflation — how do we actually measure that in Planck CMB data?").
4. **Suggested sustainable rhythm (~3–4 hours/week):**
   - **2–3 hours/week:** Watch 1–2 videos or lecture modules at your own pace.
   - **30–60 min/week:** Open the matching plots in `results/`, read the matching sections of `LEARNING_GUIDE.md` & `LAB_LOG.md`, and check off boxes below as you go.

---

## Stage 1: The Cosmic Map & Existential Big Picture (~2–3 Weeks)
*Build the complete 13.8-billion-year story in your head before touching any heavy equations.*

- [ ] **Existential Kickoff Lecture (1 hr):** Sean Carroll at The Royal Institution — [From the Big Bang to the Meaning of Life](https://www.youtube.com/watch?v=2JsKwyRFiYY)  
  *Why watch:* Connects the Big Bang, low-entropy origins, arrow of time, emergence of complexity, life, consciousness, and human meaning in one sweep.
- [ ] **Visual Astronomy Foundation:** Phil Plait — [Crash Course Astronomy (Full Playlist)](https://www.youtube.com/playlist?list=PL8dPuuaLjXtPAJr1ysd5yGIyiSFuh0mIL)  
  *14-Episode Cosmic Origins Fast-Track (~10 mins each):*
  - [ ] `#24 Light` (how every telescope decodes the universe from photons)
  - [ ] `#25 Distances` (how astronomers measure across billions of light-years)
  - [ ] `#26 Stars` (how gravity + fusion forge the elements we're made of)
  - [ ] `#30 White Dwarfs` (where Type Ia Supernovae — our Pantheon+ & DES cosmic mile-markers — come from!)
  - [ ] `#31 High-Mass Stars` & `#32 Neutron Stars`
  - [ ] `#33 Black Holes` (stellar collapse & event horizons)
  - [ ] `#38 Galaxies, Part 1` & `#39 Galaxies, Part 2` (the cosmic web)
  - [ ] `#41 Dark Matter` (the invisible gravitational scaffolding of galaxies)
  - [ ] `#42 The Big Bang, Cosmology Part 1`
  - [ ] `#43 Dark Energy & Cosmology, Part 2`
  - [ ] `#44 A Brief History of the Universe`
  - [ ] `#46 Everything, The Universe... And Life`
- [ ] **`cosmic-engine` Lab Tie-In:** Read Sections 1–5 of [`LEARNING_GUIDE.md`](LEARNING_GUIDE.md) and inspect Cycle 1's dark-energy evolution curve in `results/exp02_multiprobe_arena/fig2_wz_evolution.png`.

---

## Stage 2: Visual Math Superpowers — Seeing What Equations Mean (~3–4 Weeks)
*Stop memorizing formulas. Learn to see calculus, matrices, and probability as moving geometry.*

- [ ] **Visual Calculus (Rates of Expansion & Cosmic Distances):** 3Blue1Brown — [Essence of Calculus Playlist](https://www.youtube.com/playlist?list=PLZHQObOWTQDMsr9K-rj53DwVRMYO3t5Yr)  
  - [ ] Focus on **Chapters 1, 2, 3, 7, and 8** (~2 hours total) to grasp slopes (how fast space is stretching: $H(z)$) and area-under-the-curve integration (how far light traveled to reach our telescopes).
  - [ ] Bonus bridge to physics laws: 3Blue1Brown — [Differential Equations, a Tourist's Guide](https://www.youtube.com/watch?v=p_di4Zn4wz4).
- [ ] **Visual Linear Algebra (Vectors, Spaces & Error Matrices):** 3Blue1Brown — [Essence of Linear Algebra Playlist](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab)  
  - [ ] Focus on **Chapters 1–4 and 14** (~1.5 hours total) to see what vectors, spaces, and covariance matrices actually do.
- [ ] **Bayesian Thinking (How Science Weighs Competing Universe Theories):**
  - [ ] 3Blue1Brown — [Bayes' Theorem, the Geometry of Changing Beliefs](https://www.youtube.com/watch?v=HZGCoVF3YvM) (21 mins)
  - [ ] StatQuest (Josh Starmer) — [Probability is NOT Likelihood](https://www.youtube.com/watch?v=pYxNSUDSFH4) (5 mins)
  - [ ] StatQuest (Josh Starmer) — [Maximum Likelihood, Clearly Explained!](https://www.youtube.com/watch?v=XepXtl9YKwc) (5 mins)
- [ ] **`cosmic-engine` Lab Tie-In:** Look at `comoving_distance_grid` in [`src/cosmology.py`](src/cosmology.py) (literally adding up tiny area slices under $1/E(z)$!) and read Section 7 of [`LEARNING_GUIDE.md`](LEARNING_GUIDE.md) on Bayesian Evidence ($\ln Z$) & Occam's Razor.

---

## Stage 3: Spacetime, Einstein's Gravity & Black Holes (~3–4 Weeks)
*Upgrade from high-school "gravity pulls downward" to warped 4D spacetime, black holes, and ripples in reality.*

- [ ] **Visual Intuition Breakthroughs:**
  - [ ] Veritasium — [Why Gravity is NOT a Force](https://www.youtube.com/watch?v=XRr1kaXKBsU) (18 mins)
  - [ ] ScienceClic English — [A New Way to Visualize General Relativity](https://www.youtube.com/watch?v=wrwgIjBUYVc) (15 mins)
- [ ] **Structured Free Interactive Video Courses (High-School Algebra Only!):**
  - [ ] Brian Greene (World Science U) — [Space, Time, and Einstein](https://worldscienceu.com/courses/space-time-and-einstein-brian-greene/) (conceptual ride through relativity and $E = mc^2$)
  - [ ] Brian Greene (World Science U) — [Special Relativity](https://worldscienceu.com/courses/special-relativity-world-science-u/) (visual + algebra-only math track)
- [ ] **Frontier Deep Dive:**
  - [ ] PBS Space Time — [Curated Cosmology, General Relativity & Black Hole Playlists](https://www.pbsspacetime.com/playlists)
  - [ ] PBS Space Time — [What If Black Holes ARE Dark Energy?](https://www.youtube.com/watch?v=EGe5qvIzjTY) *(the exact hypothesis our lab tested against 259 LIGO colliding black holes in Cycle 3!)*
- [ ] **`cosmic-engine` Lab Tie-In:** Explore Cycle 3's black-hole–dark-energy showdown in [`src/ccbh.py`](src/ccbh.py), [`src/gwtc_ccbh.py`](src/gwtc_ccbh.py), and `results/exp04_ccbh_and_gwtc_multimessenger/`.

---

## Stage 4: The Micro-to-Macro Bridge — Quantum Fields to Cosmic Structure (~4–5 Weeks)
*Connect the ultra-small quantum world to the largest structures in the universe.*

- [ ] **The Single Best 1-Hour Physics Lecture Ever Filmed:**  
  - [ ] David Tong at The Royal Institution — [Quantum Fields: The Real Building Blocks of the Universe](https://www.youtube.com/watch?v=zNVQfWC_evg) *(why particles aren't fundamental — reality is vibrating quantum fields filling all of space)*
- [ ] **Real Equations Without the Intimidation:** Sean Carroll — [The Biggest Ideas in the Universe (24-Part Video Series)](https://www.youtube.com/playlist?list=PLrxfgDEc2NxZJcWcrxH3jyjUUrJlnoyzX) (also indexed cleanly with Q&As at [preposterousuniverse.com/biggestideas/videos](https://preposterousuniverse.com/biggestideas/videos/))  
  *Recommended core existential episodes:*
  - [ ] `#6 Spacetime`
  - [ ] `#7 Quantum Mechanics`
  - [ ] `#8 Entanglement`
  - [ ] `#9 Fields`
  - [ ] `#12 Scale`
  - [ ] `#16 Gravity`
  - [ ] `#20 Entropy & Information`
  - [ ] `#21 Emergence`
  - [ ] `#22 Cosmology`
  - [ ] `#23 Criticality & Complexity`
- [ ] **`cosmic-engine` Lab Tie-In:** Connects directly to **Phase 6** of [`ROADMAP.md`](ROADMAP.md) (testing how microscopic quantum vacuum fluctuations during inflation stretched into the cosmic web of galaxies).

---

## Stage 5: MIT's Legendary Creation Course — Mastering the Early Universe (~6–8 Weeks, Self-Paced)
*Go straight to the creator of Cosmic Inflation and learn the exact physics of how our universe began.*

- [ ] **Full MIT Video Course:** Alan Guth (originator of Cosmic Inflation) — [MIT 8.286: The Early Universe (MIT OpenCourseWare)](https://ocw.mit.edu/courses/8-286-the-early-universe-fall-2013/)  
  - [ ] Start right now with [Lecture 1 on YouTube: Inflationary Cosmology — Is Our Universe Part of a Multiverse?](https://www.youtube.com/watch?v=ANCN7vr9FVk)  
  *Why this course is gold:* Taught specifically for students with just basic calculus; builds the exact Friedmann expansion equations, Big Bang Nucleosynthesis, Cosmic Microwave Background, Dark Energy, and Cosmic Inflation / Multiverse physics from first principles.
- [ ] **Optional Stanford Companion:** Leonard Susskind — [The Theoretical Minimum: Cosmology](https://theoreticalminimum.com/courses/cosmology/2013/winter) (for deeper theoretical intuition on horizons, inflation, and black hole cosmology).
- [ ] **`cosmic-engine` Lab Tie-In:** You'll be able to derive `E_flat_w0wa(z)` in [`src/cosmology.py`](src/cosmology.py) by hand and directly design experiments for **Phases 6 & 7**.

---

## Stage 6: Existential Physics — Time, Entropy, Fine-Tuning, Life & Fate (Ongoing Frontier)
*Attack the biggest "why are we here?" questions at the intersection of cosmology, thermodynamics, complexity, and biology.*

- [ ] **Why Time Flows & Why Life Exists at All:**  
  - [ ] Veritasium — [The Most Misunderstood Concept in Physics (Entropy)](https://www.youtube.com/watch?v=DxL2HoqLbyA) *(how the Big Bang's improbably low-entropy starting state creates the arrow of time and powers life)*
- [ ] **Quantum Gravity & Relational Reality:**  
  - [ ] Carlo Rovelli at The Royal Institution — [The Universe Isn't Made of "Things"](https://www.youtube.com/watch?v=NnAt8omBUSY)
- [ ] **From Physics to Biology, Complexity & Mind:**  
  - [ ] Sean Carroll, Sara Imari Walker, Nick Lane & colleagues at The Royal Institution — [The Black Hole at the Heart of Biology](https://www.youtube.com/watch?v=Ci0ph4--8CQ)
  - [ ] [World Science U Masterclasses](https://worldscienceu.com/courses/) — Explore Andrei Linde's *Universe or Multiverse?* and Sara Walker's origin-of-life talks
- [ ] **Ultimate Fate of Everything:**  
  - [ ] Katie Mack at The Royal Institution — [How the Universe Ends](https://www.youtube.com/watch?v=HF0SRWdnMb0)
- [x] **`cosmic-engine` Lab Tie-In (Horizon II Finale — Phase 8 ✅):** Executed in [`src/habitability.py`](src/habitability.py), [`experiments/exp08_counterfactual_habitability.py`](experiments/exp08_counterfactual_habitability.py), and [`results/exp08_counterfactual_habitability/`](results/exp08_counterfactual_habitability/) (plain-English guide in [`LEARNING_GUIDE.md`](LEARNING_GUIDE.md) Sections 26–29 — uniting all 6 engines to map Weinberg's anthropic bound, the 2,025-universe $(\Lambda, Q_{\rm prim})$ Habitable Island, self-regulated Hoyle carbon/oxygen forging, and relativistic `X2C` water chemistry across 3,000 counterfactual universes).
- [x] **`cosmic-engine` Lab Tie-In (Horizon III — Phase 9 ✅):** Executed in [`src/varying_constants.py`](src/varying_constants.py), [`experiments/exp09_quantum_to_cosmos_bridge.py`](experiments/exp09_quantum_to_cosmos_bridge.py), and [`results/exp09_quantum_to_cosmos_bridge/`](results/exp09_quantum_to_cosmos_bridge/) (plain-English guide in [`LEARNING_GUIDE.md`](LEARNING_GUIDE.md) Sections 30–33 — bridging `PySCF X2C` atomic clocks & `NH3`/`CH3OH` quantum tunneling, `MICROSCOPE` gravity, `ESPRESSO` quasars, Peebles+`CAMB` Hubble-tension recombination, and `PRyMordial` BBN across 13.8 billion years).

---

## Stage 7: Active Mission — From Quarks & Electron Clouds to the First Living Protocell
*Visual, zero-jargon videos mapped directly to the 6 Rungs of **[`MISSION_SPINE.md`](MISSION_SPINE.md)** so you can picture every step our computer is running.*

- [ ] **Rung 1 (Quarks → Atomic Cores & Electron Clouds):**
  - [ ] Kurzgesagt — [What Are You? / Elementary Particles & Quarks](https://www.youtube.com/watch?v=ehHoOYqAT_U) (visual intro to `up`/`down` quarks building protons & neutrons)
  - [ ] Crash Course Chemistry #25 — [Orbitals: Crash Course Chemistry](https://www.youtube.com/watch?v=cPDptc0wUYI) (10 mins — why electrons form 3D fuzzy clouds with open "LEGO slots" for bonding)
- [ ] **Rung 2 & 3 (Water, Chemical Valleys & Reaction Energy Hills):**
  - [ ] Crash Course Chemistry #17 — [Polarity & Why Water Is Liquid Magic](https://www.youtube.com/watch?v=PVL24HAesnc) (10 mins — why water's lopsided electron cloud pulls molecules together)
  - [ ] TED-Ed — [How to Speed Up Chemical Reactions (Energy Hills & Collisions)](https://www.youtube.com/watch?v=OttRV5ykP7A) (5 mins — the exact "energy hill = clock time" picture our Rung 3 Referee measures!)
- [ ] **Rung 4, 5 & 6 (Self-Copying Loops, Tar Traps & Minimal Protocells):**
  - [ ] Nick Lane at The Royal Institution — [How Life Began: From Deep-Sea Rocks & CO2 + H2 to Living Cells](https://www.youtube.com/watch?v=gb7pZyks_2zk) (why simple food atoms like `CO2` and `H2` want to react, but get stuck behind tall energy hills without a shortcut)
  - [ ] Stated Clearly — [What Is Chemical Evolution? (Self-Copying Molecules & Bubble Walls)](https://www.youtube.com/watch?v=mRzxTzKIsp8) (9 mins — visual tour of how non-living molecules cross into self-copying bubbles)
- [ ] **`cosmic-engine` Lab Tie-In:** Follow our live 6-rung Subway Map in [`MISSION_SPINE.md`](MISSION_SPINE.md) and [`state/protocell_state.json`](state/protocell_state.json).
