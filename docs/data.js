/* Cosmic Origins — Verified Curriculum, Plain-English Glossary & Live Lab Highlights */

export const REPO_RAW = 'https://raw.githubusercontent.com/rbrossiii-lang/cosmic-engine/main';
export const REPO_BLOB = 'https://github.com/rbrossiii-lang/cosmic-engine/blob/main';

export const STAGES = [
  {
    id: 1,
    shortLabel: '1 · Map',
    title: 'The Cosmic Map & Existential Big Picture',
    pace: '~2–3 Weeks',
    summary: 'Build the complete 13.8-billion-year story in your head — from light, stars, and black holes to dark energy and life — before touching heavy math.'
  },
  {
    id: 2,
    shortLabel: '2 · Math',
    title: 'Visual Math Superpowers',
    pace: '~3–4 Weeks',
    summary: 'See calculus, matrices, and Bayesian odds as moving geometry — the exact visual toolkit powering our telescope pipelines.'
  },
  {
    id: 3,
    shortLabel: '3 · Gravity',
    title: 'Spacetime, Gravity & Black Holes',
    pace: '~3–4 Weeks',
    summary: 'Upgrade from high-school forces to warped 4D spacetime, black holes, and the exact black-hole–dark-energy theory our lab tested against 259 LIGO mergers.'
  },
  {
    id: 4,
    shortLabel: '4 · Quantum',
    title: 'Micro-to-Macro: Quantum Fields to Cosmos',
    pace: '~4–5 Weeks',
    summary: 'Cross the bridge from subatomic vibrating quantum fields to galaxy formation, entropy, and emergence.'
  },
  {
    id: 5,
    shortLabel: '5 · MIT',
    title: "MIT's Creation Course: The Early Universe",
    pace: '~6–8 Weeks',
    summary: 'Learn the origin of the Big Bang and cosmic inflation directly from Alan Guth, who invented inflationary cosmology.'
  },
  {
    id: 6,
    shortLabel: '6 · Origins',
    title: 'Existential Physics: Time, Life & Fate',
    pace: 'Ongoing Frontier',
    summary: 'Tackle the deepest "why are we here?" questions — entropy, quantum reality, the origin of biological complexity, and how the cosmos ends.'
  }
];

export const LESSONS = [
  // ================= STAGE 1 =================
  {
    id: 's1-01',
    stage: 1,
    num: 1,
    type: 'youtube',
    youtubeId: '2JsKwyRFiYY',
    title: 'From the Big Bang to the Meaning of Life',
    creator: 'Sean Carroll · The Royal Institution',
    duration: '60m',
    durationMin: 60,
    whyItMatters: 'Your existential launchpad. Carroll traces one unbroken physical arc from the ultra-low-entropy Big Bang to atoms, complexity, consciousness, and human purpose.',
    labConnection: 'Frames why Cosmic Engine asks not only how fast space stretches today, but what physical conditions at the beginning allow observers like us to exist.',
    labUrl: `${REPO_BLOB}/ROADMAP.md`,
    tutorPrompt: 'I just watched Sean Carroll\'s "From the Big Bang to the Meaning of Life." Can you explain in simple high-school physics terms how low entropy at the Big Bang connects to why complex things like stars and life can exist?'
  },
  {
    id: 's1-02',
    stage: 1,
    num: 2,
    type: 'youtube',
    youtubeId: 'jjy-eqWM38g',
    title: 'Light (#24)',
    creator: 'Phil Plait · Crash Course Astronomy',
    duration: '11m',
    durationMin: 11,
    whyItMatters: 'Almost everything we know about the distant universe arrives encoded in ancient photons. Understanding wavelength and spectra is how telescopes become time machines.',
    labConnection: 'DESI DR2 splits the light of tens of millions of galaxies into rainbows to measure exact cosmological redshifts up to z = 2.33 (~10.9 billion years ago).',
    labUrl: `${REPO_BLOB}/LEARNING_GUIDE.md`,
    tutorPrompt: 'I just watched Crash Course Astronomy #24 on Light. How does stretching a light wave as it crosses expanding space tell our DESI scripts how far back in time we are looking?'
  },
  {
    id: 's1-03',
    stage: 1,
    num: 3,
    type: 'youtube',
    youtubeId: 'CWMh61yutjU',
    title: 'Distances (#25)',
    creator: 'Phil Plait · Crash Course Astronomy',
    duration: '12m',
    durationMin: 12,
    whyItMatters: 'Space looks flat like wallpaper until you build a cosmic distance ladder. This shows how standard candles and geometric rulers unlock 3D cosmology.',
    labConnection: 'Directly powers our distance modulus equation distance_modulus_sn() in src/cosmology.py, used across 3,410 real Pantheon+ and DES-Dovekie supernovae.',
    labUrl: `${REPO_BLOB}/src/cosmology.py`,
    tutorPrompt: 'I watched Crash Course Astronomy #25 on Distances. Can you walk me through how our code converts a supernova\'s apparent brightness into a cosmic distance and why we subtract out its intrinsic brightness M_B?'
  },
  {
    id: 's1-04',
    stage: 1,
    num: 4,
    type: 'youtube',
    youtubeId: 'ld75W1dz-h0',
    title: 'Stars (#26)',
    creator: 'Phil Plait · Crash Course Astronomy',
    duration: '11m',
    durationMin: 11,
    whyItMatters: 'Stars are cosmic alchemy factories that fuse primordial hydrogen and helium into the carbon, oxygen, and iron inside your body.',
    labConnection: 'In Cycle 3 (Phase 4), our lab modeled cosmic star-formation history (Trinca vs. Madau SFRDs) to test whether dying stars turning into black holes could power dark energy.',
    labUrl: `${REPO_BLOB}/src/ccbh.py`,
    tutorPrompt: 'I watched Crash Course Astronomy #26 on Stars. How does nuclear fusion in stars tie into the cosmic star formation rate curves we used in Cycle 3?'
  },
  {
    id: 's1-05',
    stage: 1,
    num: 5,
    type: 'youtube',
    youtubeId: 'Mj06h8BeeOA',
    title: 'White Dwarfs & Planetary Nebulae (#30)',
    creator: 'Phil Plait · Crash Course Astronomy',
    duration: '10m',
    durationMin: 10,
    whyItMatters: 'White dwarfs are the dense carbon-oxygen embers of Sun-like stars — and when one tips over the 1.4-solar-mass Chandrasekhar limit, it explodes as a Type Ia Supernova.',
    labConnection: 'Type Ia white-dwarf explosions are the exact "standard candles" inside our Pantheon+ (1,590 stars), DES-Dovekie (1,820 stars), and Union3 datasets!',
    labUrl: `${REPO_BLOB}/experiments/exp03_calibration_audit_and_modelfree.py`,
    tutorPrompt: 'I watched Crash Course #30 on White Dwarfs. Why do exploding white dwarfs (Type Ia supernovae) shine at almost identical peak brightness, and how did our Cycle 2 audit catch a 0.033-magnitude calibration shift between surveys?'
  },
  {
    id: 's1-06',
    stage: 1,
    num: 6,
    type: 'youtube',
    youtubeId: 'PWx9DurgPn8',
    title: 'High Mass Stars (#31)',
    creator: 'Phil Plait · Crash Course Astronomy',
    duration: '12m',
    durationMin: 12,
    whyItMatters: 'Massive stars burn fast, fuse heavy elements up to iron, and detonate as core-collapse supernovae — seeding the universe with life-making elements and black holes.',
    labConnection: 'Sets the theoretical maximum fraction of stellar mass that can collapse into black holes (~7% for metal-poor stars), which exposed an 18x–28x baryon deficit in Black-Hole Dark Energy!',
    labUrl: `${REPO_BLOB}/results/exp04_ccbh_and_gwtc_multimessenger/fig5_redteam_sfrd_imf_and_lowz_step.png`,
    tutorPrompt: 'I watched Crash Course #31 on High Mass Stars. Why can\'t high-mass stars forge enough black holes to explain dark energy without violating what we know about how stars die?'
  },
  {
    id: 's1-07',
    stage: 1,
    num: 7,
    type: 'youtube',
    youtubeId: 'RrMvUL8HFlM',
    title: 'Neutron Stars (#32)',
    creator: 'Phil Plait · Crash Course Astronomy',
    duration: '13m',
    durationMin: 13,
    whyItMatters: 'A city-sized atomic nucleus spinning hundreds of times per second — the last stable stop before gravity crushes matter all the way into a black hole.',
    labConnection: 'Defines the famous ~2.0–2.2 solar mass ceiling (the neutron star / black hole boundary) that our LIGO GWTC-5.0 black-hole test used as its sharpest physical guillotine.',
    labUrl: `${REPO_BLOB}/src/gwtc_ccbh.py`,
    tutorPrompt: 'I watched Crash Course #32 on Neutron Stars. Why does the maximum mass of a neutron star (~2 solar masses) become a giant weapon for testing whether black holes gain mass as the universe expands?'
  },
  {
    id: 's1-08',
    stage: 1,
    num: 8,
    type: 'youtube',
    youtubeId: 'qZWPBKULkdQ',
    title: 'Black Holes (#33)',
    creator: 'Phil Plait · Crash Course Astronomy',
    duration: '12m',
    durationMin: 12,
    whyItMatters: 'Regions where gravity warps spacetime beyond an event horizon — nature\'s ultimate laboratory where General Relativity and quantum mystery collide.',
    labConnection: 'In Cycle 3, we analyzed 273 real colliding binary black holes detected by LIGO/Virgo/KAGRA (GWTC-2.1 through GWTC-5.0) to test if black holes drive cosmic expansion.',
    labUrl: `${REPO_BLOB}/experiments/exp04_ccbh_and_gwtc_multimessenger.py`,
    tutorPrompt: 'I watched Crash Course #33 on Black Holes. Explain in plain English how LIGO measures black-hole crashes and what our 259-black-hole experiment in Cycle 3 proved!'
  },
  {
    id: 's1-09',
    stage: 1,
    num: 9,
    type: 'youtube',
    youtubeId: '_O2sg-PGhEg',
    title: 'Galaxies, Part 2 (#39)',
    creator: 'Phil Plait · Crash Course Astronomy',
    duration: '15m',
    durationMin: 15,
    whyItMatters: 'Galaxies aren\'t scattered randomly — gravity weaves them into an enormous cosmic web of filaments, clusters, and voids spanning billions of light-years. Also check Episode #38 in the full Crash Course Astronomy playlist.',
    labConnection: 'DESI DR2 maps the 3D positions of millions of galaxies across this exact cosmic web to measure frozen Big Bang sound waves (Baryon Acoustic Oscillations). Full playlist: https://www.youtube.com/playlist?list=PL8dPuuaLjXtPAJr1ysd5yGIyiSFuh0mIL',
    labUrl: `${REPO_BLOB}/data/desi_dr2/desi_gaussian_bao_ALL_GCcomb_mean.txt`,
    tutorPrompt: 'I watched Crash Course #39 on Galaxies. How do astronomers use the spacing between millions of galaxies as a giant "frozen sound-wave ruler" across the universe?'
  },
  {
    id: 's1-10',
    stage: 1,
    num: 10,
    type: 'youtube',
    youtubeId: '9W3RsaWuCuE',
    title: 'Dark Matter (#41)',
    creator: 'Phil Plait · Crash Course Astronomy',
    duration: '12m',
    durationMin: 12,
    whyItMatters: 'Roughly 85% of all gravitating matter in the cosmos is invisible scaffolding that doesn\'t touch light — yet without its gravity, galaxies would never have formed.',
    labConnection: 'Our models separate ordinary atoms (baryons ~5%, omega_b_h2) from total matter (Omega_m ~30%). Phase 4 even tested whether neutrinos or dark-matter conversion shift that balance.',
    labUrl: `${REPO_BLOB}/results/exp04_ccbh_and_gwtc_multimessenger/fig2_ccbh_neutrino_mass_and_baryons.png`,
    tutorPrompt: 'I watched Crash Course #41 on Dark Matter. What is the difference between Dark Matter (pulls things together) and Dark Energy (pushes space apart) in our Cosmic Engine models?'
  },
  {
    id: 's1-11',
    stage: 1,
    num: 11,
    type: 'youtube',
    youtubeId: '9B7Ix2VQEGo',
    title: 'The Big Bang, Cosmology Part 1 (#42)',
    creator: 'Phil Plait · Crash Course Astronomy',
    duration: '13m',
    durationMin: 13,
    whyItMatters: 'The universe isn\'t exploding *into* empty room — space itself has been stretching and cooling for 13.8 billion years, leaving behind the Cosmic Microwave Background afterglow.',
    labConnection: 'That 380,000-year-old Big Bang baby picture gives us our razor-sharp Planck 2018 priors (0.03% precision!) anchored inside load_planck2018_cmb_prior().',
    labUrl: `${REPO_BLOB}/src/datasets.py`,
    tutorPrompt: 'I watched Crash Course #42 on the Big Bang. Why do the Cosmic Microwave Background (CMB) sound-wave spots at 380,000 years old lock down our universe models so tightly?'
  },
  {
    id: 's1-12',
    stage: 1,
    num: 12,
    type: 'youtube',
    youtubeId: 'gzLM6ltw3l0',
    title: 'Dark Energy, Cosmology Part 2 (#43)',
    creator: 'Phil Plait · Crash Course Astronomy',
    duration: '11m',
    durationMin: 11,
    whyItMatters: 'The 1998 shock discovery that cosmic expansion is speeding up, not slowing down — introducing the ~68% mystery ingredient dominating our universe today.',
    labConnection: 'This is the centerpiece of Cycles 0–3: testing Einstein\'s constant Lambda against dying/evolving dark energy using DESI DR2, Planck, Supernovae, and Cosmic Chronometers.',
    labUrl: `${REPO_BLOB}/results/exp02_multiprobe_arena/fig2_wz_evolution.png`,
    tutorPrompt: 'I watched Crash Course #43 on Dark Energy. Based on our latest Cosmic Engine results, is dark energy actually constant or might it be changing over time?'
  },
  {
    id: 's1-13',
    stage: 1,
    num: 13,
    type: 'youtube',
    youtubeId: 'IGCVTSQw7WU',
    title: 'A Brief History of the Universe (#44)',
    creator: 'Phil Plait · Crash Course Astronomy',
    duration: '12m',
    durationMin: 12,
    whyItMatters: 'Connects cosmic inflation, the first protons, nuclear fusion in the first three minutes, first atoms, first stars, and accelerating expansion into one clean timeline.',
    labConnection: 'Mirrors our exact 8-Phase Cosmic Engine Roadmap — Horizon I studies late-time acceleration, while Horizon II (Phases 6–8) dives back to inflation and the first three minutes.',
    labUrl: `${REPO_BLOB}/ROADMAP.md`,
    tutorPrompt: 'I watched Crash Course #44 on the History of the Universe. Can you map each major era from that video to the datasets and Phases in our Cosmic Engine roadmap?'
  },
  {
    id: 's1-14',
    stage: 1,
    num: 14,
    type: 'youtube',
    youtubeId: 'mgdq6DOTU3M',
    title: 'Everything, The Universe... And Life (#46)',
    creator: 'Phil Plait · Crash Course Astronomy',
    duration: '11m',
    durationMin: 11,
    whyItMatters: 'Brings cosmology back home: how cosmic structure, stellar nucleosynthesis, and deep time make living observers possible.',
    labConnection: 'Sets up Phase 8 (Counterfactual Universes & Cosmic Habitability), where we will simulate what happens to stars and life if dark energy changes.',
    labUrl: `${REPO_BLOB}/ROADMAP.md`,
    tutorPrompt: 'I finished the Stage 1 Crash Course fast-track (#46)! Give me a quick plain-English recap quiz or connect Stage 1 to what I\'ll unlock in Stage 2 visual math.'
  },

  // ================= STAGE 2 =================
  {
    id: 's2-01',
    stage: 2,
    num: 1,
    type: 'youtube',
    youtubeId: 'WUvTyaaNkzM',
    title: 'The Essence of Calculus (Chapter 1)',
    creator: 'Grant Sanderson · 3Blue1Brown',
    duration: '17m',
    durationMin: 17,
    whyItMatters: 'The single best visual antidote to intimidating calculus: see how slicing circles and areas reveals why nature\'s laws are written in rates of change.',
    labConnection: 'Every distance calculation in Cosmic Engine slices the 13.8-billion-year expansion history into 800 tiny redshift strips and adds them up.',
    labUrl: `${REPO_BLOB}/src/cosmology.py`,
    tutorPrompt: 'I watched 3Blue1Brown Essence of Calculus Ch. 1. How does slicing a curve into tiny pieces show up inside comoving_distance_grid() in our Python cosmology engine?'
  },
  {
    id: 's2-02',
    stage: 2,
    num: 2,
    type: 'youtube',
    youtubeId: '9vKqVkMQHKk',
    title: 'The Paradox of the Derivative (Chapter 2)',
    creator: 'Grant Sanderson · 3Blue1Brown',
    duration: '19m',
    durationMin: 19,
    whyItMatters: 'What does "speed at a single frozen instant" even mean? Understanding derivatives unlocks the Hubble expansion speedometer H(z) = (da/dt) / a.',
    labConnection: 'In Cycle 2, we took derivatives of noisy telescope data using Gaussian Processes to measure dark energy\'s changing behavior without forcing a straight line.',
    labUrl: `${REPO_BLOB}/results/exp03_calibration_audit_and_modelfree/fig2_modelfree_wz_rho_de.png`,
    tutorPrompt: 'I watched 3Blue1Brown Ch. 2 on Derivatives. Why is taking a derivative of real noisy supernova data tricky, and how did our Gaussian Process in Cycle 2 solve it?'
  },
  {
    id: 's2-03',
    stage: 2,
    num: 3,
    type: 'youtube',
    youtubeId: 'rfG8ce4nNh0',
    title: 'Integration & the Fundamental Theorem (Chapter 8)',
    creator: 'Grant Sanderson · 3Blue1Brown',
    duration: '21m',
    durationMin: 21,
    whyItMatters: 'Connects speedometers (derivatives) to odometers (integrals). Knowing how fast the universe expanded at every moment lets you integrate the total distance light traveled.',
    labConnection: 'Shows literally how cumulative_trapezoid() and Gauss-Legendre integration in src/cosmology.py compute supernova distances and the Big Bang sound horizon r_d.',
    labUrl: `${REPO_BLOB}/src/cosmology.py`,
    tutorPrompt: 'I watched 3Blue1Brown Ch. 8 on Integration. Can you explain our comoving_distance_dimless integral using the speedometer-and-odometer analogy?'
  },
  {
    id: 's2-04',
    stage: 2,
    num: 4,
    type: 'youtube',
    youtubeId: 'p_di4Zn4wz4',
    title: "Differential Equations, a Tourist's Guide",
    creator: 'Grant Sanderson · 3Blue1Brown',
    duration: '28m',
    durationMin: 28,
    whyItMatters: 'Physics doesn\'t tell you where a system will be — it tells you the rule for how it changes next. That rule is a differential equation.',
    labConnection: 'In Cycle 3, our file src/ccbh.py used an 80-step RK4 differential-equation solver to simulate baryons turning into black holes as the universe expanded!',
    labUrl: `${REPO_BLOB}/src/ccbh.py`,
    tutorPrompt: 'I watched 3Blue1Brown on Differential Equations. How does our RK4 solver in src/ccbh.py step forward through cosmic time like the phase-space arrows in the video?'
  },
  {
    id: 's2-05',
    stage: 2,
    num: 5,
    type: 'youtube',
    youtubeId: 'fNk_zzaMoSs',
    title: 'Vectors (Essence of Linear Algebra, Ch. 1)',
    creator: 'Grant Sanderson · 3Blue1Brown',
    duration: '10m',
    durationMin: 10,
    whyItMatters: 'Think of a vector as a list of measurements (1,820 supernova brightnesses) or a single point in parameter space (matter, Hubble speed, w0, wa).',
    labConnection: 'Every dataset in src/datasets.py is a vector of observations, and every candidate universe is a vector theta = [Omega_m, h, ...].',
    labUrl: `${REPO_BLOB}/src/datasets.py`,
    tutorPrompt: 'I watched 3Blue1Brown Linear Algebra Ch. 1 on Vectors. How does our lab represent an entire universe hypothesis as a vector?'
  },
  {
    id: 's2-06',
    stage: 2,
    num: 6,
    type: 'youtube',
    youtubeId: 'kYB8IZa5AuE',
    title: 'Linear Transformations & Matrices (Ch. 3)',
    creator: 'Grant Sanderson · 3Blue1Brown',
    duration: '11m',
    durationMin: 11,
    whyItMatters: 'Matrices aren\'t spreadsheets to multiply blindly — they stretch and rotate space. Covariance matrices capture how telescope errors lean together.',
    labConnection: 'Powers our 1,820 x 1,820 supernova precision matrices and our Gaussian Process spline kernel!',
    labUrl: `${REPO_BLOB}/src/likelihoods.py`,
    tutorPrompt: 'I watched 3Blue1Brown Ch. 3 on Matrices. Why do we multiply residuals by an inverse covariance matrix instead of just squaring simple errors?'
  },
  {
    id: 's2-07',
    stage: 2,
    num: 7,
    type: 'youtube',
    youtubeId: 'HZGCoVF3YvM',
    title: "Bayes' Theorem: The Geometry of Changing Beliefs",
    creator: 'Grant Sanderson · 3Blue1Brown',
    duration: '15m',
    durationMin: 15,
    whyItMatters: 'The mathematical engine of modern science: start with prior possibilities, multiply by how well data matches each theory, and update reality cleanly.',
    labConnection: 'Directly explains Bayesian Evidence (ln Z) and Bayes Factors in src/inference.py and LEARNING_GUIDE.md Section 7 — how Occam\'s Razor penalizes overly flexible theories.',
    labUrl: `${REPO_BLOB}/src/inference.py`,
    tutorPrompt: 'I watched 3Blue1Brown on Bayes\' Theorem. Using his visual rectangles analogy, explain how Bayesian Evidence (ln Z) acts like Occam\'s Razor on evolving dark energy!'
  },
  {
    id: 's2-08',
    stage: 2,
    num: 8,
    type: 'youtube',
    youtubeId: 'pYxNSUDSFH4',
    title: 'Probability Is NOT Likelihood',
    creator: 'Josh Starmer · StatQuest',
    duration: '5m',
    durationMin: 5,
    whyItMatters: 'Clears up the #1 confusion in statistics in five minutes flat: Probability predicts data from fixed laws; Likelihood scores competing laws from fixed telescope data.',
    labConnection: 'Explains why our core scoring file is named src/likelihoods.py — we hold real DESI + Supernova data fixed and slide universe laws underneath it.',
    labUrl: `${REPO_BLOB}/src/likelihoods.py`,
    tutorPrompt: 'I watched StatQuest on Probability vs. Likelihood. Show me how MultiProbeLikelihood in src/likelihoods.py slides universe parameters across fixed telescope data.'
  },
  {
    id: 's2-09',
    stage: 2,
    num: 9,
    type: 'youtube',
    youtubeId: 'XepXtl9YKwc',
    title: 'Maximum Likelihood, Clearly Explained!',
    creator: 'Josh Starmer · StatQuest',
    duration: '5m',
    durationMin: 5,
    whyItMatters: 'Visualizes how computers slide model knobs until the curve fits the data as tightly as possible — the exact intuition behind chi-squared minimization.',
    labConnection: 'Explains what optimize_map() does before our MCMC walkers map the full uncertainty cloud around the best-fit universe.',
    labUrl: `${REPO_BLOB}/src/inference.py`,
    tutorPrompt: 'I watched StatQuest on Maximum Likelihood. Explain how optimize_map() and emcee MCMC work together to find both the best universe and the honest error bars around it.'
  },

  // ================= STAGE 3 =================
  {
    id: 's3-01',
    stage: 3,
    num: 1,
    type: 'youtube',
    youtubeId: 'XRr1kaXKBsU',
    title: 'Why Gravity Is NOT a Force',
    creator: 'Derek Muller · Veritasium',
    duration: '18m',
    durationMin: 18,
    whyItMatters: 'A mind-bending mental shift: an apple doesn\'t fall because Earth pulls it with a rope — curved spacetime turns straight paths through time into motion toward Earth.',
    labConnection: 'General Relativity is the foundation of Friedmann cosmology and gravitational waves; without curved spacetime, neither cosmic expansion nor LIGO ripples exist.',
    labUrl: `${REPO_BLOB}/src/cosmology.py`,
    tutorPrompt: 'I watched Veritasium\'s "Why Gravity Is NOT a Force." If mass curves spacetime locally, how does empty dark energy push spacetime apart globally?'
  },
  {
    id: 's3-02',
    stage: 3,
    num: 2,
    type: 'youtube',
    youtubeId: 'wrwgIjBUYVc',
    title: 'A New Way to Visualize General Relativity',
    creator: 'Alessandro Roussel · ScienceClic English',
    duration: '15m',
    durationMin: 15,
    whyItMatters: 'Replaces the misleading "bowling ball on a rubber sheet" cliché with genuine 4D spacetime animations — showing space and time flowing into black holes.',
    labConnection: 'Prepares you to picture event horizons, gravitational wave chirps, and cosmic scale factor expansion in 4D.',
    labUrl: `${REPO_BLOB}/src/gwtc_ccbh.py`,
    tutorPrompt: 'I watched ScienceClic on visualizing General Relativity. Why is the rubber-sheet trampoline analogy broken, and how does 4D spacetime curvature apply to black holes?'
  },
  {
    id: 's3-03',
    stage: 3,
    num: 3,
    type: 'course',
    externalUrl: 'https://worldscienceu.com/courses/space-time-and-einstein-brian-greene/',
    title: 'Space, Time, and Einstein (Visual Course)',
    creator: 'Brian Greene · World Science U',
    duration: 'Self-Paced Course',
    durationMin: 120,
    whyItMatters: 'Free, studio-grade short video modules with interactive animations by Brian Greene — zero advanced math required to grasp time dilation and E = mc^2.',
    labConnection: 'Time dilation directly affects distant supernovae too: a supernova at redshift z = 1 appears to brighten and fade in slow motion (stretched by 1 + z)!',
    labUrl: `${REPO_BLOB}/src/cosmology.py`,
    tutorPrompt: 'I\'m taking Brian Greene\'s "Space, Time, and Einstein." Why does cosmic expansion stretch both light wavelengths and the clock speed of distant exploding stars by (1 + z)?'
  },
  {
    id: 's3-04',
    stage: 3,
    num: 4,
    type: 'course',
    externalUrl: 'https://worldscienceu.com/courses/special-relativity-world-science-u/',
    title: 'Special Relativity (High-School Algebra Track)',
    creator: 'Brian Greene · World Science U',
    duration: 'Self-Paced Course',
    durationMin: 180,
    whyItMatters: 'Walks through spacetime diagrams and Lorentz transformations using only high-school algebra — turning intuition into real calculation skill.',
    labConnection: 'Gives you the quantitative grip on spacetime intervals and relativistic energy needed before jumping to expanding universes.',
    labUrl: `${REPO_BLOB}/LEARNING_GUIDE.md`,
    tutorPrompt: 'I\'m working through Brian Greene\'s Special Relativity math course. How does the invariant speed of light force space and time to trade off against each other?'
  },
  {
    id: 's3-05',
    stage: 3,
    num: 5,
    type: 'youtube',
    youtubeId: 'EGe5qvIzjTY',
    title: 'What If Black Holes ARE Dark Energy?',
    creator: 'Matt O\'Dowd · PBS Space Time',
    duration: '17m',
    durationMin: 17,
    whyItMatters: 'Explores the exact wild hypothesis our lab tested in Cycle 3: could vacuum-energy interiors inside black holes grow with expanding space (M proportional to a^k) and drive cosmic acceleration?',
    labConnection: 'Read Cycle 3 in LAB_LOG.md right after watching! Our lab actually reproduced its cosmological wins — then crushed k = 3 at 6.70 sigma using 259 LIGO black holes.',
    labUrl: `${REPO_BLOB}/results/exp04_ccbh_and_gwtc_multimessenger/fig4_ccbh_multimessenger_exclusion_frontier.png`,
    tutorPrompt: 'I just watched PBS Space Time "What If Black Holes ARE Dark Energy?" Walk me through Cycle 3 (exp04) and explain why LIGO\'s 259 black holes rejected k = 3 at 6.70 sigma!'
  },
  {
    id: 's3-06',
    stage: 3,
    num: 6,
    type: 'course',
    externalUrl: 'https://www.pbsspacetime.com/playlists',
    title: 'Curated General Relativity, Black Holes & Cosmology Playlists',
    creator: 'Matt O\'Dowd · PBS Space Time',
    duration: 'Curated Library',
    durationMin: 90,
    whyItMatters: 'PBS Space Time organizes dozens of crisp 12–18 minute deep dives by topic (Black Holes, The Big Bang, Dark Energy, Gravitational Waves).',
    labConnection: 'Pick episodes on Gravitational Waves or Hubble Tension to pair directly with our multi-probe scorecard.',
    labUrl: `${REPO_BLOB}/README.md`,
    tutorPrompt: 'Which 3 PBS Space Time episodes should I pick next to understand the Hubble Tension and LIGO gravitational waves in our Cosmic Engine lab?'
  },

  // ================= STAGE 4 =================
  {
    id: 's4-01',
    stage: 4,
    num: 1,
    type: 'youtube',
    youtubeId: 'zNVQfWC_evg',
    title: 'Quantum Fields: The Real Building Blocks of the Universe',
    creator: 'David Tong · The Royal Institution',
    duration: '60m',
    durationMin: 60,
    whyItMatters: 'Often called the finest 1-hour public physics lecture ever filmed. Leaves tiny billiard balls behind and shows how all matter and forces are ripples in universe-wide quantum fields.',
    labConnection: 'Directly unlocks Horizon II (Phase 6): during cosmic inflation, microscopic quantum ripples in a primordial field stretched across space to become every galaxy.',
    labUrl: `${REPO_BLOB}/ROADMAP.md`,
    tutorPrompt: 'I just watched David Tong on Quantum Fields! If "particles" are just ripples in invisible fields filling empty space, why doesn\'t empty vacuum energy weigh so much it rips the universe apart?'
  },
  {
    id: 's4-02',
    stage: 4,
    num: 2,
    type: 'youtube',
    youtubeId: 'KYfFCApo-Rg',
    title: 'Biggest Ideas #5: Time',
    creator: 'Sean Carroll',
    duration: '55m',
    durationMin: 55,
    whyItMatters: 'Examines why time differs from space, how Einstein merged them, and why the arrow of time points forward even though microscopic physics equations work backward.',
    labConnection: 'Connects cosmic expansion history (z -> a -> cosmic age t) with why our universe looks fundamentally different 10 billion years ago vs. today.',
    labUrl: `${REPO_BLOB}/LEARNING_GUIDE.md`,
    tutorPrompt: 'I watched Sean Carroll\'s Biggest Ideas #5 on Time. Why do fundamental physics equations work the same forward and backward in time, yet the universe clearly evolves one way?'
  },
  {
    id: 's4-03',
    stage: 4,
    num: 3,
    type: 'youtube',
    youtubeId: 'BJlkkOIFjx4',
    title: 'Biggest Ideas #7: Quantum Mechanics',
    creator: 'Sean Carroll',
    duration: '65m',
    durationMin: 65,
    whyItMatters: 'Demystifies wavefunctions, probability amplitudes, superposition, and the quantum measurement problem — tying your interest in the ultra-small directly to real physics.',
    labConnection: 'Quantum mechanics in the first 10^-35 seconds set the statistical spectrum (n_s, A_s) of primordial density fluctuations we test in Phase 6.',
    labUrl: `${REPO_BLOB}/ROADMAP.md`,
    tutorPrompt: 'I watched Sean Carroll\'s Biggest Ideas #7 on Quantum Mechanics. Explain wavefunctions and probability amplitudes simply, and tell me how quantum uncertainty seeded galaxies!'
  },
  {
    id: 's4-04',
    stage: 4,
    num: 4,
    type: 'youtube',
    youtubeId: 'yZ1KSJbJAng',
    title: 'Biggest Ideas #8: Entanglement',
    creator: 'Sean Carroll',
    duration: '80m',
    durationMin: 80,
    whyItMatters: 'Explores nature\'s weirdest non-local link, Bell\'s theorem, and why some physicists suspect spacetime geometry itself emerges from quantum entanglement.',
    labConnection: 'Bridges your micro/quantum curiosity with cosmology\'s black hole information paradox and quantum spacetime.',
    labUrl: `${REPO_BLOB}/ROADMAP.md`,
    tutorPrompt: 'I watched Sean Carroll\'s Biggest Ideas #8 on Entanglement. Does quantum entanglement let anything travel faster than light, and how do physicists link entanglement to spacetime?'
  },
  {
    id: 's4-05',
    stage: 4,
    num: 5,
    type: 'youtube',
    youtubeId: 'Dy1LNk_B6IE',
    title: 'Biggest Ideas #9: Fields',
    creator: 'Sean Carroll',
    duration: '76m',
    durationMin: 76,
    whyItMatters: 'Shows mathematically why quantizing a continuous field like a plucked guitar string produces discrete particles — and gives birth to the inflaton & dark-energy scalar fields.',
    labConnection: 'In Phases 3 and 5, our "Thawing Quintessence" dark-energy models are literally a cosmic scalar field slowly rolling downhill!',
    labUrl: `${REPO_BLOB}/experiments/exp03_calibration_audit_and_modelfree.py`,
    tutorPrompt: 'I watched Sean Carroll\'s Biggest Ideas #9 on Fields. How does a cosmic scalar field rolling down a hill explain "thawing dark energy" in our experiments?'
  },
  {
    id: 's4-06',
    stage: 4,
    num: 6,
    type: 'youtube',
    youtubeId: '353lEB63iyg',
    title: 'Biggest Ideas #16: Gravity',
    creator: 'Sean Carroll',
    duration: '109m',
    durationMin: 109,
    whyItMatters: 'Walks intuitively through Einstein\'s field equation — why energy, pressure, and vacuum density all curve spacetime and govern the fate of the entire universe.',
    labConnection: 'Directly explains why pressure (w = pressure / energy density) enters our cosmic expansion equations in src/cosmology.py!',
    labUrl: `${REPO_BLOB}/src/cosmology.py`,
    tutorPrompt: 'I watched Sean Carroll\'s Biggest Ideas #16 on Gravity. Why does negative pressure (w = -1) cause gravity to push space apart instead of pulling it together?'
  },
  {
    id: 's4-07',
    stage: 4,
    num: 7,
    type: 'youtube',
    youtubeId: 'rBPPOI5UIe0',
    title: 'Biggest Ideas #20: Entropy and Information',
    creator: 'Sean Carroll',
    duration: '99m',
    durationMin: 99,
    whyItMatters: 'Connects Boltzmann\'s counting of states, Shannon information, and black-hole entropy — revealing why the early universe had to be extraordinarily ordered.',
    labConnection: 'Relates directly to horizon thermodynamics and Stage 6\'s deep questions about why complex structures (stars, brains, biosphere) emerge as entropy rises.',
    labUrl: `${REPO_BLOB}/ROADMAP.md`,
    tutorPrompt: 'I watched Sean Carroll\'s Biggest Ideas #20 on Entropy and Information. How does a black hole store more entropy than the whole observable universe?'
  },
  {
    id: 's4-08',
    stage: 4,
    num: 8,
    type: 'youtube',
    youtubeId: '0_PdLja-eGQ',
    title: 'Biggest Ideas #21: Emergence',
    creator: 'Sean Carroll',
    duration: '94m',
    durationMin: 94,
    whyItMatters: 'How large-scale laws (like fluid temperature, stars, biology, and maybe even psychology and gravity) emerge cleanly from tiny microscopic quantum rules.',
    labConnection: 'Directly links your interest in psychology/micro-scale quantum ideas to macro-scale astrophysics and effective field theories.',
    labUrl: `${REPO_BLOB}/ROADMAP.md`,
    tutorPrompt: 'I watched Sean Carroll\'s Biggest Ideas #21 on Emergence. How does emergence let psychology, chemistry, and cosmology each have true laws without contradicting quantum physics?'
  },
  {
    id: 's4-09',
    stage: 4,
    num: 9,
    type: 'youtube',
    youtubeId: 'tZQadPmTd84',
    title: 'Biggest Ideas #22: Cosmology',
    creator: 'Sean Carroll',
    duration: '119m',
    durationMin: 119,
    whyItMatters: 'Full synthesis of how radiation, matter, dark energy, and cosmic temperature evolved together across 13.8 billion years — the complete manual for our lab. Full series index: https://preposterousuniverse.com/biggestideas/videos/',
    labConnection: 'Every single term inside E_flat_w0wa(z) in src/cosmology.py (radiation z^4, matter z^3, dark energy) is derived right here.',
    labUrl: `${REPO_BLOB}/src/cosmology.py`,
    tutorPrompt: 'I watched Sean Carroll\'s Biggest Ideas #22 on Cosmology! Walk me line by line through E_flat_w0wa(z) in src/cosmology.py now that I understand why radiation scales as (1+z)^4 and matter as (1+z)^3.'
  },

  // ================= STAGE 5 =================
  {
    id: 's5-01',
    stage: 5,
    num: 1,
    type: 'youtube',
    youtubeId: 'ANCN7vr9FVk',
    title: 'MIT 8.286 Lec 1: Inflationary Cosmology & Multiverse (Pt. I)',
    creator: 'Alan Guth · MIT OpenCourseWare',
    duration: '77m',
    durationMin: 77,
    whyItMatters: 'Taught by Alan Guth himself — the physicist who discovered Cosmic Inflation. Explains how a subatomic patch of space doubled at least 60 times in a trillionth of a trillionth of a second.',
    labConnection: 'Direct foundation for Horizon II Phase 6 (Quantum Seeds of Creation), where we test inflationary field potentials against Planck & DESI measurements.',
    labUrl: `${REPO_BLOB}/ROADMAP.md`,
    tutorPrompt: 'I just watched MIT 8.286 Lecture 1 with Alan Guth! What problems with the original Big Bang forced him to invent cosmic inflation, and how do we test it today?'
  },
  {
    id: 's5-02',
    stage: 5,
    num: 2,
    type: 'youtube',
    youtubeId: '4OinSH6sAUo',
    title: 'MIT 8.286 Lec 2: Inflationary Cosmology & Multiverse (Pt. II)',
    creator: 'Alan Guth · MIT OpenCourseWare',
    duration: '78m',
    durationMin: 78,
    whyItMatters: 'Explains the repulsive-gravity magic of false vacuum energy and why once inflation begins, eternal inflation may naturally spawn pocket universes.',
    labConnection: 'Connects cosmic inflation\'s vacuum push directly to today\'s mysterious dark-energy push and Phase 8\'s Counterfactual Universes.',
    labUrl: `${REPO_BLOB}/ROADMAP.md`,
    tutorPrompt: 'I watched MIT 8.286 Lecture 2. How does a "false vacuum" create repulsive gravity just like dark energy, and why does eternal inflation imply pocket universes?'
  },
  {
    id: 's5-03',
    stage: 5,
    num: 3,
    type: 'youtube',
    youtubeId: 'wuPEmfon9lg',
    title: 'MIT 8.286 Lec 4: Kinematics of the Expanding Universe',
    creator: 'Alan Guth · MIT OpenCourseWare',
    duration: '78m',
    durationMin: 78,
    whyItMatters: 'Turns the balloon analogy into clean high-school-accessible coordinates: comoving grids vs. physical distances and Hubble\'s law v = H * d.',
    labConnection: 'Explains why comoving distances in src/cosmology.py strip out expansion so galaxies sit still on a grid while space stretches around them.',
    labUrl: `${REPO_BLOB}/src/cosmology.py`,
    tutorPrompt: 'I watched MIT 8.286 Lecture 4 on Kinematics. Explain "comoving coordinates" vs. physical distance, and how Hubble\'s law allows faraway galaxies to recede faster than light without breaking Einstein.'
  },
  {
    id: 's5-04',
    stage: 5,
    num: 4,
    type: 'youtube',
    youtubeId: '45RQrWHzovU',
    title: 'MIT 8.286 Lec 5: Cosmological Redshift & Dynamics',
    creator: 'Alan Guth · MIT OpenCourseWare',
    duration: '79m',
    durationMin: 79,
    whyItMatters: 'Derives why light stretches by 1 + z = 1/a and introduces the Newtonian Friedmann equation governing the cosmic tug-of-war.',
    labConnection: 'Shows how you can derive the core expansion equation used in our entire codebase using just conservation of energy and high-school physics!',
    labUrl: `${REPO_BLOB}/src/cosmology.py`,
    tutorPrompt: 'I watched MIT 8.286 Lecture 5. Can you derive the basic Friedmann expansion equation with me using just kinetic + gravitational potential energy like Guth does?'
  },
  {
    id: 's5-05',
    stage: 5,
    num: 5,
    type: 'youtube',
    youtubeId: 'U_Ot1PTuUv4',
    title: 'MIT 8.286 Lec 19: The Cosmological Constant (Dark Energy)',
    creator: 'Alan Guth · MIT OpenCourseWare',
    duration: '79m',
    durationMin: 79,
    whyItMatters: 'Deep dive into Einstein\'s cosmological constant, vacuum energy\'s 120-orders-of-magnitude quantum puzzle, and how Type Ia supernovae proved cosmic acceleration.',
    labConnection: 'Covers the exact physics of our Cycle 0–3 experiments — comparing Lambda-CDM against evolving dark energy and dark-sector interactions.',
    labUrl: `${REPO_BLOB}/experiments/exp02_multiprobe_arena.py`,
    tutorPrompt: 'I watched MIT 8.286 Lecture 19 on the Cosmological Constant. Why is the quantum vacuum energy calculation off by 10^120, and what does our Cosmic Engine data say about Lambda right now?'
  },
  {
    id: 's5-06',
    stage: 5,
    num: 6,
    type: 'youtube',
    youtubeId: 'PsfyE1-s9Rs',
    title: 'MIT 8.286 Lec 23: Cosmic Inflation (How Quantum Fluctuations Became Galaxies)',
    creator: 'Alan Guth · MIT OpenCourseWare',
    duration: '80m',
    durationMin: 80,
    whyItMatters: 'The grand climax of MIT 8.286: why the sky looks identical in every direction (Horizon Problem), why space is flat, and how quantum jitters painted the seeds of galaxies.',
    labConnection: 'Unlocks Phase 6 & Phase 7 of Cosmic Engine — inflation models and Big Bang Nucleosynthesis!',
    labUrl: `${REPO_BLOB}/ROADMAP.md`,
    tutorPrompt: 'I watched MIT 8.286 Lecture 23 on Inflation! How do the Horizon and Flatness problems work, and what real numbers in Planck CMB data prove inflation happened?'
  },
  {
    id: 's5-07',
    stage: 5,
    num: 7,
    type: 'course',
    externalUrl: 'https://ocw.mit.edu/courses/8-286-the-early-universe-fall-2013/',
    title: 'MIT 8.286: Full 23-Lecture Archive, Slide Notes & Problem Sets',
    creator: 'Alan Guth · MIT OpenCourseWare',
    duration: 'Full Course Archive',
    durationMin: 1200,
    whyItMatters: 'Free access to all 23 video lectures, Alan Guth\'s clean lecture notes, and real problem sets with worked solutions — including Big Bang Nucleosynthesis and the CMB.',
    labConnection: 'Reference Lectures 15–18 for Big Bang Nucleosynthesis (Phase 7) and Lectures 21–22 for CMB anisotropies (Phase 6).',
    labUrl: `${REPO_BLOB}/ROADMAP.md`,
    tutorPrompt: 'Give me an intuitive overview of MIT 8.286 Lectures 15–18 (Big Bang Nucleosynthesis) so I\'m ready for our Phase 7 element-forging experiments.'
  },
  {
    id: 's5-08',
    stage: 5,
    num: 8,
    type: 'course',
    externalUrl: 'https://theoreticalminimum.com/courses/cosmology/2013/winter',
    title: 'The Theoretical Minimum: Cosmology (Companion Series)',
    creator: 'Leonard Susskind · Stanford',
    duration: '10-Lecture Course',
    durationMin: 900,
    whyItMatters: 'Leonard Susskind teaches black-hole cosmology, baryogenesis (why matter beat antimatter), and inflation in his signature conversational chalkboard style.',
    labConnection: 'Great companion when exploring Phase 7 ("why something rather than nothing?" — matter vs. antimatter asymmetry) and Phase 8.',
    labUrl: `${REPO_BLOB}/ROADMAP.md`,
    tutorPrompt: 'Explain Leonard Susskind\'s take on Baryogenesis — why did the Big Bang leave behind a tiny leftover speck of matter instead of wiping out everything with antimatter?'
  },

  // ================= STAGE 6 =================
  {
    id: 's6-01',
    stage: 6,
    num: 1,
    type: 'youtube',
    youtubeId: 'DxL2HoqLbyA',
    title: 'The Most Misunderstood Concept in Physics (Entropy)',
    creator: 'Derek Muller · Veritasium',
    duration: '27m',
    durationMin: 27,
    whyItMatters: 'Reveals why Earth doesn\'t run on "energy" from the Sun — it runs on *low-entropy* concentrated sunlight, turning cosmic order into life, ecosystems, and thinking minds.',
    labConnection: 'Connects cosmic thermodynamics directly to Phase 8 (what makes a universe capable of hosting stars, energy gradients, and living complexity).',
    labUrl: `${REPO_BLOB}/ROADMAP.md`,
    tutorPrompt: 'I watched Veritasium on Entropy. Explain why gravity makes clumped galaxies *higher* entropy than uniform gas — and why that cosmic energy gradient feeds life!'
  },
  {
    id: 's6-02',
    stage: 6,
    num: 2,
    type: 'youtube',
    youtubeId: 'NnAt8omBUSY',
    title: 'The Universe Isn\'t Made of "Things"',
    creator: 'Carlo Rovelli · The Royal Institution',
    duration: '58m',
    durationMin: 58,
    whyItMatters: 'One of the pioneers of Loop Quantum Gravity argues that at the deepest quantum level, reality isn\'t isolated objects — it\'s a web of interactions and relationships.',
    labConnection: 'Ties your interest in philosophy, psychology, and quantum perspective directly into modern quantum-gravity thought.',
    labUrl: `${REPO_BLOB}/ROADMAP.md`,
    tutorPrompt: 'I watched Carlo Rovelli\'s Royal Institution lecture. What does "relational quantum mechanics" mean, and how does quantum gravity reimagine the Big Bang?'
  },
  {
    id: 's6-03',
    stage: 6,
    num: 3,
    type: 'youtube',
    youtubeId: 'Ci0ph4--8CQ',
    title: 'The Black Hole at the Heart of Biology',
    creator: 'Sean Carroll, Sara Walker & Nick Lane · Royal Institution',
    duration: '65m',
    durationMin: 65,
    whyItMatters: 'Brings cosmologists and origin-of-life scientists onto one stage to explore how physics, thermodynamics, proton gradients, and information give birth to biology and consciousness.',
    labConnection: 'Bridges our astrophysical origins lab with the ultimate existential jump from dead matter to living observers.',
    labUrl: `${REPO_BLOB}/ROADMAP.md`,
    tutorPrompt: 'I watched "The Black Hole at the Heart of Biology." How do physicists and astrobiologists think information and energy gradients turn lifeless chemistry into living organisms?'
  },
  {
    id: 's6-04',
    stage: 6,
    num: 4,
    type: 'youtube',
    youtubeId: 'HF0SRWdnMb0',
    title: 'How the Universe Ends',
    creator: 'Katie Mack · The Royal Institution',
    duration: '62m',
    durationMin: 62,
    whyItMatters: 'Tours all five ways physics says everything could end — Big Freeze, Big Rip, Big Crunch, Vacuum Decay, and Bounce — and which one our telescope measurements actually point toward.',
    labConnection: 'Directly tied to our lab\'s core question: if w < -1 (Phantom Dark Energy), we risk a Big Rip; if dark energy weakens (w > -1), could expansion slow or even reverse?',
    labUrl: `${REPO_BLOB}/results/exp02_multiprobe_arena/fig2_wz_evolution.png`,
    tutorPrompt: 'I watched Katie Mack on "How the Universe Ends." Based on our Cosmic Engine data (w0, wa, and our GP-spline curve), which cosmic ending looks most likely right now?'
  },
  {
    id: 's6-05',
    stage: 6,
    num: 5,
    type: 'course',
    externalUrl: 'https://worldscienceu.com/courses/',
    title: 'World Science U Masterclasses (Multiverse & Origin of Life)',
    creator: 'Andrei Linde, Sara Walker & Nobel Laureates',
    duration: 'Masterclass Collection',
    durationMin: 180,
    whyItMatters: 'Explore short masterclasses from the founders of modern cosmology and astrobiology — including Andrei Linde on Eternal Inflation and Sara Walker on what makes life physics.',
    labConnection: 'Pairs directly with Horizon II Phase 8 (Counterfactual Universes & Weinberg\'s Anthropic Dark-Energy Bound).',
    labUrl: `${REPO_BLOB}/ROADMAP.md`,
    tutorPrompt: 'I\'m exploring World Science U masterclasses. What is Steven Weinberg\'s "anthropic bound" on dark energy, and how will we simulate counterfactual universes in Phase 8?'
  }
];

export const GLOSSARY = [
  {
    term: 'Scale Factor (a)',
    analogy: 'How stretched the balloon is right now compared to today.',
    detail: 'Today, a = 1. When the universe was half its current linear size (about 7.8 billion years ago), a = 0.5. All cosmic expansion laws track how a grows over time.'
  },
  {
    term: 'Redshift (z)',
    analogy: 'Our cosmic time machine — how much stretching turned ancient light redder.',
    detail: 'Linked to scale factor by a = 1 / (1 + z). z = 0 means right here, right now. z = 1 means 7.8 billion years ago. DESI\'s farthest ruler at z = 2.33 looks back ~10.9 billion years.'
  },
  {
    term: 'Hubble Parameter H(z)',
    analogy: 'The universe\'s speedometer at any moment in history.',
    detail: 'Measures how fast space stretches per unit distance at redshift z. Today\'s value H0 (~67–73 km/s/Mpc) is at the heart of the famous Hubble Tension.'
  },
  {
    term: 'Dark Energy & w(z)',
    analogy: 'The "pushiness knob" of empty space making expansion speed up.',
    detail: 'w is the ratio of pressure to energy density. Matter has w = 0. Constant Dark Energy (Einstein\'s Lambda) has w = -1. Weakening dark energy has w > -1; "phantom" dark energy has w < -1.'
  },
  {
    term: 'BAO (Frozen Sound Waves)',
    analogy: 'A 490-million-light-year ruler frozen into galaxy spacing after the Big Bang.',
    detail: 'Sound waves rippled through the hot primordial plasma until the universe cooled at 380,000 years, freezing a characteristic spacing between galaxies that DESI measures across time.'
  },
  {
    term: 'Type Ia Supernovae ("Standard Candles")',
    analogy: 'Identical 100-watt cosmic lightbulbs exploding across billions of light-years.',
    detail: 'White dwarfs that accrete matter until hitting a crisp mass threshold explode with nearly uniform peak luminosity, letting Pantheon+ and DES measure cosmic distances by apparent dimness.'
  },
  {
    term: 'CMB (Cosmic Microwave Background)',
    analogy: 'A baby picture of the entire universe taken at 380,000 years old.',
    detail: 'The oldest light in existence, mapped by ESA\'s Planck satellite. Its tiny hot/cold spots preserve the quantum seeds of galaxies and pin down early-universe physics to 0.03%.'
  },
  {
    term: 'Cosmic Chronometers',
    analogy: 'Ancient passive galaxies acting like synchronized clocks across cosmic history.',
    detail: 'By comparing the ages of "red-and-dead" galaxies at slightly different redshifts, astronomers measure H(z) directly without relying on supernovae or sound waves.'
  },
  {
    term: 'Bayesian Evidence (ln Z) & Occam\'s Razor',
    analogy: 'A "complexity tax" that stops overly wiggly curves from fooling us.',
    detail: 'Instead of grading a theory only at its luckiest knob setting, ln Z averages across all allowed knob settings. A model with extra parameters (like w0 and wa) must fit dramatically better to win.'
  },
  {
    term: 'Sigma (σ) Significance',
    analogy: 'How surprising a pattern would be if the boring standard theory were actually true.',
    detail: '2σ happens ~5% of the time by fluke; 3σ is ~0.3% (intriguing clue); 5σ (~1 in 3.5 million) is the gold-standard physics discovery threshold.'
  },
  {
    term: 'Gaussian Process (GP)',
    analogy: 'Letting the telescope data draw its own smooth curve without forcing a formula.',
    detail: 'Used in Cycle 2 to reconstruct dark energy w(z) directly from data without forcing a straight line that can create fake phantom-divide crossings.'
  },
  {
    term: 'Jackknife & Null Injection',
    analogy: 'Skeptic torture tests: delete slices or inject fake boring universes to catch mirages.',
    detail: 'If deleting one single redshift slice destroys your "breakthrough," or if fake Lambda-CDM universes produce the same pattern 20% of the time, it isn\'t new physics yet.'
  },
  {
    term: 'CCBH (Cosmologically Coupled Black Holes)',
    analogy: 'What if black holes swell as space expands (M ∝ a^k) and power dark energy?',
    detail: 'Tested rigorously in Cycle 3! While k < 3 mimics dark energy in galaxy/SN data, 259 real LIGO colliding black holes would have been born impossibly light (below 2 solar masses), falsifying k = 3 at 6.70σ.'
  },
  {
    term: 'Gravitational Waves (GWTC)',
    analogy: 'Spacetime ripples recorded like cosmic audio when black holes collide.',
    detail: 'LIGO/Virgo/KAGRA measure chirping waves from merging black holes, directly weighing their masses across billions of light-years.'
  },
  {
    term: 'Symbolic Equation Discovery',
    analogy: 'Letting a computer combine math LEGO blocks to invent brand-new laws of cosmic expansion.',
    detail: 'Tested 341 unique expansion equations in Cycle 4 — discovering ((p0 / x))^x, a 1-parameter law that predicts unseen DESI galaxy data at chi2 = 10.62 vs Lambda-CDM 37.85.'
  },
  {
    term: 'Structure Growth (f·sigma8 & S8)',
    analogy: 'Measuring how fast gravity clumps galaxies together instead of just how fast space stretches.',
    detail: 'Cycle 4 added 24 Redshift-Space Distortion measurements to break the tie between uncoupled dark energy (S8 ~ 0.80) and dark-matter-to-dark-energy transfer (S8 ~ 0.75).'
  },
  {
    term: 'Cosmic Inflation & (n_s, r)',
    analogy: 'Hyper-fast stretching in the first 10^-35 seconds that turned quantum jitters into galaxies.',
    detail: 'Tested in Cycle 5 across 9 public CMB/BK18/BAO archives: scalar tilt n_s measures scale dependence (~0.965–0.974) and r measures primordial gravity waves (<0.035). Pure CMB supports Starobinsky R^2, while DESI+LCDM shifts n_s right unless late dark energy evolves.'
  },
  {
    term: 'Mukhanov-Sasaki Freeze-Out',
    analogy: 'A vibrating microscopic quantum string gets stretched wider than the cosmos and freezes solid.',
    detail: 'While inside the horizon (k >> aH), Bunch-Davies quantum modes oscillate. Once stretched outside k = aH during inflation, they freeze into permanent classical density seeds that grew into today\'s cosmic web.'
  },
  {
    term: 'Big Bang Nucleosynthesis (BBN) & Deuterium Bottleneck',
    analogy: 'A 4-minute cosmic oven where blazing photons shatter Deuterium until the cosmos cools enough to snap neutrons into Helium.',
    detail: 'Tested in Cycle 6 with 63-reaction networks (PRyMordial + pynucastro + CAMB): n/p freeze-out occurs at t ~ 1 s, the Deuterium Bottleneck breaks at t = 248 s (T = 72 keV), forging 24.7% He-4 and 75.3% Hydrogen.'
  },
  {
    term: 'Cosmic Lithium Problem',
    analogy: 'Standard BBN nails Hydrogen, Helium, and Deuterium to sub-percent precision — yet predicts 3.5x too much Lithium-7.',
    detail: 'Cycle 6 proved via a 12-reaction nuclear Jacobian that all nuclear rate uncertainties combined add only ±3.3% (a 10.8σ gap), pointing to stellar depletion or exotic early-universe physics.'
  },
  {
    term: 'Entropy & Arrow of Time',
    analogy: 'Energy naturally spreads out — and living complexity thrives by riding that downhill flow.',
    detail: 'Because the Big Bang started in an extraordinarily low-entropy state, energy flows from hot stars to cold space, fueling chemistry, evolution, and consciousness.'
  },
  {
    term: 'Weinberg Anthropic Bound',
    analogy: 'Building sandcastles before a rising cosmic tide wipes the beach flat.',
    detail: 'If empty space held 114x more dark energy (Lambda), the universe would accelerate apart before 1% of Milky-Way galaxies could collapse. Weinberg (1987) predicted Lambda ~ 16x observed, putting us comfortably near the 6.2nd percentile.'
  },
  {
    term: 'Habitable Island (Lambda, Q_prim)',
    analogy: 'A safe valley squeezed between a desert that never builds cities and an earthquake zone where planets get bumped out.',
    detail: 'Across 2,025 simulated universes, habitable cosmoses cover 41.19% of the (Lambda, Q) plane — bounded below by Weinberg freeze-out / atomic cooling and above by stellar flybys disrupting 1 AU orbits above Q > 48.4x Q_obs.'
  },
  {
    term: 'Hoyle Resonance Self-Regulation',
    analogy: 'A pressure-cooker thermostat inside dying stars — gravity squeezes hotter until fusion balances it.',
    detail: 'Self-regulating stellar cores widen the carbon+oxygen Hoyle window 1.5x (0.08 -> 0.12 MeV), yet shifting it further still leaves pure Carbon (negative) or blasts straight into lifeless Neon (positive).'
  },
  {
    term: 'Relativistic Dirac-Coulomb X2C',
    analogy: 'Einstein’s speed limit tugging inner electrons tighter around oxygen nuclei, slightly loosening water bonds.',
    detail: 'Exact two-component relativistic DFT in PySCF shows inner 1s electrons contract at higher fine-structure constant alpha_em, softening water O-H bonds by -6.71% at 12x alpha_0 and triggering Iron 1s collapse past alpha/alpha_0 = 5.27.'
  },
  {
    term: 'Fine-Structure Constant (alpha ≈ 1/137)',
    analogy: 'The guitar-string tension of the universe — setting how tightly electrons grip nuclei and what musical notes starlight plays.',
    detail: 'By computing ab initio PySCF X2C sensitivities for Be->Hg optical clocks and NH3/CH3OH quantum tunneling, we directly test whether the universe’s guitar has drifted out of tune over 13.8 billion years.'
  },
  {
    term: 'MICROSCOPE Equivalence Principle',
    analogy: 'Galileo dropping a titanium and platinum ball in orbit to check for a hidden dark-energy magnet.',
    detail: 'MICROSCOPE bounded free-fall differences to 15 decimal places (eta < 6.9e-15), killing linear dark-energy EM couplings above |zeta_alpha| > 2.5e-6 — leaving quadratic valley attractors (DS_Noon_Quadratic) as the clean escape hatch.'
  },
  {
    term: 'Zero-Silk-Distortion Hubble Bridge',
    analogy: 'Shrinking the early universe’s sound-wave ruler without blurring its crisp baby photo.',
    detail: 'Shifting alpha (+4.46%) and electron mass m_e (-4.38%) together at 380,000 years shrinks r_d while preserving CMB Silk damping, pulling H0 from 67.05 up to 70.96 km/s/Mpc (+8.71 lnZ with SH0ES).'
  },
  {
    term: 'Scale Factor a(t)',
    tag: 'Stage 1',
    analogy: 'The universal stretch dial on the raisin-bread dough of spacetime — set to 1.000 today and 0.500 when all unglued distances were half as big.',
    detail: 'Rewinding from a = 1 to 10^-32 shrinks our 46.16 Gly observable bubble proportionally without needing an empty room outside to explode into.'
  },
  {
    term: 'Particle Horizon R_p(t)',
    tag: 'Stage 1',
    analogy: 'How far light could possibly carry news since t = 0 — even when our whole future universe fits in a 1 cm fingertip (t = 2.01e-38 s), light had only traveled 1.21e-29 m.',
    detail: 'Dividing our shrinking observable sphere by R_p(t) proves a 1 cm fingertip held 5.70 × 10^80 disconnected causal patches!'
  },
  {
    term: 'Thermal Species g_*(T)',
    tag: 'Stage 1',
    analogy: 'How many particle types (photons, electrons, quarks, W/Z/Higgs) are hot enough to bounce around like light as you rewind past QCD and Electroweak thresholds.',
    detail: 'g_*(T) climbs from 3.38 today to 106.75 above 100 GeV; ignoring it (constant g_*) overpredicts early temperature at a = 10^-29 by 3.004x.'
  },
  {
    term: 'Cosmic Age Crisis',
    tag: 'Stage 1',
    analogy: 'An impossible birth certificate where the cosmos ends up younger than the oldest stars inside the Milky Way.',
    detail: 'Dropping Dark Energy gives t0 = 9.68 Gyr (EdS) or 11.67 Gyr (Open) — contradicting ~13.5 Gyr stars, whereas DESI2+Planck+CC+Pantheon+ yields 13.751 (+0.016/-0.014) Gyr.'
  },
  {
    term: 'Kretschmann Curvature (K)',
    tag: 'Stage 2',
    analogy: 'The true "tidal torture thermometer" of spacetime — squaring all 4D bending so negative and positive stretches never cancel out.',
    detail: 'Even when radiation tricks Ricci scalar R into looking tiny (R^2/K = 2.89e-57), Kretschmann K explodes by 5.726e+245x from Today to the Planck density wall (tide = 4.90e87 m/s^2 across 1.7 m, ripping protons at 2.43e72 m/s^2).'
  },
  {
    term: 'Strong Energy Condition (SEC)',
    tag: 'Stage 2',
    analogy: 'Gravity\'s one-way focusing lens (rho + 3P/c^2 > 0) — pressure adds weight, so even hot radiation pulls trajectories inward twice as hard.',
    detail: 'Real data flips SEC at z_SEC = 0.668 [0.655, 0.678] (~7.5 Gyr). Earlier than that, Raychaudhuri focusing plus any lumpiness/shear (sigma^2 ~ a^-6) crushes the funnel sooner instead of dodging t = 0.'
  },
  {
    term: 'Heisenberg-Schwarzschild Collision',
    tag: 'Stage 2',
    analogy: 'Shrinking a photon\'s fuzzy quantum wave until its own concentrated energy turns it into a black hole that swallows itself.',
    detail: 'At t = 2.293e-44 s (E = 8.63e18 GeV), R_s = lambda_C locks a minimum scale sqrt(2)*l_P. Even earlier at t = 4.624e-43 s, the entire causal horizon shrinks inside one thermal photon\'s wavelength.'
  },
  {
    term: 'Borde–Guth–Vilenkin (BGV) Theorem',
    tag: 'Stage 2',
    analogy: 'Trying to outrun an endless expanding cosmic past still hits a mathematical starting line if you look backward along your own motion.',
    detail: 'Even though real BK18 + DESI2 bounds (r < 0.0349) cap our hot plasma at 1.74e-12 rho_Planck (t_re >= 7.06e-39 s), Earth\'s 370 km/s CMB motion gives <= 7.391 past e-folds before a past boundary!'
  },
  {
    term: 'Wick Rotation (Imaginary Time t = -i tau)',
    tag: 'Stage 3',
    analogy: 'Multiplying time by i = sqrt(-1) flips Einstein\'s minus sign into a plus — turning time into a fourth spatial direction at cosmic birth.',
    detail: 'On Hawking-Hartle\'s smooth S^4 Euclidean cap (a(tau) = sin(H tau)/H), tidal curvature stays finite (K = 24 H^4) right down to a = 0, then rotates 90° at the equator (H a = 1) into real cosmic inflation.'
  },
  {
    term: 'Hartle–Hawking South Pole',
    tag: 'Stage 3',
    analogy: 'Asking what happened "before" the Big Bang is like standing at Earth\'s South Pole and asking what lies further south.',
    detail: 'Only exact slope da/dtau|_0 = 1.000 cancels the 1/tau^4 conical pole (2.54e-6 4D Riemann precision). Even a 1% pinch (alpha = 0.99) triggers a 94.3x tidal spike (1.76M x at alpha = 0.50).'
  },
  {
    term: 'Wheeler–DeWitt Quantum Tunneling',
    tag: 'Stage 3',
    analogy: 'A baby universe cannot shrink below radius 1/H in real time — so quantum waves tunnel across the forbidden gap from 0 to 1/H.',
    detail: 'Because gravity\'s Euclidean kinetic term carries a minus sign, Hartle-Hawking amplifies across the barrier (P ~ exp(+S_dS), 10^+10.77 at sigma=14) while Vilenkin decays (exp(-S_dS), 10^-13.53).'
  },
  {
    term: 'Picard–Lefschetz Ripple War',
    tag: 'Stage 3',
    analogy: 'Choosing the wrong boundary condition at birth flips quantum ripples from calm ocean waves into an exploding storm.',
    detail: 'Our DOP853 test shows naive Dirichlet contours pick FLT saddle N_++ with runaway perturbation weights (+1.00..+11.93 at ell=2..16), whereas Hawking\'s smooth South Pole picks N_+- and locks in stable Bunch-Davies waves (-1.00..-11.93).'
  },
  {
    term: 'Loop Quantum Cosmology (LQC) Bounce',
    tag: 'Stage 4',
    analogy: 'Space is woven out of tiny indivisible quantum tiles — squeeze it to max tile density (0.409 rho_Planck) and gravity flips into a trampoline.',
    detail: 'Modified Friedmann H^2 = (8*pi*G/3)*rho*(1 - rho/rho_crit) turns gravity repulsive above 0.40 rho_crit and triggers super-inflation above 0.50 rho_crit, rebounding at finite curvature K = 1,269 l_P^-4 (1.86e142 m^-4, 2.9e-7 4D Riemann err) instead of crashing to infinity.'
  },
  {
    term: 'Barbero–Immirzi Area Gap',
    tag: 'Stage 4',
    analogy: 'The smallest non-zero pixel size of curved spacetime area in Loop Quantum Gravity, setting the exact ceiling where collapse bounces.',
    detail: 'With black-hole entropy calibration gamma_BI = 0.23753, the area gap is 5.17 l_P^2 and rho_crit = 0.4092 rho_Planck. Red-Team D1 shows sweeping gamma in [0.12, 0.35] shifts rho_crit by 24.8x while preserving c_s^2 = +1 (no phantom ghost).'
  },
  {
    term: 'Bianchi-I Quantum Kasner Shift',
    tag: 'Stage 4',
    analogy: 'When a lumpy collapsing universe bounces, its three axes rebound at different moments and swap stretch directions without ripping apart.',
    detail: 'Exact Ashtekar-Wilson-Ewing 3-axis Bianchi-I LQC ODEs (H_constr <= 7.4e-11) show even 50x shear domination bounces with finite Weyl^2 (146.7 l_P^-4), cutting peak matter density 56.8x (1.000 -> 0.0176 rho_crit) while reversing volume cleanly.'
  },
  {
    term: 'Ekpyrotic BKL Erasure & Tolman BH Trap',
    tag: 'Stage 4',
    analogy: 'Squeezing slowly with ultra-stiff negative energy irons out cosmic lumpiness by 10^-100 — otherwise old black holes would swallow the bounce.',
    detail: 'Ekpyrotic super-stiff contraction (w = 11 for c_ek = 6) crushes shear by 1.7e-100 (whereas radiation/dust collapse into 1.000 BKL chaos). Without pre-bounce smoothing, our 46.2 Gly sky shrinks to 8.08 um at rho_crit — 1.1e9x smaller than a 3 M_sun black hole!'
  },
  {
    term: 'Zero-Net-Energy Tunneling (Vilenkin)',
    tag: 'Stage 5',
    analogy: 'A universe bought on a perfect zero-interest loan: positive vacuum cash (+E) equals negative gravitational debt (-E), summing to exact $0.00.',
    detail: 'Closed S^3 GR locks E_mat + E_grav = 0 to 2.84e-14 over 60 e-folds (10^78x growth). Requiring an outgoing expanding wave (J err 1.51e-7) yields exp(-S_dS) (slope -1.961) vs Hawking exp(+S_dS) (+2.041) — fixing N->0 while biasing birth toward the Planck wall!'
  },
  {
    term: 'Coleman–De Luccia (CDL) Bubble',
    tag: 'Stage 5',
    analogy: 'Superheated water flashing into a steam bubble that expands at nearly light speed — and gravity actually makes the boiling faster!',
    detail: 'Exact O(4) DOP853 shooting (f_err <= 8.3e-15, shoot_res 1.8e-7) drops B_CDL from 963.5 -> 516.8 as g goes 0 -> 2 before Hawking-Moss takes over past beta_JS = 4. Every CDL bubble is open (Omega_k > 0); real exp10 DESI2+Planck+CC+PP favors +0.0030, needing N_in >= 63.04 e-folds.'
  },
  {
    term: 'Eternal Inflation & R_crit = 0.408',
    tag: 'Stage 5',
    analogy: 'Rolling downhill with quantum dice that occasionally bounce you higher — and every lucky upward jump gets rewarded with e^(3N) extra space!',
    detail: 'Exact Fokker-Planck eigenvalues (grid err 1.45e-4) + 12,000 Langevin walkers (7.3% diff) trigger volume-eternal fractals at R = 1/sqrt(6) = 0.408. Real SPA+BK18+DESI2 puts Starobinsky_R2 at 1.82e-13 rho_Planck (safely sub-Planckian!).'
  },
  {
    term: 'Measure Problem & BGV Past Limit',
    tag: 'Stage 5',
    analogy: 'Counting pockets inside an infinite fractal depends entirely on your clock — and even forever-forward inflation still hits a past starting line.',
    detail: 'Proper-time cutoff swings pocket ratios by 10^13.0x by t = 40 (Youngness Paradox) vs 1.0x for scale-factor cutoff. Meanwhile, Earth\'s real CMB dipole caps past expansion at <= 7.391 e-folds (BGV theorem: future-eternal, NOT past-eternal!).'
  },
  {
    term: 'Cosmic Variance Wall',
    tag: 'Stage 6',
    analogy: 'Trying to prove a die is loaded when the universe only lets you roll it 5 times — no better telescope can add more skies!',
    detail: 'At multipole ell=2 (quadrupole), only 2*ell+1 = 5 independent patterns exist on the whole sky (63% error!). In 2,000 pure-LCDM nulls, Planck\'s 0.22x quadrupole happens 9.4% of the time and best IR cutoff (+0.37 lnL) is beaten 22.9% of the time.'
  },
  {
    term: 'Primordial Non-Gaussianity (f_NL)',
    tag: 'Stage 6',
    analogy: 'Checking whether baby-universe ripples follow a pure symmetrical bell curve (inflation) or skewed 3-point triangles (colliding Ekpyrotic fields).',
    detail: 'Planck 2018 IX measures f_NL^local = -0.9 +/- 5.1 (equil -26+/-47, ortho -38+/-24). Single-field inflation predicts +0.015; classic bending 2F Ekpyrotic loses -2.04 lnZ. Future SPHEREx/LSS (sigma ~ 1.0) nails f_NL=6 at 100% >=3 sigma!'
  },
  {
    term: 'B-Modes & LiteBIRD Tie-Breaker',
    tag: 'Stage 6',
    analogy: 'Tiny curling swirl patterns in polarized Big Bang light — the smoking gun for gravitational waves from creation.',
    detail: 'BK18 kills Chaotic Phi^2 (r=0.144, -42.54 lnZ). Next-gen Simons Observatory (sigma_r=0.003) catches SYM0 arctan^2 at >=3 sigma 72% of the time; LiteBIRD (0.001) nails SYM0 at 100% >=5 sigma and Starobinsky R^2 at 71% >=3 sigma!'
  }
];

export const LAB_HIGHLIGHTS = {
  headline: 'Cycle 14 (ALL 6 SPINE STAGES COMPLETE — Stage 6: The Reality Check!): Exact CAMB vs Planck R3 (0.12%), A vs B vs C Showdown & [Interactive Simulator](https://rbrossiii-lang.github.io/cosmic-engine/toys/stage6_reality_check.html)!',
  metrics: [
    { label: 'CAMB vs Planck R3', value: '0.123% med', sub: 'Exact TT match (l=2..2000, max 0.495%)! Kills Phi^2 (-43), FLT N++ (-1000) & 1F Ekp (-285k).' },
    { label: 'Obs Leader (Modern)', value: '+5.98 lnZ', sub: 'C2 CDL Open arctan^2 leads SPA+BK18+DESI2+Omega_k; PureCMB flips back to R^2 (+1.26 P18)!' },
    { label: 'Low-l & Cosmic Luck', value: 'LEE p = 22.9%', sub: 'Stage 4 BD LQC hits D_2=2,418 uK^2 (10.7x Planck\'s 226); 2,000 nulls explain IR cutoff!' },
    { label: 'LiteBIRD / LSS Verdict', value: '100% / 71%', sub: 'LiteBIRD nails SYM0 (>=5 sig) 100% & R^2 (>=3 sig) 71%; SPHEREx nails f_NL=6 at 100%!' }
  ],
  plots: [
    {
      title: 'Stage 6: Exact CAMB Boltzmann Spectra vs. Real Planck 2018 R3 & BK18',
      cycle: 'Cycle 14 · exp15',
      caption: 'Low-ell Planck TT deficit vs Stage 4 LQC BD excess (2,418 uK^2), full acoustic peaks (0.123% med err, 1F Ekpyrotic clipped), real BK18 B95/150 bandpowers, and low-ell k-scale scan.',
      src: `${REPO_RAW}/results/exp15_stage6_reality_check/fig1_planck_tt_and_bk18_bb.png`
    },
    {
      title: 'Stage 6: Grand Unified Bayesian Evidence Showdown (Theories A vs B vs C)',
      cycle: 'Cycle 14 · exp15',
      caption: 'Stacked dln Z across SPA+BK18+DESI2, exp10 Omega_k, Planck IX f_NL, and low-ell Planck TT alongside the 6-archive heatmap exposing the pure-CMB vs DESI2 dichotomy.',
      src: `${REPO_RAW}/results/exp15_stage6_reality_check/fig2_unified_bayesian_scoreboard.png`
    },
    {
      title: 'Stage 6: Future Telescope Verdict (SO, LiteBIRD, SPHEREx & Cosmic Variance)',
      cycle: 'Cycle 14 · exp15',
      caption: 'BK18 vs SO/LiteBIRD r likelihoods, Planck 2018 IX f_NL^local (-0.9+/-5.1), 2,500-trial MC discovery odds heatmap, and the unbeatable sqrt(2/(2l+1)) Cosmic Variance wall.',
      src: `${REPO_RAW}/results/exp15_stage6_reality_check/fig3_future_telescopes_and_fnl.png`
    },
    {
      title: 'Stage 6 Red-Team: 2,000 Cosmic-Variance Nulls, Omega_k & Late-DE Rescue',
      cycle: 'Cycle 14 · exp15',
      caption: 'Look-Elsewhere CDF (real Planck +0.37 lnL, p=22.9%), real exp10 open Omega_k=+0.003 (-4.13 chi2), exp06 SR_Best_1p healing R^2 (2.64->1.63 sig), and pre-bounce trap audit.',
      src: `${REPO_RAW}/results/exp15_stage6_reality_check/fig4_redteam_cv_nulls_and_de_rescue.png`
    },
    {
      title: 'Stage 5 Archive: Zero-Net-Energy Ledger & Vilenkin Outgoing-Wave WDW',
      cycle: 'Cycle 13 · exp14',
      caption: 'Closed S^3 balance over 60 e-folds (2.84e-14), dynamic Starobinsky reheating (3.22e-8), DOP853 WDW barrier wavefunctions (J err 1.51e-7), and exact WKB sign flip.',
      src: `${REPO_RAW}/results/exp14_tunneling_eternal_inflation/fig1_zero_energy_and_vilenkin_wdw.png`
    },
    {
      title: 'Stage 4 Archive: LQC Modified-Friedmann Bounce & 4D Riemann Curvature Audit',
      cycle: 'Cycle 12 · exp13',
      caption: 'Scale factor hourglass throat, repulsive flip (0.40 rho_c) & super-inflation (0.50 rho_c), and 4D Riemann verification confirming finite K_max = 1,269 l_P^-4 vs GR singularity.',
      src: `${REPO_RAW}/results/exp13_quantum_bounce/fig1_lqc_bounce_and_4d_riemann.png`
    }
  ],
  fallbackCycles: [
    {
      title: 'Cycle 14 — 2026-12-19 (Mission Spine Stage 6 COMPLETE: The Reality Check — Theories A vs B vs C!)',
      bullets: [
        'Ingested official Planck 2018 R3 TT/TE/EE power spectra (data/planck_r3/, fetch_data.sh [9/9]) and built unified exact CAMB 2.0.5 showdown engine (src/origin_showdown.py + exp15) + Interactive Stage 6 Simulator (https://rbrossiii-lang.github.io/cosmic-engine/toys/stage6_reality_check.html): CAMB matches Planck R3 TT (l=2..2000) to 0.123% median / 0.495% max!',
        'Kills Chaotic Phi^2 (-42.54 lnZ), unstable FLT N++ (-999.94), and 1-field Ekpyrotic (-284,827). On full SPA+BK18+DESI2+Omega_k+f_NL+Low-l, C2 CDL Open SYM0 leads (+5.98 lnZ, 397:1) over A2 HH SYM0 (+3.55), B2 LQC IR-cut (+3.33), C1 CDL Open R^2 (+2.44), & B4b 2F Ekpyrotic Smooth (+1.66) — while PureCMB flips back to R^2 (+1.26 P18, +0.82 SPA) and SR_Best_1p heals R^2 (2.64 -> 1.63 sigma at N_*=55)!',
        'Honest Red-Team: Stage 4 BD LQC amplifies D_2 = 2,418 uK^2 (10.7x Planck\'s 226), 2,000 pure-LCDM nulls yield p_quad=9.4% & LEE p=22.9% (+0.37 vs 95% +1.52), and 2,500 MC forecasts prove LiteBIRD nails SYM0 (100% >=5 sig) & R^2 (71% >=3 sig) while SPHEREx/LSS catches f_NL=6 Ekpyrotic at 100%!'
      ]
    },
    {
      title: 'Cycle 13 — 2026-12-18 (Mission Spine Stage 5: Theory C — Quantum Tunneling & Eternal Inflation & Interactive Simulator)',
      bullets: [
        'Built zero-net-energy Hamiltonian verifier, DOP853 Vilenkin outgoing-wave WDW solver, coupled O(4) Coleman-De Luccia shooting engine, and Fokker-Planck + 12k Langevin simulator (src/tunneling_eternal.py + exp14) + Interactive Stage 5 Simulator (https://rbrossiii-lang.github.io/cosmic-engine/toys/stage5_tunneling_eternal.html).',
        'Closed S^3 holds E_net = 0 to 2.84e-14 over 60 e-folds (3.22e-8 across dynamic Starobinsky reheating), Vilenkin flips Hawking odds (-1.961 vs +2.041, J err 1.51e-7), and gravitational CDL shooting (shoot_res 1.80e-7, f_err <= 8.3e-15) tracks monotonic B_CDL suppression 963.5 -> 516.8.',
        'Real SPA+BK18+DESI2 puts Starobinsky_R2 eternal onset at 1.82e-13 rho_Pl (MC vs FP 7.3%, R_crit = 0.408); Red-Team flags 10^13.0x Youngness Paradox swing, real exp10 open Omega_k = +0.0030 (N_in >= 63.04), Vilenkin Planck bias 10^9.18e11x, and Earth BGV <= 7.391 e-folds (NOT past-eternal!).'
      ]
    },
    {
      title: 'Cycle 12 — 2026-12-18 (Mission Spine Stage 4: Theory B — The Quantum Bounce & Interactive Simulator)',
      bullets: [
        'Built exact Loop Quantum Cosmology holonomy-modified Friedmann (rho_crit = 0.4092 rho_Pl, t_B = 9.71e-45 s), 3-axis Bianchi-I LQC, Ekpyrotic BKL erasure, and Mukhanov-Sasaki bounce engine (src/quantum_bounce.py + exp13) + Interactive Stage 4 Simulator (https://rbrossiii-lang.github.io/cosmic-engine/toys/stage4_quantum_bounce.html): 4D Riemann audit confirms K_max = 1,269 l_P^-4 (2.92e-7 err) while gravity flips repulsive above 0.40 rho_crit.',
        'Exact Ashtekar-Wilson-Ewing Bianchi-I LQC (H_constr <= 7.4e-11) proves even 50x shear domination bounces with finite Weyl^2 (146.7 l_P^-4, 56.8x peak matter drop & Kasner shift), while Ekpyrotic super-stiff contraction (c=6, w=11) crushes shear by 1.7e-100 against radiation/dust BKL collapse.',
        'Confronted real SPA+BK18+DESI2 + exp10 curvature bounds: LQC+Starobinsky_R2 solves Stage 3\'s N->0 paradox for +vel phi_B >= -4 (placing ell_LQC = 7.5-33.6 in Planck\'s low-ell window at N_inf = 67.5-69), single-field Ekpyrotic fails at n_s = 3.11 without a 2nd field, and Red-Team D3 proves an 8.08 um radiation bounce sky is 1.10e9x smaller than one 3 M_sun black hole!'
      ]
    },
    {
      title: 'Cycle 11 — 2026-12-17 (Mission Spine Stage 3: Hawking\'s "No-Boundary" & Interactive Visual Explorer)',
      bullets: [
        'Built Wick-rotated S^4 geometry, DOP853 Wheeler-DeWitt, complex HH instanton, and Picard-Lefschetz stability engine (src/no_boundary.py + exp12) + Interactive Stage 3 Simulator (https://rbrossiii-lang.github.io/cosmic-engine/toys/stage3_no_boundary.html): 4D Riemann audit confirms K = 24 H^4 down to tau = 0.05 (2.54e-6 err), while even a 1% cone pinch (0.99) triggers a 94.3x tidal spike (1.76Mx at 0.50).',
        'Solved exact Wheeler-DeWitt tunneling across 0 < H*a < 1 (WKB err <= 3.81e-16, |Psi_HH|^2 = 10^+10.77 vs Vilenkin 10^-13.53 at sigma=14) and complex fuzzy instantons (Im(b)/|b| <= 4.85e-16) against real SPA_BK18_DESI2 archives: Starobinsky_R2 (S_dS = 2.12e12, r=0.0036) & SYM0_Arctan2 (7.00e11) pass BK18 while Phi^2 (r=0.144) fails, and exp10 DESI2 curvature requires N >= 63.85 e-folds.',
        'Red-Team audited the 2017-2024 Picard-Lefschetz debate (Cauchy diff = 1.47e-13): DOP853 tensor modes (ell=2..16) prove FLT Dirichlet N_++ gives runaway +1.00..+11.93 while Hawking regular N_+- locks Bunch-Davies -1.00..-11.93 (1.37e-12 err), alongside quantifying the N -> 0 Short-Inflation Paradox (+2.70e12 ln P).'
      ]
    },
    {
      title: 'Cycle 10 — 2026-12-16 (Mission Spine Stage 2: Hitting the Singularity Wall & Interactive Simulator)',
      bullets: [
        'Built verified 4D Christoffel-Riemann & Raychaudhuri solver (src/singularity_wall.py + exp11, max_K_err = 9.56e-8) + Interactive Stage 2 HTML Simulator (https://rbrossiii-lang.github.io/cosmic-engine/toys/stage2_singularity_wall.html): Kretschmann K explodes by 5.726e+245x (tide_proton = 2.425e72 m/s^2 at rho_P) while Milne gives K = 8.31e-15 (exact 0) and pure radiation tricks R ~ 0.',
        'Integrated Raychaudhuri focusing with Bianchi-I shear (max_friedmann_err <= 8.03e-9): real DESI2+Planck+CC+PP flips SEC at z_SEC = 0.668 [0.655, 0.678], zero trajectories bounce across shear 0..0.20 (-4.04 Gyr faster crunch!) or closed Omega_k, and BBN-safe 1e-22 shear unleashes Weyl^2 = 1.16e139 m^-4 at t_Planck.',
        'Pinned chronological 8-wall breakdown: Horizon = Photon Wave breaks first at 4.624e-43 s (8.58 t_P, 924 bits; GUT g*=1000 pushes it to 1.42e-42 s), followed by Curvature (5.97e-44 s), Action=1 hbar (3.81e-44 s), Heisenberg-BH (2.29e-44 s at sqrt(2)*l_P), 1-bit (1.52e-44 s), and rho_P (9.31e-45 s). Real SPA+BK18+DESI2 (r < 0.0349) caps hot plasma at 1.74e-12 rho_Planck (t_re >= 7.06e-39 s), yet BGV proves a past boundary (Earth <= 7.391 e-folds).'
      ]
    },
    {
      title: 'Cycle 9 — 2026-12-15 (Mission Spine Stage 1: Rewinding the Cosmic Clock & Interactive Simulator)',
      bullets: [
        'Built verified SM thermal FLRW solver (src/clock_rewind.py + exp10) + standalone Interactive Simulator (https://rbrossiii-lang.github.io/cosmic-engine/toys/stage1_rewinding_clock.html): matches CAMB to +0.0023% in t0 (13.7972 Gyr), 0.00014% in observable horizon (46.162 Gly), and PRyMordial BBN T(t) within 0.234%.',
        'Real-data MCMC (DESI DR2 + Planck + 32 CC + Pantheon+) yields t0 = 13.751 (+0.016/-0.014) Gyr with DE takeover at z_acc = 0.663 (~7.7 Gyr), while No-DE universes (EdS 9.677 Gyr, Open 11.665 Gyr) die younger than 13.5 Gyr Milky Way stars and fail even zero-CMB/zero-SN DESI2+CC (chi2 = 1600.6 vs 26.9).',
        'Killed the Fingertip Explosion myth: shrinking our 46.16 Gly observable bubble to 1 cm (t = 2.01e-38 s) packs 5.70e80 disconnected causal horizons, DESI2+Planck bounds whole volume >= 4,390x observable sphere, and constant-g_* overpredicts early T by 3.004x.'
      ]
    },
    {
      title: 'Cycle 8 — 2026-12-15 (Horizon III Phase 9: Quantum-to-Cosmos Fine-Structure Bridge Across 5 Scales)',
      bullets: [
        'Computed ab initio PySCF X2C Be->Hg clock ladder (Hg 5d->6s K = -1.616), NH3 umbrella DVR (K_mu = -4.10), CH3OH Mathieu torsion (K_mu = +32.38), and novel X2C relativistic tunneling shift proving CH3OH is 47x cleaner than NH3 against alpha-contamination!',
        'Late-time 5-scale Bayesian arena: Yb+ optical clocks pin linear DE couplings to |zeta| < 1.9e-8, whereas Damour-Polyakov quadratic coupling (DS_Noon_Quadratic) evades clocks & MICROSCOPE WEP with +5.40 ln Z (221:1).',
        'Early-universe Peebles+CAMB bridge pulls H0 from 67.05 -> 70.96 ± 0.77 (+8.71 ln Z w/ SH0ES; null without SH0ES); Red-Team exposes 4.69σ Keck/VLT dipole, Oklo S-R=+0.11 blindness pole, and 69.0% legacy false alarms across 200 nulls.'
      ]
    },
    {
      title: 'Cycle 7 — 2026-12-15 (Horizon II Finale — Phase 8: Weinberg Bound, Habitable Island, Stellar Hoyle Forging & Relativistic X2C Water)',
      bullets: [
        'Unified all 6 engines (src/inflation.py, PRyMordial, CAMB, Colossus, pynucastro, PySCF X2C): Weinberg flat-prior median 15.9x puts Lambda_obs at the 6.23rd percentile (1% limit 114.1x; AdS Big Crunch <4.5 Gyr below -72.68x), while CAMB+Tinker08 proves Cycle 3 neutrinos (<0.086 eV) clear the 6.5 eV galaxy-suppression wall.',
        'Evaluated 2,025 universes across (Lambda, Q_prim): the Habitable Island covers 41.19% of the plane (Q/Q_0 in [0.208, 48.4] at Lambda_obs), while Cycle 5 SR_Best_1p yields +35.4% future structure growth vs w0waCDM +116.3% kination re-growth and Phantom Big Rip at ~57 Gyr.',
        'Hydrostatic pynucastro cores widen Hoyle C+O forging 1.5x (0.080 -> 0.120 MeV) and confine alpha_em/alpha_0 to [0.758, 1.741]; PySCF X2C reveals -6.71% O-H relativistic bond softening at 12x alpha_0; 1.47% (44/3,000) pass all 6 gates, and Red-Team D3 proves the 2D Q^3 ridge reaches 90,375x Lambda_0 before Tegmark-Rees chaos kills 1 AU planets!'
      ]
    },
    {
      title: 'Cycle 6 — 2026-12-14 (Phase 7: First Three Minutes, 63-Reaction BBN, Fundamental Constants & Cosmic Lithium)',
      bullets: [
        'Ran 63-reaction PRyMordial (PRIMAT vs NACRE II), pynucastro JINA ReacLib audit, and exact CAMB YHe->r_d bridge (147.101 Mpc, -0.026% match). Standard Aver+21 + Cooke+18 + Planck18 favors SBBN decisively (dlnZ = -1.65 vs DeltaNeff), while EMPRESS+22 + Planck18 kills DeltaNeff (-1.97) and isolates lepton asymmetry xi_nu = +0.033 (+2.37 lnZ).',
        'Exact CAMB + BBN + DESI DR2 crushes the dark-radiation Hubble-tension escape hatch (best +SH0ES stalls at H0=70.10, +10.42 chi2).',
        'Mapped the fixed-G_F Hydrogen-Life Cliff (Q=0.60 MeV -> Y_p=63.9%, Q=2.20 MeV -> Y_p=0.00%) and proved via 12-reaction Jacobian (±3.3% RSS) that nuclear rate noise cannot solve the 10.8σ (3.46x) Cosmic Lithium Problem.'
      ]
    },
    {
      title: 'Cycle 5 — 2026-12-13 (Phase 6: Cosmic Inflation, 150 Symbolic Inflatons & Cross-Horizon Unification)',
      bullets: [
        'Ingested 9 public CMB/BK18/DESI archives and built exact Bunch-Davies Mukhanov-Sasaki quantum ODE + reheating PGW + 150 symbolic inflaton solvers (MS vs KG match: 1.15e-5 in n_s). Pure CMB keeps Starobinsky R^2 competitive, while DESI2 under Lambda-CDM favors 0-knob symbolic atan(phi)^2 (+3.02 lnZ, chi2=0.04).',
        'Cross-Horizon breakthrough across 21 joint Early+Late MCMC+IS chains: Cycle 4 SR_Best_1p beats Lambda-CDM by +4.43 lnZ (84:1 on Dovekie+DESI2+CC+RSD; +3.42 Pantheon+; +6.08 Union3) and pulls n_s down into 0.12σ–0.57σ agreement with Starobinsky R^2, while DS_Noon_Thawing scores +2.97 lnZ at S8 = 0.779.',
        'Red-Team killed tau and reheating escape hatches (higher tau worsens R^2 to 2.64σ; PGW caps R^2 at n_s <= 0.9681) and found global LEE p = 0.010 across 200 synthetic Starobinsky null universes.'
      ]
    }
  ]
};



