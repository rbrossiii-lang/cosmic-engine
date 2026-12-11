# Plain-English Cosmology Field Guide (High-School Physics Edition)

Welcome to your personal textbook for **Cosmic Engine**. Every concept we use in code gets translated here into everyday physics — no PhD jargon allowed without a plain-English translation.

---

## 1. What Does "The Universe Is Expanding" Actually Mean?
Imagine drawing dots on the surface of a balloon and blowing it up.
- The dots (galaxies) aren't flying *through* the rubber — the **rubber itself (space)** is stretching between them.
- The farther apart two dots are, the faster they move away from each other.
- We measure how stretched space is with one number called the **scale factor**, $a$:
  - Today, $a = 1$.
  - When the universe was half its current size, $a = 0.5$.

## 2. What Is Redshift ($z$)? (Our Cosmic Time Machine)
Light travels like a wave. As light crosses billions of light-years of stretching space, the light wave stretches too — turning bluer light redder. That stretch is called **redshift ($z$)**.
- $z = 0$ means **right now** (nearby).
- $z = 1$ means light left that galaxy when the universe was **half its current size** (about 7.8 billion years ago).
- $z = 2.33$ (DESI's farthest ruler) means **~10.9 billion years ago**!
- Formula linking them: $a = \frac{1}{1 + z}$.

## 3. The Cosmic Tug-of-War: Gravity vs. Dark Energy
Think of throwing a ball straight up on Earth:
- **Matter (ordinary stuff + invisible dark matter)** pulls inward like gravity, trying to **slow expansion down**.
- **Dark energy** pushes outward, trying to **speed expansion up**.

We measure the expansion speed at any moment in history with $H(z)$ (the **Hubble rate** — basically the universe's speedometer at redshift $z$).

## 4. What Is $w$? (Dark Energy's "Pushiness" Knob)
In physics, $w$ is the ratio of **pressure to energy density**. You don't need to memorize the derivation — just remember what the number means:
- **$w = 0$**: Normal matter / dark matter (pulls inward, slows expansion).
- **$w = -1$**: **Constant Dark Energy** (Einstein's "cosmological constant" $\Lambda$). Its density never dilutes even as space stretches, causing runaway acceleration forever.
- **$-1 < w < -1/3$**: **Weakening / Fading Dark Energy** (still pushes space apart, just less strongly than a constant).
- **$w < -1$**: **"Phantom" Dark Energy** (weirdest of all — gets *stronger* as space expands!).

In the famous **evolving dark energy model** ($w_0 w_a \text{CDM}$), we let $w$ change smoothly over time:
$$w(a) = w_0 + w_a (1 - a)$$
- $w_0$ = dark energy's pushiness **today** ($a = 1$).
- $w_a$ = how fast it has **changed** since the early universe.
- If $w_0 = -1$ and $w_a = 0$, we're back to boring, constant dark energy!

## 5. How Do Telescopes Actually Measure This? (Our 3 Cosmic Rulers)
1. **DESI (Baryon Acoustic Oscillations / "Frozen Sound Waves"):**
   Right after the Big Bang, the universe was a hot soup ringing with sound waves. When the universe cooled 380,000 years later, those sound ripples **froze in place** as a fixed spacing (~490 million light-years) between galaxies. By measuring how big that "standard ruler" looks at different redshifts $z$, DESI maps the stretching of space!
2. **Supernovae (Pantheon+ & DES-SN5YR — "Standard Candles"):**
   Type Ia supernovae are exploding white dwarf stars that detonate with almost identical peak brightness. Just like you can tell how far away a 100-watt lightbulb is by how dim it looks, astronomers use thousands of supernovae to measure cosmic distances.
3. **Planck CMB (Big Bang Afterglow):**
   A baby picture of the universe at 380,000 years old ($z \approx 1090$), locking down the exact starting conditions of the cosmos.

## 6. How Could Black Holes Be Linked to Dark Energy?
A wild, testable hypothesis (**Cosmologically Coupled Black Holes**) asks: what if black holes aren't just dead point-masses, but contain trapped vacuum energy inside them? If so, as space stretches ($a$ grows), black holes gain mass like $M \propto a^k$. When $k \approx 3$, black holes as a population behave mathematically like **dark energy** — meaning star formation and black hole births could literally power cosmic acceleration! We will test this ruthlessly against real data in Phase 4.

---
*New plain-English lessons will be appended here automatically as we unlock new math and physics in each experiment!*

---

## 7. Bayesian Evidence & Occam's Razor (Cycle 1 Lesson)
Suppose you're trying to connect 10 dots on a graph.
- A **straight line** (2 knobs: slope and intercept) gets close to the dots, with a little leftover error.
- A **wiggly 5-knob curve** can bend around to hit the dots even closer — so its raw error ($\chi^2$) will *almost always* look better!

So how do scientists avoid fooling themselves with overly flexible equations? **Bayesian Evidence ($\ln Z$)** — the mathematical version of **Occam's Razor**.
- Instead of only checking the single *best* knob setting, Bayesian Evidence averages how well a theory predicts the data across **all** its allowed knob settings.
- If a model adds 2 extra knobs ($w_0$ and $w_a$), it has to pay a "complexity tax." To truly beat standard constant dark energy ($\Lambda$CDM), evolving dark energy can't just fit slightly better — it has to fit **dramatically** better to overcome that tax.
- The **Bayes Factor** ($e^{\Delta \ln Z}$) tells you the betting odds:
  - $1\times \text{ to } 3\times$: Barely worth a mention (coin-flip territory).
  - $10\times \text{ to } 30\times$: Strong evidence.
  - $> 100\times$: Decisive — rewrite the physics textbooks!

In Cycle 1, even when evolving dark energy hit **$3.05\sigma$** in raw error on DES-SN5YR, its Bayes Factor was only **$2.0\times$** (and **$0.32\times$** on Pantheon+, actually favoring constant dark energy 3-to-1!). That's why real physicists check *both* $\sigma$ and Bayesian Evidence!

---

## 8. The "Same Star, Two Rulers" Calibration Trap (Cycle 2 Lesson)
Suppose you measure your height using a metal ruler in inches for your legs and a stretched plastic tape measure for your torso. You might think your torso grew weird!
Astronomers face the exact same trap when stitching together supernova surveys:
- **DES-Dovekie** measured ~1,620 distant exploding stars ($z > 0.1$) with one telescope (the Blanco 4m in Chile), then stitched on ~200 *nearby* supernovae ($z < 0.1$) measured by completely different telescopes (Foundation, CfA, CSP).
- In Cycle 2, we noticed **339 identical exploding stars** appear in *both* DES-Dovekie and Pantheon+. Comparing the exact same stars directly cancels out all cosmology — and exposed a **3.3% brightness jump (`+0.0327 mag`, $4.18\sigma$)** between the nearby anchor stars and the distant DES stars!
- Allowing **one single calibration number** for that ruler mismatch beats "dying dark energy" in Bayesian Evidence on DES-Dovekie, dropping the signal from $2.78\sigma$ down to a sleepy $1.10\sigma$!

## 9. Gaussian Process Splines & The Sahni $Om(z)$ Null Test (Cycle 2 Lesson)
In Cycle 1 we forced dark energy to follow a rigid straight line: $w(a) = w_0 + w_a (1 - a)$. That's dangerous: if dark energy bends slightly today, a stiff straight line can **overshoot** past $w = -1$ at early times just because straight lines have to keep going straight!
- A **Gaussian Process Spline (`GPSplineW`)** removes the ruler: it places 5 smooth control knots across cosmic history and lets the telescope data bend the curve freely — penalized only for unnecessary wiggles.
- Even better, **Cosmic Chronometers** are ancient, dead galaxies whose stars all formed together like cosmic stopwatches. Comparing their ages at different redshifts measures the universe's expansion speed $H(z)$ directly — **without needing supernovae or early-universe rulers**. Feeding them into **Sahni's $Om(z)$ formula** turns constant dark energy ($\Lambda$CDM) into a simple test: *is the line horizontal?* (Spoiler: with current error bars, $Om(z)$ is completely flat at $0.273$, $p = 0.36$!).

## 10. Beware the "Look-Elsewhere Trap" (Why We Test on Fake Universes!)
If you flip a fair coin 140 times and ask, *"What is the chance the running average ever dipped below 50%?"*, the answer is **almost 100%**!
In Cycle 2, when we asked our flexible 5-knot curve *"Did $w(z)$ dip below $-1$ anywhere between $z = 0.15$ and $z = 2.0$?"*, it said **100%** on real data — *and* **100%** on a completely fake $\Lambda$CDM universe where the true value was nailed to $-1.0$! Checking synthetic null universes saved us from a classic statistical illusion!

