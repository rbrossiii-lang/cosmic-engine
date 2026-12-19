"""Build the self-contained Stage 6 Interactive Reality-Check HTML Simulator."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAYLOAD_PATH = ROOT / "results" / "exp15_stage6_reality_check" / "toy_payload.json"
OUT_DOCS = ROOT / "docs" / "toys" / "stage6_reality_check.html"
OUT_RES = ROOT / "results" / "exp15_stage6_reality_check" / "reality_check_toy.html"

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Stage 6 Finale Simulator — The Reality Check (Theories A vs. B vs. C)</title>
  <style>
    :root {
      --background: #0e1116; --card: #161b22; --foreground: #eef1f4;
      --muted-foreground: #9aa4b2; --border: rgba(255,255,255,0.12);
      --primary: #d99b38; --primary-foreground: #0e1116;
      --secondary: #222a35; --secondary-foreground: #eef1f4;
      --fam-a: #60a5fa; --fam-b: #f59e0b; --fam-c: #34d399;
      --warning: #f59e0b; --error: #ef4444; --success: #10b981;
    }
    [data-theme='light'] {
      --background: #f6f4ef; --card: #ffffff; --foreground: #181a1f;
      --muted-foreground: #535b66; --border: rgba(20,24,31,0.14);
      --primary: #b07219; --primary-foreground: #ffffff;
      --secondary: #e7e2d8; --secondary-foreground: #181a1f;
      --fam-a: #2563eb; --fam-b: #d97706; --fam-c: #059669;
      --warning: #d97706; --error: #dc2626; --success: #059669;
    }
    *, *::before, *::after { box-sizing: border-box; }
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: var(--background); color: var(--foreground); padding: 16px; line-height: 1.5; -webkit-font-smoothing: antialiased; }
    .container { max-width: 74rem; margin: 0 auto; }
    .nav-bar-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; font-size: 0.82rem; gap: 8px; flex-wrap: wrap; }
    .nav-link { color: var(--primary); text-decoration: none; font-weight: 600; }
    .btn { background: var(--secondary); color: var(--secondary-foreground); border: 1px solid var(--border); border-radius: 8px; padding: 7px 13px; font-size: 0.8rem; font-weight: 600; cursor: pointer; }
    .btn:hover { border-color: var(--primary); }
    .btn-primary { background: var(--primary); color: var(--primary-foreground); border-color: var(--primary); }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; margin-bottom: 14px; }
    .header { border-bottom: 1px solid var(--border); padding-bottom: 12px; margin-bottom: 14px; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; }
    .eyebrow { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--primary); font-weight: 700; }
    h1 { margin: 4px 0 6px; font-size: 1.45rem; }
    h2 { margin: 0 0 8px; font-size: 1.04rem; }
    h3 { margin: 0 0 6px; font-size: 0.9rem; color: var(--primary); }
    .muted { color: var(--muted-foreground); font-size: 0.83rem; margin: 0; }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }
    .tabs { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
    .tab-btn { background: var(--card); color: var(--muted-foreground); border: 1px solid var(--border); border-radius: 9px; padding: 8px 14px; font-size: 0.82rem; font-weight: 600; cursor: pointer; }
    .tab-btn.active { background: var(--primary); color: var(--primary-foreground); border-color: var(--primary); }
    .tab-panel { display: none; }
    .tab-panel.active { display: block; }
    .grid-2 { display: grid; grid-template-columns: 1fr; gap: 14px; }
    @media (min-width: 900px) { .grid-2 { grid-template-columns: 1.15fr 0.85fr; } .grid-2-eq { grid-template-columns: 1fr 1fr; } }
    .grid-2-eq { display: grid; grid-template-columns: 1fr; gap: 14px; }
    @media (min-width: 900px) { .grid-2-eq { grid-template-columns: 1fr 1fr; } }
    .kpi-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; margin-top: 10px; }
    @media (min-width: 680px) { .kpi-grid-4 { grid-template-columns: repeat(4, 1fr); } }
    .kpi { background: var(--background); border: 1px solid var(--border); border-radius: 8px; padding: 9px 11px; }
    .kpi-label { font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted-foreground); }
    .kpi-val { font-size: 1rem; font-weight: 700; margin-top: 2px; }
    .slider-row { display: flex; flex-direction: column; gap: 4px; margin: 9px 0; }
    .slider-head { display: flex; justify-content: space-between; font-size: 0.8rem; }
    input[type='range'] { width: 100%; accent-color: var(--primary); cursor: pointer; }
    select { background: var(--background); color: var(--foreground); border: 1px solid var(--border); border-radius: 7px; padding: 6px 10px; font-size: 0.82rem; }
    label.toggle { display: inline-flex; align-items: center; gap: 6px; font-size: 0.8rem; cursor: pointer; padding: 5px 9px; background: var(--background); border: 1px solid var(--border); border-radius: 7px; }
    canvas { width: 100%; height: auto; border-radius: 8px; background: var(--background); border: 1px solid var(--border); display: block; }
    .callout { background: var(--background); border-left: 3px solid var(--primary); padding: 10px 12px; border-radius: 0 8px 8px 0; font-size: 0.82rem; margin-top: 10px; }
    .callout-ok { border-left-color: var(--success); }
    .callout-warn { border-left-color: var(--error); }
    .table-wrap { overflow-x: auto; }
    table { width: 100%; border-collapse: collapse; font-size: 0.79rem; }
    th, td { text-align: left; padding: 7px 8px; border-bottom: 1px solid var(--border); vertical-align: top; }
    th { font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted-foreground); }
    .badge { display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 0.69rem; font-weight: 700; white-space: nowrap; }
    .badge-ok { background: rgba(16,185,129,0.18); color: var(--success); }
    .badge-bad { background: rgba(239,68,68,0.18); color: var(--error); }
    .badge-warn { background: rgba(245,158,11,0.18); color: var(--warning); }
    .badge-a { background: rgba(96,165,250,0.18); color: var(--fam-a); }
    .badge-b { background: rgba(245,158,11,0.18); color: var(--fam-b); }
    .badge-c { background: rgba(52,211,153,0.18); color: var(--fam-c); }
    .flex-row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
    .fam-card { background: var(--background); border: 1px solid var(--border); border-top: 3px solid var(--primary); border-radius: 10px; padding: 13px; }
    .fam-card.a { border-top-color: var(--fam-a); }
    .fam-card.b { border-top-color: var(--fam-b); }
    .fam-card.c { border-top-color: var(--fam-c); }
    .grid-3 { display: grid; grid-template-columns: 1fr; gap: 12px; }
    @media (min-width: 900px) { .grid-3 { grid-template-columns: repeat(3, 1fr); } }
    .legend-dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 4px; vertical-align: middle; }
  </style>
</head>
<body>
  <div class="container">
    <div class="nav-bar-top">
      <a class="nav-link" href="../index.html">&larr; Back to Cosmic Origins App</a>
      <div class="flex-row">
        <a class="nav-link" href="stage5_tunneling_eternal.html">&larr; Stage 5 Toy</a>
        <button type="button" id="btnTheme" class="btn">Switch Light / Dark</button>
      </div>
    </div>

    <header class="header">
      <div>
        <div class="eyebrow">Cosmic Origin Mission Spine &middot; Stage 6 Grand Finale</div>
        <h1>The Reality Check: Theories A vs. B vs. C</h1>
        <p class="muted">Confront <strong>Hawking No-Boundary (A)</strong>, <strong>LQC / Ekpyrotic Bounce (B)</strong>, and <strong>Quantum Tunneling &amp; Eternal Inflation (C)</strong> live against real Planck, ACT DR6, SPT-3G, BICEP/Keck BK18, DESI DR2, Pantheon+, DES-Dovekie, Union3 &amp; <code>CAMB 2.0.5</code> spectra.</p>
      </div>
      <div class="flex-row">
        <span class="badge badge-ok mono" id="topVerdictBadge">14 Models &middot; Real Data</span>
      </div>
    </header>

    <div class="tabs" role="tablist">
      <button class="tab-btn active" data-tab="tab1">1. Telescope Showdown Arena</button>
      <button class="tab-btn" data-tab="tab2">2. Real CAMB Sky Lab</button>
      <button class="tab-btn" data-tab="tab3">3. 2026 &rarr; 2035 Time Machine</button>
      <button class="tab-btn" data-tab="tab4">4. Data vs. Origin Traps</button>
    </div>

    <!-- TAB 1: SHOWDOWN ARENA -->
    <section id="tab1" class="tab-panel active">
      <div class="card">
        <div class="flex-row" style="justify-content:space-between;">
          <div class="flex-row">
            <label for="archiveSel" class="muted"><strong>Real Telescope Archive:</strong></label>
            <select id="archiveSel"></select>
          </div>
          <div class="flex-row">
            <label class="toggle"><input type="checkbox" id="chkFnL" checked /> Add Planck <code>f_NL</code></label>
            <label class="toggle"><input type="checkbox" id="chkCurv" checked /> Add <code>&Omega;_k</code> Geometry</label>
            <label class="toggle"><input type="checkbox" id="chkDE" /> Show Dynamic DE Rescue (<code>SR_Best_1p</code>)</label>
          </div>
        </div>
        <div class="kpi-grid kpi-grid-4">
          <div class="kpi"><div class="kpi-label">Current Leader</div><div class="kpi-val" id="kpiLeader">—</div></div>
          <div class="kpi"><div class="kpi-label">Survivors (Pass/Mild)</div><div class="kpi-val" id="kpiSurvivors">—</div></div>
          <div class="kpi"><div class="kpi-label">95% r Ceiling</div><div class="kpi-val mono" id="kpiR95">—</div></div>
          <div class="kpi"><div class="kpi-label">Archive n_s Mean</div><div class="kpi-val mono" id="kpiNs">—</div></div>
        </div>
      </div>

      <div class="grid-2">
        <div class="card">
          <h2>Real (n<sub>s</sub>, r) Plane &amp; Live 68%/95% Contours</h2>
          <p class="muted" style="margin-bottom:8px;">
            <span class="legend-dot" style="background:var(--fam-a);"></span>Theory A (No-Boundary) &nbsp;
            <span class="legend-dot" style="background:var(--fam-b);"></span>Theory B (Bounce/Ekpyrotic) &nbsp;
            <span class="legend-dot" style="background:var(--fam-c);"></span>Theory C (Tunneling/Eternal)
          </p>
          <canvas id="canvasNsR" width="640" height="440"></canvas>
          <div class="callout" id="deRescueCallout">Toggle <strong>Dynamic DE Rescue</strong> above to see what happens when late-time dark energy evolves instead of staying rigid &Lambda;CDM!</div>
        </div>
        <div class="card">
          <h2>Bayesian Scoreboard (&Delta;ln Z vs. Starobinsky R&sup2;)</h2>
          <p class="muted" style="margin-bottom:8px;">Bars to the right beat R&sup2; on real telescope evidence. Red = excluded by BK18, Planck <code>f_NL</code>, blue tilt, or contour instability.</p>
          <canvas id="canvasBayes" width="520" height="440"></canvas>
          <div class="callout callout-ok" id="leaderNote">—</div>
        </div>
      </div>

      <div class="card">
        <h2>All 14 Pre-Big-Bang Realizations (Live Updated)</h2>
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>Model</th><th>Theory</th><th>n<sub>s</sub></th><th>r<sub>0.05</sub></th><th>f<sub>NL</sub></th><th>&Omega;<sub>k</sub></th><th>&Delta;ln Z vs R&sup2;</th><th>Verdict</th></tr>
            </thead>
            <tbody id="candTableBody"></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- TAB 2: CAMB SKY FINGERPRINT LAB -->
    <section id="tab2" class="tab-panel">
      <div class="card">
        <div class="flex-row" style="justify-content:space-between;">
          <div class="flex-row">
            <label for="curvSel" class="muted"><strong>Geometry (&Omega;<sub>k</sub>):</strong></label>
            <select id="curvSel">
              <option value="flat">Flat (Theory B: &Omega;_k = 0.000)</option>
              <option value="closed">Closed S&sup3; (Theory A: &Omega;_k = -0.001)</option>
              <option value="open">CDL Open Bubble (Theory C: &Omega;_k = +0.003)</option>
            </select>
            <label for="lqcSel" class="muted"><strong>LQC Bounce Window:</strong></label>
            <select id="lqcSel">
              <option value="none">Off (pure R&sup2; smooth sky)</option>
              <option value="avg" selected>Phase-Avg LQC (N_inf &approx; 69, k_B = 5.4e-4)</option>
              <option value="coh">Coherent LQC Ripples (N_inf &approx; 69)</option>
            </select>
          </div>
          <label class="toggle"><input type="checkbox" id="chkFLT" /> Overlay FLT N<sub>++</sub> Runaway</label>
        </div>
        <div class="slider-row">
          <div class="slider-head">
            <span><strong>Curvature Dataset for &Delta;&chi;&sup2;(&Omega;<sub>k</sub>):</strong></span>
            <select id="snCurvSel">
              <option value="NoSN_DESI2_Planck_CC">No SNe (DESI2 + Planck + 32 CC)</option>
              <option value="PantheonPlus" selected>+ Pantheon+ (1,590 SNe)</option>
              <option value="DES_Dovekie">+ DES-Dovekie (1,820 SNe)</option>
              <option value="Union3">+ Union3 (22 nodes)</option>
            </select>
          </div>
        </div>
      </div>

      <div class="grid-2-eq">
        <div class="card">
          <h2>Low-&ell; Sky Temperature Ratio vs. Cosmic Variance</h2>
          <p class="muted" style="margin-bottom:8px;">Real <code>CAMB 2.0.5</code> output divided by baseline R&sup2;. Gray band = irreducible &plusmn;1&sigma; Cosmic Variance (we only have ONE sky!).</p>
          <canvas id="canvasLowEll" width="580" height="360"></canvas>
          <div class="callout" id="lowEllNote">Notice how Stage 4's exact Mukhanov–Sasaki LQC bounce boosts power at &ell; &lt; 25 — and vanishes behind Cosmic Variance if inflation lasts &gt; 71 e-folds!</div>
        </div>
        <div class="card">
          <h2>Real BICEP/Keck BK18 B-Modes vs. CAMB</h2>
          <p class="muted" style="margin-bottom:8px;">Dots = real BK18 auto-spectra (which still include Galactic dust + synchrotron). Lines = exact <code>CAMB</code> CMB-only B-modes.</p>
          <canvas id="canvasBB" width="580" height="360"></canvas>
          <div class="callout">Chaotic <code>&phi;&sup2;</code> (r = 0.144) shoots right through the BK18 points and is dead. R&sup2; (0.0036) and atan(&phi;)&sup2; (0.011) hide cleanly below lensed E&rarr;B noise!</div>
        </div>
      </div>

      <div class="card">
        <h2>Live Multi-Survey Real Spatial Curvature Test (Closed A vs. Flat B vs. Open C)</h2>
        <canvas id="canvasCurv" width="1080" height="290"></canvas>
        <div class="callout callout-warn" id="curvCaveat"></div>
      </div>
    </section>

    <!-- TAB 3: 2026 -> 2035 TIME MACHINE -->
    <section id="tab3" class="tab-panel">
      <div class="card">
        <div class="grid-2-eq">
          <div class="slider-row">
            <div class="slider-head">
              <span><strong>Observatory Era:</strong></span>
              <strong class="mono" id="obsEraLabel">—</strong>
            </div>
            <input type="range" id="obsSlider" min="0" max="3" step="1" value="0" />
            <div class="flex-row" style="justify-content:space-between;font-size:0.72rem;color:var(--muted-foreground);">
              <span>2026 BK18</span><span>2028 SO 3-SAT</span><span>2033 SO Exp.</span><span>2035 LiteBIRD</span>
            </div>
          </div>
          <div class="slider-row">
            <div class="slider-head"><span><strong>Suppose Nature Actually Chose:</strong></span></div>
            <select id="trueScenSel"></select>
          </div>
        </div>
        <div class="kpi-grid kpi-grid-4" id="obsKpis"></div>
      </div>

      <div class="card">
        <h2>How Many Sigma (&sigma;) Until Each Rival Theory Dies?</h2>
        <p class="muted" style="margin-bottom:8px;">Combined sensitivity across primordial gravitational waves (<code>r</code>), local non-Gaussianity (<code>f_NL</code>), and spatial curvature (<code>&Omega;_k</code>).</p>
        <canvas id="canvasFuture" width="1080" height="360"></canvas>
        <div class="callout callout-ok" id="futureTakeaway">—</div>
      </div>
    </section>

    <!-- TAB 4: DATA VS ORIGIN TRAPS -->
    <section id="tab4" class="tab-panel">
      <div class="grid-3" id="familyCards"></div>
      <div class="card" style="margin-top:14px;">
        <h2>Why All Three Still Survive in 2026: The Great Attractor Tie</h2>
        <div class="callout callout-ok">
          <strong>The Key Discovery of Stage 6:</strong> Pure telescope measurements cannot yet distinguish Hawking's South Pole (<strong>A1</strong>), an LQC Quantum Bounce (<strong>B1</strong>), and Vilenkin/Eternal Bubble Inflation (<strong>C1</strong>) when all three launch into the <strong>Starobinsky R&sup2; plateau</strong> (<code>r &approx; 0.0036</code>, <code>f_NL &approx; +0.014</code>, <code>|&Omega;_k| &lt; 0.001</code>, <code>N_inf &gt; 71</code>). What <em>actually</em> separates them right now is their built-in theoretical baggage — and next decade's <strong>&sigma;(r) &le; 0.001</strong> telescopes + <strong>&sigma;(f_NL) &le; 0.5</strong> galaxy surveys!
        </div>
      </div>
      <div class="card">
        <h2>2,000-Sky Cosmic-Variance Wall (Red-Team D3)</h2>
        <p class="muted" id="cvSummary"></p>
      </div>
    </section>
  </div>

  <script>
  const PAYLOAD = __PAYLOAD_JSON__;

  // Theme toggle
  const btnTheme = document.getElementById('btnTheme');
  btnTheme.addEventListener('click', () => {
    const cur = document.documentElement.getAttribute('data-theme');
    document.documentElement.setAttribute('data-theme', cur === 'light' ? 'dark' : 'light');
    renderAll();
  });

  // Tabs
  document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById(btn.dataset.tab).classList.add('active');
      renderAll();
    });
  });

  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function famColor(fam) {
    return fam === 'A' ? cssVar('--fam-a') : fam === 'B' ? cssVar('--fam-b') : cssVar('--fam-c');
  }

  // Populate selectors
  const archiveSel = document.getElementById('archiveSel');
  PAYLOAD.archives.forEach(k => {
    const opt = document.createElement('option');
    opt.value = k;
    opt.textContent = PAYLOAD.archive_labels[k];
    if (k === 'SPA_BK18_DESI2') opt.selected = true;
    archiveSel.appendChild(opt);
  });

  const trueScenSel = document.getElementById('trueScenSel');
  PAYLOAD.d1_scenarios.forEach(s => {
    const opt = document.createElement('option');
    opt.value = s.id;
    opt.textContent = `${s.label} (r=${s.r}, f_NL=${s.fnl}, Ω_k=${s.omega_k >= 0 ? '+' : ''}${s.omega_k})`;
    trueScenSel.appendChild(opt);
  });

  // Event listeners
  ['archiveSel', 'chkFnL', 'chkCurv', 'chkDE', 'curvSel', 'lqcSel', 'chkFLT', 'snCurvSel', 'obsSlider', 'trueScenSel']
    .forEach(id => document.getElementById(id).addEventListener('change', renderAll));
  document.getElementById('obsSlider').addEventListener('input', renderAll);

  function computeAdjustedScore(c, archKey, useFnL, useCurv) {
    const base = c.dlnZ_vs_R2[archKey];
    const fnlBonus = useFnL ? c.dlogL_fnl_planck18 : 0.0;
    const cs = PAYLOAD.curvature_suites.PantheonPlus;
    let curvBonus = 0.0;
    if (useCurv) {
      if (c.geom_sign === 'open') curvBonus = cs.lnZ_open_vs_flat;
      else if (c.geom_sign === 'closed') curvBonus = cs.lnZ_closed_vs_flat;
    }
    return base + fnlBonus + curvBonus;
  }

  function renderTab1() {
    const archKey = archiveSel.value;
    const useFnL = document.getElementById('chkFnL').checked;
    const useCurv = document.getElementById('chkCurv').checked;
    const showDE = document.getElementById('chkDE').checked;
    const sm = PAYLOAD.archive_summaries[archKey];

    const scored = PAYLOAD.candidates.map(c => ({
      ...c,
      score: computeAdjustedScore(c, archKey, useFnL, useCurv),
    }));
    const bestScore = Math.max(...scored.map(s => s.score));
    scored.forEach(s => {
      s.gap = s.score - bestScore;
      if (s.special_fail || !s.passes_bk18_r95 || s.gap < -5.0) s.status = 'RULED_OUT';
      else if (s.gap < -2.3) s.status = 'DISFAVORED';
      else if (s.gap < -1.0) s.status = 'MILD_TENSION';
      else s.status = 'PASS';
    });

    const sorted = [...scored].sort((a, b) => b.score - a.score);
    const leader = sorted[0];
    const survivors = scored.filter(s => s.status === 'PASS' || s.status === 'MILD_TENSION').length;

    document.getElementById('kpiLeader').textContent = leader.label.split(':')[0] + ' ' + leader.label.split(':')[1].trim().slice(0, 15);
    document.getElementById('kpiSurvivors').textContent = `${survivors} / ${scored.length}`;
    document.getElementById('kpiR95').textContent = `< ${sm.r_95.toFixed(3)}`;
    document.getElementById('kpiNs').textContent = `${sm.ns_mean.toFixed(4)} ± ${sm.ns_std.toFixed(4)}`;
    document.getElementById('leaderNote').innerHTML = `<strong>${PAYLOAD.archive_labels[archKey]} Leader:</strong> ${leader.label} (<code>${leader.score >= 0 ? '+' : ''}${leader.score.toFixed(2)} ln Z</code> vs. R²). <em>Note:</em> Pure CMB archives keep R² competitive; only DESI2/BAO under rigid &Lambda;CDM pushes atan(&phi;)&sup2; ahead!`;

    const deBox = document.getElementById('deRescueCallout');
    if (showDE) {
      const pp = PAYLOAD.d2_dynamic_de_rescue.find(x => x.suite.includes('Dovekie') && x.suite.startsWith('SPA')) || PAYLOAD.d2_dynamic_de_rescue[0];
      deBox.innerHTML = `<strong>Dynamic DE Rescue ON (<code>SR_Best_1p</code>, &Delta;ln Z = +${pp.dlnZ_SR1_vs_LCDM.toFixed(2)}):</strong> Evolving late-time dark energy pulls <code>n_s</code> from <strong>${pp.ns_LCDM.toFixed(4)} &rarr; ${pp.ns_SR1.toFixed(4)}</strong> — healing Starobinsky R&sup2; tension from <strong>${pp.sigma_from_R2_LCDM.toFixed(2)}&sigma; &rarr; ${pp.sigma_from_R2_SR1.toFixed(2)}&sigma;</strong>!`;
    } else {
      deBox.innerHTML = `Toggle <strong>Dynamic DE Rescue</strong> above to test whether <code>atan(&phi;)&sup2;</code>'s apparent lead over R&sup2; disappears when dark energy evolves!`;
    }

    // Draw (n_s, r) contour plot
    const cv = document.getElementById('canvasNsR');
    const ctx = cv.getContext('2d');
    const W = cv.width, H = cv.height;
    ctx.clearRect(0, 0, W, H);
    const pad = { l: 58, r: 22, t: 24, b: 44 };
    const nsMin = 0.952, nsMax = 0.985, rMin = -0.005, rMax = 0.160;
    const xOf = ns => pad.l + (ns - nsMin) / (nsMax - nsMin) * (W - pad.l - pad.r);
    const yOf = r => H - pad.b - (r - rMin) / (rMax - rMin) * (H - pad.t - pad.b);

    // Subtle grid
    ctx.strokeStyle = cssVar('--border');
    ctx.lineWidth = 1;
    ctx.font = '11px ui-monospace, monospace';
    ctx.fillStyle = cssVar('--muted-foreground');
    for (let ns = 0.955; ns <= 0.985; ns += 0.005) {
      const x = xOf(ns);
      ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, H - pad.b); ctx.stroke();
      ctx.textAlign = 'center'; ctx.fillText(ns.toFixed(3), x, H - pad.b + 16);
    }
    for (let r = 0; r <= 0.15; r += 0.03) {
      const y = yOf(r);
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
      ctx.textAlign = 'right'; ctx.fillText(r.toFixed(2), pad.l - 7, y + 4);
    }

    // Heatmap contour for selected archive (68% = dchi2<=2.3, 95% = dchi2<=6.18)
    const ct = PAYLOAD.contours[archKey];
    const ng = ct.ns_grid, rg = ct.r_grid, dc = ct.dchi2;
    const dx = (ng[1] - ng[0]), dr = (rg[1] - rg[0]);
    for (let i = 0; i < ng.length; i++) {
      for (let j = 0; j < rg.length; j++) {
        const v = dc[i][j];
        if (v > 6.18) continue;
        const x1 = xOf(ng[i] - dx * 0.5), x2 = xOf(ng[i] + dx * 0.5);
        const y1 = yOf(rg[j] + dr * 0.5), y2 = yOf(rg[j] - dr * 0.5);
        ctx.fillStyle = v <= 2.30 ? 'rgba(217,155,56,0.42)' : 'rgba(217,155,56,0.18)';
        ctx.fillRect(x1, y1, Math.max(1.5, x2 - x1), Math.max(1.5, y2 - y1));
      }
    }

    // If Dynamic DE rescue ON, draw rescued n_s vertical band
    if (showDE) {
      const pp = PAYLOAD.d2_dynamic_de_rescue.find(x => x.suite.includes('Dovekie') && x.suite.startsWith('SPA')) || PAYLOAD.d2_dynamic_de_rescue[0];
      const rx1 = xOf(pp.ns_SR1 - pp.ns_SR1_err), rx2 = xOf(pp.ns_SR1 + pp.ns_SR1_err);
      ctx.fillStyle = 'rgba(96,165,250,0.16)';
      ctx.fillRect(rx1, pad.t, rx2 - rx1, H - pad.t - pad.b);
      ctx.strokeStyle = cssVar('--fam-a'); ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(xOf(pp.ns_SR1), pad.t); ctx.lineTo(xOf(pp.ns_SR1), H - pad.b); ctx.stroke();
      ctx.setLineDash([]);
    }

    // 95% r limit
    ctx.strokeStyle = cssVar('--error'); ctx.setLineDash([5, 4]); ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.moveTo(pad.l, yOf(sm.r_95)); ctx.lineTo(W - pad.r, yOf(sm.r_95)); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = cssVar('--error'); ctx.textAlign = 'right';
    ctx.fillText(`95% r < ${sm.r_95.toFixed(3)}`, W - pad.r - 4, yOf(sm.r_95) - 5);

    // Candidate markers
    scored.forEach(c => {
      if (c.id === 'A5_FLT_Runaway_Npp' || c.id === 'B3_Ekpyrotic_1Field') return;
      const x = xOf(c.n_s_55), y = yOf(Math.min(c.r_55, 0.153));
      ctx.beginPath();
      ctx.arc(x, y, c.status === 'PASS' ? 6.5 : 5.2, 0, Math.PI * 2);
      ctx.fillStyle = famColor(c.family);
      ctx.fill();
      ctx.lineWidth = 1.6;
      ctx.strokeStyle = c.status === 'RULED_OUT' ? cssVar('--error') : cssVar('--foreground');
      ctx.stroke();
    });

    // Clean labels for archetypes
    ctx.fillStyle = cssVar('--foreground'); ctx.font = 'bold 11px sans-serif'; ctx.textAlign = 'left';
    ctx.fillText('R² (A1/B1/C1)', xOf(0.96489) - 70, yOf(0.00355) - 11);
    ctx.fillText('atan(φ)² (A2/C2)', xOf(0.97413) + 6, yOf(0.01073) - 6);
    ctx.fillText('φ² (KILLED)', xOf(0.96338) + 8, yOf(0.14405) + 4);
    ctx.fillText('Ekp-2F', xOf(0.970) + 6, yOf(0) + 12);

    ctx.fillStyle = cssVar('--muted-foreground'); ctx.font = '12px sans-serif'; ctx.textAlign = 'center';
    ctx.fillText('Scalar Spectral Tilt n_s', (pad.l + W - pad.r) / 2, H - 10);
    ctx.save(); ctx.translate(16, (pad.t + H - pad.b) / 2); ctx.rotate(-Math.PI / 2);
    ctx.fillText('Primordial GW Ratio r_0.05', 0, 0); ctx.restore();

    // Draw Bayes Evidence Bar Chart (survivors + classic ekpyrotic)
    const bv = document.getElementById('canvasBayes');
    const bctx = bv.getContext('2d');
    const BW = bv.width, BH = bv.height;
    bctx.clearRect(0, 0, BW, BH);
    const showList = sorted.filter(c => c.id !== 'A5_FLT_Runaway_Npp' && c.id !== 'B3_Ekpyrotic_1Field' && c.id !== 'B2_LQC_Monomial_Phi2' && c.id !== 'C4_Vilenkin_Phi2_HighV');
    const bp = { l: 176, r: 28, t: 24, b: 36 };
    const xMin = -18, xMax = 6;
    const bx = v => bp.l + (Math.max(xMin, Math.min(xMax, v)) - xMin) / (xMax - xMin) * (BW - bp.l - bp.r);
    const rowH = (BH - bp.t - bp.b) / showList.length;

    // Grid
    bctx.strokeStyle = cssVar('--border'); bctx.font = '10px ui-monospace, monospace'; bctx.fillStyle = cssVar('--muted-foreground');
    for (let v = -15; v <= 5; v += 5) {
      const px = bx(v);
      bctx.beginPath(); bctx.moveTo(px, bp.t); bctx.lineTo(px, BH - bp.b); bctx.stroke();
      bctx.textAlign = 'center'; bctx.fillText((v > 0 ? '+' : '') + v, px, BH - bp.b + 14);
    }
    bctx.strokeStyle = cssVar('--foreground'); bctx.beginPath(); bctx.moveTo(bx(0), bp.t); bctx.lineTo(bx(0), BH - bp.b); bctx.stroke();

    showList.forEach((c, i) => {
      const cy = bp.t + i * rowH + rowH * 0.5;
      const x0 = bx(0), x1 = bx(c.score);
      bctx.fillStyle = c.status === 'RULED_OUT' ? cssVar('--error') : famColor(c.family);
      bctx.globalAlpha = 0.85;
      bctx.fillRect(Math.min(x0, x1), cy - rowH * 0.31, Math.max(2, Math.abs(x1 - x0)), rowH * 0.62);
      bctx.globalAlpha = 1.0;
      bctx.fillStyle = cssVar('--foreground'); bctx.font = '11px sans-serif'; bctx.textAlign = 'right';
      bctx.fillText(c.label.replace(' (AI Law)', ''), bp.l - 8, cy + 4);
      bctx.font = 'bold 10px ui-monospace, monospace'; bctx.textAlign = c.score >= 0 ? 'left' : 'right';
      const lbl = c.score < -18 ? '<-18' : (c.score >= 0 ? '+' : '') + c.score.toFixed(1);
      bctx.fillText(lbl, c.score >= 0 ? x1 + 4 : Math.max(bp.l + 32, x1 - 4), cy + 3);
    });
    bctx.fillStyle = cssVar('--muted-foreground'); bctx.font = '11px sans-serif'; bctx.textAlign = 'center';
    bctx.fillText('Δln Z vs. Starobinsky R²', (bp.l + BW - bp.r) / 2, BH - 8);

    // Populate table
    const tb = document.getElementById('candTableBody');
    tb.innerHTML = sorted.map(c => {
      const cls = c.status === 'PASS' ? 'badge-ok' : c.status === 'RULED_OUT' ? 'badge-bad' : 'badge-warn';
      const fcls = c.family === 'A' ? 'badge-a' : c.family === 'B' ? 'badge-b' : 'badge-c';
      const scStr = c.score < -99 ? '<-100' : (c.score >= 0 ? '+' : '') + c.score.toFixed(2);
      return `<tr>
        <td><strong>${c.label}</strong></td>
        <td><span class="badge ${fcls}">Theory ${c.family}</span></td>
        <td class="mono">${c.n_s_55.toFixed(4)}</td>
        <td class="mono">${c.r_55 < 1e-10 ? '~0' : c.r_55.toFixed(4)}</td>
        <td class="mono">${c.fnl_local_pred >= 0 ? '+' : ''}${c.fnl_local_pred.toFixed(2)}</td>
        <td>${c.geom_sign}</td>
        <td class="mono">${scStr}</td>
        <td><span class="badge ${cls}">${c.status.replace('_', ' ')}</span></td>
      </tr>`;
    }).join('');
  }

  function renderTab2() {
    const sp = PAYLOAD.spectra_sample;
    const ell = sp.ell;
    const curvMode = document.getElementById('curvSel').value;
    const lqcMode = document.getElementById('lqcSel').value;
    const showFLT = document.getElementById('chkFLT').checked;

    // (1) Low-ell ratio plot
    const cv = document.getElementById('canvasLowEll');
    const ctx = cv.getContext('2d');
    const W = cv.width, H = cv.height;
    ctx.clearRect(0, 0, W, H);
    const pad = { l: 48, r: 18, t: 20, b: 38 };
    const maxEll = 45, yMin = 0.2, yMax = showFLT ? 6.0 : 2.6;
    const xOf = e => pad.l + (e - 2) / (maxEll - 2) * (W - pad.l - pad.r);
    const yOf = v => H - pad.b - (Math.max(yMin, Math.min(yMax, v)) - yMin) / (yMax - yMin) * (H - pad.t - pad.b);

    // CV ±1 sigma shaded band
    ctx.fillStyle = 'rgba(148,163,184,0.28)';
    ctx.beginPath();
    for (let i = 0; i < ell.length && ell[i] <= maxEll; i++) {
      const px = xOf(ell[i]), py = yOf(1 + sp.cv_1sigma_frac[i]);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    for (let i = ell.length - 1; i >= 0; i--) {
      if (ell[i] > maxEll) continue;
      ctx.lineTo(xOf(ell[i]), yOf(1 - sp.cv_1sigma_frac[i]));
    }
    ctx.closePath(); ctx.fill();

    // Baseline line
    ctx.strokeStyle = cssVar('--muted-foreground'); ctx.setLineDash([4, 3]);
    ctx.beginPath(); ctx.moveTo(pad.l, yOf(1)); ctx.lineTo(W - pad.r, yOf(1)); ctx.stroke();
    ctx.setLineDash([]);

    function drawCurve(arr, col, lw, dash) {
      ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.setLineDash(dash || []);
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < ell.length && ell[i] <= maxEll; i++) {
        const px = xOf(ell[i]), py = yOf(arr[i] / sp.R2_TT[i]);
        if (!started) { ctx.moveTo(px, py); started = true; } else ctx.lineTo(px, py);
      }
      ctx.stroke(); ctx.setLineDash([]);
    }

    if (curvMode === 'closed') drawCurve(sp.Closed_S3_TT, cssVar('--fam-a'), 2.2);
    if (curvMode === 'open') drawCurve(sp.Open_CDL_TT, cssVar('--fam-c'), 2.2);
    if (lqcMode === 'avg') drawCurve(sp.LQC_avg_54e4_TT, cssVar('--fam-b'), 2.5);
    if (lqcMode === 'coh') drawCurve(sp.LQC_coh_54e4_TT, cssVar('--fam-b'), 2.0, [5, 3]);

    if (showFLT) {
      const flt = PAYLOAD.flt_npp_runaway;
      ctx.strokeStyle = cssVar('--error'); ctx.lineWidth = 2.4;
      ctx.beginPath();
      flt.ell.forEach((e, i) => {
        if (e > maxEll) return;
        const val = Math.min(yMax, 1 + Math.exp(2 * Math.min(flt.Re_iS2[i], 3.0)) * 0.15);
        if (i === 0) ctx.moveTo(xOf(e), yOf(val)); else ctx.lineTo(xOf(e), yOf(val));
      });
      ctx.stroke();
    }

    // Axes labels
    ctx.fillStyle = cssVar('--muted-foreground'); ctx.font = '10px ui-monospace, monospace';
    for (let e = 5; e <= 45; e += 10) { ctx.textAlign = 'center'; ctx.fillText(String(e), xOf(e), H - pad.b + 14); }
    [0.5, 1.0, 1.5, 2.0, yMax].forEach(v => { ctx.textAlign = 'right'; ctx.fillText(v.toFixed(1) + '×', pad.l - 5, yOf(v) + 4); });
    ctx.font = '11px sans-serif'; ctx.textAlign = 'center';
    ctx.fillText('Sky Multipole ℓ (large angles ← → small patches)', (pad.l + W - pad.r) / 2, H - 6);

    // (2) Real BK18 BB vs CAMB log-plot
    const bbv = document.getElementById('canvasBB');
    const bc = bbv.getContext('2d');
    const BW = bbv.width, BH = bbv.height;
    bc.clearRect(0, 0, BW, BH);
    const bp = { l: 58, r: 18, t: 20, b: 38 };
    const bx = e => bp.l + (e - 10) / (350 - 10) * (BW - bp.l - bp.r);
    const by = v => BH - bp.b - (Math.log10(Math.max(2e-5, Math.min(0.12, v))) - Math.log10(2e-5)) / (Math.log10(0.12) - Math.log10(2e-5)) * (BH - bp.t - bp.b);

    bc.strokeStyle = cssVar('--border'); bc.font = '10px ui-monospace, monospace'; bc.fillStyle = cssVar('--muted-foreground');
    [1e-4, 1e-3, 1e-2, 1e-1].forEach(v => {
      bc.beginPath(); bc.moveTo(bp.l, by(v)); bc.lineTo(BW - bp.r, by(v)); bc.stroke();
      bc.textAlign = 'right'; bc.fillText(v.toExponential(0), bp.l - 6, by(v) + 4);
    });
    const bb = PAYLOAD.bb_spectra;
    function plotBB(arr, col, lw, dash) {
      bc.strokeStyle = col; bc.lineWidth = lw; bc.setLineDash(dash || []);
      bc.beginPath();
      bb.ell.forEach((e, i) => {
        if (e < 10) return;
        const px = bx(e), py = by(arr[i]);
        if (i === 0 || bb.ell[i - 1] < 10) bc.moveTo(px, py); else bc.lineTo(px, py);
      });
      bc.stroke(); bc.setLineDash([]);
    }
    plotBB(bb.lensed_scalar_BB, cssVar('--muted-foreground'), 1.5, [3, 3]);
    plotBB(bb.R2_total_BB, cssVar('--fam-a'), 2.1);
    plotBB(bb.SYM0_total_BB, cssVar('--fam-c'), 2.1, [5, 3]);
    plotBB(bb.Phi2_total_BB, cssVar('--error'), 2.1, [8, 3]);

    // Real BK18 bandpowers
    const bkd = PAYLOAD.bk18_bandpowers;
    bkd.ell.forEach((e, i) => {
      const px = bx(e), v = bkd.B95_val[i], err = bkd.B95_err[i];
      bc.strokeStyle = cssVar('--foreground'); bc.lineWidth = 1.6;
      bc.beginPath(); bc.moveTo(px, by(Math.max(2e-5, v - err))); bc.lineTo(px, by(v + err)); bc.stroke();
      bc.fillStyle = cssVar('--foreground');
      bc.beginPath(); bc.arc(px, by(v), 4, 0, Math.PI * 2); bc.fill();
    });
    bc.fillStyle = cssVar('--muted-foreground'); bc.font = '11px sans-serif'; bc.textAlign = 'center';
    bc.fillText('Multipole ℓ (BICEP/Keck BK18 real data dots vs. CAMB curves)', (bp.l + BW - bp.r) / 2, BH - 6);

    // (3) Live multi-survey curvature profile
    const snKey = document.getElementById('snCurvSel').value;
    const cs = PAYLOAD.curvature_suites[snKey];
    const ccv = document.getElementById('canvasCurv');
    const cc = ccv.getContext('2d');
    const CW = ccv.width, CH = ccv.height;
    cc.clearRect(0, 0, CW, CH);
    const cp = { l: 58, r: 24, t: 24, b: 38 };
    const ox = v => cp.l + (v + 0.012) / 0.024 * (CW - cp.l - cp.r);
    const oy = v => CH - cp.b - (Math.max(-6, Math.min(40, v)) + 6) / 46 * (CH - cp.t - cp.b);

    cc.fillStyle = 'rgba(96,165,250,0.12)'; cc.fillRect(cp.l, cp.t, ox(0) - cp.l, CH - cp.t - cp.b);
    cc.fillStyle = 'rgba(52,211,153,0.12)'; cc.fillRect(ox(0), cp.t, CW - cp.r - ox(0), CH - cp.t - cp.b);
    cc.strokeStyle = cssVar('--foreground'); cc.lineWidth = 1.2;
    cc.beginPath(); cc.moveTo(ox(0), cp.t); cc.lineTo(ox(0), CH - cp.b); cc.stroke();
    cc.strokeStyle = cssVar('--muted-foreground'); cc.setLineDash([4, 3]);
    cc.beginPath(); cc.moveTo(cp.l, oy(0)); cc.lineTo(CW - cp.r, oy(0)); cc.stroke();
    cc.setLineDash([]);

    cc.strokeStyle = cssVar('--fam-c'); cc.lineWidth = 2.6;
    cc.beginPath();
    cs.ok.forEach((o, i) => {
      if (i === 0) cc.moveTo(ox(o), oy(cs.dchi2_vs_flat[i])); else cc.lineTo(ox(o), oy(cs.dchi2_vs_flat[i]));
    });
    cc.stroke();
    cs.ok.forEach((o, i) => {
      cc.fillStyle = o > 0 ? cssVar('--fam-c') : o < 0 ? cssVar('--fam-a') : cssVar('--fam-b');
      cc.beginPath(); cc.arc(ox(o), oy(cs.dchi2_vs_flat[i]), 4.5, 0, Math.PI * 2); cc.fill();
    });
    cc.fillStyle = cssVar('--foreground'); cc.font = 'bold 12px sans-serif';
    cc.textAlign = 'left'; cc.fillText('← Closed (Theory A: Ω_k < 0)', cp.l + 10, cp.t + 16);
    cc.textAlign = 'right'; cc.fillText('Open CDL Bubble (Theory C: Ω_k > 0) →', CW - cp.r - 10, cp.t + 16);
    cc.fillStyle = cssVar('--muted-foreground'); cc.font = '10px ui-monospace, monospace';
    [-0.012, -0.008, -0.004, 0, 0.004, 0.008, 0.012].forEach(v => {
      cc.textAlign = 'center'; cc.fillText((v > 0 ? '+' : '') + v.toFixed(3), ox(v), CH - cp.b + 15);
    });
    document.getElementById('curvCaveat').innerHTML = `<strong>${snKey}:</strong> &Omega;_k = <code>${cs.omega_k_mean >= 0 ? '+' : ''}${cs.omega_k_mean.toFixed(5)} &plusmn; ${cs.omega_k_std.toFixed(5)}</code> | Open vs. Closed: <code>${cs.lnZ_open_vs_closed >= 0 ? '+' : ''}${cs.lnZ_open_vs_closed.toFixed(2)} ln Z</code> (${(100 * cs.P_open_given_curved).toFixed(1)}% open). <strong>Red-Team Caveat:</strong> Uncombined Planck primary CMB alone prefers slightly closed (&sim;-0.04) due to its 2.8&sigma; <em>A<sub>L</sub></em> lensing excess; adding DESI2 BAO breaks that degeneracy and shifts the fit mildly open!`;
  }

  function renderTab3() {
    const idx = parseInt(document.getElementById('obsSlider').value, 10);
    const scenId = document.getElementById('trueScenSel').value;
    const entry = PAYLOAD.observatory_matrix[idx];
    const obs = entry.observatory;
    const rows = entry.scenarios[scenId];

    document.getElementById('obsEraLabel').textContent = obs.label;
    document.getElementById('obsKpis').innerHTML = `
      <div class="kpi"><div class="kpi-label">Year</div><div class="kpi-val">${obs.year}</div></div>
      <div class="kpi"><div class="kpi-label">GW Sensitivity &sigma;(r)</div><div class="kpi-val mono">${obs.sigma_r.toFixed(4)}</div></div>
      <div class="kpi"><div class="kpi-label">&sigma;(f_NL^local)</div><div class="kpi-val mono">${obs.sigma_fnl_local.toFixed(1)}</div></div>
      <div class="kpi"><div class="kpi-label">&sigma;(&Omega;_k)</div><div class="kpi-val mono">${obs.sigma_omega_k.toFixed(4)}</div></div>
    `;

    const cv = document.getElementById('canvasFuture');
    const ctx = cv.getContext('2d');
    const W = cv.width, H = cv.height;
    ctx.clearRect(0, 0, W, H);
    const pad = { l: 210, r: 44, t: 24, b: 36 };
    const maxSig = 14.0;
    const xOf = s => pad.l + Math.min(maxSig, s) / maxSig * (W - pad.l - pad.r);
    const rowH = (H - pad.t - pad.b) / rows.length;

    ctx.strokeStyle = cssVar('--border'); ctx.font = '10px ui-monospace, monospace'; ctx.fillStyle = cssVar('--muted-foreground');
    for (let s = 0; s <= 14; s += 2) {
      ctx.beginPath(); ctx.moveTo(xOf(s), pad.t); ctx.lineTo(xOf(s), H - pad.b); ctx.stroke();
      ctx.textAlign = 'center'; ctx.fillText(s + 'σ', xOf(s), H - pad.b + 15);
    }
    [3, 5].forEach(th => {
      ctx.strokeStyle = th === 5 ? cssVar('--error') : cssVar('--warning');
      ctx.setLineDash([5, 4]); ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(xOf(th), pad.t); ctx.lineTo(xOf(th), H - pad.b); ctx.stroke();
      ctx.setLineDash([]);
    });

    rows.forEach((r, i) => {
      const cy = pad.t + i * rowH + rowH * 0.5;
      const col = r.sigma_total >= 5 ? cssVar('--error') : r.sigma_total >= 3 ? cssVar('--warning') : cssVar('--success');
      ctx.fillStyle = col; ctx.globalAlpha = 0.85;
      ctx.fillRect(pad.l, cy - rowH * 0.30, Math.max(4, xOf(r.sigma_total) - pad.l), rowH * 0.60);
      ctx.globalAlpha = 1;
      ctx.fillStyle = cssVar('--foreground'); ctx.font = '12px sans-serif'; ctx.textAlign = 'right';
      ctx.fillText(r.label, pad.l - 10, cy + 4);
      ctx.font = 'bold 11px ui-monospace, monospace'; ctx.textAlign = 'left';
      const verdict = r.sigma_total >= 5 ? ' KILLED' : r.sigma_total >= 3 ? ' TENSION' : ' ALIVE';
      ctx.fillText((r.sigma_total > 14 ? '>14' : r.sigma_total.toFixed(1)) + 'σ' + verdict, Math.min(W - 92, xOf(r.sigma_total) + 6), cy + 4);
    });

    const alive = rows.filter(r => r.sigma_total < 3).map(r => r.label).join(', ');
    document.getElementById('futureTakeaway').innerHTML = `<strong>In ${obs.year} (${obs.source}):</strong> Models still alive below 3&sigma;: <strong>${alive || 'Only the true universe!'}</strong>.`;
  }

  function renderTab4() {
    document.getElementById('familyCards').innerHTML = PAYLOAD.families.map(f => {
      const cls = f.family.toLowerCase();
      return `<div class="fam-card ${cls}">
        <h3>${f.title}</h3>
        <p class="muted" style="margin-bottom:8px;"><strong>Geometry:</strong> ${f.predicted_geometry} &middot; <strong>r:</strong> ${f.predicted_r}</p>
        <p style="font-size:0.8rem;margin:5px 0;"><strong>Cures Singularity?</strong> ${f.singularity_resolved}</p>
        <p style="font-size:0.8rem;margin:5px 0;"><strong>Anisotropy / Shear:</strong> ${f.anisotropy_safe}</p>
        <p style="font-size:0.8rem;margin:5px 0;"><strong>Perturbations:</strong> ${f.perturbation_stable}</p>
        <p style="font-size:0.8rem;margin:5px 0;"><strong>Past-Complete / BGV:</strong> ${f.past_complete_bgv}</p>
        <div class="callout callout-warn" style="font-size:0.77rem;"><strong>Key Trap:</strong> ${f.key_weakness}</div>
      </div>`;
    }).join('');
    const cv = PAYLOAD.d3_cosmic_variance_mc;
    document.getElementById('cvSummary').innerHTML =
      `Across <strong>${cv.n_skies.toLocaleString()} exact random Gaussian skies</strong> (&ell; = ${cv.ell_range[0]}..${cv.ell_range[1]}) drawn from pure Starobinsky R&sup2;, random cosmic noise mimics LQC (<code>k_B = 5.4e-4 Mpc^-1</code>) at &Delta;&chi;&sup2; &ge; 4 in <strong>${(100 * cv.null_FP_gt_4).toFixed(1)}%</strong> of universes (&ge; 9 in <strong>${(100 * cv.null_FP_gt_9).toFixed(1)}%</strong>), while even a TRUE LQC universe hits &ge; 4 only <strong>${(100 * cv.injected_LQC_power_gt_4).toFixed(1)}%</strong> of the time (&ge; 9: <strong>${(100 * cv.injected_LQC_power_gt_9).toFixed(1)}%</strong>)! That is Nature's fundamental single-sky wall.`;
  }

  function renderAll() {
    renderTab1();
    renderTab2();
    renderTab3();
    renderTab4();
  }
  renderAll();
  </script>
</body>
</html>
"""


def main() -> None:
    payload_text = PAYLOAD_PATH.read_text(encoding="utf-8")
    # Ensure JSON parses cleanly and compactly
    payload_obj = json.loads(payload_text)
    compact_json = json.dumps(payload_obj, separators=(",", ":"))
    html = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", compact_json)
    OUT_DOCS.parent.mkdir(parents=True, exist_ok=True)
    OUT_RES.parent.mkdir(parents=True, exist_ok=True)
    OUT_DOCS.write_text(html, encoding="utf-8")
    OUT_RES.write_text(html, encoding="utf-8")
    print(f"Built {OUT_DOCS} ({len(html):,} bytes) and copied to {OUT_RES}")


if __name__ == "__main__":
    main()
