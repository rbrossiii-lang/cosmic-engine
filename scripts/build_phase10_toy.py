#!/usr/bin/env python3
"""Build self-contained docs/toys/phase10_full_sky_cmb.html from exp16 toy_payload.json."""

from __future__ import annotations

import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
PAYLOAD_PATH = ROOT_DIR / "results" / "exp16_full_cmb_boltzmann_arena" / "toy_payload.json"
OUT_HTML = ROOT_DIR / "docs" / "toys" / "phase10_full_sky_cmb.html"

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Phase 10 Simulator — Full-Sky Exact CAMB CMB, Lensing A_L & Neutrino Mass</title>
  <style>
    :root {
      --background: #0e1116; --card: #161b22; --foreground: #eef1f4;
      --muted-foreground: #9aa4b2; --border: rgba(255,255,255,0.12);
      --primary: #d99b38; --primary-foreground: #0e1116;
      --secondary: #222a35; --secondary-foreground: #eef1f4;
      --chart-1: #60a5fa; --chart-2: #f59e0b; --chart-3: #34d399; --chart-4: #ff6e7f;
      --chart-5: #ce93d8; --chart-6: #4dd0e1;
      --warning: #f59e0b; --error: #ef4444; --success: #10b981;
    }
    [data-theme='light'] {
      --background: #f6f4ef; --card: #ffffff; --foreground: #181a1f;
      --muted-foreground: #535b66; --border: rgba(20,24,31,0.14);
      --primary: #b07219; --primary-foreground: #ffffff;
      --secondary: #e7e2d8; --secondary-foreground: #181a1f;
      --chart-1: #2563eb; --chart-2: #d97706; --chart-3: #059669; --chart-4: #e11d48;
      --chart-5: #7c3aed; --chart-6: #0891b2;
    }
    *, *::before, *::after { box-sizing: border-box; }
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: var(--background); color: var(--foreground); padding: 16px; line-height: 1.5; }
    .container { max-width: 74rem; margin: 0 auto; }
    .nav-bar-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; font-size: 0.82rem; }
    .nav-link { color: var(--primary); text-decoration: none; font-weight: 600; }
    .btn { background: var(--secondary); color: var(--secondary-foreground); border: 1px solid var(--border); border-radius: 8px; padding: 7px 13px; font-size: 0.8rem; font-weight: 600; cursor: pointer; }
    .btn:hover { border-color: var(--primary); }
    .btn.active { background: var(--primary); color: var(--primary-foreground); border-color: var(--primary); }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; margin-bottom: 14px; }
    .header { border-bottom: 1px solid var(--border); padding-bottom: 12px; margin-bottom: 14px; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; }
    .eyebrow { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--primary); font-weight: 700; }
    h1 { margin: 4px 0 6px; font-size: 1.45rem; }
    h2 { margin: 0 0 8px; font-size: 1.05rem; }
    h3 { margin: 0 0 6px; font-size: 0.92rem; color: var(--primary); }
    .muted { color: var(--muted-foreground); font-size: 0.83rem; margin: 0; }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }
    .tabs { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
    .tab-btn { background: var(--card); color: var(--muted-foreground); border: 1px solid var(--border); border-radius: 9px; padding: 8px 14px; font-size: 0.82rem; font-weight: 600; cursor: pointer; }
    .tab-btn.active { background: var(--primary); color: var(--primary-foreground); border-color: var(--primary); }
    .tab-panel { display: none; }
    .tab-panel.active { display: block; }
    .grid-2 { display: grid; grid-template-columns: 1fr; gap: 14px; }
    @media (min-width: 900px) { .grid-2 { grid-template-columns: 1.25fr 0.75fr; } .grid-2-eq { grid-template-columns: 1fr 1fr; } }
    .grid-2-eq { display: grid; grid-template-columns: 1fr; gap: 14px; }
    .kpi-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; margin-top: 10px; }
    @media (min-width: 680px) { .kpi-grid-4 { grid-template-columns: repeat(4, 1fr); } }
    .kpi { background: var(--background); border: 1px solid var(--border); border-radius: 8px; padding: 9px 11px; }
    .kpi-label { font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted-foreground); }
    .kpi-val { font-size: 1.0rem; font-weight: 700; margin-top: 2px; }
    .slider-row { display: flex; flex-direction: column; gap: 4px; margin: 10px 0; }
    .slider-head { display: flex; justify-content: space-between; font-size: 0.8rem; }
    input[type='range'] { width: 100%; accent-color: var(--primary); cursor: pointer; }
    canvas { width: 100%; height: auto; border-radius: 8px; background: var(--background); border: 1px solid var(--border); display: block; }
    .callout { background: var(--background); border-left: 3px solid var(--primary); padding: 10px 12px; border-radius: 0 8px 8px 0; font-size: 0.82rem; margin-top: 10px; }
    .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.7rem; font-weight: 700; background: rgba(16,185,129,0.18); color: var(--success); }
    .flex-row { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin-bottom: 10px; }
    .chip-toggle { display: inline-flex; align-items: center; gap: 6px; background: var(--background); border: 1px solid var(--border); border-radius: 999px; padding: 5px 11px; font-size: 0.78rem; cursor: pointer; user-select: none; }
    .chip-toggle input { accent-color: var(--primary); margin: 0; }
    table { width: 100%; border-collapse: collapse; font-size: 0.79rem; }
    th, td { text-align: left; padding: 7px 8px; border-bottom: 1px solid var(--border); }
    th { font-size: 0.69rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted-foreground); }
  </style>
</head>
<body>
  <div class="container">
    <div class="nav-bar-top">
      <a class="nav-link" href="../index.html">&larr; Back to Cosmic Origins App</a>
      <button type="button" id="btnTheme" class="btn">Switch Light / Dark</button>
    </div>

    <header class="header">
      <div>
        <div class="eyebrow">Horizon III &middot; Phase 10 Interactive Simulator</div>
        <h1>Full-Sky Exact CAMB CMB, Lensing A_L &amp; Neutrino Mass</h1>
        <p class="muted">Explore all 613 real Planck 2018 <code>plik_lite</code> TT/TE/EE bandpowers + 9 Planck PR4 gravitational lensing bins with exact CAMB 2.0.5 theory curves and live response sliders.</p>
      </div>
      <span class="badge mono">Planck 2018 + PR4 + DESI DR2</span>
    </header>

    <div class="tabs">
      <button class="tab-btn active" data-tab="t1">1. Live Full-Sky Spectrum</button>
      <button class="tab-btn" data-tab="t2">2. Pool-Ripple A_L Mystery</button>
      <button class="tab-btn" data-tab="t3">3. Probe Tug-of-War &amp; S₈</button>
      <button class="tab-btn" data-tab="t4">4. Plain-English Guide</button>
    </div>

    <!-- TAB 1 -->
    <section id="t1" class="tab-panel active">
      <div class="card">
        <div class="flex-row" id="specBtns">
          <button class="btn active" data-spec="tt_log">TT Full (ℓ=2–2500)</button>
          <button class="btn" data-spec="tt_hi">TT Peaks Zoom (ℓ=550–2000)</button>
          <button class="btn" data-spec="te">TE Polarization</button>
          <button class="btn" data-spec="ee">EE Polarization</button>
          <button class="btn" data-spec="pp">PR4 Lensing C_L^φφ</button>
        </div>
        <div class="grid-2">
          <div>
            <canvas id="cvMain" width="760" height="420"></canvas>
            <div class="kpi-grid kpi-grid-4" id="kpiMain"></div>
          </div>
          <div>
            <h3>Choose Universe Model</h3>
            <div class="flex-row" id="modelBtns"></div>
            <h3>Tweak Real Physics Sliders</h3>
            <p class="muted">Uses exact CAMB finite-difference response templates around the ΛCDM best fit.</p>
            <div class="slider-row">
              <div class="slider-head"><span>Peak-Smoothing Lensing <b>A_L</b></span><span class="mono" id="lblAL">1.00</span></div>
              <input type="range" id="slAL" min="0.70" max="1.50" step="0.01" value="1.00" />
            </div>
            <div class="slider-row">
              <div class="slider-head"><span>Total Neutrino Mass <b>Σm_ν</b> [eV]</span><span class="mono" id="lblMnu">0.06</span></div>
              <input type="range" id="slMnu" min="0.00" max="0.40" step="0.01" value="0.06" />
            </div>
            <div class="slider-row">
              <div class="slider-head"><span>Expansion Rate Shift <b>ΔH₀</b> [km/s/Mpc]</span><span class="mono" id="lblH0">+0.0</span></div>
              <input type="range" id="slH0" min="-4.0" max="6.0" step="0.2" value="0.0" />
            </div>
            <button class="btn" id="btnReset">Reset Sliders to Pure Fit</button>
            <div class="callout" id="liveNote"></div>
          </div>
        </div>
      </div>
    </section>

    <!-- TAB 2 -->
    <section id="t2" class="tab-panel">
      <div class="card">
        <h2>Seeing the Famous A_L "Wavy Pool Water" Effect</h2>
        <p class="muted">Subtracting the standard ΛCDM curve reveals a subtle ringing pattern between ℓ = 800 and 1800: Planck's peaks look slightly <b>more blurred</b> than standard gravity predicts — exactly like raising A_L above 1.0!</p>
        <canvas id="cvRes" width="1020" height="360"></canvas>
        <div class="slider-row" style="max-width:460px;">
          <div class="slider-head"><span>Drag <b>A_L</b> to match the real Planck ringing</span><span class="mono" id="lblAL2">1.00</span></div>
          <input type="range" id="slAL2" min="0.80" max="1.40" step="0.01" value="1.00" />
        </div>
        <div class="callout" id="alCallout"></div>
      </div>
    </section>

    <!-- TAB 3 -->
    <section id="t3" class="tab-panel">
      <div class="card">
        <h2>Which Telescope Drives the Scoreboard?</h2>
        <p class="muted">Toggle individual real probes on/off to see the exact χ² tug-of-war between high-ℓ Planck light, PR4 lensing, DESI DR2 galaxies, and DES-Dovekie supernovae.</p>
        <div class="flex-row" id="probeChecks"></div>
        <div class="grid-2-eq">
          <div><canvas id="cvTug" width="520" height="330"></canvas></div>
          <div><canvas id="cvS8" width="520" height="330"></canvas></div>
        </div>
        <div class="callout" id="tugNote"></div>
      </div>
    </section>

    <!-- TAB 4 -->
    <section id="t4" class="tab-panel">
      <div class="grid-2-eq">
        <div class="card">
          <h3>1. Why Upgrade from 3 Numbers to 627 Bins?</h3>
          <p class="muted">Before Phase 10, our lab squeezed the entire baby-universe photograph into just 3 summary numbers (like rating a concert by volume, tempo, and key). Now CAMB simulates all 2,508 sound-wave overtones across temperature (TT), polarization (TE/EE), and bent starlight (PR4 lensing).</p>
        </div>
        <div class="card">
          <h3>2. What Is the A_L Lensing Anomaly?</h3>
          <p class="muted">Think of looking at sharp mosaic tiles at the bottom of a swimming pool. Massive galaxies between us and the Big Bang act like rippling water, slightly blurring the CMB's sharp peaks and filling in its troughs. Planck's temperature map looks slightly blurrier than expected — a ~1.5–2.8σ puzzle!</p>
        </div>
        <div class="card">
          <h3>3. Why Are Neutrinos Being "Squeezed"?</h3>
          <p class="muted">Ghostly neutrinos race at nearly the speed of light and wash out small galaxy clumps, pulling the PR4 gravitational lensing curve downward. Lab experiments prove neutrinos weigh at least 0.059 eV — so squeezing them below 0.059 eV forces cosmologists to ask whether dark energy itself is evolving.</p>
        </div>
        <div class="card">
          <h3>4. Why Two S₈ Dots for DS_Noon_Thawing?</h3>
          <p class="muted">A standard dark-energy fluid leaves cold dark matter untouched (high S₈ ≈ 0.82). In our lab's conserved-baryon DS_Noon_Thawing model, ~9% of dark matter slowly converts into dark energy — leaving fewer clumps and dropping S₈ right down into weak-lensing territory (~0.76) while keeping 100% of baryons and LIGO black holes untouched!</p>
        </div>
      </div>
      <div class="card">
        <h3>Full-Sky Exact CAMB Summary Table</h3>
        <div style="overflow-x:auto"><table id="tblSum"></table></div>
      </div>
    </section>
  </div>

<script>
const PAYLOAD = __PAYLOAD_JSON__;
const COLORS = {
  LCDM: '#64b5f6', wCDM: '#90a4ae', w0waCDM: '#ffb74d',
  SR_Best_0p: '#4dd0e1', SR_Best_1p: '#ff6e7f', DS_Noon_Thawing: '#81c784'
};
let state = { spec: 'tt_log', model: 'LCDM', al: 1.0, mnu: 0.06, dh0: 0.0 };
const themeBtn = document.getElementById('btnTheme');
themeBtn.onclick = () => {
  const cur = document.documentElement.getAttribute('data-theme');
  document.documentElement.setAttribute('data-theme', cur === 'dark' ? 'light' : 'dark');
  drawAll();
};
document.querySelectorAll('.tab-btn').forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById(btn.dataset.tab).classList.add('active');
    drawAll();
  };
});

// Build model buttons
const mWrap = document.getElementById('modelBtns');
Object.keys(PAYLOAD.models).forEach(m => {
  const b = document.createElement('button');
  b.className = 'btn' + (m === state.model ? ' active' : '');
  b.textContent = m;
  b.style.borderBottom = `3px solid ${COLORS[m]}`;
  b.onclick = () => {
    state.model = m;
    mWrap.querySelectorAll('button').forEach(x => x.classList.remove('active'));
    b.classList.add('active');
    drawAll();
  };
  mWrap.appendChild(b);
});
document.querySelectorAll('#specBtns button').forEach(b => {
  b.onclick = () => {
    state.spec = b.dataset.spec;
    document.querySelectorAll('#specBtns button').forEach(x => x.classList.remove('active'));
    b.classList.add('active');
    drawMain();
  };
});

function syncSliders(fromAL2=false) {
  state.al = parseFloat(fromAL2 ? document.getElementById('slAL2').value : document.getElementById('slAL').value);
  state.mnu = parseFloat(document.getElementById('slMnu').value);
  state.dh0 = parseFloat(document.getElementById('slH0').value);
  document.getElementById('slAL').value = state.al.toFixed(2);
  document.getElementById('slAL2').value = state.al.toFixed(2);
  document.getElementById('lblAL').textContent = state.al.toFixed(2);
  document.getElementById('lblAL2').textContent = state.al.toFixed(2);
  document.getElementById('lblMnu').textContent = state.mnu.toFixed(2);
  document.getElementById('lblH0').textContent = (state.dh0 >= 0 ? '+' : '') + state.dh0.toFixed(1);
  drawAll();
}
['slAL','slMnu','slH0'].forEach(id => document.getElementById(id).oninput = () => syncSliders(false));
document.getElementById('slAL2').oninput = () => syncSliders(true);
document.getElementById('btnReset').onclick = () => {
  document.getElementById('slAL').value = '1.00';
  document.getElementById('slMnu').value = '0.06';
  document.getElementById('slH0').value = '0.0';
  syncSliders(false);
};

// Probe toggles
const probes = [
  ['chi2_plik', 'High-ℓ CMB (613)'],
  ['chi2_pp', 'PR4 Lensing (9)'],
  ['chi2_desi', 'DESI DR2 BAO (13)'],
  ['chi2_sn', 'DES-Dovekie SN (1820)']
];
let activeProbes = { chi2_plik: true, chi2_pp: true, chi2_desi: true, chi2_sn: true };
const pWrap = document.getElementById('probeChecks');
probes.forEach(([k, lbl]) => {
  const lab = document.createElement('label'); lab.className = 'chip-toggle';
  const cb = document.createElement('input'); cb.type = 'checkbox'; cb.checked = true;
  cb.onchange = () => { activeProbes[k] = cb.checked; drawTug(); };
  lab.appendChild(cb); lab.appendChild(document.createTextNode(lbl));
  pWrap.appendChild(lab);
});

function cssVar(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }

function tweakedCurve(modelName, key) {
  const base = PAYLOAD.models[modelName].spec[key];
  const dAL = PAYLOAD.derivatives.dAL_020[key];
  const dMn = PAYLOAD.derivatives.dMnu_019[key];
  const dH0 = PAYLOAD.derivatives.dH0_3[key];
  const fAL = (state.al - 1.0) / 0.20;
  const fMn = (state.mnu - 0.06) / 0.19;
  const fH0 = state.dh0 / 3.0;
  return base.map((v, i) => v + fAL * dAL[i] + fMn * dMn[i] + fH0 * dH0[i]);
}

function drawAxes(ctx, W, H, pad, xlabel, ylabel, ticksX, ticksY, fx, fy) {
  const fg = cssVar('--foreground'), mut = cssVar('--muted-foreground'), brd = cssVar('--border');
  ctx.strokeStyle = brd; ctx.lineWidth = 1; ctx.fillStyle = mut; ctx.font = '11px ui-monospace, monospace';
  ticksX.forEach(([v, lbl]) => {
    const x = fx(v); if (x < pad.l || x > W - pad.r) return;
    ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, H - pad.b); ctx.stroke();
    ctx.textAlign = 'center'; ctx.fillText(lbl, x, H - pad.b + 15);
  });
  ticksY.forEach(([v, lbl]) => {
    const y = fy(v); if (y < pad.t || y > H - pad.b) return;
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.textAlign = 'right'; ctx.fillText(lbl, pad.l - 6, y + 4);
  });
  ctx.strokeStyle = mut; ctx.beginPath();
  ctx.moveTo(pad.l, pad.t); ctx.lineTo(pad.l, H - pad.b); ctx.lineTo(W - pad.r, H - pad.b); ctx.stroke();
  ctx.fillStyle = fg; ctx.font = '12px sans-serif'; ctx.textAlign = 'center';
  ctx.fillText(xlabel, (pad.l + W - pad.r) / 2, H - 6);
  ctx.save(); ctx.translate(15, (pad.t + H - pad.b) / 2); ctx.rotate(-Math.PI / 2);
  ctx.fillText(ylabel, 0, 0); ctx.restore();
}

function drawMain() {
  const cv = document.getElementById('cvMain'), ctx = cv.getContext('2d');
  const W = cv.width, H = cv.height, pad = { l: 58, r: 18, t: 18, b: 40 };
  ctx.clearRect(0, 0, W, H);
  const ell = PAYLOAD.ell;
  const spec = state.spec;
  let fx, fy, ticksX, ticksY, ylabel, key, pts = [];
  if (spec === 'tt_log') {
    key = 'tt'; ylabel = 'D_ℓ^TT [μK²]';
    fx = l => pad.l + (Math.log10(Math.max(2, l)) - Math.log10(2)) / (Math.log10(2500) - Math.log10(2)) * (W - pad.l - pad.r);
    fy = v => H - pad.b - (v + 200) / 6700 * (H - pad.t - pad.b);
    ticksX = [[2,'2'],[10,'10'],[30,'30'],[100,'100'],[300,'300'],[1000,'1000'],[2500,'2500']];
    ticksY = [[0,'0'],[2000,'2000'],[4000,'4000'],[6000,'6000']];
    const lo = PAYLOAD.data.low_tt;
    lo.l.forEach((l,i) => pts.push([l, lo.d[i], lo.em[i], lo.ep[i], 0.55]));
    const d = PAYLOAD.data.tt;
    d.l.forEach((l,i) => pts.push([l, d.d[i], d.s[i], d.s[i], 0.78]));
  } else if (spec === 'tt_hi') {
    key = 'tt'; ylabel = 'D_ℓ^TT [μK²]';
    fx = l => pad.l + (l - 550) / (2000 - 550) * (W - pad.l - pad.r);
    fy = v => H - pad.b - (v - 0) / 2800 * (H - pad.t - pad.b);
    ticksX = [[600,'600'],[900,'900'],[1200,'1200'],[1500,'1500'],[1800,'1800'],[2000,'2000']];
    ticksY = [[0,'0'],[700,'700'],[1400,'1400'],[2100,'2100'],[2800,'2800']];
    const d = PAYLOAD.data.tt;
    d.l.forEach((l,i) => { if (l >= 550 && l <= 2000) pts.push([l, d.d[i], d.s[i], d.s[i], 0.85]); });
  } else if (spec === 'te') {
    key = 'te'; ylabel = 'D_ℓ^TE [μK²]';
    fx = l => pad.l + (l - 30) / (1996 - 30) * (W - pad.l - pad.r);
    fy = v => H - pad.b - (v + 170) / 335 * (H - pad.t - pad.b);
    ticksX = [[100,'100'],[500,'500'],[1000,'1000'],[1500,'1500'],[1900,'1900']];
    ticksY = [[-150,'-150'],[-75,'-75'],[0,'0'],[75,'75'],[150,'150']];
    const d = PAYLOAD.data.te;
    d.l.forEach((l,i) => pts.push([l, d.d[i], d.s[i], d.s[i], 0.72]));
  } else if (spec === 'ee') {
    key = 'ee'; ylabel = 'D_ℓ^EE [μK²]';
    fx = l => pad.l + (l - 30) / (1996 - 30) * (W - pad.l - pad.r);
    fy = v => H - pad.b - (v + 5) / 60 * (H - pad.t - pad.b);
    ticksX = [[100,'100'],[500,'500'],[1000,'1000'],[1500,'1500'],[1900,'1900']];
    ticksY = [[0,'0'],[15,'15'],[30,'30'],[45,'45']];
    const d = PAYLOAD.data.ee;
    d.l.forEach((l,i) => pts.push([l, d.d[i], d.s[i], d.s[i], 0.72]));
  } else {
    key = 'pp'; ylabel = '10⁷ [L(L+1)]² C_L^φφ / 2π';
    fx = l => pad.l + (l - 5) / 425 * (W - pad.l - pad.r);
    fy = v => H - pad.b - v / 1.75 * (H - pad.t - pad.b);
    ticksX = [[50,'50'],[100,'100'],[200,'200'],[300,'300'],[400,'400']];
    ticksY = [[0,'0'],[0.4,'0.4'],[0.8,'0.8'],[1.2,'1.2'],[1.6,'1.6']];
    const d = PAYLOAD.data.pp;
    d.l.forEach((l,i) => pts.push([l, d.d[i], d.s[i], d.s[i], 0.95]));
  }
  drawAxes(ctx, W, H, pad, 'Multipole ℓ (angular scale)', ylabel, ticksX, ticksY, fx, fy);

  // Data points
  const fg = cssVar('--foreground');
  pts.forEach(([l, d, em, ep, al]) => {
    const x = fx(l);
    ctx.globalAlpha = al; ctx.strokeStyle = fg; ctx.fillStyle = fg; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(x, fy(d - em)); ctx.lineTo(x, fy(d + ep)); ctx.stroke();
    ctx.beginPath(); ctx.arc(x, fy(d), spec === 'pp' ? 3.5 : 1.9, 0, 2 * Math.PI); ctx.fill();
  });
  ctx.globalAlpha = 1;

  // Baseline LCDM dashed reference
  ctx.strokeStyle = COLORS.LCDM; ctx.lineWidth = 1.3; ctx.setLineDash([4, 4]);
  ctx.beginPath(); let first = true;
  ell.forEach((l, i) => {
    if (spec === 'pp' && (l < 8 || l > 430)) return;
    if (spec === 'tt_hi' && (l < 550 || l > 2000)) return;
    if ((spec === 'te' || spec === 'ee') && (l < 30 || l > 1996)) return;
    const x = fx(l), y = fy(PAYLOAD.models.LCDM.spec[key][i]);
    if (first) { ctx.moveTo(x, y); first = false; } else ctx.lineTo(x, y);
  });
  ctx.stroke(); ctx.setLineDash([]);

  // Active tweaked curve
  const yMod = tweakedCurve(state.model, key);
  ctx.strokeStyle = COLORS[state.model]; ctx.lineWidth = 2.4;
  ctx.beginPath(); first = true;
  ell.forEach((l, i) => {
    if (spec === 'pp' && (l < 8 || l > 430)) return;
    if (spec === 'tt_hi' && (l < 550 || l > 2000)) return;
    if ((spec === 'te' || spec === 'ee') && (l < 30 || l > 1996)) return;
    const x = fx(l), y = fy(yMod[i]);
    if (first) { ctx.moveTo(x, y); first = false; } else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // KPI cards
  const m = PAYLOAD.models[state.model];
  document.getElementById('kpiMain').innerHTML = [
    ['Model Δln Z vs ΛCDM', (m.dlnZ >= 0 ? '+' : '') + m.dlnZ.toFixed(2)],
    ['H₀ [km/s/Mpc]', (m.H0 + state.dh0).toFixed(2)],
    ['S₈ (PPF / 2-fluid)', m.S8.toFixed(3) + (state.model === 'DS_Noon_Thawing' ? ` / ${m.S8c.toFixed(3)}` : '')],
    ['PR4 A_lens / A_ISW', `${m.A_lens.toFixed(3)} / ${m.A_isw.toFixed(2)}`],
  ].map(([k, v]) => `<div class="kpi"><div class="kpi-label">${k}</div><div class="kpi-val mono">${v}</div></div>`).join('');

  document.getElementById('liveNote').innerHTML =
    `<b>${state.model}</b>: χ² = <span class="mono">${m.chi2_total.toFixed(2)}</span> (High-ℓ CMB ${m.chi2_plik.toFixed(1)}, PR4 Lens ${m.chi2_pp.toFixed(2)}, DESI DR2 ${m.chi2_desi.toFixed(2)}, Dovekie SN ${m.chi2_sn.toFixed(1)}). ` +
    `Sliders apply exact CAMB response modes relative to A_L=1.00, Σm_ν=0.06 eV, ΔH₀=0.`;
}

function drawRes() {
  const cv = document.getElementById('cvRes'), ctx = cv.getContext('2d');
  const W = cv.width, H = cv.height, pad = { l: 60, r: 20, t: 18, b: 40 };
  ctx.clearRect(0, 0, W, H);
  const fx = l => pad.l + (l - 550) / (2000 - 550) * (W - pad.l - pad.r);
  const fy = v => H - pad.b - (v + 40) / 80 * (H - pad.t - pad.b);
  drawAxes(ctx, W, H, pad, 'Multipole ℓ (high-ℓ acoustic peaks)', 'ΔD_ℓ^TT vs ΛCDM [μK²]',
    [[600,'600'],[800,'800'],[1000,'1000'],[1200,'1200'],[1400,'1400'],[1600,'1600'],[1800,'1800'],[2000,'2000']],
    [[-30,'-30'],[-15,'-15'],[0,'0'],[15,'+15'],[30,'+30']], fx, fy);

  // Rebin real Planck residuals into 50-ell bins
  const ell = PAYLOAD.ell, ref = PAYLOAD.models.LCDM.spec.tt;
  const d = PAYLOAD.data.tt, fg = cssVar('--foreground');
  for (let lo = 550; lo < 2000; lo += 50) {
    let sw = 0, srx = 0, slx = 0;
    d.l.forEach((l, i) => {
      if (l >= lo && l < lo + 50) {
        // linear interp ref
        let j = 0; while (j < ell.length - 2 && ell[j+1] < l) j++;
        const t = (l - ell[j]) / Math.max(1, ell[j+1] - ell[j]);
        const r = ref[j] + t * (ref[j+1] - ref[j]);
        const w = 1 / (d.s[i] * d.s[i]);
        sw += w; srx += w * (d.d[i] - r); slx += w * l;
      }
    });
    if (sw > 0) {
      const lx = slx / sw, rx = srx / sw, sx = 1 / Math.sqrt(sw);
      ctx.strokeStyle = fg; ctx.fillStyle = fg; ctx.globalAlpha = 0.85;
      ctx.beginPath(); ctx.moveTo(fx(lx), fy(rx - sx)); ctx.lineTo(fx(lx), fy(rx + sx)); ctx.stroke();
      ctx.beginPath(); ctx.arc(fx(lx), fy(rx), 3.6, 0, 2 * Math.PI); ctx.fill();
    }
  }
  ctx.globalAlpha = 1;
  // Overlay current A_L ringing curve
  const fAL = (state.al - 1.0) / 0.20, dAL = PAYLOAD.derivatives.dAL_020.tt;
  ctx.strokeStyle = '#ce93d8'; ctx.lineWidth = 2.6; ctx.beginPath(); let first = true;
  ell.forEach((l, i) => {
    if (l < 550 || l > 2000) return;
    const x = fx(l), y = fy(fAL * dAL[i]);
    if (first) { ctx.moveTo(x, y); first = false; } else ctx.lineTo(x, y);
  });
  ctx.stroke();

  const [an, as] = PAYLOAD.anomalies.AL_nolens;
  const [af, afs] = PAYLOAD.anomalies.AL_full;
  document.getElementById('alCallout').innerHTML =
    `Real exact CAMB fit: <b>Planck CMB-only A_L = ${an.toFixed(3)} ± ${as.toFixed(3)}</b> (${((an-1)/as).toFixed(2)}σ above 1.00) · ` +
    `With <b>PR4 Lensing + DESI DR2 + DES-Dovekie: A_L = ${af.toFixed(3)} ± ${afs.toFixed(3)}</b> (${((af-1)/afs).toFixed(2)}σ).`;
}

function drawTug() {
  const cv = document.getElementById('cvTug'), ctx = cv.getContext('2d');
  const W = cv.width, H = cv.height, pad = { l: 120, r: 22, t: 24, b: 36 };
  ctx.clearRect(0, 0, W, H);
  const mods = Object.keys(PAYLOAD.models);
  const sum = m => probes.reduce((acc, [k]) => acc + (activeProbes[k] ? PAYLOAD.models[m][k] : 0), 0);
  const base = sum('LCDM');
  const dvals = mods.map(m => sum(m) - base);
  const minV = Math.min(-2, ...dvals) - 2, maxV = Math.max(2, ...dvals) + 2;
  const fx = v => pad.l + (v - minV) / (maxV - minV) * (W - pad.l - pad.r);
  const rowH = (H - pad.t - pad.b) / mods.length;
  ctx.strokeStyle = cssVar('--border'); ctx.beginPath(); ctx.moveTo(fx(0), pad.t); ctx.lineTo(fx(0), H - pad.b); ctx.stroke();
  ctx.font = '11px ui-monospace, monospace';
  mods.forEach((m, i) => {
    const y = pad.t + i * rowH + rowH * 0.2, bh = rowH * 0.6;
    const x0 = fx(0), x1 = fx(dvals[i]);
    ctx.fillStyle = COLORS[m];
    ctx.fillRect(Math.min(x0, x1), y, Math.max(2, Math.abs(x1 - x0)), bh);
    ctx.fillStyle = cssVar('--foreground'); ctx.textAlign = 'right';
    ctx.fillText(m, pad.l - 8, y + bh * 0.68);
    ctx.textAlign = dvals[i] >= 0 ? 'left' : 'right';
    ctx.fillText((dvals[i] >= 0 ? '+' : '') + dvals[i].toFixed(1), x1 + (dvals[i] >= 0 ? 4 : -4), y + bh * 0.68);
  });
  ctx.fillStyle = cssVar('--muted-foreground'); ctx.textAlign = 'center';
  ctx.fillText('Δχ² vs ΛCDM (negative = better fit)', (pad.l + W - pad.r)/2, H - 10);

  // S8 vs H0 scatter
  const c2 = document.getElementById('cvS8'), x2 = c2.getContext('2d');
  const W2 = c2.width, H2 = c2.height, p2 = { l: 58, r: 18, t: 24, b: 38 };
  x2.clearRect(0, 0, W2, H2);
  const fH = h => p2.l + (h - 66.0) / 8.8 * (W2 - p2.l - p2.r);
  const fS = s => H2 - p2.b - (s - 0.74) / 0.12 * (H2 - p2.t - p2.b);
  x2.fillStyle = 'rgba(239,68,68,0.14)'; x2.fillRect(fH(72.0), p2.t, fH(74.08) - fH(72.0), H2 - p2.t - p2.b);
  x2.fillStyle = 'rgba(129,199,132,0.13)'; x2.fillRect(p2.l, fS(0.793), W2 - p2.l - p2.r, fS(0.759) - fS(0.793));
  drawAxes(x2, W2, H2, p2, 'H₀ [km/s/Mpc]  (red band = SH0ES)', 'S₈  (green band = DES Y3)',
    [[66,'66'],[68,'68'],[70,'70'],[72,'72'],[74,'74']],
    [[0.75,'0.75'],[0.78,'0.78'],[0.81,'0.81'],[0.84,'0.84']], fH, fS);
  mods.forEach(m => {
    const r = PAYLOAD.models[m];
    x2.fillStyle = COLORS[m]; x2.beginPath(); x2.arc(fH(r.H0), fS(r.S8), 6, 0, 2 * Math.PI); x2.fill();
    x2.fillStyle = cssVar('--foreground'); x2.font = '10px sans-serif'; x2.textAlign = 'left';
    x2.fillText(m.replace('_Thawing',''), fH(r.H0) + 8, fS(r.S8) + 3);
  });
  const ds = PAYLOAD.models.DS_Noon_Thawing;
  x2.strokeStyle = '#c8e6c9'; x2.lineWidth = 2; x2.beginPath();
  x2.moveTo(fH(ds.H0), fS(ds.S8)); x2.lineTo(fH(ds.H0), fS(ds.S8c)); x2.stroke();
  x2.fillStyle = '#c8e6c9'; x2.beginPath(); x2.arc(fH(ds.H0), fS(ds.S8c), 6, 0, 2 * Math.PI); x2.fill();
  x2.fillText('DS 2-fluid!', fH(ds.H0) + 8, fS(ds.S8c) + 4);

  document.getElementById('tugNote').innerHTML =
    `Neutrino mass 95% upper limits (exact CAMB): <b>ΛCDM &lt; ${PAYLOAD.anomalies.mnu95_lcdm} eV</b> · ` +
    `<b>SR_Best_1p &lt; ${PAYLOAD.anomalies.mnu95_sr1} eV</b> · <b>w0waCDM &lt; ${PAYLOAD.anomalies.mnu95_w0wa} eV</b> (Normal Ordering floor = 0.059 eV).`;
}

function buildTable() {
  const tb = document.getElementById('tblSum');
  const rows = Object.entries(PAYLOAD.models).map(([m, r]) =>
    `<tr><td style="color:${COLORS[m]};font-weight:700">${m}</td>` +
    `<td class="mono">${r.chi2_total.toFixed(2)}</td>` +
    `<td class="mono">${(r.dlnZ>=0?'+':'')+r.dlnZ.toFixed(2)}</td>` +
    `<td class="mono">${r.chi2_plik.toFixed(1)}</td>` +
    `<td class="mono">${r.chi2_desi.toFixed(2)}</td>` +
    `<td class="mono">${r.chi2_sn.toFixed(1)}</td>` +
    `<td class="mono">${r.H0.toFixed(2)}</td>` +
    `<td class="mono">${r.S8.toFixed(3)}${m==='DS_Noon_Thawing'?' ('+r.S8c.toFixed(3)+' 2f)':''}</td></tr>`
  ).join('');
  tb.innerHTML = `<thead><tr><th>Model</th><th>Total χ²</th><th>Δln Z</th><th>CMB (613)</th><th>DESI (13)</th><th>SN (1820)</th><th>H₀</th><th>S₈</th></tr></thead><tbody>${rows}</tbody>`;
}

function drawAll() { drawMain(); drawRes(); drawTug(); }
buildTable();
drawAll();
</script>
</body>
</html>
"""


def main() -> None:
    payload = json.loads(PAYLOAD_PATH.read_text(encoding="utf-8"))
    html = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", json.dumps(payload, separators=(",", ":")))
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Built {OUT_HTML} ({len(html):,} bytes)")


if __name__ == "__main__":
    main()
