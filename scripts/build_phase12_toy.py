#!/usr/bin/env python3
"""Build self-contained docs/toys/phase12_cmb_spa_and_sr1.html from exp17 toy_payload.json."""

from __future__ import annotations

import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
PAYLOAD_PATH = ROOT_DIR / "results" / "exp17_cmb_spa_and_sr1_physics" / "toy_payload.json"
OUT_HTML = ROOT_DIR / "docs" / "toys" / "phase12_cmb_spa_and_sr1.html"

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Phase 12 Simulator — 3-Telescope CMB-SPA &amp; SR_Best_1p Physics Lab</title>
  <style>
    :root {
      --bg: #0e1116; --card: #161b22; --fg: #eef1f4; --muted: #9aa4b2;
      --border: rgba(255,255,255,0.12); --primary: #34d399; --primary-fg: #0e1116;
      --secondary: #222a35; --c1: #60a5fa; --c2: #f59e0b; --c3: #34d399;
      --c4: #ff6e7f; --c5: #ce93d8; --c6: #4dd0e1;
    }
    [data-theme='light'] {
      --bg: #f6f4ef; --card: #ffffff; --fg: #181a1f; --muted: #535b66;
      --border: rgba(20,24,31,0.14); --primary: #059669; --primary-fg: #ffffff;
      --secondary: #e7e2d8; --c1: #2563eb; --c2: #d97706; --c3: #059669;
      --c4: #e11d48; --c5: #7c3aed; --c6: #0891b2;
    }
    *, *::before, *::after { box-sizing: border-box; }
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: var(--bg); color: var(--fg); padding: 16px; line-height: 1.5; }
    .container { max-width: 74rem; margin: 0 auto; }
    .nav { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; font-size: 0.82rem; }
    .nav a { color: var(--primary); text-decoration: none; font-weight: 600; }
    .btn { background: var(--secondary); color: var(--fg); border: 1px solid var(--border); border-radius: 8px; padding: 7px 13px; font-size: 0.8rem; font-weight: 600; cursor: pointer; }
    .btn:hover { border-color: var(--primary); }
    .btn.active { background: var(--primary); color: var(--primary-fg); border-color: var(--primary); }
    .header { border-bottom: 1px solid var(--border); padding-bottom: 12px; margin-bottom: 14px; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; }
    .eyebrow { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--primary); font-weight: 700; }
    h1 { margin: 4px 0 6px; font-size: 1.45rem; }
    h2 { margin: 0 0 8px; font-size: 1.05rem; }
    .muted { color: var(--muted); font-size: 0.83rem; margin: 0; }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
    .badge { padding: 3px 10px; border-radius: 999px; font-size: 0.7rem; font-weight: 700; background: rgba(52,211,153,0.16); color: var(--primary); }
    .tabs { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
    .tab-btn { background: var(--card); color: var(--muted); border: 1px solid var(--border); border-radius: 9px; padding: 8px 14px; font-size: 0.82rem; font-weight: 600; cursor: pointer; }
    .tab-btn.active { background: var(--primary); color: var(--primary-fg); border-color: var(--primary); }
    .panel { display: none; }
    .panel.active { display: block; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; margin-bottom: 14px; }
    .grid2 { display: grid; grid-template-columns: 1fr; gap: 14px; }
    @media (min-width: 900px) { .grid2 { grid-template-columns: 1.2fr 0.8fr; } .grid2eq { grid-template-columns: 1fr 1fr; } }
    .grid2eq { display: grid; grid-template-columns: 1fr; gap: 14px; }
    .kpis { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; margin-top: 10px; }
    @media (min-width: 680px) { .kpis4 { grid-template-columns: repeat(4, 1fr); } }
    .kpi { background: var(--bg); border: 1px solid var(--border); border-radius: 8px; padding: 9px 11px; }
    .kl { font-size: 0.67rem; text-transform: uppercase; color: var(--muted); letter-spacing: 0.04em; }
    .kv { font-size: 1.0rem; font-weight: 700; margin-top: 2px; }
    .srow { margin: 10px 0; }
    .shead { display: flex; justify-content: space-between; font-size: 0.8rem; margin-bottom: 3px; }
    input[type='range'] { width: 100%; accent-color: var(--primary); cursor: pointer; }
    canvas { width: 100%; height: auto; border-radius: 8px; background: var(--bg); border: 1px solid var(--border); display: block; }
    .callout { background: var(--bg); border-left: 3px solid var(--primary); padding: 10px 12px; border-radius: 0 8px 8px 0; font-size: 0.82rem; margin-top: 10px; }
    .flex { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
    table { width: 100%; border-collapse: collapse; font-size: 0.78rem; }
    th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border); }
    th { font-size: 0.68rem; text-transform: uppercase; color: var(--muted); }
  </style>
</head>
<body>
<div class="container">
  <div class="nav">
    <a href="../index.html">&larr; Back to Cosmic Origins App</a>
    <button type="button" id="btnTheme" class="btn">Switch Light / Dark</button>
  </div>
  <header class="header">
    <div>
      <div class="eyebrow">Horizon III &middot; Phase 12 Interactive Simulator</div>
      <h1>3-Telescope CMB-SPA &amp; SR_Best_1p Physics Lab</h1>
      <p class="muted">Cross-examine <b>Planck PR4 CamSpec</b> (6,413 multipoles), <b>ACT DR6</b> (Chile), <b>SPT-3G D1</b> (South Pole), and <b>3-observatory lensing</b> (1.59% precision!) — then test what physical laws could power <code>X(z) = p₀^z (1+z)^{-(1+z)}</code>.</p>
    </div>
    <span class="badge mono">Planck PR4 + ACT DR6 + SPT-3G D1</span>
  </header>

  <div class="tabs">
    <button class="tab-btn active" data-tab="t1">1. 3-Telescope Blind Test</button>
    <button class="tab-btn" data-tab="t2">2. Live SR_Best_1p Physics Lab</button>
    <button class="tab-btn" data-tab="t3">3. A_L, Neutrinos &amp; R² Rescue</button>
    <button class="tab-btn" data-tab="t4">4. Plain-English &amp; DESI DR3</button>
  </div>

  <!-- TAB 1 -->
  <section id="t1" class="panel active">
    <div class="grid2eq">
      <div class="card">
        <h2>Blind Unseen-Telescope Verdict vs. Joint Refit</h2>
        <div class="flex">
          <button class="btn active" id="btnBlind">Zero-Refit Blind Δχ²</button>
          <button class="btn" id="btnSuites">5-Suite Joint Δln Z</button>
        </div>
        <canvas id="cvArena" width="600" height="330"></canvas>
        <div class="callout" id="arenaNote">
          Cycle 15 fit models ONLY to <b>Planck PR3 plik_lite</b>. Then we froze every parameter and predicted 4 unseen 2025–2026 datasets: <b>SR_Best_1p</b> improved every single one, while <b>SR_Best_0p</b> got worse on all four!
        </div>
      </div>
      <div class="card">
        <h2>3-Observatory Combined CMB Lensing (1.59%!)</h2>
        <p class="muted" style="margin-bottom:8px;">Blue = ACT DR6 &middot; Amber = Planck PR4 &middot; Purple = SPT-3G D1 MUSE &middot; Green = SR_Best_1p &middot; Red = ΛCDM</p>
        <canvas id="cvLens" width="600" height="330"></canvas>
        <div class="kpis kpis4" id="kpiT1"></div>
      </div>
    </div>
  </section>

  <!-- TAB 2 -->
  <section id="t2" class="panel">
    <div class="grid2">
      <div class="card">
        <h2>Generalized Stirling Dark Energy &amp; Ghost-Free DM→DE Transfer</h2>
        <p class="muted" style="margin-bottom:8px;"><code>X(z) = p₀^z · (1+z)^(-β(1+z))</code> — drag <b>p₀</b>, <b>β</b>, and true DE state <b>w_true</b> to see if pure non-phantom dark matter decay mimics the curve with <b>100% Q &gt; 0</b>!</p>
        <canvas id="cvDE" width="660" height="320"></canvas>
        <div class="kpis kpis4" id="kpiT2"></div>
      </div>
      <div class="card">
        <h2>Live Theory Controls</h2>
        <div class="srow">
          <div class="shead"><span>p₀ (shape parameter)</span><span class="mono" id="valP0">4.09</span></div>
          <input type="range" id="slP0" min="2.2" max="6.5" step="0.01" value="4.09" />
        </div>
        <div class="srow">
          <div class="shead"><span>β (Stirling exponent — SR_Best_1p is 1.00!)</span><span class="mono" id="valBeta">1.00</span></div>
          <input type="range" id="slBeta" min="0.50" max="1.60" step="0.01" value="1.00" />
        </div>
        <div class="srow">
          <div class="shead"><span>True DE w_true (for zero-ghost DM→DE inversion)</span><span class="mono" id="valWt">-0.75</span></div>
          <input type="range" id="slWt" min="-1.00" max="-0.65" step="0.01" value="-0.75" />
        </div>
        <div class="flex" style="margin-top:8px;">
          <button class="btn" id="btnResetDE">Reset to CMB-SPA Best-Fit</button>
          <button class="btn active" id="btnModeW">Show w(z)</button>
          <button class="btn" id="btnModeX">Show X(z)</button>
          <button class="btn" id="btnModeQ">Show Q(z) DM→DE</button>
        </div>
        <div class="callout" id="physCallout"></div>
      </div>
    </div>
  </section>

  <!-- TAB 3 -->
  <section id="t3" class="panel">
    <div class="grid2eq">
      <div class="card">
        <h2>A_L Peak-Smoothing Anomaly Across Telescopes</h2>
        <canvas id="cvAL" width="600" height="310"></canvas>
        <div class="callout">A_L = 1.00 is standard Einstein gravity. Watch how moving from Planck PR3 to PR4 CamSpec, ACT DR6, and SPT-3G D1 shifts the wavy-pool anomaly!</div>
      </div>
      <div class="card">
        <h2>Neutrino Mass Squeeze (Σm_ν vs. 0.059 eV Lab Floor)</h2>
        <canvas id="cvMnu" width="600" height="310"></canvas>
        <div class="callout">Dots = median, bars = 95% upper bound. Underground neutrino labs require <b>Σm_ν ≥ 0.059 eV</b> (amber dashed line).</div>
      </div>
    </div>
    <div class="card">
      <h2>Primordial Tilt n_s vs. Starobinsky R² Inflation (0.9631–0.9675)</h2>
      <div style="overflow-x:auto;">
        <table id="tblNs"></table>
      </div>
    </div>
  </section>

  <!-- TAB 4 -->
  <section id="t4" class="panel">
    <div class="grid2eq">
      <div class="card">
        <h2>Future DESI DR3 &amp; Euclid Tie-Breaker Forecast</h2>
        <canvas id="cvFc" width="600" height="310"></canvas>
        <div class="callout">Notice where <b>SR_Best_1p</b> (green) separates from textbook <b>w0waCDM</b> (blue): the amber curve shows the exact percent gap in cosmic ruler <code>D_H(z)</code>!</div>
      </div>
      <div class="card">
        <h2>Plain-English Guide (High-School Physics)</h2>
        <div class="callout" style="margin-top:0;">
          <b>1. Three Judges in Three Continents:</b> Earlier we only checked one space telescope's older processing (<b>Planck PR3</b>). Now we cross-checked its newer rerun (<b>PR4 CamSpec</b>, 6,413 notes), Chile's mountain dish (<b>ACT DR6</b>), and the South Pole dish (<b>SPT-3G D1</b>) — plus their combined <b>1.59%-precision</b> dark-matter bending map.
        </div>
        <div class="callout">
          <b>2. No Big Rip, No Early Pollution:</b> Even though <code>SR_Best_1p</code> dips below <code>w = -1</code> at <code>z ≈ 0.5</code>, it does NOT rip the universe apart! As time goes to infinity, it settles smoothly into a calm cosmological constant (<code>1/p₀ ≈ 24%</code> of today's value), doubling our eventual cosmic horizon from 17 to 35 billion light-years. And at the Big Bang it drops to zero!
        </div>
        <div class="callout">
          <b>3. Ghost-Free Escape Hatch:</b> If true dark energy is ordinary non-phantom quintessence (<code>w ≈ -0.75</code>) fed by dark matter slowly leaking energy into it during cosmic noon, an observer who assumes dark matter never decays gets <i>fooled</i> into seeing a phantom crossing — zero ghosts required!
        </div>
        <div class="callout">
          <b>4. Unscreened Modified Gravity Caught:</b> Trying to fake <code>SR_Best_1p</code> with a changing Newton's constant <code>G</code> breaks Lunar Laser Ranging bounds by <b>7×</b> (unless screened near planets!).
        </div>
      </div>
    </div>
  </section>
</div>

<script>
const DATA = __PAYLOAD__;
let arenaMode = 'blind';
let deMode = 'w';

function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
function setupCanvas(id) {
  const c = document.getElementById(id);
  const ctx = c.getContext('2d');
  ctx.clearRect(0, 0, c.width, c.height);
  return { c, ctx, W: c.width, H: c.height };
}

function drawArena() {
  const { ctx, W, H } = setupCanvas('cvArena');
  const pad = { l: 56, r: 16, t: 24, b: 46 };
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  let groups = [], series = [];
  if (arenaMode === 'blind') {
    groups = ['PR3\n(seen)', 'CamSpec\n(unseen)', 'ACT DR6\n(unseen)', 'SPT-3G\n(unseen)', 'APS Lens\n(unseen)'];
    const keys = ['plik_dchi2', 'camspec_dchi2', 'act_dchi2', 'spt_dchi2', 'aps_lens_dchi2'];
    series = [
      { name: 'SR_Best_1p', col: css('--c3'), vals: keys.map(k => DATA.blind_unseen.SR_Best_1p[k]) },
      { name: 'w0waCDM', col: css('--c1'), vals: keys.map(k => DATA.blind_unseen.w0waCDM[k]) },
      { name: 'DS_Noon', col: css('--c2'), vals: keys.map(k => DATA.blind_unseen.DS_Noon_Thawing[k]) },
      { name: 'SR_Best_0p', col: css('--c4'), vals: keys.map(k => DATA.blind_unseen.SR_Best_0p[k]) },
    ];
  } else {
    const sks = ['PR3_PR4L', 'CamSpec_PR4L', 'PACT_L', 'CamSpec_APSL', 'CMB_SPA'];
    groups = ['PR3 plik', 'CamSpec', 'P-ACT-L', 'Cam+APS', 'CMB-SPA'];
    series = [
      { name: 'SR_Best_1p', col: css('--c3'), vals: sks.map(s => DATA.suites[s]?.SR_Best_1p?.dlnZ_vs_LCDM ?? 0) },
      { name: 'SR_Best_0p', col: css('--c5'), vals: sks.map(s => DATA.suites[s]?.SR_Best_0p?.dlnZ_vs_LCDM ?? 0) },
      { name: 'DS_Noon', col: css('--c2'), vals: sks.map(s => DATA.suites[s]?.DS_Noon_Thawing?.dlnZ_vs_LCDM ?? 0) },
      { name: 'w0waCDM', col: css('--c1'), vals: sks.map(s => DATA.suites[s]?.w0waCDM?.dlnZ_vs_LCDM ?? 0) },
    ];
  }
  const allV = series.flatMap(s => s.vals).concat([0]);
  const vmin = Math.min(...allV) - 1, vmax = Math.max(...allV) + 1;
  const yOf = v => pad.t + (vmax - v) / (vmax - vmin) * ph;
  ctx.strokeStyle = css('--border'); ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const v = vmin + (vmax - vmin) * i / 4;
    const y = yOf(v);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.fillStyle = css('--muted'); ctx.font = '10px monospace'; ctx.textAlign = 'right';
    ctx.fillText(v.toFixed(1), pad.l - 6, y + 3);
  }
  ctx.strokeStyle = css('--muted'); ctx.setLineDash([4,4]);
  ctx.beginPath(); ctx.moveTo(pad.l, yOf(0)); ctx.lineTo(W - pad.r, yOf(0)); ctx.stroke(); ctx.setLineDash([]);
  const gw = pw / groups.length, bw = gw * 0.19;
  groups.forEach((g, gi) => {
    const cx = pad.l + (gi + 0.5) * gw;
    series.forEach((s, si) => {
      const v = s.vals[gi];
      const x = cx + (si - 1.5) * bw - bw * 0.45;
      const y0 = yOf(0), yv = yOf(v);
      ctx.fillStyle = s.col;
      ctx.fillRect(x, Math.min(y0, yv), bw * 0.9, Math.abs(yv - y0));
    });
    ctx.fillStyle = css('--fg'); ctx.font = '10px sans-serif'; ctx.textAlign = 'center';
    g.split('\n').forEach((ln, li) => ctx.fillText(ln, cx, H - pad.b + 15 + li * 12));
  });
  let lx = pad.l;
  series.forEach(s => {
    ctx.fillStyle = s.col; ctx.fillRect(lx, 7, 10, 10);
    ctx.fillStyle = css('--fg'); ctx.font = '10px sans-serif'; ctx.textAlign = 'left';
    ctx.fillText(s.name, lx + 14, 16); lx += 95;
  });
}

function drawLens() {
  const { ctx, W, H } = setupCanvas('cvLens');
  const pad = { l: 50, r: 16, t: 18, b: 36 };
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  const L = DATA.aps_lens_data;
  const xOf = ell => pad.l + (Math.log10(ell) - Math.log10(25)) / (Math.log10(1600) - Math.log10(25)) * pw;
  const yOf = v => pad.t + (1.6 - v) / 1.6 * ph;
  ctx.strokeStyle = css('--border');
  [0.2, 0.6, 1.0, 1.4].forEach(v => {
    ctx.beginPath(); ctx.moveTo(pad.l, yOf(v)); ctx.lineTo(W - pad.r, yOf(v)); ctx.stroke();
    ctx.fillStyle = css('--muted'); ctx.font = '10px monospace'; ctx.textAlign = 'right';
    ctx.fillText(v.toFixed(1), pad.l - 5, yOf(v) + 3);
  });
  [40, 100, 300, 1000].forEach(el => {
    ctx.fillStyle = css('--muted'); ctx.textAlign = 'center';
    ctx.fillText(el, xOf(el), H - pad.b + 15);
  });
  function plotCurve(arr, col, dash) {
    ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.setLineDash(dash); ctx.beginPath();
    L.th_ell.forEach((el, i) => {
      const x = xOf(el), y = yOf(arr[i]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke(); ctx.setLineDash([]);
  }
  plotCurve(L.th_lcdm, css('--c4'), [4,3]);
  plotCurve(L.th_sr1, css('--c3'), []);
  function plotPts(els, vs, es, col) {
    ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = 1.3;
    els.forEach((el, i) => {
      if (el < 25 || el > 1600) return;
      const x = xOf(el), y = yOf(vs[i]), y1 = yOf(vs[i] - es[i]), y2 = yOf(vs[i] + es[i]);
      ctx.beginPath(); ctx.moveTo(x, y1); ctx.lineTo(x, y2); ctx.stroke();
      ctx.beginPath(); ctx.arc(x, y, 3, 0, 2 * Math.PI); ctx.fill();
    });
  }
  plotPts(L.act_ell, L.act_val, L.act_sig, css('--c1'));
  plotPts(L.p_ell, L.p_val, L.p_sig, css('--c2'));
  plotPts(L.s_ell, L.s_val, L.s_sig, css('--c5'));
  ctx.fillStyle = css('--muted'); ctx.font = '10px sans-serif'; ctx.textAlign = 'center';
  ctx.fillText('Lensing Multipole L', pad.l + pw / 2, H - 6);
}

function X_stirling(z, p0, beta) {
  const x = 1 + z;
  return Math.exp((x - 1) * Math.log(p0) - beta * x * Math.log(x));
}
function w_stirling(z, p0, beta) {
  const x = 1 + z;
  return -1 + (x / 3) * (Math.log(p0) - beta * (1 + Math.log(x)));
}

function drawDE() {
  const p0 = parseFloat(document.getElementById('slP0').value);
  const beta = parseFloat(document.getElementById('slBeta').value);
  const wt = parseFloat(document.getElementById('slWt').value);
  document.getElementById('valP0').textContent = p0.toFixed(2);
  document.getElementById('valBeta').textContent = beta.toFixed(2);
  document.getElementById('valWt').textContent = wt.toFixed(2);

  const zs = []; for (let i = 0; i <= 150; i++) zs.push(i * 0.02);
  const Xs = zs.map(z => X_stirling(z, p0, beta));
  const ws = zs.map(z => w_stirling(z, p0, beta));
  const om = 0.305, omde = 1 - om;
  const Ds = zs.map((z, i) => om * Math.pow(1 + z, 3) + omde * Xs[i]);
  const dD = zs.map((z, i) => 3 * om * Math.pow(1 + z, 3) + 3 * (1 + ws[i]) * omde * Xs[i]);
  const rDE = zs.map((_, i) => (dD[i] - 3 * Ds[i]) / (3 * wt));
  const rC = zs.map((_, i) => Ds[i] - rDE[i]);
  const Qs = zs.map((z, i) => {
    const i0 = Math.max(0, i - 1), i1 = Math.min(zs.length - 1, i + 1);
    const dlnx = Math.log(1 + zs[i1]) - Math.log(1 + zs[i0]);
    return ((rC[i1] - rC[i0]) / dlnx - 3 * rC[i]) / omde;
  });

  const { ctx, W, H } = setupCanvas('cvDE');
  const pad = { l: 54, r: 16, t: 20, b: 36 };
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  const arr = deMode === 'w' ? ws : (deMode === 'X' ? Xs : Qs);
  const ref = deMode === 'w' ? -1 : (deMode === 'X' ? 1 : 0);
  const ymin = deMode === 'w' ? -2.4 : (deMode === 'X' ? 0 : Math.min(-0.6, ...arr) - 0.15);
  const ymax = deMode === 'w' ? -0.6 : (deMode === 'X' ? Math.max(1.4, ...arr) + 0.15 : Math.max(2.0, ...arr) + 0.2);
  const xOf = z => pad.l + z / 3.0 * pw;
  const yOf = v => pad.t + (ymax - v) / (ymax - ymin) * ph;

  ctx.strokeStyle = css('--border');
  for (let i = 0; i <= 4; i++) {
    const v = ymin + (ymax - ymin) * i / 4;
    ctx.beginPath(); ctx.moveTo(pad.l, yOf(v)); ctx.lineTo(W - pad.r, yOf(v)); ctx.stroke();
    ctx.fillStyle = css('--muted'); ctx.font = '10px monospace'; ctx.textAlign = 'right';
    ctx.fillText(v.toFixed(2), pad.l - 5, yOf(v) + 3);
  }
  ctx.strokeStyle = css('--c2'); ctx.setLineDash([4,4]);
  ctx.beginPath(); ctx.moveTo(pad.l, yOf(ref)); ctx.lineTo(W - pad.r, yOf(ref)); ctx.stroke(); ctx.setLineDash([]);
  ctx.strokeStyle = css('--c3'); ctx.lineWidth = 2.6; ctx.beginPath();
  zs.forEach((z, i) => {
    const y = Math.max(pad.t, Math.min(H - pad.b, yOf(arr[i])));
    if (i === 0) ctx.moveTo(xOf(z), y); else ctx.lineTo(xOf(z), y);
  });
  ctx.stroke();

  const xStar = Math.pow(p0, 1 / beta) / Math.E;
  const zStar = xStar - 1;
  const fracPos = Qs.filter(q => q >= 0).length / Qs.length * 100;
  document.getElementById('kpiT2').innerHTML = `
    <div class="kpi"><div class="kl">w(z=0) Today</div><div class="kv mono">${ws[0].toFixed(3)}</div></div>
    <div class="kpi"><div class="kl">Phantom Cross z*</div><div class="kv mono">${zStar.toFixed(3)}</div></div>
    <div class="kpi"><div class="kl">Future X(∞)</div><div class="kv mono">${(1/p0).toFixed(3)}</div></div>
    <div class="kpi"><div class="kl">Q &gt; 0 (z=0..3)</div><div class="kv mono">${fracPos.toFixed(0)}%</div></div>`;
  document.getElementById('physCallout').innerHTML = fracPos > 99
    ? `<b>ZERO-GHOST MATCH!</b> At <code>w_true = ${wt.toFixed(2)}</code>, <b>100%</b> of cosmic history (z=0..3) has positive DM→DE transfer <code>Q &gt; 0</code> — no phantom field needed!`
    : `At <code>w_true = ${wt.toFixed(2)}</code>, <code>Q(z)</code> flips sign over ${(100-fracPos).toFixed(0)}% of z=0..3. Try pushing <b>w_true</b> upward toward <b>-0.75</b> to watch the negative dip vanish!`;
}

function drawAL() {
  const { ctx, W, H } = setupCanvas('cvAL');
  const rows = [
    ['PR3 (CMB)', DATA.alens.PR3_nolens_LCDM, css('--c1')],
    ['CamSpec (CMB)', DATA.alens.CamSpec_nolens_LCDM, css('--c1')],
    ['P-ACT (CMB)', DATA.alens.PACT_nolens_LCDM, css('--c1')],
    ['CMB-SPA (CMB)', DATA.alens.SPA_nolens_LCDM, css('--c1')],
    ['PR3 (joint)', DATA.alens.PR3_joint_LCDM, css('--c2')],
    ['CamSpec (joint)', DATA.alens.CamSpec_joint_LCDM, css('--c2')],
    ['SPA LCDM', DATA.alens.SPA_joint_LCDM, css('--c2')],
    ['SPA SR1', DATA.alens.SPA_joint_SR1, css('--c3')],
  ].filter(r => r[1]);
  const pad = { l: 112, r: 22, t: 18, b: 34 };
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  const xOf = v => pad.l + (v - 0.90) / 0.42 * pw;
  ctx.strokeStyle = css('--c3'); ctx.setLineDash([4,4]); ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.moveTo(xOf(1.0), pad.t); ctx.lineTo(xOf(1.0), H - pad.b); ctx.stroke(); ctx.setLineDash([]);
  [0.95, 1.00, 1.10, 1.20, 1.30].forEach(v => {
    ctx.fillStyle = css('--muted'); ctx.font = '10px monospace'; ctx.textAlign = 'center';
    ctx.fillText(v.toFixed(2), xOf(v), H - pad.b + 15);
  });
  rows.forEach(([lbl, obj, col], i) => {
    const y = pad.t + (i + 0.5) * (ph / rows.length);
    ctx.fillStyle = css('--fg'); ctx.font = '11px sans-serif'; ctx.textAlign = 'right';
    ctx.fillText(lbl, pad.l - 10, y + 4);
    ctx.strokeStyle = col; ctx.lineWidth = 2.4;
    ctx.beginPath(); ctx.moveTo(xOf(obj.A_L - obj.A_L_err), y); ctx.lineTo(xOf(obj.A_L + obj.A_L_err), y); ctx.stroke();
    ctx.fillStyle = col; ctx.beginPath(); ctx.arc(xOf(obj.A_L), y, 5.5, 0, 2 * Math.PI); ctx.fill();
    ctx.fillStyle = css('--muted'); ctx.font = '10px monospace'; ctx.textAlign = 'left';
    ctx.fillText(`${obj.A_L.toFixed(3)}±${obj.A_L_err.toFixed(3)}`, xOf(obj.A_L + obj.A_L_err) + 6, y + 3);
  });
}

function drawMnu() {
  const { ctx, W, H } = setupCanvas('cvMnu');
  const keys = ['PR3_LCDM','PR3_SR1','CamSpec_LCDM','CamSpec_w0wa','CamSpec_SR1','SPA_LCDM','SPA_w0wa','SPA_SR1'];
  const lbls = ['PR3 LCDM','PR3 SR1','CamSpec LCDM','CamSpec w0wa','CamSpec SR1','SPA LCDM','SPA w0wa','SPA SR1'];
  const pad = { l: 108, r: 22, t: 18, b: 34 };
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  const xOf = v => pad.l + v / 0.25 * pw;
  ctx.strokeStyle = css('--c2'); ctx.setLineDash([4,3]); ctx.lineWidth = 1.6;
  ctx.beginPath(); ctx.moveTo(xOf(0.059), pad.t); ctx.lineTo(xOf(0.059), H - pad.b); ctx.stroke(); ctx.setLineDash([]);
  [0, 0.059, 0.10, 0.15, 0.20].forEach(v => {
    ctx.fillStyle = css('--muted'); ctx.font = '10px monospace'; ctx.textAlign = 'center';
    ctx.fillText(v.toFixed(v===0.059?3:2), xOf(v), H - pad.b + 15);
  });
  keys.forEach((k, i) => {
    const r = DATA.mnu[k]; if (!r) return;
    const y = pad.t + (i + 0.5) * (ph / keys.length);
    const col = k.includes('SR1') ? css('--c3') : (k.includes('w0wa') ? css('--c1') : css('--c4'));
    ctx.fillStyle = css('--fg'); ctx.font = '11px sans-serif'; ctx.textAlign = 'right';
    ctx.fillText(lbls[i], pad.l - 10, y + 4);
    ctx.fillStyle = col; ctx.globalAlpha = 0.78;
    ctx.fillRect(xOf(0), y - 8, xOf(r.q95_eV) - xOf(0), 16);
    ctx.globalAlpha = 1.0;
    ctx.fillStyle = css('--fg'); ctx.beginPath(); ctx.arc(xOf(r.q50_eV), y, 4, 0, 2*Math.PI); ctx.fill();
    ctx.fillStyle = css('--muted'); ctx.font = '10px monospace'; ctx.textAlign = 'left';
    ctx.fillText(`${(r.P_gt_0059*100).toFixed(0)}% > NO`, xOf(r.q95_eV) + 5, y + 3);
  });
}

function drawFc() {
  const { ctx, W, H } = setupCanvas('cvFc');
  const fc = DATA.forecast;
  const pad = { l: 50, r: 16, t: 18, b: 36 };
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  const all = fc.dh_sr1.concat(fc.dh_cpl, fc.dh_sep);
  const ymin = Math.min(...all) - 0.5, ymax = Math.max(...all) + 0.5;
  const xOf = z => pad.l + z / 4.0 * pw;
  const yOf = v => pad.t + (ymax - v) / (ymax - ymin) * ph;
  ctx.strokeStyle = css('--border');
  [ymin, 0, ymax].forEach(v => {
    ctx.beginPath(); ctx.moveTo(pad.l, yOf(v)); ctx.lineTo(W - pad.r, yOf(v)); ctx.stroke();
    ctx.fillStyle = css('--muted'); ctx.font = '10px monospace'; ctx.textAlign = 'right';
    ctx.fillText(v.toFixed(1) + '%', pad.l - 5, yOf(v) + 3);
  });
  [[fc.dh_sr1, css('--c3'), []], [fc.dh_cpl, css('--c1'), [5,3]], [fc.dh_sep, css('--c2'), [2,3]]].forEach(([arr, col, d]) => {
    ctx.strokeStyle = col; ctx.lineWidth = 2.2; ctx.setLineDash(d); ctx.beginPath();
    fc.z.forEach((z, i) => i === 0 ? ctx.moveTo(xOf(z), yOf(arr[i])) : ctx.lineTo(xOf(z), yOf(arr[i])));
    ctx.stroke(); ctx.setLineDash([]);
  });
  ctx.fillStyle = css('--muted'); ctx.font = '10px sans-serif'; ctx.textAlign = 'center';
  ctx.fillText('Redshift z (DESI DR3 / Euclid target window)', pad.l + pw/2, H - 6);
}

function initStatic() {
  const spa = DATA.suites.CMB_SPA;
  document.getElementById('kpiT1').innerHTML = `
    <div class="kpi"><div class="kl">Unseen Δχ² (SR1)</div><div class="kv mono">${DATA.blind_unseen.SR_Best_1p.unseen_dchi2.toFixed(2)}</div></div>
    <div class="kpi"><div class="kl">CMB-SPA Δln Z</div><div class="kv mono">${spa.SR_Best_1p.dlnZ_vs_LCDM.toFixed(2)}</div></div>
    <div class="kpi"><div class="kl">SR1 H₀</div><div class="kv mono">${spa.SR_Best_1p.H0.toFixed(2)}</div></div>
    <div class="kpi"><div class="kl">SR1 n_s</div><div class="kv mono">${spa.SR_Best_1p.ns.toFixed(4)}</div></div>`;
  document.getElementById('tblNs').innerHTML =
    '<thead><tr><th>CMB Suite</th><th>ΛCDM n_s</th><th>σ vs R²</th><th>SR_Best_1p n_s</th><th>σ vs R²</th></tr></thead><tbody>' +
    DATA.ns_rescue.map(r => `<tr><td class="mono">${r.suite}</td><td class="mono">${r.ns_LCDM.toFixed(4)} ± ${r.ns_LCDM_err.toFixed(4)}</td><td class="mono">${r.sigma_vs_R2_LCDM.toFixed(2)}σ</td><td class="mono">${r.ns_SR1.toFixed(4)} ± ${r.ns_SR1_err.toFixed(4)}</td><td class="mono" style="color:var(--c3)">${r.sigma_vs_R2_SR1.toFixed(2)}σ</td></tr>`).join('') +
    '</tbody>';
}

function redrawAll() { drawArena(); drawLens(); drawDE(); drawAL(); drawMnu(); drawFc(); }

document.querySelectorAll('.tab-btn').forEach(b => b.addEventListener('click', () => {
  document.querySelectorAll('.tab-btn, .panel').forEach(el => el.classList.remove('active'));
  b.classList.add('active'); document.getElementById(b.dataset.tab).classList.add('active');
  redrawAll();
}));
document.getElementById('btnTheme').addEventListener('click', () => {
  const r = document.documentElement;
  r.setAttribute('data-theme', r.getAttribute('data-theme') === 'dark' ? 'light' : 'dark');
  redrawAll();
});
document.getElementById('btnBlind').addEventListener('click', e => {
  arenaMode = 'blind'; e.target.classList.add('active'); document.getElementById('btnSuites').classList.remove('active'); drawArena();
});
document.getElementById('btnSuites').addEventListener('click', e => {
  arenaMode = 'suites'; e.target.classList.add('active'); document.getElementById('btnBlind').classList.remove('active'); drawArena();
});
[['btnModeW','w'],['btnModeX','X'],['btnModeQ','Q']].forEach(([id, md]) => document.getElementById(id).addEventListener('click', e => {
  deMode = md; ['btnModeW','btnModeX','btnModeQ'].forEach(x => document.getElementById(x).classList.remove('active'));
  e.target.classList.add('active'); drawDE();
}));
['slP0','slBeta','slWt'].forEach(id => document.getElementById(id).addEventListener('input', drawDE));
document.getElementById('btnResetDE').addEventListener('click', () => {
  document.getElementById('slP0').value = 4.09; document.getElementById('slBeta').value = 1.00; document.getElementById('slWt').value = -0.75; drawDE();
});
initStatic();
redrawAll();
</script>
</body>
</html>
"""


def main() -> None:
    payload = json.loads(PAYLOAD_PATH.read_text())
    html = HTML_TEMPLATE.replace("__PAYLOAD__", json.dumps(payload, separators=(",", ":")))
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html)
    print(f"Built {OUT_HTML} ({OUT_HTML.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
