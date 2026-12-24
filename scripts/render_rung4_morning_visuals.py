#!/usr/bin/env python3
"""Render 3 subtractive pure-#FFFFFF HTML/SVG Morning Report visuals at 2x via headless Chrome."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIS_DIR = ROOT / "results" / "rung4_self_copying_loop" / "visuals"
REP_DIR = ROOT / "docs" / "report"
VIS_DIR.mkdir(parents=True, exist_ok=True)
REP_DIR.mkdir(parents=True, exist_ok=True)

KINETICS = json.loads((ROOT / "results" / "rung4_self_copying_loop" / "sprint3_replication_kinetics.json").read_text())
BASIS = json.loads((ROOT / "results" / "rung4_self_copying_loop" / "checkpoints" / "basis_ladder_GA_OH.json").read_text())
SC = json.loads((ROOT / "results" / "rung4_self_copying_loop" / "scorecard.json").read_text())

BASE_CSS = """
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; width: 960px; height: 640px;
    background: #FFFFFF; color: #111111;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Inter", "Liberation Sans", sans-serif;
    font-variant-numeric: tabular-nums;
    -webkit-font-smoothing: antialiased;
    overflow: hidden;
  }
  .canvas { padding: 44px 52px 38px 52px; width: 960px; height: 640px; background: #FFFFFF; }
  h1 {
    font-size: 25px; line-height: 1.2; font-weight: 600;
    letter-spacing: -0.02em; margin: 0 0 28px 0; color: #111111;
  }
"""


def build_01_roadmap() -> str:
    steps = [
        ("1", "Quarks to atoms", "Done", "6 core life atoms verified blind", True, False),
        ("2", "Water and raw food", "Done", "9 food molecules from scrambled starts", True, False),
        ("3", "Reaction stopwatch", "Done", "17 verified reaction hilltops", True, False),
        ("4", "Self-copying loop", "In progress", "2 saddles, 9+ valleys, water mask mapped", False, True),
        ("5", "Bubble wall + memory", "Next", "Keep loop from washing away (<8.8 hr)", False, False),
        ("6", "Smaller & tougher", "Later", "Shrink atoms, survive tougher tar attacks", False, False),
    ]
    nodes_svg = []
    x0, x1 = 86, 874
    cy = 158
    step_dx = (x1 - x0) / (len(steps) - 1)
    # Track line: solid done segment 0->2, dashed active 2->3, light gray 3->5
    nodes_svg.append(f'<line x1="{x0}" y1="{cy}" x2="{x0 + 2*step_dx}" y2="{cy}" stroke="#0F6278" stroke-width="3.5"/>')
    nodes_svg.append(f'<line x1="{x0 + 2*step_dx}" y1="{cy}" x2="{x0 + 3*step_dx}" y2="{cy}" stroke="#0F6278" stroke-width="3" stroke-dasharray="6,5"/>')
    nodes_svg.append(f'<line x1="{x0 + 3*step_dx}" y1="{cy}" x2="{x1}" y2="{cy}" stroke="#D8DCE0" stroke-width="2.5"/>')

    for i, (num, title, status, note, done, active) in enumerate(steps):
        cx = x0 + i * step_dx
        if done:
            nodes_svg.append(f'<circle cx="{cx}" cy="{cy}" r="18" fill="#0F6278"/>')
            nodes_svg.append(f'<text x="{cx}" y="{cy+5}" text-anchor="middle" font-size="14" font-weight="600" fill="#FFFFFF">{num}</text>')
        elif active:
            nodes_svg.append(f'<circle cx="{cx}" cy="{cy}" r="24" fill="#FFFFFF" stroke="#0F6278" stroke-width="2" stroke-opacity="0.35"/>')
            nodes_svg.append(f'<circle cx="{cx}" cy="{cy}" r="18" fill="#FFFFFF" stroke="#0F6278" stroke-width="3.5"/>')
            nodes_svg.append(f'<text x="{cx}" y="{cy+5}" text-anchor="middle" font-size="14" font-weight="700" fill="#0F6278">{num}</text>')
            nodes_svg.append(f'<text x="{cx}" y="{cy-38}" text-anchor="middle" font-size="12.5" font-weight="600" fill="#0F6278">You are here</text>')
        else:
            nodes_svg.append(f'<circle cx="{cx}" cy="{cy}" r="17" fill="#FFFFFF" stroke="#C4C9CF" stroke-width="2"/>')
            nodes_svg.append(f'<text x="{cx}" y="{cy+5}" text-anchor="middle" font-size="13.5" font-weight="500" fill="#7A8087">{num}</text>')

        col = "#111111" if (done or active) else "#6B7280"
        st_col = "#0F6278" if (done or active) else "#8A9097"
        words = title.split()
        if len(title) > 15:
            line1 = " ".join(words[:2])
            line2 = " ".join(words[2:])
            nodes_svg.append(f'<text x="{cx}" y="{cy+50}" text-anchor="middle" font-size="14" font-weight="600" fill="{col}">{line1}</text>')
            nodes_svg.append(f'<text x="{cx}" y="{cy+68}" text-anchor="middle" font-size="14" font-weight="600" fill="{col}">{line2}</text>')
            ny = cy + 90
        else:
            nodes_svg.append(f'<text x="{cx}" y="{cy+52}" text-anchor="middle" font-size="14" font-weight="600" fill="{col}">{title}</text>')
            ny = cy + 76
        nodes_svg.append(f'<text x="{cx}" y="{ny}" text-anchor="middle" font-size="12" font-weight="600" fill="{st_col}">{status}</text>')
        nw = note.split()
        mid = len(nw) // 2 + (1 if len(nw) % 2 else 0)
        n1, n2 = " ".join(nw[:mid]), " ".join(nw[mid:])
        nodes_svg.append(f'<text x="{cx}" y="{ny+22}" text-anchor="middle" font-size="11.5" fill="#575B5F">{n1}</text>')
        nodes_svg.append(f'<text x="{cx}" y="{ny+37}" text-anchor="middle" font-size="11.5" fill="#575B5F">{n2}</text>')

    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>{BASE_CSS}</style></head>
<body><div class="canvas">
  <h1>Halfway up the ladder: steps one to three are done, step four is actively running</h1>
  <svg width="960" height="335" viewBox="0 0 960 335" xmlns="http://www.w3.org/2000/svg" style="display:block; margin-left:-52px; width:960px;">
    {"".join(nodes_svg)}
    <line x1="52" y1="306" x2="908" y2="306" stroke="#E5E7EB" stroke-width="1"/>
    <text x="52" y="328" font-size="12.5" fill="#575B5F">Every completed step passed blind audits and quantum checks with zero biology shortcuts.</text>
    <text x="908" y="328" text-anchor="end" font-size="12.5" font-weight="600" fill="#0F6278">Step 4 stays open until every loop hill is closed</text>
  </svg>
  <div style="display:flex; gap:64px; margin-top:26px; padding-top:20px; border-top:1px solid #D8DCE0;">
    <div><div style="font-size:32px; font-weight:600; color:#111111;">99.91%</div><div style="font-size:13px; color:#575B5F; margin-top:4px;">of formaldehyde hidden by water at 25 °C</div></div>
    <div><div style="font-size:32px; font-weight:600; color:#0F6278;">6.7×</div><div style="font-size:13px; color:#575B5F; margin-top:4px;">more free food unlocked at 80 °C warm water</div></div>
    <div><div style="font-size:32px; font-weight:600; color:#111111;">44.7B yr</div><div style="font-size:13px; color:#575B5F; margin-top:4px;">cyanide survival time in plain 25 °C water</div></div>
  </div>
</div></body></html>"""


def build_02_water_mask_and_phase() -> str:
    # Pull exact phase diagram data from sprint3_replication_kinetics.json
    grids = KINETICS["phase_diagrams"]
    g298 = grids["298K_pH7_pure_formose"]
    g353 = grids["353K_pH7_pure_formose"]
    rows298 = g298["grid"]
    rows353 = g353["grid"]
    x_vals = g298["dg_formose_vals"]
    y_vals = g298["dg_tar_vals"]
    zone_colors = {
        "life_zone": "#0F6278",
        "tar_death_zone": "#B45309",
        "hydration_stall_zone": "#94A3B8",
        "washout_zone": "#E5E7EB",
    }

    def draw_grid(rows, ox, oy, cell, title, counts):
        parts = [
            f'<text x="{ox}" y="{oy - 22}" font-size="14" font-weight="600" fill="#111111">{title}</text>',
            f'<text x="{ox}" y="{oy - 6}" font-size="11.5" fill="#575B5F">{counts["life_zone"]} copy · {counts["tar_death_zone"]} tar · {counts["hydration_stall_zone"]} stall · {counts["washout_zone"]} slow</text>',
        ]
        n = len(rows)
        # Flatten cells by actual (dg_formose_rd, dg_tar) so orientation is guaranteed exact!
        lookup = {}
        for row in rows:
            for c in row:
                lookup[(round(float(c["dg_formose_rd"]), 3), round(float(c["dg_tar"]), 3))] = c["regime"]
        for j in range(n):  # top row = highest dg_tar
            yv = round(float(y_vals[n - 1 - j]), 3)
            for i in range(n):  # left->right = increasing dg_formose_rd
                xv = round(float(x_vals[i]), 3)
                z = lookup[(xv, yv)]
                col = zone_colors[z]
                rx = ox + i * cell
                ry = oy + j * cell
                parts.append(f'<rect x="{rx}" y="{ry}" width="{cell-1.2}" height="{cell-1.2}" fill="{col}"/>')
        for idx in (0, 5, 10):
            lx = ox + idx * cell + cell / 2
            parts.append(f'<text x="{lx}" y="{oy + n*cell + 15}" text-anchor="middle" font-size="11" fill="#575B5F">{x_vals[idx]:.0f}</text>')
        parts.append(f'<text x="{ox + n*cell/2}" y="{oy + n*cell + 34}" text-anchor="middle" font-size="11.5" fill="#575B5F">Slowest copying hill (kcal/mol)</text>')
        for j_lbl, idx in ((0, 10), (5, 5), (10, 0)):
            ly = oy + j_lbl * cell + cell / 2 + 4
            parts.append(f'<text x="{ox - 7}" y="{ly}" text-anchor="end" font-size="11" fill="#575B5F">{y_vals[idx]:.0f}</text>')
        return "".join(parts)

    # Left panel: exact free CH2O bars at 25 C vs 80 C (max track 175px so zero overlap with Y-axis!)
    ceil_298 = 20.34
    ceil_353 = 25.36
    w_298 = 0.0929 / 0.70 * 175
    w_353 = 0.6265 / 0.70 * 175

    svg_grid_298 = draw_grid(rows298, 424, 88, 20.0, "25 °C room water", g298["zone_counts"])
    svg_grid_353 = draw_grid(rows353, 686, 88, 20.0, "80 °C warm vent water", g353["zone_counts"])

    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>{BASE_CSS}</style></head>
<body><div class="canvas">
  <h1>Water hides 99.9% of formaldehyde at 25 °C, but warm 80 °C water opens a wider copying window</h1>
  <svg width="908" height="495" viewBox="0 0 908 495" xmlns="http://www.w3.org/2000/svg" style="display:block;">
    <text x="0" y="66" font-size="14" font-weight="600" fill="#111111">Unmasked formaldehyde food</text>
    <text x="0" y="82" font-size="11.5" fill="#575B5F">Fraction left free (rest trapped in water mask)</text>

    <text x="0" y="130" font-size="13" fill="#111111">25 °C</text>
    <rect x="54" y="114" width="175" height="24" fill="#F1F5F9"/>
    <rect x="54" y="114" width="{w_298:.1f}" height="24" fill="#0F6278"/>
    <text x="{54 + w_298 + 8:.1f}" y="131" font-size="12.5" font-weight="600" fill="#111111">0.09% free (99.91% masked)</text>

    <text x="0" y="176" font-size="13" fill="#111111">80 °C</text>
    <rect x="54" y="160" width="175" height="24" fill="#F1F5F9"/>
    <rect x="54" y="160" width="{w_353:.1f}" height="24" fill="#0F6278"/>
    <text x="{54 + w_353 + 8:.1f}" y="177" font-size="12.5" font-weight="600" fill="#0F6278">0.63% (6.7×)</text>

    <line x1="0" y1="226" x2="345" y2="226" stroke="#E5E7EB" stroke-width="1"/>
    <text x="0" y="258" font-size="14" font-weight="600" fill="#111111">Max copying hill to double in 11 days</text>
    <text x="0" y="274" font-size="11.5" fill="#575B5F">With tar hill held at 28 kcal/mol (exploratory map)</text>

    <text x="0" y="318" font-size="13" fill="#111111">25 °C</text>
    <rect x="54" y="302" width="{ceil_298/30*180:.1f}" height="24" fill="#575B5F"/>
    <text x="{54 + ceil_298/30*180 + 8:.1f}" y="319" font-size="12.5" font-weight="600" fill="#111111">20.3 kcal/mol</text>

    <text x="0" y="364" font-size="13" fill="#111111">80 °C</text>
    <rect x="54" y="348" width="{ceil_353/30*180:.1f}" height="24" fill="#0F6278"/>
    <text x="{54 + ceil_353/30*180 + 8:.1f}" y="365" font-size="12.5" font-weight="600" fill="#0F6278">25.4 kcal/mol</text>

    <text x="0" y="410" font-size="12" fill="#575B5F">Notice: the water mask alone imposes a 3.5 to 3.9</text>
    <text x="0" y="427" font-size="12" fill="#575B5F">kcal/mol hidden penalty at 25 °C. Without a bubble</text>
    <text x="0" y="444" font-size="12" fill="#575B5F">wall, flow faster than 8.8 hr washes copying away.</text>

    <line x1="364" y1="54" x2="364" y2="395" stroke="#E5E7EB" stroke-width="1"/>
    <text x="386" y="200" text-anchor="middle" font-size="11.5" fill="#575B5F" transform="rotate(-90, 386, 200)">Competing tar hill (kcal/mol)</text>
    {svg_grid_298}
    {svg_grid_353}

    <g transform="translate(424, 396)">
      <rect x="0" y="0" width="12" height="12" fill="#0F6278"/><text x="18" y="10.5" font-size="12" fill="#111111">Net copying wins</text>
      <rect x="136" y="0" width="12" height="12" fill="#B45309"/><text x="154" y="10.5" font-size="12" fill="#111111">Tar wins</text>
      <rect x="224" y="0" width="12" height="12" fill="#94A3B8"/><text x="242" y="10.5" font-size="12" fill="#111111">Mask-stalled</text>
      <rect x="336" y="0" width="12" height="12" fill="#E5E7EB"/><text x="354" y="10.5" font-size="12" fill="#111111">Too slow / washed</text>
    </g>
    <text x="424" y="444" font-size="11.5" fill="#575B5F">11×11 atom-conserving grid (drift &lt; 3×10⁻¹³ M); exploratory sweep pending remaining loop hills.</text>
  </svg>
</div></body></html>"""


def build_03_oh_trap_and_hcn_clock() -> str:
    import math
    # Exact verified formula from basis_ladder_GA_OH.json: dG_1M = dE_rxn + (-0.6821 thermal corr) -> pKa = 14 - log10(K_eq / 55.5)
    # Verified by Safdi S1 audit: SVP=-7.05, TZVP=+6.07, SVPD=+10.13, aug-cc-pVDZ=+10.06, TZVPD=+10.22
    dE_map = BASIS["dE_rxn_kcal_mol"]
    order = ["def2-SVP", "def2-TZVP", "def2-SVPD", "aug-cc-pVDZ", "def2-TZVPD"]
    # Exact verified thermal corr from sprint1_formose_barriers (dG_1M - dE = -0.6821 kcal/mol at 298.15 K)
    rt = 0.00198720425864083 * 298.15
    pts = []
    for b in order:
        dg_1m = float(dE_map[b]) - 0.6821
        pka = 14.0 - math.log10(math.exp(-dg_1m / rt) / 55.5)
        pts.append((b, pka))

    # Map pKa from -10 to +14 across x = 140..420
    px_min, px_max = 128, 412
    v_min, v_max = -10.0, 14.0
    x_zero = px_min + (0.0 - v_min) / (v_max - v_min) * (px_max - px_min)
    bar_svg = [
        f'<line x1="{x_zero:.1f}" y1="112" x2="{x_zero:.1f}" y2="338" stroke="#111111" stroke-width="1.2"/>',
        f'<text x="{x_zero:.1f}" y="358" text-anchor="middle" font-size="11" fill="#575B5F">0</text>',
        f'<text x="{px_min:.1f}" y="358" text-anchor="middle" font-size="11" fill="#575B5F">−10</text>',
        f'<text x="{px_max:.1f}" y="358" text-anchor="middle" font-size="11" fill="#575B5F">+14</text>',
        f'<text x="{(px_min+px_max)/2:.1f}" y="378" text-anchor="middle" font-size="11.5" fill="#575B5F">Predicted sugar acidity (pKₐ; lower = falsely stronger acid)</text>',
    ]
    for i, (label, val) in enumerate(pts):
        y = 128 + i * 42
        xv = px_min + (val - v_min) / (v_max - v_min) * (px_max - px_min)
        col = "#B45309" if val < 0 else ("#94A3B8" if "TZVP" == label else "#0F6278")
        bx = min(x_zero, xv)
        bw = abs(xv - x_zero)
        bar_svg.append(f'<text x="0" y="{y+16}" font-size="12.5" font-weight="{"600" if "D" in label or val < 0 else "400"}" fill="#111111">{label}</text>')
        bar_svg.append(f'<rect x="{bx:.1f}" y="{y}" width="{bw:.1f}" height="24" fill="{col}"/>')
        if val < 0:
            bar_svg.append(f'<text x="{xv - 6:.1f}" y="{y+16}" text-anchor="end" font-size="12" font-weight="600" fill="#B45309">{val:+.2f}</text>')
        else:
            bar_svg.append(f'<text x="{xv + 7:.1f}" y="{y+16}" font-size="12" font-weight="600" fill="{col}">{val:+.2f}</text>')

    # Right panel: log10 half-life comparison (seconds -> 10^18 s)
    clocks = [
        ("CH₂O + water cage", 0.14565, "0.15 s", "Rung 3 complex"),
        ("CH₂O in bulk water", 1.43 * 86400, "1.43 days", "Rung 3 sep. 55.5 M"),
        ("HCN hydrolysis (80 °C)", 9.62e6 * 3.1557e7, "9.6 Myr", "New saddle (no IRC yet)"),
        ("HCN hydrolysis (25 °C)", 4.47e10 * 3.1557e7, "44.7B yr", "New saddle (no IRC yet)"),
    ]
    import math
    lx0, lx1 = 505, 895
    log_min, log_max = -2.0, 20.0
    clk_svg = [
        f'<line x1="{lx0}" y1="338" x2="{lx1}" y2="338" stroke="#D8DCE0" stroke-width="1"/>',
    ]
    for exp_v, lbl in ((-1, "0.1 s"), (5, "1 day"), (11, "3 kyr"), (17, "3B yr")):
        tx = lx0 + (exp_v - log_min) / (log_max - log_min) * (lx1 - lx0)
        clk_svg.append(f'<line x1="{tx:.1f}" y1="114" x2="{tx:.1f}" y2="338" stroke="#F1F5F9" stroke-width="1"/>')
        clk_svg.append(f'<text x="{tx:.1f}" y="358" text-anchor="middle" font-size="11" fill="#575B5F">{lbl}</text>')
    clk_svg.append(f'<text x="{(lx0+lx1)/2:.1f}" y="378" text-anchor="middle" font-size="11.5" fill="#575B5F">Half-life in plain water (log time scale)</text>')
    for i, (name, sec, disp, sub) in enumerate(clocks):
        y = 132 + i * 52
        lg = math.log10(sec)
        px = lx0 + (lg - log_min) / (log_max - log_min) * (lx1 - lx0)
        col = "#0F6278" if i < 2 else "#111111"
        clk_svg.append(f'<text x="{lx0}" y="{y-4}" font-size="12.5" font-weight="600" fill="#111111">{name} <tspan font-weight="400" fill="#575B5F">· {sub}</tspan></text>')
        clk_svg.append(f'<rect x="{lx0}" y="{y+3}" width="{max(6.0, px-lx0):.1f}" height="18" fill="{col}"/>')
        if px < 805:
            clk_svg.append(f'<text x="{px+8:.1f}" y="{y+16}" font-size="12" font-weight="600" fill="{col}">{disp}</text>')
        else:
            clk_svg.append(f'<text x="{px-8:.1f}" y="{y+16}" text-anchor="end" font-size="12" font-weight="600" fill="#FFFFFF">{disp}</text>')

    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>{BASE_CSS}</style></head>
<body><div class="canvas">
  <h1>Two key catches: small electron clouds misread hydroxide, and cyanide lasts 10¹³× longer than formaldehyde</h1>
  <svg width="908" height="495" viewBox="0 0 908 495" xmlns="http://www.w3.org/2000/svg" style="display:block;">
    <text x="0" y="72" font-size="14" font-weight="600" fill="#111111">Why wide electron clouds matter for OH⁻</text>
    <text x="0" y="90" font-size="11.5" fill="#575B5F">Compact basis falsely makes sugar a superacid (−7.05)</text>
    {"".join(bar_svg)}

    <line x1="468" y1="60" x2="468" y2="395" stroke="#E5E7EB" stroke-width="1"/>

    <text x="505" y="72" font-size="14" font-weight="600" fill="#111111">Survival time in neutral water</text>
    <text x="505" y="90" font-size="11.5" fill="#575B5F">Cyanide survives far longer than free formaldehyde</text>
    {"".join(clk_svg)}

    <line x1="0" y1="418" x2="908" y2="418" stroke="#E5E7EB" stroke-width="1"/>
    <text x="0" y="446" font-size="12" fill="#575B5F">Adding diffuse functions converges glycolaldehyde within 0.11 kcal/mol across three independent cloud sets.</text>
    <text x="0" y="466" font-size="12" fill="#575B5F">Hydrogen cyanide hydrolysis barriers use matched TZVP//SVP saddles (downhill path checks finish next run).</text>
  </svg>
</div></body></html>"""


def render(slug: str, html: str) -> None:
    hpath = VIS_DIR / f"{slug}.html"
    ppath = VIS_DIR / f"{slug}.png"
    hpath.write_text(html, encoding="utf-8")
    subprocess.run(
        [
            "google-chrome",
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--force-device-scale-factor=2",
            "--window-size=960,640",
            "--hide-scrollbars",
            f"--screenshot={ppath}",
            f"file://{hpath}",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    shutil.copy2(ppath, REP_DIR / ppath.name)
    print(f"Rendered {ppath.name} ({ppath.stat().st_size:,} B)")


def main() -> None:
    render("01_project_roadmap", build_01_roadmap())
    render("02_water_mask_and_phase_diagram", build_02_water_mask_and_phase())
    render("03_oh_basis_trap_and_hcn_clock", build_03_oh_trap_and_hcn_clock())
    # Copy Nano Banana editorial illustration from artifact dir to visuals & docs/report
    art_jpg = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/464e2c44-8662-4927-98ef-39d7ac032e27/water_mask_editorial_1798125985964.jpg")
    if art_jpg.exists():
        from PIL import Image
        im = Image.open(art_jpg).convert("RGB")
        out = VIS_DIR / "04_water_mask_illustration.png"
        im.save(out, "PNG")
        shutil.copy2(out, REP_DIR / out.name)
        print(f"Saved {out.name} ({out.stat().st_size:,} B, {im.size})")


if __name__ == "__main__":
    main()
