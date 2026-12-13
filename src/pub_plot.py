"""
Cosmic Engine Frontier Lab — Zero-Dependency Publication Plotter (`src/pub_plot.py`)
=====================================================================================
Pure Python + PIL + Playwright Chromium SVG->PNG rendering engine generating crisp
arXiv/Nature-grade multi-panel figures (240+ DPI Retina PNG) with:
  - Linear & log10 axes with clean power-of-10 scientific typography
  - Optional secondary top x-axis (e.g., Temperature MeV above cosmic time t [s])
  - Ribbons (`fill_between`), curves, dashed lines, errorbar scatter markers (including stars)
  - Smooth bilinear raster heatmaps (`imshow_grid`) + crisp colorbars via PIL
  - Marching-Squares 2D iso-contours & 68%/95% MCMC credibility contours (`contour_mcmc`)
  - Horizontal bar / forest / tornado panels (`barh`)
  - Auto-escaped rich mathematical text (`^{...}`, `_{...}`, Greek symbols) in SVG
"""

from __future__ import annotations

import base64
import html
import io
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

from PIL import Image
from playwright.sync_api import sync_playwright

# Colorblind-safe arXiv / Okabe-Ito scientific palette
PALETTE = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "teal": "#009E73",
    "amber": "#E69F00",
    "purple": "#7C3AED",
    "magenta": "#CC79A7",
    "sky": "#38BDF8",
    "navy": "#1E3A8A",
    "crimson": "#DC2626",
    "emerald": "#059669",
    "charcoal": "#0F172A",
    "slate": "#475569",
    "gray": "#94A3B8",
    "gold": "#CA8A04",
}

CMAPS = {
    "viridis": [
        (0.00, (68, 1, 84)),
        (0.25, (59, 82, 139)),
        (0.50, (33, 145, 140)),
        (0.75, (94, 201, 98)),
        (1.00, (253, 231, 37)),
    ],
    "plasma": [
        (0.00, (13, 8, 135)),
        (0.25, (126, 3, 168)),
        (0.50, (204, 71, 120)),
        (0.75, (248, 149, 64)),
        (1.00, (240, 249, 33)),
    ],
    "habitability": [
        (0.00, (30, 41, 59)),
        (0.22, (127, 29, 29)),
        (0.48, (217, 119, 6)),
        (0.75, (16, 185, 129)),
        (1.00, (236, 253, 245)),
    ],
    "rdbu": [
        (0.00, (178, 24, 43)),
        (0.25, (239, 138, 98)),
        (0.50, (247, 247, 247)),
        (0.75, (103, 169, 207)),
        (1.00, (33, 102, 172)),
    ],
    "ylgnbu": [
        (0.00, (247, 252, 240)),
        (0.25, (186, 228, 188)),
        (0.50, (78, 179, 211)),
        (0.75, (43, 140, 190)),
        (1.00, (8, 64, 129)),
    ],
}


def _interp_cmap(t: float, cmap_name: str) -> tuple[int, int, int]:
    stops = CMAPS.get(cmap_name, CMAPS["viridis"])
    t = max(0.0, min(1.0, float(t)))
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t <= t1:
            f = (t - t0) / max(1e-12, t1 - t0)
            return (
                int(round(c0[0] + f * (c1[0] - c0[0]))),
                int(round(c0[1] + f * (c1[1] - c0[1]))),
                int(round(c0[2] + f * (c1[2] - c0[2]))),
            )
    return stops[-1][1]


def svg_rich_text(text: str, base_size: float) -> str:
    """
    Convert lightweight scientific markup (`^{...}` / `_{...}` / `-` -> Unicode minus in exponents)
    into clean SVG `<tspan>` segments inside a `<text>` element.
    """
    out = []
    i = 0
    n = len(text)
    sub_size = round(base_size * 0.72, 2)
    while i < n:
        ch = text[i]
        if ch in ("^", "_") and i + 2 < n and text[i + 1] == "{":
            end = text.find("}", i + 2)
            if end != -1:
                is_sup = (ch == "^")
                inner = text[i + 2 : end]
                i = end + 1
                dy = round(-0.36 * base_size, 2) if is_sup else round(0.24 * base_size, 2)
                inv_dy = round(-dy, 2)
                out.append(
                    f'<tspan dy="{dy}" font-size="{sub_size}">{html.escape(inner)}</tspan>'
                    f'<tspan dy="{inv_dy}" font-size="{base_size}">\u200b</tspan>'
                )
                continue
        j = i + 1
        while j < n and not (text[j] in ("^", "_") and j + 2 < n and text[j + 1] == "{"):
            j += 1
        out.append(html.escape(text[i:j]))
        i = j
    return "".join(out)


def _nice_ticks_linear(vmin: float, vmax: float, target_n: int = 5) -> list[float]:
    span = vmax - vmin
    if span <= 0.0:
        return [vmin]
    raw_step = span / max(2, target_n)
    mag = 10.0 ** math.floor(math.log10(raw_step))
    norm = raw_step / mag
    for cand in (1.0, 2.0, 2.5, 5.0, 10.0):
        if norm <= cand + 1e-9:
            step = cand * mag
            break
    else:
        step = 10.0 * mag
    start = math.ceil((vmin - 1e-9 * span) / step) * step
    ticks = []
    k = 0
    while start + k * step <= vmax + 1e-9 * span:
        val = start + k * step
        if abs(val) < 1e-12 * step:
            val = 0.0
        ticks.append(val)
        k += 1
    return ticks


def _fmt_linear_tick(v: float, span: float) -> str:
    if abs(v) < 1e-12 * max(span, 1e-12):
        return "0"
    mag = math.floor(math.log10(abs(v))) if abs(v) > 0 else 0
    if abs(v) >= 1e4 or (abs(v) > 0 and abs(v) < 1e-3):
        m = v / (10.0 ** mag)
        if abs(m - round(m)) < 1e-6:
            return f"{int(round(m))}×10^{{{mag}}}"
        return f"{m:.1f}×10^{{{mag}}}"
    if span < 0.02:
        s = f"{v:.4f}"
    elif span < 0.2:
        s = f"{v:.3f}"
    elif span < 2.0:
        s = f"{v:.2f}"
    elif span < 20.0:
        s = f"{v:.1f}"
    else:
        s = f"{v:.0f}" if abs(v - round(v)) < 1e-6 else f"{v:.1f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s.replace("-", "\u2212")


def _nice_ticks_log(vmin: float, vmax: float) -> tuple[list[float], list[str], list[float]]:
    """Return (major_vals, major_labels, minor_vals) for positive log10 axis."""
    l0 = math.floor(math.log10(max(vmin, 1e-300)))
    l1 = math.ceil(math.log10(max(vmax, 1e-299)))
    decades = l1 - l0
    step_dec = 1 if decades <= 7 else (2 if decades <= 14 else 3)
    majors, labels, minors = [], [], []
    for k in range(l0, l1 + 1):
        val = 10.0 ** k
        if vmin * 0.999 <= val <= vmax * 1.001 and ((k - l0) % step_dec == 0):
            majors.append(val)
            if k == 0:
                labels.append("1")
            elif k == 1:
                labels.append("10")
            elif k == -1:
                labels.append("0.1")
            else:
                labels.append(f"10^{{{str(k).replace('-', '\u2212')}}}")
        if step_dec == 1 and decades <= 6:
            for mult in range(2, 10):
                mv = mult * val
                if vmin < mv < vmax:
                    minors.append(mv)
    if len(majors) < 2:
        # Sub-decade zoom (e.g. 1e-5 to 5e-5)
        majors = _nice_ticks_linear(vmin, vmax, 5)
        majors = [m for m in majors if vmin * 0.999 <= m <= vmax * 1.001 and m > 0]
        labels = [_fmt_linear_tick(m, vmax - vmin) for m in majors]
        minors = []
    return majors, labels, minors


def _marching_squares(xs: Sequence[float], ys: Sequence[float], Z: Sequence[Sequence[float]], level: float):
    """Extract line segments [(x0,y0,x1,y1), ...] along Z == level on rectilinear grid Z[iy][ix]."""
    segs = []
    ny = len(ys)
    nx = len(xs)
    for j in range(ny - 1):
        y0, y1 = ys[j], ys[j + 1]
        for i in range(nx - 1):
            x0, x1 = xs[i], xs[i + 1]
            v00 = Z[j][i] - level
            v10 = Z[j][i + 1] - level
            v11 = Z[j + 1][i + 1] - level
            v01 = Z[j + 1][i] - level
            idx = (1 if v00 >= 0 else 0) | (2 if v10 >= 0 else 0) | (4 if v11 >= 0 else 0) | (8 if v01 >= 0 else 0)
            if idx == 0 or idx == 15:
                continue

            def _lerp(p0, p1, a, b):
                d = a - b
                t = 0.5 if abs(d) < 1e-18 else max(0.0, min(1.0, a / d))
                return p0 + t * (p1 - p0)

            pts = {}
            if (idx & 1) != ((idx >> 1) & 1):  # bottom
                pts[0] = (_lerp(x0, x1, v00, v10), y0)
            if ((idx >> 1) & 1) != ((idx >> 2) & 1):  # right
                pts[1] = (x1, _lerp(y0, y1, v10, v11))
            if ((idx >> 2) & 1) != ((idx >> 3) & 1):  # top
                pts[2] = (_lerp(x1, x0, v11, v01), y1)
            if ((idx >> 3) & 1) != (idx & 1):  # left
                pts[3] = (x0, _lerp(y1, y0, v01, v00))

            pairs_map = {
                1: [(3, 0)], 2: [(0, 1)], 3: [(3, 1)], 4: [(1, 2)],
                5: [(3, 0), (1, 2)], 6: [(0, 2)], 7: [(3, 2)],
                8: [(2, 3)], 9: [(0, 2)], 10: [(0, 1), (2, 3)], 11: [(1, 2)],
                12: [(1, 3)], 13: [(0, 1)], 14: [(3, 0)],
            }
            for e0, e1 in pairs_map.get(idx, []):
                if e0 in pts and e1 in pts:
                    segs.append((pts[e0][0], pts[e0][1], pts[e1][0], pts[e1][1]))
    return segs


def _kde_2d_levels(xs_samp: Sequence[float], ys_samp: Sequence[float], nx: int = 44, ny: int = 44):
    """Compute smoothed 2D histogram/KDE density grid + 68.27% and 95.45% credible level thresholds."""
    if len(xs_samp) < 10:
        return None
    mx = sum(xs_samp) / len(xs_samp)
    my = sum(ys_samp) / len(ys_samp)
    sx = max(1e-12, math.sqrt(sum((v - mx) ** 2 for v in xs_samp) / len(xs_samp)))
    sy = max(1e-12, math.sqrt(sum((v - my) ** 2 for v in ys_samp) / len(ys_samp)))

    n_eff = len(xs_samp)
    # Scott's rule bandwidth
    hx = 1.08 * sx * (n_eff ** (-1.0 / 6.0))
    hy = 1.08 * sy * (n_eff ** (-1.0 / 6.0))

    x_lo = min(xs_samp) - 1.5 * hx
    x_hi = max(xs_samp) + 1.5 * hx
    y_lo = min(ys_samp) - 1.5 * hy
    y_hi = max(ys_samp) + 1.5 * hy

    gx = [x_lo + (x_hi - x_lo) * i / (nx - 1) for i in range(nx)]
    gy = [y_lo + (y_hi - y_lo) * j / (ny - 1) for j in range(ny)]

    # Fast subsampling if MCMC chain is huge
    stride = max(1, len(xs_samp) // 1200)
    sx_pts = xs_samp[::stride]
    sy_pts = ys_samp[::stride]
    inv2hx2 = 0.5 / (hx * hx)
    inv2hy2 = 0.5 / (hy * hy)

    Z = [[0.0] * nx for _ in range(ny)]
    flat = []
    for j, yv in enumerate(gy):
        dy2 = [(yv - yp) ** 2 * inv2hy2 for yp in sy_pts]
        for i, xv in enumerate(gx):
            s = 0.0
            for k, xp in enumerate(sx_pts):
                arg = (xv - xp) ** 2 * inv2hx2 + dy2[k]
                if arg < 20.0:
                    s += math.exp(-arg)
            Z[j][i] = s
            flat.append(s)

    flat.sort(reverse=True)
    tot = sum(flat)
    if tot <= 0.0:
        return None
    acc = 0.0
    l68 = flat[0]
    l95 = flat[-1]
    got68 = False
    for val in flat:
        acc += val / tot
        if not got68 and acc >= 0.6827:
            l68 = val
            got68 = True
        if acc >= 0.9545:
            l95 = val
            break
    return gx, gy, Z, l68, l95


@dataclass
class Panel:
    x: float
    y: float
    w: float
    h: float
    title: str = ""
    xlabel: str = ""
    ylabel: str = ""
    xlog: bool = False
    ylog: bool = False
    xlim: Optional[tuple[float, float]] = None
    ylim: Optional[tuple[float, float]] = None
    invert_y: bool = False
    show_grid: bool = True
    xticks_custom: Optional[tuple[list[float], list[str]]] = None
    yticks_custom: Optional[tuple[list[float], list[str]]] = None
    top_ticks: Optional[tuple[list[float], list[str], str]] = None
    clip_id: str = ""
    elements: list[str] = field(default_factory=list)
    overlay_elements: list[str] = field(default_factory=list)
    legend_items: list[tuple[str, str, str, str]] = field(default_factory=list)  # (kind, color, dash, label)
    legend_opts: Optional[dict] = None
    colorbar_spec: Optional[dict] = None

    def _tr_x(self, v: float) -> float:
        x0, x1 = self.xlim
        if self.xlog:
            v = max(v, 1e-300)
            lx0, lx1 = math.log10(x0), math.log10(x1)
            f = (math.log10(v) - lx0) / max(1e-12, lx1 - lx0)
        else:
            f = (v - x0) / max(1e-12, x1 - x0)
        return self.x + f * self.w

    def _tr_y(self, v: float) -> float:
        y0, y1 = self.ylim
        if self.ylog:
            v = max(v, 1e-300)
            ly0, ly1 = math.log10(y0), math.log10(y1)
            f = (math.log10(v) - ly0) / max(1e-12, ly1 - ly0)
        else:
            f = (v - y0) / max(1e-12, y1 - y0)
        if self.invert_y:
            return self.y + f * self.h
        return self.y + (1.0 - f) * self.h

    def _add_legend(self, kind: str, color: str, dash: str, label: Optional[str]):
        if label:
            self.legend_items.append((kind, color, dash or "", label))

    def plot(self, xs: Sequence[float], ys: Sequence[float], color: str = PALETTE["blue"],
             lw: float = 2.0, dash: str = "", alpha: float = 1.0, label: Optional[str] = None) -> None:
        pts = []
        for xv, yv in zip(xs, ys):
            if xv is None or yv is None or not (math.isfinite(xv) and math.isfinite(yv)):
                continue
            if self.xlog and xv <= 0.0:
                continue
            if self.ylog and yv <= 0.0:
                continue
            pts.append(f"{self._tr_x(xv):.2f},{self._tr_y(yv):.2f}")
        if len(pts) < 2:
            return
        da = f' stroke-dasharray="{dash}"' if dash else ""
        op = f' stroke-opacity="{alpha:.2f}"' if alpha < 0.99 else ""
        self.elements.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="{lw:.2f}" '
            f'stroke-linecap="round" stroke-linejoin="round"{da}{op} points="{" ".join(pts)}"/>'
        )
        self._add_legend("line", color, dash, label)

    def fill_between(self, xs: Sequence[float], y1s: Sequence[float], y2s: Sequence[float],
                     color: str = PALETTE["blue"], alpha: float = 0.22,
                     edgecolor: str = "none", lw: float = 0.0, label: Optional[str] = None) -> None:
        top_pts, bot_pts = [], []
        for xv, ya, yb in zip(xs, y1s, y2s):
            if not (math.isfinite(xv) and math.isfinite(ya) and math.isfinite(yb)):
                continue
            if self.xlog and xv <= 0.0:
                continue
            if self.ylog and (ya <= 0.0 or yb <= 0.0):
                continue
            px = self._tr_x(xv)
            top_pts.append(f"{px:.2f},{self._tr_y(yb):.2f}")
            bot_pts.append(f"{px:.2f},{self._tr_y(ya):.2f}")
        if len(top_pts) < 2:
            return
        poly = " ".join(top_pts + bot_pts[::-1])
        self.elements.append(
            f'<polygon fill="{color}" fill-opacity="{alpha:.2f}" '
            f'stroke="{edgecolor}" stroke-width="{lw:.2f}" points="{poly}"/>'
        )
        self._add_legend("band", color, "", label)

    def hspan(self, y0: float, y1: float, color: str = PALETTE["teal"], alpha: float = 0.16,
              edgecolor: str = "none", dash: str = "", label: Optional[str] = None) -> None:
        py0, py1 = self._tr_y(y0), self._tr_y(y1)
        top = min(py0, py1)
        ht = max(1.0, abs(py1 - py0))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        self.elements.append(
            f'<rect x="{self.x:.2f}" y="{top:.2f}" width="{self.w:.2f}" height="{ht:.2f}" '
            f'fill="{color}" fill-opacity="{alpha:.2f}" stroke="{edgecolor}" stroke-width="1.0"{da}/>'
        )
        self._add_legend("band", color, dash, label)

    def vspan(self, x0: float, x1: float, color: str = PALETTE["sky"], alpha: float = 0.16,
              edgecolor: str = "none", dash: str = "", label: Optional[str] = None) -> None:
        px0, px1 = self._tr_x(x0), self._tr_x(x1)
        left = min(px0, px1)
        wd = max(1.0, abs(px1 - px0))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        self.elements.append(
            f'<rect x="{left:.2f}" y="{self.y:.2f}" width="{wd:.2f}" height="{self.h:.2f}" '
            f'fill="{color}" fill-opacity="{alpha:.2f}" stroke="{edgecolor}" stroke-width="1.0"{da}/>'
        )
        self._add_legend("band", color, dash, label)

    def axhline(self, y: float, color: str = PALETTE["slate"], lw: float = 1.2, dash: str = "5,4",
                alpha: float = 0.85, label: Optional[str] = None) -> None:
        py = self._tr_y(y)
        da = f' stroke-dasharray="{dash}"' if dash else ""
        self.elements.append(
            f'<line x1="{self.x:.2f}" y1="{py:.2f}" x2="{self.x + self.w:.2f}" y2="{py:.2f}" '
            f'stroke="{color}" stroke-width="{lw:.2f}" stroke-opacity="{alpha:.2f}"{da}/>'
        )
        self._add_legend("line", color, dash, label)

    def axvline(self, x: float, color: str = PALETTE["slate"], lw: float = 1.2, dash: str = "5,4",
                alpha: float = 0.85, label: Optional[str] = None) -> None:
        px = self._tr_x(x)
        da = f' stroke-dasharray="{dash}"' if dash else ""
        self.elements.append(
            f'<line x1="{px:.2f}" y1="{self.y:.2f}" x2="{px:.2f}" y2="{self.y + self.h:.2f}" '
            f'stroke="{color}" stroke-width="{lw:.2f}" stroke-opacity="{alpha:.2f}"{da}/>'
        )
        self._add_legend("line", color, dash, label)

    def _draw_marker(self, cx: float, cy: float, marker: str, size: float,
                     color: str, edgecolor: str, alpha: float) -> str:
        r = size
        if marker == "square":
            return (
                f'<rect x="{cx - r:.2f}" y="{cy - r:.2f}" width="{2 * r:.2f}" height="{2 * r:.2f}" '
                f'fill="{color}" fill-opacity="{alpha:.2f}" stroke="{edgecolor}" stroke-width="1.0"/>'
            )
        if marker == "diamond":
            r1 = r * 1.25
            pts = f"{cx:.2f},{cy - r1:.2f} {cx + r1:.2f},{cy:.2f} {cx:.2f},{cy + r1:.2f} {cx - r1:.2f},{cy:.2f}"
            return f'<polygon fill="{color}" fill-opacity="{alpha:.2f}" stroke="{edgecolor}" stroke-width="1.0" points="{pts}"/>'
        if marker == "triangle":
            r1 = r * 1.3
            pts = f"{cx:.2f},{cy - r1:.2f} {cx + r1 * 0.9:.2f},{cy + r1 * 0.75:.2f} {cx - r1 * 0.9:.2f},{cy + r1 * 0.75:.2f}"
            return f'<polygon fill="{color}" fill-opacity="{alpha:.2f}" stroke="{edgecolor}" stroke-width="1.0" points="{pts}"/>'
        if marker == "star":
            pts = []
            r_out = r * 1.7
            r_in = r * 0.72
            for k in range(10):
                ang = -math.pi / 2 + k * math.pi / 5
                rad = r_out if k % 2 == 0 else r_in
                pts.append(f"{cx + rad * math.cos(ang):.2f},{cy + rad * math.sin(ang):.2f}")
            return f'<polygon fill="{color}" fill-opacity="{alpha:.2f}" stroke="{edgecolor}" stroke-width="1.1" points="{" ".join(pts)}"/>'
        return (
            f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" '
            f'fill="{color}" fill-opacity="{alpha:.2f}" stroke="{edgecolor}" stroke-width="1.0"/>'
        )

    def scatter(self, xs: Sequence[float], ys: Sequence[float],
                xerr: Optional[Sequence[float]] = None, yerr: Optional[Sequence[float]] = None,
                color: str = PALETTE["charcoal"], edgecolor: str = "#ffffff",
                marker: str = "circle", size: float = 4.2, alpha: float = 0.95,
                cap: float = 3.0, label: Optional[str] = None) -> None:
        for idx, (xv, yv) in enumerate(zip(xs, ys)):
            if not (math.isfinite(xv) and math.isfinite(yv)):
                continue
            px, py = self._tr_x(xv), self._tr_y(yv)
            if yerr is not None and yerr[idx] is not None and yerr[idx] > 0.0:
                dy_lo = self._tr_y(max(1e-300, yv - yerr[idx]) if self.ylog else (yv - yerr[idx]))
                dy_hi = self._tr_y(yv + yerr[idx])
                self.elements.append(
                    f'<line x1="{px:.2f}" y1="{dy_lo:.2f}" x2="{px:.2f}" y2="{dy_hi:.2f}" '
                    f'stroke="{color}" stroke-width="1.35" stroke-opacity="0.85"/>'
                    f'<line x1="{px - cap:.2f}" y1="{dy_lo:.2f}" x2="{px + cap:.2f}" y2="{dy_lo:.2f}" stroke="{color}" stroke-width="1.2"/>'
                    f'<line x1="{px - cap:.2f}" y1="{dy_hi:.2f}" x2="{px + cap:.2f}" y2="{dy_hi:.2f}" stroke="{color}" stroke-width="1.2"/>'
                )
            if xerr is not None and xerr[idx] is not None and xerr[idx] > 0.0:
                dx_lo = self._tr_x(max(1e-300, xv - xerr[idx]) if self.xlog else (xv - xerr[idx]))
                dx_hi = self._tr_x(xv + xerr[idx])
                self.elements.append(
                    f'<line x1="{dx_lo:.2f}" y1="{py:.2f}" x2="{dx_hi:.2f}" y2="{py:.2f}" '
                    f'stroke="{color}" stroke-width="1.35" stroke-opacity="0.85"/>'
                    f'<line x1="{dx_lo:.2f}" y1="{py - cap:.2f}" x2="{dx_lo:.2f}" y2="{py + cap:.2f}" stroke="{color}" stroke-width="1.2"/>'
                    f'<line x1="{dx_hi:.2f}" y1="{py - cap:.2f}" x2="{dx_hi:.2f}" y2="{py + cap:.2f}" stroke="{color}" stroke-width="1.2"/>'
                )
            self.elements.append(self._draw_marker(px, py, marker, size, color, edgecolor, alpha))
        self._add_legend(f"marker:{marker}", color, "", label)

    def barh(self, y_positions: Sequence[float], widths: Sequence[float],
             lefts: Optional[Sequence[float]] = None,
             colors: Optional[Sequence[str]] = None,
             xerr: Optional[Sequence[float]] = None,
             height: float = 0.62, alpha: float = 0.88, edgecolor: str = "#1E293B") -> None:
        if lefts is None:
            lefts = [0.0] * len(widths)
        for idx, (yp, wd, lf) in enumerate(zip(y_positions, widths, lefts)):
            col = colors[idx] if colors is not None else PALETTE["blue"]
            px0 = self._tr_x(lf)
            px1 = self._tr_x(lf + wd)
            py_top = self._tr_y(yp + 0.5 * height)
            py_bot = self._tr_y(yp - 0.5 * height)
            rx = min(px0, px1)
            rw = max(1.0, abs(px1 - px0))
            ry = min(py_top, py_bot)
            rh = max(1.0, abs(py_bot - py_top))
            self.elements.append(
                f'<rect x="{rx:.2f}" y="{ry:.2f}" width="{rw:.2f}" height="{rh:.2f}" '
                f'rx="2" fill="{col}" fill-opacity="{alpha:.2f}" stroke="{edgecolor}" stroke-width="0.7"/>'
            )
            if xerr is not None and xerr[idx] is not None and xerr[idx] > 0.0:
                vx = lf + wd
                py_mid = 0.5 * (py_top + py_bot)
                ex0 = self._tr_x(vx - xerr[idx])
                ex1 = self._tr_x(vx + xerr[idx])
                self.elements.append(
                    f'<line x1="{ex0:.2f}" y1="{py_mid:.2f}" x2="{ex1:.2f}" y2="{py_mid:.2f}" stroke="#0F172A" stroke-width="1.4"/>'
                )

    def hist_bars(self, edges: Sequence[float], counts: Sequence[float],
                  color: str = PALETTE["blue"], alpha: float = 0.55,
                  edgecolor: str = "#0F172A", label: Optional[str] = None) -> None:
        for i, cnt in enumerate(counts):
            if cnt <= 0.0 and not self.ylog:
                continue
            if self.ylog and cnt <= 0.0:
                continue
            px0 = self._tr_x(edges[i])
            px1 = self._tr_x(edges[i + 1])
            ybase = self.ylim[0] if self.ylog else max(0.0, self.ylim[0])
            py0 = self._tr_y(ybase)
            py1 = self._tr_y(cnt)
            self.elements.append(
                f'<rect x="{min(px0, px1):.2f}" y="{min(py0, py1):.2f}" '
                f'width="{max(0.8, abs(px1 - px0)):.2f}" height="{max(0.5, abs(py1 - py0)):.2f}" '
                f'fill="{color}" fill-opacity="{alpha:.2f}" stroke="{edgecolor}" stroke-width="0.7"/>'
            )
        self._add_legend("band", color, "", label)

    def imshow_grid(self, xs: Sequence[float], ys: Sequence[float], Z_2d: Sequence[Sequence[float]],
                    vmin: float, vmax: float, cmap: str = "viridis",
                    colorbar_label: str = "", colorbar_ticks: Optional[list[float]] = None) -> None:
        """Render rectilinear grid Z_2d[iy][ix] as a smooth bilinear-upsampled raster embedded inside SVG."""
        ny = len(ys)
        nx = len(xs)
        img = Image.new("RGB", (nx, ny))
        px = img.load()
        span = max(1e-12, vmax - vmin)
        for j in range(ny):
            for i in range(nx):
                val = Z_2d[j][i]
                t = (val - vmin) / span if math.isfinite(val) else 0.0
                # Put row ny-1-j at top (high y) since PIL y=0 is top!
                px[i, ny - 1 - j] = _interp_cmap(t, cmap)
        buf = io.BytesIO()
        img.resize((max(240, nx * 6), max(240, ny * 6)), Image.Resampling.BILINEAR).save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        # Half-cell padding cleanly aligns pixel centers with xs/ys endpoints
        dx0 = 0.5 * (xs[1] - xs[0]) if nx > 1 else 0.0
        dx1 = 0.5 * (xs[-1] - xs[-2]) if nx > 1 else 0.0
        dy0 = 0.5 * (ys[1] - ys[0]) if ny > 1 else 0.0
        dy1 = 0.5 * (ys[-1] - ys[-2]) if ny > 1 else 0.0
        x_left = self._tr_x(xs[0] - dx0)
        x_right = self._tr_x(xs[-1] + dx1)
        y_bot = self._tr_y(ys[0] - dy0)
        y_top = self._tr_y(ys[-1] + dy1)

        self.elements.append(
            f'<image x="{min(x_left, x_right):.2f}" y="{min(y_top, y_bot):.2f}" '
            f'width="{abs(x_right - x_left):.2f}" height="{abs(y_bot - y_top):.2f}" '
            f'preserveAspectRatio="none" href="data:image/png;base64,{b64}"/>'
        )
        self.colorbar_spec = {
            "vmin": vmin, "vmax": vmax, "cmap": cmap,
            "label": colorbar_label, "ticks": colorbar_ticks,
        }

    def contour_2d(self, xs: Sequence[float], ys: Sequence[float], Z_2d: Sequence[Sequence[float]],
                   levels: Sequence[float], colors: Sequence[str], lws: Optional[Sequence[float]] = None,
                   dashes: Optional[Sequence[str]] = None, labels: Optional[Sequence[str]] = None) -> None:
        for k, lv in enumerate(levels):
            segs = _marching_squares(xs, ys, Z_2d, lv)
            if not segs:
                continue
            col = colors[k] if k < len(colors) else "#ffffff"
            lw = lws[k] if (lws and k < len(lws)) else 1.7
            da = dashes[k] if (dashes and k < len(dashes)) else ""
            da_attr = f' stroke-dasharray="{da}"' if da else ""
            d_parts = [
                f"M{self._tr_x(x0):.2f},{self._tr_y(y0):.2f}L{self._tr_x(x1):.2f},{self._tr_y(y1):.2f}"
                for (x0, y0, x1, y1) in segs
            ]
            self.elements.append(
                f'<path d="{" ".join(d_parts)}" fill="none" stroke="{col}" stroke-width="{lw:.2f}"{da_attr}/>'
            )
            if labels and k < len(labels) and labels[k]:
                self._add_legend("line", col, da, labels[k])

    def contour_mcmc(self, xs_samp: Sequence[float], ys_samp: Sequence[float],
                     color: str = PALETTE["blue"], lw_68: float = 2.1, lw_95: float = 1.4,
                     label: Optional[str] = None) -> None:
        res = _kde_2d_levels(xs_samp, ys_samp)
        if res is None:
            return
        gx, gy, Z, l68, l95 = res
        self.contour_2d(
            gx, gy, Z, [l95, l68],
            colors=[color, color], lws=[lw_95, lw_68], dashes=["5,3", ""],
            labels=[None, label],
        )

    def text(self, x: float, y: float, txt: str, data_coords: bool = True,
             color: str = "#0F172A", fontsize: float = 10.5, weight: str = "600",
             anchor: str = "start", box: bool = False, box_alpha: float = 0.86) -> None:
        px = self._tr_x(x) if data_coords else (self.x + x * self.w)
        py = self._tr_y(y) if data_coords else (self.y + (1.0 - y) * self.h)
        lines = txt.split("\n")
        line_h = fontsize * 1.32
        if box:
            def _vlen(s):
                return len(s.replace("^{", "").replace("_{", "").replace("}", ""))
            max_len = max(_vlen(ln) for ln in lines)
            est_w = max(24.0, max_len * fontsize * 0.60 + 12.0)
            est_h = len(lines) * line_h + 6.0
            bx = px - (est_w * 0.5 if anchor == "middle" else (est_w if anchor == "end" else 5.0))
            by = py - fontsize * 1.02
            self.overlay_elements.append(
                f'<rect x="{bx:.2f}" y="{by:.2f}" width="{est_w:.2f}" height="{est_h:.2f}" '
                f'rx="3.5" fill="#ffffff" fill-opacity="{box_alpha:.2f}" stroke="#CBD5E1" stroke-width="0.7"/>'
            )
        for k_ln, ln in enumerate(lines):
            self.overlay_elements.append(
                f'<text x="{px:.2f}" y="{py + k_ln * line_h:.2f}" text-anchor="{anchor}" '
                f'font-family="DejaVu Sans, Arial, sans-serif" font-size="{fontsize}" '
                f'font-weight="{weight}" fill="{color}">{svg_rich_text(ln, fontsize)}</text>'
            )

    def legend(self, loc: str = "upper right", fontsize: float = 9.8, ncols: int = 1,
               y_offset_px: float = 0.0, x_offset_px: float = 0.0) -> None:
        self.legend_opts = {
            "loc": loc, "fontsize": fontsize, "ncols": ncols,
            "y_offset_px": y_offset_px, "x_offset_px": x_offset_px,
        }

    def render(self) -> str:
        if self.xlim is None:
            self.xlim = (0.0, 1.0)
        if self.ylim is None:
            self.ylim = (0.0, 1.0)
        parts = []

        # Panel background
        parts.append(
            f'<rect x="{self.x:.2f}" y="{self.y:.2f}" width="{self.w:.2f}" height="{self.h:.2f}" fill="#FFFFFF"/>'
        )

        # Gridlines
        if self.xticks_custom is not None:
            xticks, xlabels = self.xticks_custom
            xminors = []
        elif self.xlog:
            xticks, xlabels, xminors = _nice_ticks_log(self.xlim[0], self.xlim[1])
        else:
            xticks = _nice_ticks_linear(self.xlim[0], self.xlim[1], 5)
            xlabels = [_fmt_linear_tick(t, self.xlim[1] - self.xlim[0]) for t in xticks]
            xminors = []

        if self.yticks_custom is not None:
            yticks, ylabels = self.yticks_custom
            yminors = []
        elif self.ylog:
            yticks, ylabels, yminors = _nice_ticks_log(self.ylim[0], self.ylim[1])
        else:
            yticks = _nice_ticks_linear(self.ylim[0], self.ylim[1], 5)
            ylabels = [_fmt_linear_tick(t, self.ylim[1] - self.ylim[0]) for t in yticks]
            yminors = []

        if self.show_grid:
            for t in xticks:
                px = self._tr_x(t)
                if self.x + 1.0 < px < self.x + self.w - 1.0:
                    parts.append(
                        f'<line x1="{px:.2f}" y1="{self.y:.2f}" x2="{px:.2f}" y2="{self.y + self.h:.2f}" '
                        f'stroke="#E2E8F0" stroke-width="0.9"/>'
                    )
            for t in yticks:
                py = self._tr_y(t)
                if self.y + 1.0 < py < self.y + self.h - 1.0:
                    parts.append(
                        f'<line x1="{self.x:.2f}" y1="{py:.2f}" x2="{self.x + self.w:.2f}" y2="{py:.2f}" '
                        f'stroke="#E2E8F0" stroke-width="0.9"/>'
                    )

        # Clipped data primitives
        parts.append(f'<g clip-path="url(#{self.clip_id})">')
        parts.extend(self.elements)
        parts.extend(self.overlay_elements)
        parts.append("</g>")

        # Frame border
        parts.append(
            f'<rect x="{self.x:.2f}" y="{self.y:.2f}" width="{self.w:.2f}" height="{self.h:.2f}" '
            f'fill="none" stroke="#1E293B" stroke-width="1.35"/>'
        )

        # Ticks + Labels
        for t, lb in zip(xticks, xlabels):
            px = self._tr_x(t)
            if self.x - 1.0 <= px <= self.x + self.w + 1.0:
                parts.append(f'<line x1="{px:.2f}" y1="{self.y + self.h:.2f}" x2="{px:.2f}" y2="{self.y + self.h + 5:.2f}" stroke="#1E293B" stroke-width="1.15"/>')
                parts.append(
                    f'<text x="{px:.2f}" y="{self.y + self.h + 18:.2f}" text-anchor="middle" '
                    f'font-family="DejaVu Sans, Arial, sans-serif" font-size="10.5" fill="#1E293B">'
                    f'{svg_rich_text(lb, 10.5)}</text>'
                )
        for mv in xminors:
            px = self._tr_x(mv)
            if self.x < px < self.x + self.w:
                parts.append(f'<line x1="{px:.2f}" y1="{self.y + self.h:.2f}" x2="{px:.2f}" y2="{self.y + self.h + 3:.2f}" stroke="#475569" stroke-width="0.8"/>')

        for t, lb in zip(yticks, ylabels):
            py = self._tr_y(t)
            if self.y - 1.0 <= py <= self.y + self.h + 1.0:
                parts.append(f'<line x1="{self.x - 5:.2f}" y1="{py:.2f}" x2="{self.x:.2f}" y2="{py:.2f}" stroke="#1E293B" stroke-width="1.15"/>')
                parts.append(
                    f'<text x="{self.x - 8:.2f}" y="{py + 3.6:.2f}" text-anchor="end" '
                    f'font-family="DejaVu Sans, Arial, sans-serif" font-size="10.5" fill="#1E293B">'
                    f'{svg_rich_text(lb, 10.5)}</text>'
                )
        for mv in yminors:
            py = self._tr_y(mv)
            if self.y < py < self.y + self.h:
                parts.append(f'<line x1="{self.x - 3:.2f}" y1="{py:.2f}" x2="{self.x:.2f}" y2="{py:.2f}" stroke="#475569" stroke-width="0.8"/>')

        # Secondary top axis
        if self.top_ticks is not None:
            txs, tlbs, ttitle = self.top_ticks
            for xv, lb in zip(txs, tlbs):
                px = self._tr_x(xv)
                if self.x <= px <= self.x + self.w:
                    parts.append(f'<line x1="{px:.2f}" y1="{self.y - 5:.2f}" x2="{px:.2f}" y2="{self.y:.2f}" stroke="#1E293B" stroke-width="1.15"/>')
                    parts.append(
                        f'<text x="{px:.2f}" y="{self.y - 8:.2f}" text-anchor="middle" '
                        f'font-family="DejaVu Sans, Arial, sans-serif" font-size="9.5" fill="#334155">'
                        f'{svg_rich_text(lb, 9.5)}</text>'
                    )
            if ttitle:
                parts.append(
                    f'<text x="{self.x + 0.5 * self.w:.2f}" y="{self.y - 23:.2f}" text-anchor="middle" '
                    f'font-family="DejaVu Sans, Arial, sans-serif" font-size="10.2" font-weight="600" fill="#334155">'
                    f'{svg_rich_text(ttitle, 10.2)}</text>'
                )

        # Axis titles and panel title
        if self.xlabel:
            parts.append(
                f'<text x="{self.x + 0.5 * self.w:.2f}" y="{self.y + self.h + 36:.2f}" text-anchor="middle" '
                f'font-family="DejaVu Sans, Arial, sans-serif" font-size="11.5" font-weight="600" fill="#0F172A">'
                f'{svg_rich_text(self.xlabel, 11.5)}</text>'
            )
        if self.ylabel:
            yl_x = self.x - (56.0 if self.yticks_custom else 48.0)
            yl_y = self.y + 0.5 * self.h
            parts.append(
                f'<text x="{yl_x:.2f}" y="{yl_y:.2f}" text-anchor="middle" '
                f'transform="rotate(-90 {yl_x:.2f} {yl_y:.2f})" '
                f'font-family="DejaVu Sans, Arial, sans-serif" font-size="11.5" font-weight="600" fill="#0F172A">'
                f'{svg_rich_text(self.ylabel, 11.5)}</text>'
            )
        if self.title:
            ty = self.y - (38.0 if self.top_ticks else 11.0)
            parts.append(
                f'<text x="{self.x + 0.5 * self.w:.2f}" y="{ty:.2f}" text-anchor="middle" '
                f'font-family="DejaVu Sans, Arial, sans-serif" font-size="12.5" font-weight="700" fill="#0F172A">'
                f'{svg_rich_text(self.title, 12.5)}</text>'
            )

        # Colorbar if imshow_grid used
        if self.colorbar_spec is not None:
            cb = self.colorbar_spec
            cb_x = self.x + self.w + 10.0
            cb_w = 13.0
            cb_h = self.h
            c_img = Image.new("RGB", (1, 128))
            c_px = c_img.load()
            for r in range(128):
                c_px[0, 127 - r] = _interp_cmap(r / 127.0, cb["cmap"])
            buf = io.BytesIO()
            c_img.save(buf, format="PNG")
            cb64 = base64.b64encode(buf.getvalue()).decode("ascii")
            parts.append(
                f'<image x="{cb_x:.2f}" y="{self.y:.2f}" width="{cb_w:.2f}" height="{cb_h:.2f}" '
                f'preserveAspectRatio="none" href="data:image/png;base64,{cb64}"/>'
                f'<rect x="{cb_x:.2f}" y="{self.y:.2f}" width="{cb_w:.2f}" height="{cb_h:.2f}" fill="none" stroke="#1E293B" stroke-width="1.0"/>'
            )
            c_ticks = cb["ticks"] or _nice_ticks_linear(cb["vmin"], cb["vmax"], 5)
            for t in c_ticks:
                f = (t - cb["vmin"]) / max(1e-12, cb["vmax"] - cb["vmin"])
                if -0.01 <= f <= 1.01:
                    py = self.y + (1.0 - f) * cb_h
                    lb = _fmt_linear_tick(t, cb["vmax"] - cb["vmin"])
                    parts.append(
                        f'<line x1="{cb_x + cb_w:.2f}" y1="{py:.2f}" x2="{cb_x + cb_w + 3.5:.2f}" y2="{py:.2f}" stroke="#1E293B" stroke-width="1.0"/>'
                        f'<text x="{cb_x + cb_w + 6:.2f}" y="{py + 3.2:.2f}" font-family="DejaVu Sans, Arial, sans-serif" font-size="9.5" fill="#1E293B">{svg_rich_text(lb, 9.5)}</text>'
                    )
            if cb["label"]:
                clx = cb_x + cb_w + 36.0
                cly = self.y + 0.5 * cb_h
                parts.append(
                    f'<text x="{clx:.2f}" y="{cly:.2f}" text-anchor="middle" '
                    f'transform="rotate(-90 {clx:.2f} {cly:.2f})" '
                    f'font-family="DejaVu Sans, Arial, sans-serif" font-size="10.2" font-weight="600" fill="#0F172A">'
                    f'{svg_rich_text(cb["label"], 10.2)}</text>'
                )

        # Legend
        if self.legend_opts and self.legend_items:
            fs = self.legend_opts["fontsize"]
            ncols = self.legend_opts["ncols"]
            loc = self.legend_opts["loc"]
            items = self.legend_items
            rows = (len(items) + ncols - 1) // ncols
            row_h = fs * 1.48
            # Clean plain text length estimate (ignore markup braces)
            def _vis_len(s):
                return len(s.replace("^{", "").replace("_{", "").replace("}", ""))

            col_widths = []
            for c in range(ncols):
                max_len = 0
                for r in range(rows):
                    idx = r * ncols + c
                    if idx < len(items):
                        max_len = max(max_len, _vis_len(items[idx][3]))
                col_widths.append(24.0 + max_len * fs * 0.61 + 14.0)
            box_w = sum(col_widths) + 12.0
            box_h = rows * row_h + 10.0
            pad = 9.0
            if "right" in loc:
                lx = self.x + self.w - box_w - pad
            elif "center" in loc:
                lx = self.x + 0.5 * (self.w - box_w)
            else:
                lx = self.x + pad
            if "lower" in loc:
                ly = self.y + self.h - box_h - pad
            elif "center" in loc and "upper" not in loc:
                ly = self.y + 0.5 * (self.h - box_h)
            else:
                ly = self.y + pad
            lx += self.legend_opts["x_offset_px"]
            ly += self.legend_opts["y_offset_px"]

            parts.append(
                f'<rect x="{lx:.2f}" y="{ly:.2f}" width="{box_w:.2f}" height="{box_h:.2f}" '
                f'rx="4" fill="#FFFFFF" fill-opacity="0.90" stroke="#CBD5E1" stroke-width="0.9"/>'
            )
            for idx, (kind, col, dash, lb) in enumerate(items):
                r = idx // ncols
                c = idx % ncols
                cx = lx + 8.0 + sum(col_widths[:c])
                cy = ly + 7.0 + r * row_h + 0.5 * row_h
                if kind == "band":
                    parts.append(f'<rect x="{cx:.2f}" y="{cy - 4.5:.2f}" width="16" height="9" fill="{col}" fill-opacity="0.32" stroke="{col}" stroke-width="0.8"/>')
                elif kind.startswith("marker:"):
                    mk = kind.split(":", 1)[1]
                    parts.append(self._draw_marker(cx + 8.0, cy, mk, 3.6, col, "#ffffff", 0.95))
                else:
                    da = f' stroke-dasharray="{dash}"' if dash else ""
                    parts.append(f'<line x1="{cx:.2f}" y1="{cy:.2f}" x2="{cx + 16:.2f}" y2="{cy:.2f}" stroke="{col}" stroke-width="2.1"{da}/>')
                parts.append(
                    f'<text x="{cx + 21:.2f}" y="{cy + 3.4:.2f}" '
                    f'font-family="DejaVu Sans, Arial, sans-serif" font-size="{fs}" fill="#0F172A">'
                    f'{svg_rich_text(lb, fs)}</text>'
                )

        return "\n".join(parts)


class Figure:
    """Multi-panel publication figure backed by SVG + Playwright Chromium headless PNG."""

    def __init__(self, width: int = 1280, height: int = 860, suptitle: str = "", subtitle: str = ""):
        self.width = width
        self.height = height
        self.suptitle = suptitle
        self.subtitle = subtitle
        self.panels: list[Panel] = []

    def add_panel(self, row: int, col: int, nrows: int = 2, ncols: int = 2,
                  w_pad: float = 0.0, top_margin: float = 76.0, bottom_margin: float = 54.0,
                  left_margin: float = 78.0, right_margin: float = 28.0,
                  hspace: float = 82.0, wspace: float = 82.0,
                  row_span: int = 1, col_span: int = 1, **kwargs) -> Panel:
        if not self.suptitle:
            top_margin = min(top_margin, 52.0)
        avail_w = self.width - left_margin - right_margin - (ncols - 1) * wspace
        avail_h = self.height - top_margin - bottom_margin - (nrows - 1) * hspace
        cell_w = avail_w / ncols
        cell_h = avail_h / nrows
        px = left_margin + col * (cell_w + wspace)
        py = top_margin + row * (cell_h + hspace)
        pw = cell_w * col_span + wspace * (col_span - 1) - w_pad
        ph = cell_h * row_span + hspace * (row_span - 1)
        p = Panel(x=px, y=py, w=pw, h=ph, clip_id=f"clip_{len(self.panels)}", **kwargs)
        self.panels.append(p)
        return p

    def add_custom_panel(self, x: float, y: float, w: float, h: float, **kwargs) -> Panel:
        p = Panel(x=x, y=y, w=w, h=h, clip_id=f"clip_{len(self.panels)}", **kwargs)
        self.panels.append(p)
        return p

    def to_svg(self) -> str:
        defs = []
        for p in self.panels:
            defs.append(
                f'<clipPath id="{p.clip_id}"><rect x="{p.x:.2f}" y="{p.y:.2f}" width="{p.w:.2f}" height="{p.h:.2f}"/></clipPath>'
            )
        hdr = []
        if self.suptitle:
            hdr.append(
                f'<text x="{self.width * 0.5:.2f}" y="27" text-anchor="middle" '
                f'font-family="DejaVu Sans, Arial, sans-serif" font-size="16" font-weight="800" fill="#0F172A">'
                f'{svg_rich_text(self.suptitle, 16)}</text>'
            )
        if self.subtitle:
            hdr.append(
                f'<text x="{self.width * 0.5:.2f}" y="46" text-anchor="middle" '
                f'font-family="DejaVu Sans, Arial, sans-serif" font-size="11.2" font-weight="500" fill="#475569">'
                f'{svg_rich_text(self.subtitle, 11.2)}</text>'
            )
        body = [p.render() for p in self.panels]
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" height="{self.height}" '
            f'viewBox="0 0 {self.width} {self.height}">\n'
            f'<rect width="{self.width}" height="{self.height}" fill="#FFFFFF"/>\n'
            f'<defs>{"".join(defs)}</defs>\n'
            + "\n".join(hdr)
            + "\n"
            + "\n".join(body)
            + "\n</svg>"
        )

    def save_png(self, path: Path | str, scale: int = 2) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        svg = self.to_svg()
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport={"width": self.width, "height": self.height}, device_scale_factor=scale)
            page.set_content(f'<!DOCTYPE html><html><body style="margin:0;padding:0;background:#fff;">{svg}</body></html>')
            page.screenshot(path=str(out_path), full_page=False)
            browser.close()
        return out_path


def render_figures_batch(figs: list[tuple[Figure, Path | str]], scale: int = 2) -> list[Path]:
    """Render multiple Figures using a single headless Chromium session for speed."""
    paths = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for fig, path in figs:
            out_path = Path(path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            svg = fig.to_svg()
            page = browser.new_page(viewport={"width": fig.width, "height": fig.height}, device_scale_factor=scale)
            page.set_content(f'<!DOCTYPE html><html><body style="margin:0;padding:0;background:#fff;">{svg}</body></html>')
            page.screenshot(path=str(out_path), full_page=False)
            page.close()
            paths.append(out_path)
        browser.close()
    return paths
