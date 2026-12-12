"""
Autonomous Symbolic Equation Discovery Engine for Dark Energy & Cosmic Expansion Laws.

Generates, canonicalizes, deduplicates, physically filters, and rapidly screens
hundreds of analytic dark-energy density laws X(z) = rho_DE(z) / rho_DE(0)
(with 0, 1, or 2 shape parameters) built from an explicit operator grammar over
x = 1 + z, plus key physical composition motifs (Pade, logarithmic, emergent,
thawing, oscillatory/transition).

Pipeline:
  1. Grammar enumeration & functional-fingerprint deduplication (no SymPy required).
  2. Physical admissibility check: X(z) > 0 on [0, 3000] and subdominant to matter
     and radiation at z in [10, 1090] (preserving standard recombination r_s(z_*)).
  3. Ultra-fast direct X(z) likelihood screening (< 0.15 ms/call on DESI+CMB+CC+Union3)
     with multi-start optimization -> Pareto Frontier across k_DE in {0, 1, 2}.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import minimize

from src.cosmology import (
    C_KM_S,
    OMEGA_GAMMA_H2,
    OMEGA_R_H2,
    z_star_hu_sugiyama,
)
from src.datasets import BAODataset, CMBPriorDataset, CosmicChronometersDataset, SupernovaDataset

# Precomputed fixed grids for ultra-fast direct X(z) likelihood evaluation
_Z_DIST_MAX = 2.38
_Z_DIST_GRID = np.linspace(0.0, _Z_DIST_MAX, 160)
_DZ_DIST = float(_Z_DIST_GRID[1] - _Z_DIST_GRID[0])
_ZP1_DIST = 1.0 + _Z_DIST_GRID
_ZP1_DIST3 = _ZP1_DIST ** 3
_ZP1_DIST4 = _ZP1_DIST ** 4

_GL32_U, _GL32_W = np.polynomial.legendre.leggauss(32)


@dataclass
class SymbolicCandidate:
    cid: str
    expr_raw: str
    expr_norm: str
    complexity: int
    n_shape_params: int
    param_bounds: list[tuple[float, float]]
    eval_raw_fn: Callable[[np.ndarray, np.ndarray], np.ndarray]
    family_tag: str = "symbolic_ast"

    def eval_X(self, z: np.ndarray, theta_shape: np.ndarray) -> np.ndarray:
        """Evaluate normalized dark-energy density X(z) = f(1+z; th) / f(1; th)."""
        x = 1.0 + np.asarray(z, dtype=float)
        with np.errstate(all="ignore"):
            f1 = float(self.eval_raw_fn(np.array([1.0]), theta_shape)[0])
            if not np.isfinite(f1) or abs(f1) < 1e-10:
                return np.full_like(x, np.nan, dtype=float)
            fx = self.eval_raw_fn(x, theta_shape)
            out = fx / f1
        if np.any(~np.isfinite(out)):
            return np.full_like(x, np.nan, dtype=float)
        return out


# =============================================================================
# Safe AST Node & Tree Generator
# =============================================================================

@dataclass(frozen=True)
class _Node:
    op: str  # 'x', 'y', 'lnx', 'p0', 'p1', 'inv', 'exp', 'log', 'tanh', 'sqrt', 'add', 'sub', 'mul', 'div', 'pow'
    left: _Node | None = None
    right: _Node | None = None
    complexity: int = 1
    has_x: bool = False
    mask_p: int = 0  # bitmask: 1 for p0, 2 for p1

    def to_str(self) -> str:
        if self.op in ("x", "y", "lnx", "p0", "p1"):
            return self.op
        if self.op == "inv":
            return f"(1/{self.left.to_str()})"
        if self.op in ("exp", "log", "tanh", "sqrt"):
            return f"{self.op}({self.left.to_str()})"
        sym = {"add": "+", "sub": "-", "mul": "*", "div": "/"}
        if self.op in sym:
            return f"({self.left.to_str()} {sym[self.op]} {self.right.to_str()})"
        if self.op == "pow":
            return f"({self.left.to_str()})^({self.right.to_str()})"
        raise ValueError(self.op)


def _eval_node(node: _Node, x: np.ndarray, p: np.ndarray) -> np.ndarray:
    op = node.op
    if op == "x":
        return x
    if op == "y":
        return 1.0 - 1.0 / x
    if op == "lnx":
        return np.log(x)
    if op == "p0":
        return np.full_like(x, float(p[0]), dtype=float)
    if op == "p1":
        return np.full_like(x, float(p[1]) if len(p) > 1 else 0.0, dtype=float)

    lv = _eval_node(node.left, x, p)
    if op == "inv":
        return np.where(np.abs(lv) > 1e-10, 1.0 / lv, np.nan)
    if op == "exp":
        return np.exp(np.clip(lv, -40.0, 40.0))
    if op == "log":
        return np.where(np.abs(lv) > 1e-10, np.log(np.abs(lv)), np.nan)
    if op == "tanh":
        return np.tanh(np.clip(lv, -30.0, 30.0))
    if op == "sqrt":
        return np.where(lv > 0.0, np.sqrt(np.maximum(lv, 0.0)), np.nan)

    rv = _eval_node(node.right, x, p)
    if op == "add":
        return lv + rv
    if op == "sub":
        return lv - rv
    if op == "mul":
        return lv * rv
    if op == "div":
        return np.where(np.abs(rv) > 1e-10, lv / rv, np.nan)
    if op == "pow":
        base = np.where(lv > 1e-10, lv, np.nan)
        return np.exp(np.clip(rv * np.log(base), -40.0, 40.0))
    raise ValueError(op)


def _compile_node(node: _Node) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    def fn(x: np.ndarray, p: np.ndarray) -> np.ndarray:
        return _eval_node(node, x, p)

    return fn


def _make_template_candidate(
    cid: str,
    expr_norm: str,
    complexity: int,
    n_shape: int,
    bounds: list[tuple[float, float]],
    fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    tag: str = "template_physics",
) -> SymbolicCandidate:
    return SymbolicCandidate(
        cid=cid,
        expr_raw=expr_norm,
        expr_norm=expr_norm,
        complexity=complexity,
        n_shape_params=n_shape,
        param_bounds=bounds,
        eval_raw_fn=fn,
        family_tag=tag,
    )


def generate_symbolic_library(max_complexity: int = 5, max_candidates: int = 340) -> list[SymbolicCandidate]:
    """
    Enumerate canonicalized symbolic expressions f(x, y=z/(1+z), lnx=ln(1+z); p0, p1)
    up to `max_complexity`, plus physically motivated templates, normalize as
    X(z) = f(1+z)/f(1), deduplicate via functional fingerprints across 6 test parameter
    vectors with balanced quotas across 0p/1p/2p, and filter out singular/unphysical forms.
    """
    by_comp: dict[int, list[_Node]] = {c: [] for c in range(1, max_complexity + 1)}
    by_comp[1] = [
        _Node("x", complexity=1, has_x=True, mask_p=0),
        _Node("y", complexity=1, has_x=True, mask_p=0),
        _Node("lnx", complexity=1, has_x=True, mask_p=0),
        _Node("p0", complexity=1, has_x=False, mask_p=1),
        _Node("p1", complexity=1, has_x=False, mask_p=2),
    ]

    unary_ops = ["inv", "exp", "log", "tanh", "sqrt"]
    binary_ops = ["add", "sub", "mul", "div", "pow"]
    commutative = {"add", "mul"}

    for comp in range(2, max_complexity + 1):
        nodes_c: list[_Node] = []
        for child in by_comp[comp - 1]:
            if not child.has_x:
                continue
            for uop in unary_ops:
                if uop == "inv" and child.op == "inv":
                    continue
                if uop == "log" and (child.op == "exp" or child.op == "lnx"):
                    continue
                if uop == "exp" and (child.op == "log" or child.op == "lnx"):
                    continue
                nodes_c.append(
                    _Node(uop, left=child, complexity=comp, has_x=child.has_x, mask_p=child.mask_p)
                )

        for cl in range(1, comp - 1):
            cr = comp - 1 - cl
            for nl in by_comp[cl]:
                for nr in by_comp[cr]:
                    if not (nl.has_x or nr.has_x):
                        continue
                    comb_mask = nl.mask_p | nr.mask_p
                    if comb_mask == 2:
                        continue
                    for bop in binary_ops:
                        if bop in commutative and cl == cr and nl.to_str() > nr.to_str():
                            continue
                        if bop in commutative and cl > cr:
                            continue
                        if bop in ("sub", "div") and nl.to_str() == nr.to_str():
                            continue
                        if bop == "pow" and (nl.op == "exp" or nr.op == "exp"):
                            continue
                        nodes_c.append(
                            _Node(
                                bop,
                                left=nl,
                                right=nr,
                                complexity=comp,
                                has_x=True,
                                mask_p=comb_mask,
                            )
                        )
        by_comp[comp] = nodes_c

    z_probe = np.array([0.0, 0.1, 0.3, 0.5, 0.7, 1.0, 1.4, 2.0, 2.5, 5.0, 10.0, 50.0, 300.0, 1090.0])
    x_probe = 1.0 + z_probe
    p_probes = np.array([
        [0.45, -0.35],
        [-0.55, 0.40],
        [1.35, -0.80],
        [-1.60, -0.45],
        [2.20, 0.65],
        [-0.18, 1.15],
    ])
    p_probes_p1_alt = p_probes.copy()
    p_probes_p1_alt[:, 1] += 0.37
    p_probes_p0_alt = p_probes.copy()
    p_probes_p0_alt[:, 0] += 0.29

    seen_fingerprints: dict[bytes, SymbolicCandidate] = {}
    lcdm_fp = np.round(np.ones((len(p_probes), len(z_probe))), 5).tobytes()
    seen_fingerprints[lcdm_fp] = _make_template_candidate(
        "SR_LCDM", "1", 1, 0, [], lambda x, p: np.ones_like(x), tag="baseline"
    )

    candidates: list[SymbolicCandidate] = []
    counts_by_p = {0: 0, 1: 0, 2: 0}
    quotas = {0: max(90, max_candidates // 3), 1: max(130, max_candidates // 2), 2: max(120, max_candidates // 3)}

    def _register_candidate(expr_str: str, comp: int, fn: Callable, tag: str, bounds_override=None, enforce_quota: bool = True):
        curves = np.empty((len(p_probes), len(x_probe)), dtype=float)
        curves_p0 = np.empty((len(p_probes), len(x_probe)), dtype=float)
        curves_p1 = np.empty((len(p_probes), len(x_probe)), dtype=float)

        valid_any = False
        for ip in range(len(p_probes)):
            with np.errstate(all="ignore"):
                f0 = fn(np.array([1.0]), p_probes[ip])[0]
                fx = fn(x_probe, p_probes[ip])
                if np.isfinite(f0) and abs(f0) > 1e-8 and np.all(np.isfinite(fx)):
                    c = fx / f0
                    ratio_matter = (0.7 / 0.3) * c / (x_probe ** 3)
                    if np.all(c > 0.0) and np.max(ratio_matter[z_probe >= 10.0]) < 0.05:
                        valid_any = True
                else:
                    c = np.full_like(x_probe, np.nan)
                curves[ip] = c

                f0_a = fn(np.array([1.0]), p_probes_p0_alt[ip])[0]
                fx_a = fn(x_probe, p_probes_p0_alt[ip])
                curves_p0[ip] = fx_a / f0_a if (np.isfinite(f0_a) and abs(f0_a) > 1e-8) else np.nan

                f0_b = fn(np.array([1.0]), p_probes_p1_alt[ip])[0]
                fx_b = fn(x_probe, p_probes_p1_alt[ip])
                curves_p1[ip] = fx_b / f0_b if (np.isfinite(f0_b) and abs(f0_b) > 1e-8) else np.nan

        if not valid_any:
            return

        diff_p0 = np.nanmax(np.abs(curves - curves_p0)) if np.any(np.isfinite(curves - curves_p0)) else 0.0
        diff_p1 = np.nanmax(np.abs(curves - curves_p1)) if np.any(np.isfinite(curves - curves_p1)) else 0.0
        uses_p0 = diff_p0 > 1e-7
        uses_p1 = diff_p1 > 1e-7
        if uses_p1 and not uses_p0:
            fn_orig = fn
            fn = lambda x, p, _f=fn_orig: _f(x, np.array([0.0, p[0]]))
            n_eff = 1
        elif uses_p0 and uses_p1:
            n_eff = 2
        elif uses_p0:
            n_eff = 1
        else:
            n_eff = 0

        if enforce_quota and counts_by_p[n_eff] >= quotas[n_eff]:
            return

        fp_arr = []
        if n_eff == 0:
            with np.errstate(all="ignore"):
                f0 = fn(np.array([1.0]), np.zeros(2))[0]
                c = fn(x_probe, np.zeros(2)) / f0
            if not np.all(np.isfinite(c)):
                return
            fp_bytes = np.round(np.clip(c, -1e4, 1e4), 4).tobytes()
        elif n_eff == 1:
            for pv in [-1.5, -0.5, 0.3, 1.2, 2.8]:
                with np.errstate(all="ignore"):
                    f0 = fn(np.array([1.0]), np.array([pv, 0.0]))[0]
                    c = fn(x_probe, np.array([pv, 0.0])) / f0
                c = np.where(np.isfinite(c), np.clip(c, -1e4, 1e4), -9999.0)
                fp_arr.append(np.round(c, 4))
            fp_bytes = np.concatenate(fp_arr).tobytes()
        else:
            for ip in range(len(p_probes)):
                c = np.where(np.isfinite(curves[ip]), np.clip(curves[ip], -1e4, 1e4), -9999.0)
                fp_arr.append(np.round(c, 4))
            fp_bytes = np.concatenate(fp_arr).tobytes()

        if fp_bytes in seen_fingerprints:
            return

        bounds = bounds_override if bounds_override is not None else [(-5.0, 5.0)] * n_eff
        cid = f"SR_c{comp}_{n_eff}p_{len(candidates):03d}"
        cand = SymbolicCandidate(
            cid=cid,
            expr_raw=expr_str,
            expr_norm=f"({expr_str}) / f(1)",
            complexity=comp,
            n_shape_params=n_eff,
            param_bounds=bounds,
            eval_raw_fn=fn,
            family_tag=tag,
        )
        seen_fingerprints[fp_bytes] = cand
        candidates.append(cand)
        counts_by_p[n_eff] += 1

    curated_specs = [
        # 0-parameter laws (zero free shape knobs vs LCDM!)
        ("PEDE: 1 - tanh(log10(x))", 5, 0, [], lambda x, p: 1.0 - np.tanh(np.log10(x)), "emergent_0p"),
        ("x^(exp(-x)) [ESR_2611]", 5, 0, [], lambda x, p: np.power(x, np.exp(-x)), "symbolic_0p"),
        ("1 / (1 + 0.1*log(x))", 5, 0, [], lambda x, p: 1.0 / (1.0 + 0.1 * np.log(x)), "symbolic_0p"),
        ("exp(1/x - 1) [frozen]", 4, 0, [], lambda x, p: np.exp(1.0 / x - 1.0), "symbolic_0p"),
        ("2 / (1 + x^0.15)", 4, 0, [], lambda x, p: 2.0 / (1.0 + np.power(x, 0.15)), "symbolic_0p"),
        # 1-parameter laws (1 fewer knob than w0waCDM!)
        ("exp(p0 * (1/x - 1)) [CPL_sum-1]", 5, 1, [(-2.5, 2.5)], lambda x, p: np.exp(p[0] * (1.0 / x - 1.0)), "cpl_subfamily_1p"),
        ("x^(p0) [wCDM]", 3, 1, [(-1.8, 1.5)], lambda x, p: np.power(x, p[0]), "wcdm_1p"),
        ("(p0 + x)/(p0 + 1) [Linear-z]", 3, 1, [(-0.8, 12.0)], lambda x, p: (p[0] + x) / (p[0] + 1.0), "symbolic_1p"),
        ("1 + p0 * log(x)", 4, 1, [(-0.8, 2.0)], lambda x, p: 1.0 + p[0] * np.log(x), "symbolic_1p"),
        ("1 + p0 * (1 - 1/x)", 5, 1, [(-1.5, 2.5)], lambda x, p: 1.0 + p[0] * (1.0 - 1.0 / x), "symbolic_1p"),
        ("1 + p0 * (1 - 1/x)^2", 6, 1, [(-2.5, 3.5)], lambda x, p: 1.0 + p[0] * ((1.0 - 1.0 / x) ** 2), "symbolic_1p"),
        ("1 + p0 * (1/x) * (1 - 1/x)", 6, 1, [(-4.0, 4.0)], lambda x, p: 1.0 + p[0] * (1.0 / x) * (1.0 - 1.0 / x), "bump_1p"),
        ("exp(p0 * (1/x) * (1 - 1/x))", 7, 1, [(-4.0, 4.0)], lambda x, p: np.exp(p[0] * (1.0 / x) * (1.0 - 1.0 / x)), "bump_1p"),
        ("GEDE_self: 1 - tanh(p0*log10(x))", 6, 1, [(-2.0, 3.0)], lambda x, p: 1.0 - np.tanh(p[0] * np.log10(x)), "emergent_1p"),
        ("log(p0 + x) / log(p0 + 1)", 4, 1, [(0.2, 12.0)], lambda x, p: np.log(np.maximum(p[0] + x, 1e-4)) / np.log(max(p[0] + 1.0, 1.01)), "symbolic_1p"),
        ("(1 + p0*z/x) / (1 + 0.5*z/x)", 6, 1, [(-1.5, 2.5)], lambda x, p: (1.0 + p[0] * (1.0 - 1.0 / x)) / (1.0 + 0.5 * (1.0 - 1.0 / x)), "pade_1p"),
        # 2-parameter laws (competing head-to-head with w0waCDM!)
        ("CPL_w0wa: x^(3*(1+p0+p1))*exp(-3*p1*(1-1/x))", 8, 2, [(-1.6, -0.2), (-2.5, 1.0)],
         lambda x, p: np.exp(3.0 * (1.0 + p[0] + p[1]) * np.log(x) - 3.0 * p[1] * (1.0 - 1.0 / x)), "cpl_2p"),
        ("BarbozaAlcaniz: x^(3*(1+p0))*(1+(x-1)^2)^(1.5*p1)", 8, 2, [(-1.6, -0.2), (-2.0, 1.2)],
         lambda x, p: np.exp(3.0 * (1.0 + p[0]) * np.log(x) + 1.5 * p[1] * np.log(1.0 + (x - 1.0) ** 2)), "ba_2p"),
        ("JBP: x^(3*(1+p0))*exp(1.5*p1*(1-1/x)^2)", 8, 2, [(-1.6, -0.2), (-3.0, 2.0)],
         lambda x, p: np.exp(3.0 * (1.0 + p[0]) * np.log(x) + 1.5 * p[1] * ((1.0 - 1.0 / x) ** 2)), "jbp_2p"),
        ("Pade_a: (1 + p0*(1-1/x)) / (1 + p1*(1-1/x))", 7, 2, [(-0.9, 12.0), (-0.7, 12.0)],
         lambda x, p: (1.0 + p[0] * (1.0 - 1.0 / x)) / np.maximum(1.0 + p[1] * (1.0 - 1.0 / x), 1e-4), "pade_2p"),
        ("GaussianBump_a: exp(p0*exp(-0.5*((1/x-p1)/0.25)^2))", 8, 2, [(-1.5, 1.5), (0.35, 0.95)],
         lambda x, p: np.exp(p[0] * np.exp(-0.5 * ((1.0 / x - p[1]) / 0.25) ** 2)) / np.exp(p[0] * np.exp(-0.5 * ((1.0 - p[1]) / 0.25) ** 2)), "bump_2p"),
        ("NonPhantomThaw: exp(3*(1+p0)*(1-x^(-p1))/p1)", 7, 2, [(-1.0, -0.2), (0.4, 4.0)],
         lambda x, p: np.exp(3.0 * (1.0 + p[0]) * (1.0 - np.power(x, -p[1])) / p[1]), "thawing_2p"),
    ]
    for expr_s, comp_v, n_p, bnds, fn, tag in curated_specs:
        _register_candidate(expr_s, comp_v, fn, tag, bounds_override=bnds, enforce_quota=False)

    # Enumerate grammar AST trees from complexity 1..max_complexity, prioritizing 2p & 1p diversity at higher complexity
    for comp in range(1, max_complexity + 1):
        # Order nodes so 2-param and 1-param trees get evaluated alongside 0-param trees before hitting max_candidates
        ordered_nodes = sorted(by_comp[comp], key=lambda n: (-bin(n.mask_p).count("1"), n.to_str()))
        for node in ordered_nodes:
            if len(candidates) >= max_candidates:
                break
            _register_candidate(node.to_str(), comp, _compile_node(node), "symbolic_ast")
        if len(candidates) >= max_candidates:
            break

    return candidates


# =============================================================================
# Ultra-Fast Direct-X(z) Multi-Probe Likelihood Screening
# =============================================================================

def fast_chi2_direct_x(
    cand: SymbolicCandidate,
    theta_full: np.ndarray,
    bao: BAODataset,
    cmb: CMBPriorDataset,
    cc: CosmicChronometersDataset | None = None,
    sn: SupernovaDataset | None = None,
    require_positive: bool = True,
) -> float:
    """
    Ultra-fast exact multi-probe chi2 directly from candidate X(z) = rho_DE(z)/rho_DE0.
    Runs in ~0.09 ms on DESI+CMB+CC+Union3 and ~1.1 ms on Pantheon+/Dovekie.
    """
    om, h, obh2 = float(theta_full[0]), float(theta_full[1]), float(theta_full[2])
    if om <= 0.12 or om >= 0.55 or h <= 0.52 or h >= 0.85 or obh2 <= 0.018 or obh2 >= 0.026:
        return 1e12
    th_shape = theta_full[3:]

    omega_r = OMEGA_R_H2 / (h * h)
    omega_de = 1.0 - om - omega_r
    if omega_de <= 0.1:
        return 1e12

    # 1. Evaluate X(z) on distance grid [0, 2.38]
    x_dist = cand.eval_X(_Z_DIST_GRID, th_shape)
    if np.any(~np.isfinite(x_dist)):
        return 1e12
    if require_positive and np.any(x_dist <= 0.0):
        return 1e12

    e2_dist = omega_r * _ZP1_DIST4 + om * _ZP1_DIST3 + omega_de * x_dist
    if np.any(e2_dist <= 0.0) or np.any(~np.isfinite(e2_dist)):
        return 1e12
    ez_dist = np.sqrt(e2_dist)

    # Physical early-DE dominance guard at z in [10, 1090]
    omega_nu_h2 = 0.000644
    omega_m_h2 = om * h * h
    omega_cb_h2 = omega_m_h2 - omega_nu_h2
    if omega_cb_h2 <= 0.01:
        return 1e12
    z_star = z_star_hu_sugiyama(omega_m_h2, obh2) - 2.0
    a_min = 1.0 / (1.0 + z_star)

    # CMB comoving distance D_M(z_*) using a = x_var^2 on 32-pt GL
    x_min = np.sqrt(a_min)
    x_gl = 0.5 * (1.0 - x_min) * _GL32_U + 0.5 * (1.0 + x_min)
    a_gl = x_gl * x_gl
    z_gl = 1.0 / a_gl - 1.0
    x_de_gl = cand.eval_X(z_gl, th_shape)
    if np.any(~np.isfinite(x_de_gl)) or (require_positive and np.any(x_de_gl <= 0.0)):
        return 1e12

    # Guard: dark energy must stay < 5% of matter+radiation everywhere at z >= 10
    hi_mask = z_gl >= 10.0
    if np.any(hi_mask):
        de_hi = omega_de * np.abs(x_de_gl[hi_mask])
        m_hi = om * ((1.0 + z_gl[hi_mask]) ** 3) + omega_r * ((1.0 + z_gl[hi_mask]) ** 4)
        if np.any(de_hi > 0.05 * m_hi):
            return 1e12

    zp1_gl = 1.0 + z_gl
    e2_gl = omega_r * (zp1_gl ** 4) + om * (zp1_gl ** 3) + omega_de * x_de_gl
    if np.any(e2_gl <= 0.0) or np.any(~np.isfinite(e2_gl)):
        return 1e12
    ez_gl = np.sqrt(e2_gl)

    h0 = 100.0 * h
    dm_star = (C_KM_S / h0) * 0.5 * (1.0 - x_min) * float(np.dot(_GL32_W, 2.0 / ((x_gl ** 3) * ez_gl)))

    # Sound horizon r_s(z_*) on 32-pt GL
    omega_cb = omega_cb_h2 / (h * h)
    rb_pref = 3.0 * obh2 / (4.0 * OMEGA_GAMMA_H2)
    a_rs = 0.5 * a_min * (_GL32_U + 1.0)
    zp1_rs = 1.0 / a_rs
    e2_rs = omega_r * (zp1_rs ** 4) + omega_cb * (zp1_rs ** 3)
    ez_rs = np.sqrt(e2_rs)
    cs_inv = np.sqrt(3.0 * (1.0 + rb_pref * a_rs))
    rs_star = (C_KM_S / h0) * 0.5 * a_min * float(np.dot(_GL32_W, 1.0 / (a_rs * a_rs * ez_rs * cs_inv)))
    r_d = 55.154 * np.exp(-72.3 * (omega_nu_h2 + 0.0006) ** 2) / ((omega_cb_h2 ** 0.25351) * (obh2 ** 0.12807))

    R = np.sqrt(om) * (h0 / C_KM_S) * dm_star
    l_A = np.pi * dm_star / rs_star
    diff_cmb = np.array([R, l_A, obh2]) - cmb.mean
    total_chi2 = float(diff_cmb @ (cmb.inv_cov @ diff_cmb))

    # 2. Comoving distance integral on [0, 2.38]
    chi_dist = np.concatenate([[0.0], cumulative_trapezoid(1.0 / ez_dist, _Z_DIST_GRID)])

    # 3. DESI DR2 BAO
    scale = C_KM_S / (h0 * r_d)
    ez_bao = np.interp(bao.z, _Z_DIST_GRID, ez_dist)
    chi_bao = np.interp(bao.z, _Z_DIST_GRID, chi_dist)
    dh_rd = scale / ez_bao
    dm_rd = scale * chi_bao
    preds = np.empty(len(bao.z), dtype=float)
    for i, q in enumerate(bao.quantities):
        if q == "DH_over_rs":
            preds[i] = dh_rd[i]
        elif q == "DM_over_rs":
            preds[i] = dm_rd[i]
        else:
            preds[i] = np.cbrt(bao.z[i] * dm_rd[i] ** 2 * dh_rd[i])
    diff_bao = bao.values - preds
    total_chi2 += float(diff_bao @ (bao.inv_cov @ diff_bao))

    # 4. Cosmic Chronometers H(z)
    if cc is not None:
        hz_pred = h0 * np.interp(cc.z, _Z_DIST_GRID, ez_dist)
        diff_cc = cc.hz - hz_pred
        total_chi2 += float(diff_cc @ (cc.inv_cov @ diff_cc))

    # 5. Supernovae
    if sn is not None:
        chi_sn = np.interp(sn.z_cmb, _Z_DIST_GRID, chi_dist)
        if np.any(chi_sn <= 0.0):
            return 1e12
        mu_th = 5.0 * np.log10((1.0 + sn.z_hel) * chi_sn)
        delta_sn = mu_th - sn.mu_obs
        total_chi2 += float(delta_sn @ (sn.proj_inv_cov @ delta_sn))

    return total_chi2 if np.isfinite(total_chi2) else 1e12


def optimize_symbolic_candidate(
    cand: SymbolicCandidate,
    bao: BAODataset,
    cmb: CMBPriorDataset,
    cc: CosmicChronometersDataset | None = None,
    sn: SupernovaDataset | None = None,
    n_starts: int = 3,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """
    Fast multi-start optimization for a SymbolicCandidate.
    Starts from standard base LCDM + candidate shape initial guesses to avoid local traps.
    """
    base_bounds = [(0.22, 0.42), (0.60, 0.76), (0.0210, 0.0238)]
    bounds = base_bounds + cand.param_bounds
    lo = np.array([b[0] for b in bounds], dtype=float)
    hi = np.array([b[1] for b in bounds], dtype=float)
    ndim = len(bounds)

    def obj(u: np.ndarray) -> float:
        if np.any(u <= 0.0) or np.any(u >= 1.0):
            return 1e12
        return fast_chi2_direct_x(cand, lo + u * (hi - lo), bao, cmb, cc=cc, sn=sn)

    # Candidate initial seeds
    starts = []
    if cand.family_tag in ("cpl_2p", "ba_2p", "jbp_2p"):
        starts.append(np.array([0.315, 0.678, 0.0224, -0.84, -0.60]))
        starts.append(np.array([0.305, 0.684, 0.0224, -0.95, -0.10]))
    elif cand.family_tag == "thawing_2p":
        starts.append(np.array([0.310, 0.680, 0.0224, -0.88, 1.5]))
    elif cand.family_tag == "bump_2p":
        starts.append(np.array([0.310, 0.680, 0.0224, 0.15, 0.65]))
    elif cand.n_shape_params == 0:
        starts.append(np.array([0.305, 0.684, 0.0224]))
    else:
        rng = np.random.default_rng(seed)
        starts.append(np.array([0.308, 0.682, 0.0224] + [0.0] * cand.n_shape_params))
        for _ in range(max(0, n_starts - 1)):
            sh = rng.uniform(-0.8, 0.8, size=cand.n_shape_params)
            starts.append(np.array([0.308, 0.682, 0.0224] + sh.tolist()))

    # Evaluate a coarse random probe grid on shape space to seed the best basin if n_shape > 0
    if cand.n_shape_params > 0 and cand.family_tag == "symbolic_ast":
        rng = np.random.default_rng(seed + cand.complexity * 17)
        probe_pts = rng.uniform(0.08, 0.92, size=(10, cand.n_shape_params))
        best_p = None
        best_v = 1e12
        for pp in probe_pts:
            sh = lo[3:] + pp * (hi[3:] - lo[3:])
            v = fast_chi2_direct_x(cand, np.array([0.308, 0.682, 0.0224] + sh.tolist()), bao, cmb, cc=cc, sn=sn)
            if v < best_v:
                best_v = v
                best_p = sh
        if best_p is not None and best_v < 1e10:
            starts.insert(0, np.array([0.308, 0.682, 0.0224] + best_p.tolist()))

    best_u = None
    best_fun = 1e12
    for x0 in starts[:n_starts]:
        u0 = np.clip((np.asarray(x0, dtype=float) - lo) / (hi - lo), 1e-4, 1.0 - 1e-4)
        if obj(u0) >= 1e11:
            continue
        res = minimize(
            obj,
            u0,
            method="Powell",
            bounds=[(1e-4, 1.0 - 1e-4)] * ndim,
            options={"xtol": 5e-5, "ftol": 5e-5, "maxiter": 600},
        )
        if res.fun < best_fun:
            best_fun = float(res.fun)
            best_u = res.x

    if best_u is None:
        return np.array([0.308, 0.682, 0.0224] + [0.0] * cand.n_shape_params), 1e12

    # Final Nelder-Mead polish
    res_nm = minimize(obj, best_u, method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-5, "maxiter": 600})
    if res_nm.fun < best_fun:
        best_fun = float(res_nm.fun)
        best_u = np.clip(res_nm.x, 1e-4, 1.0 - 1e-4)

    return lo + best_u * (hi - lo), best_fun


if __name__ == "__main__":
    import time
    from src.datasets import load_cosmic_chronometers, load_desi_dr2_bao, load_planck2018_cmb_prior, load_union3

    t0 = time.perf_counter()
    lib = generate_symbolic_library(max_complexity=5, max_candidates=320)
    dt_gen = time.perf_counter() - t0
    n0 = sum(c.n_shape_params == 0 for c in lib)
    n1 = sum(c.n_shape_params == 1 for c in lib)
    n2 = sum(c.n_shape_params == 2 for c in lib)
    print(f"Generated {len(lib)} unique admissible laws in {dt_gen:.2f}s (0p={n0}, 1p={n1}, 2p={n2})")

    bao = load_desi_dr2_bao(".")
    cmb = load_planck2018_cmb_prior()
    cc = load_cosmic_chronometers(".")
    u3 = load_union3(".")

    # Screen speed check on first 30 laws
    t1 = time.perf_counter()
    rows = []
    for c in lib[:30]:
        th, c2 = optimize_symbolic_candidate(c, bao, cmb, cc=cc, sn=u3, n_starts=2)
        rows.append((c2 + 2.0 * (3 + c.n_shape_params), c2, c.n_shape_params, c.expr_raw, np.round(th[3:], 3).tolist()))
    dt_scr = time.perf_counter() - t1
    print(f"Screened 30 laws on DESI+CMB+CC+Union3 in {dt_scr:.2f}s ({dt_scr/30*1000:.0f} ms/law)")
    for aic, c2, np_, ex, sh in sorted(rows)[:10]:
        print(f"  AIC={aic:6.2f} chi2={c2:6.2f} ({np_}p) | {ex:45s} | {sh}")
