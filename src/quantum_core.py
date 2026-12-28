"""Shared, audit-hardened quantum chemistry & aqueous kinetics primitives for Mission Spine II.

Consolidates battle-tested helpers verified across Rung 3 and Rung 4 Safdi blind audits so
builder SMEs (`quantum_chemist`, `water_kinetics_physicist`, `prebiotic_tar_chemist`,
`minimal_cell_biophysicist`) share one tested source of truth with zero cross-SME drift:
  - Mandatory diffuse basis sets (`def2-SVPD` / `def2-TZVPD`) for anions (`charge < 0`)
  - Explicit density-fitting auxiliary basis (`def2-universal-jkfit`) & `symmetry=False`
  - Origin-independent center-of-mass dipole moments for charged species
  - Exact `(3N, 3N) <-> (N, N, 3, 3)` Hessian index transpose & positive-mode TS thermo filter
  - Exact Clebsch-Gordan reaction spin conservation (zero `% 2` shortcuts)
  - Temperature-dependent liquid-water `pKw(T)` and dielectric disclosure `eps(T)`
  - Unified Eckart -> Wigner tunneling breakdown switch & Smoluchowski diffusion cap
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from pyscf import dft, gto
from pyscf.data import elements as pyscf_elements
from pyscf.hessian import thermo as pyscf_thermo

OPT_BASIS_NEUTRAL = "def2-SVP"
SP_BASIS_NEUTRAL = "def2-TZVP"
OPT_BASIS_ANION = "def2-SVPD"
SP_BASIS_ANION = "def2-TZVPD"
DF_AUXBASIS = "def2-universal-jkfit"

DEFAULT_XC = "B3LYP"
DEFAULT_SOLVENT_MODEL = "IEF-PCM"
EPS_WATER_298K = 78.4
BULK_WATER_M = 55.5
ANG_TO_BOHR = 1.0 / 0.529177210903
K_DIFF_WATER_298K = 7.0e9  # Conservative room-temperature aqueous encounter rate (M^-1 s^-1)
ECKART_BREAKDOWN_CM1 = 1800.0
ECKART_BREAKDOWN_KAPPA = 1000.0

R_KCAL_MOL_K = 1.98720425864083e-3
R_L_ATM_MOL_K = 0.082057366080960

# Formaldehyde hydration equilibrium free fractions (Rung 3 TS8 benchmark)
# CH2O(aq) + H2O <-> CH2(OH)2(aq): 99.91% masked at 298.15 K, 99.37% masked at 353.15 K
FREE_CH2O_FRAC_298K = 0.0009293522686287102
FREE_CH2O_FRAC_353K = 0.006264722708526963

# Marshall & Franck (1981) / IAPWS 1-atm liquid water pKw(T) anchors
_PKW_T_K = np.array([273.15, 298.15, 323.15, 353.15, 373.15], dtype=float)
_PKW_VALS = np.array([14.94, 14.00, 13.27, 12.60, 12.26], dtype=float)

# Malmberg & Maryott (1956) / IAPWS 1-atm liquid water dielectric constant anchors
_EPS_T_K = np.array([273.15, 298.15, 323.15, 353.15, 373.15], dtype=float)
_EPS_VALS = np.array([87.74, 78.40, 69.91, 60.90, 55.58], dtype=float)


def basis_pair_for_tier(tier: str) -> Tuple[str, str]:
    """Return `(opt_basis, sp_basis)` for a named Mission Spine II basis tier."""
    if tier == "svpd_tzvpd":
        return OPT_BASIS_ANION, SP_BASIS_ANION
    if tier == "svp_tzvp":
        return OPT_BASIS_NEUTRAL, SP_BASIS_NEUTRAL
    raise ValueError(f"Unknown basis tier: {tier!r}. Expected 'svp_tzvp' or 'svpd_tzvpd'.")


def choose_basis_for_charge(charge: int, force_diffuse: bool = False) -> Tuple[str, str]:
    """Return `(opt_basis, sp_basis)`, enforcing diffuse functions for all anions (`charge < 0`)."""
    if force_diffuse or int(charge) < 0:
        return OPT_BASIS_ANION, SP_BASIS_ANION
    return OPT_BASIS_NEUTRAL, SP_BASIS_NEUTRAL


def water_pkw(T_K: float) -> float:
    """Return 1-atm liquid water pKw(T) across [273.15, 373.15] K (Marshall & Franck 1981)."""
    t = float(T_K)
    if t < 273.15 or t > 373.15:
        raise ValueError(f"Temperature {t} K is outside 1-atm liquid water range [273.15, 373.15] K.")
    return float(np.interp(t, _PKW_T_K, _PKW_VALS))


def water_dielectric_ref(T_K: float) -> float:
    """Return physical 1-atm liquid water static dielectric constant eps(T) for disclosure."""
    t = float(T_K)
    if t < 273.15 or t > 373.15:
        raise ValueError(f"Temperature {t} K is outside 1-atm liquid water range [273.15, 373.15] K.")
    return float(np.interp(t, _EPS_T_K, _EPS_VALS))


def oh_molarity_from_ph(pH: float, T_K: float = 298.15) -> float:
    """Return equilibrium `[OH-]` (mol/L) at `(pH, T_K)` using temperature-dependent `pKw(T)`."""
    return float(10.0 ** (float(pH) - water_pkw(T_K)))


def free_ch2o_fraction(T_K: float) -> float:
    """Return physical free unmasked formaldehyde fraction at T_K in liquid water."""
    t = float(T_K)
    if t < 273.15 or t > 373.15:
        raise ValueError(f"Temperature {t} K is outside liquid water range [273.15, 373.15] K.")
    inv_t = 1.0 / t
    inv_298 = 1.0 / 298.15
    inv_353 = 1.0 / 353.15
    ln_f298 = math.log(FREE_CH2O_FRAC_298K)
    ln_f353 = math.log(FREE_CH2O_FRAC_353K)
    slope = (ln_f353 - ln_f298) / (inv_353 - inv_298)
    ln_f = ln_f298 + slope * (inv_t - inv_298)
    return float(math.exp(ln_f))


def std_1atm_to_1m_kcal(T_K: float) -> float:
    """Standard-state compression free energy (kcal/mol) from 1 atm ideal gas to 1 mol/L solution."""
    t = float(T_K)
    if t <= 0.0:
        raise ValueError(f"Temperature must be positive, got {t}.")
    return float(R_KCAL_MOL_K * t * math.log(R_L_ATM_MOL_K * t))


def water_diffusion_k_bimol(T_K: float = 298.15) -> float:
    """Conservative linear-T bimolecular diffusion encounter ceiling in liquid water (M^-1 s^-1)."""
    t = float(T_K)
    if t <= 0.0:
        raise ValueError(f"Temperature must be positive, got {t}.")
    return float(K_DIFF_WATER_298K * (t / 298.15))


def diffusion_capped_rate(k_tst: float, T_K: float = 298.15, molecularity: int = 2) -> float:
    """Apply Smoluchowski diffusion cap `1/(1/k_tst + 1/k_diff)` for `molecularity >= 2`."""
    k = float(k_tst)
    if (not math.isfinite(k)) or k < 0.0:
        raise ValueError(f"Rate constant must be finite and non-negative, got {k_tst!r}.")
    if int(molecularity) <= 1 or k == 0.0:
        return k
    k_diff = water_diffusion_k_bimol(T_K)
    return float(1.0 / ((1.0 / k) + (1.0 / k_diff)))


def get_atomic_masses_amu(symbols: Sequence[str]) -> np.ndarray:
    """Return standard PySCF atomic masses (amu) for a sequence of element symbols."""
    return np.array([float(pyscf_elements.MASSES[pyscf_elements.charge(s)]) for s in symbols], dtype=float)


def center_of_mass_ang(symbols: Sequence[str], coords_ang: np.ndarray) -> np.ndarray:
    """Compute mass-weighted molecular center of mass in Angstroms."""
    masses = get_atomic_masses_amu(symbols)
    coords = np.asarray(coords_ang, dtype=float)
    return np.average(coords, axis=0, weights=masses)


def com_dipole_debye(
    mf: Any, symbols: Sequence[str], coords_ang: np.ndarray
) -> Tuple[float, List[float]]:
    """Compute origin-independent center-of-mass dipole moment in Debye (safe for charged ions)."""
    com_bohr = center_of_mass_ang(symbols, coords_ang) * ANG_TO_BOHR
    dip_vec = mf.dip_moment(unit="Debye", origin=com_bohr, verbose=0)
    return float(np.linalg.norm(dip_vec)), [round(float(x), 4) for x in dip_vec]


def hess_2d_to_4d(hess: np.ndarray, n_atoms: int) -> np.ndarray:
    """Convert a 2D `(3N, 3N)` Cartesian Hessian into PySCF 4D `(N, N, 3, 3)` layout."""
    arr = np.asarray(hess, dtype=float)
    n = int(n_atoms)
    if arr.ndim == 4 and arr.shape == (n, n, 3, 3):
        return arr.copy()
    if arr.ndim == 2 and arr.shape == (3 * n, 3 * n):
        return arr.reshape(n, 3, n, 3).transpose(0, 2, 1, 3).copy()
    raise ValueError(f"Unexpected Hessian shape {arr.shape} for n_atoms={n}.")


def hess_4d_to_2d(hess_4d: np.ndarray) -> np.ndarray:
    """Convert a PySCF 4D `(N, N, 3, 3)` Hessian into a 2D `(3N, 3N)` matrix."""
    arr = np.asarray(hess_4d, dtype=float)
    if arr.ndim != 4 or arr.shape[0] != arr.shape[1] or arr.shape[2:] != (3, 3):
        raise ValueError(f"Expected 4D Hessian of shape (N, N, 3, 3), got {arr.shape}.")
    n = arr.shape[0]
    return arr.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n).copy()


def filter_positive_real_freqs_au(freq_au_raw: Sequence[Any]) -> Tuple[np.ndarray, int]:
    """Filter strictly positive real frequencies (a.u.) before calling `pyscf.hessian.thermo.thermo()`."""
    raw = np.asarray(freq_au_raw)
    pos = np.array(
        [
            float(np.real(f))
            for f in raw
            if abs(float(np.imag(f))) < 1e-12 and float(np.real(f)) > 0.0
        ],
        dtype=float,
    )
    return pos, int(len(raw) - len(pos))


def verify_reaction_spin_balance(
    r_spins: Sequence[int], ts_spin: int, p_spins: Sequence[int]
) -> Dict[str, Any]:
    """Exact Clebsch-Gordan spin conservation check (`2S = n_unpaired`), with zero `% 2` shortcuts."""
    def _reachable_two_s(spins: Sequence[int]) -> List[int]:
        states = {0}
        for s in spins:
            si = int(s)
            if si < 0:
                raise ValueError(f"Negative spin (2S) encountered: {si}")
            nxt = set()
            for st in states:
                for v in range(abs(st - si), st + si + 1, 2):
                    nxt.add(v)
            states = nxt
        return sorted(states)

    ts_i = int(ts_spin)
    if ts_i < 0:
        raise ValueError(f"Negative TS spin (2S) encountered: {ts_i}")
    r_reach = _reachable_two_s(r_spins)
    p_reach = _reachable_two_s(p_spins)
    all_singlet = (
        all(int(s) == 0 for s in r_spins)
        and ts_i == 0
        and all(int(s) == 0 for s in p_spins)
    )
    spin_ok = (ts_i in r_reach) and (ts_i in p_reach)
    return {
        "spin_ok": bool(spin_ok),
        "all_closed_shell_singlets": bool(all_singlet),
        "reactant_spins_2S": [int(s) for s in r_spins],
        "ts_spin_2S": ts_i,
        "product_spins_2S": [int(s) for s in p_spins],
        "reactant_reachable_2S": r_reach,
        "product_reachable_2S": p_reach,
    }


def choose_primary_tunneling(
    nu_imag_cm1: float, kappa_wigner: float, kappa_eckart: float
) -> Tuple[str, float, bool, Optional[str]]:
    """Aligned Eckart breakdown switch: fallback to Wigner if `|nu*| > 1800 cm^-1` or `kappa_e > 1000`."""
    too_steep = abs(float(nu_imag_cm1)) > ECKART_BREAKDOWN_CM1
    too_large = (not math.isfinite(float(kappa_eckart))) or (float(kappa_eckart) > ECKART_BREAKDOWN_KAPPA)
    if too_steep or too_large:
        reasons = []
        if too_steep:
            reasons.append(f"|nu*|={abs(float(nu_imag_cm1)):.1f} cm^-1 > {ECKART_BREAKDOWN_CM1:.0f}")
        if too_large:
            reasons.append(f"kappa_eckart={float(kappa_eckart):.2e} > {ECKART_BREAKDOWN_KAPPA:.0f}")
        note = "Eckart 1D parabolic breakdown (" + "; ".join(reasons) + "); Wigner used as conservative primary."
        return "Wigner_conservative", float(kappa_wigner), True, note
    return "Eckart_asymmetric_1D", float(kappa_eckart), False, None


def build_pyscf_mol(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    basis: str = OPT_BASIS_NEUTRAL,
    charge: int = 0,
    spin: int = 0,
) -> gto.Mole:
    """Build an unpinned `pyscf.gto.Mole` with `symmetry=False` in Angstroms."""
    coords = np.asarray(coords_ang, dtype=float)
    atom_spec = [(str(sym), tuple(float(x) for x in xyz)) for sym, xyz in zip(symbols, coords)]
    return gto.M(
        atom=atom_spec,
        basis=basis,
        charge=int(charge),
        spin=int(spin),
        unit="Angstrom",
        symmetry=False,
        verbose=0,
    )


def build_df_solvent_mf(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    xc: str = DEFAULT_XC,
    basis: Optional[str] = None,
    charge: int = 0,
    spin: int = 0,
    solvent_model: Optional[str] = DEFAULT_SOLVENT_MODEL,
    eps: float = EPS_WATER_298K,
    conv_tol: float = 1e-9,
    grid_level: int = 2,
    lebedev_order: int = 17,
    max_cycle: int = 140,
    auxbasis: str = DF_AUXBASIS,
    dm0: Optional[np.ndarray] = None,
) -> Any:
    """Build and converge a density-fitted DFT SCF object (`symmetry=False`, explicit `auxbasis`).

    If `basis` is omitted, automatically chooses `def2-SVPD` for anions (`charge < 0`) and
    `def2-SVP` for neutral/cationic species. Supports `IEF-PCM`, `ddCOSMO`, or gas (`None`).
    """
    eff_basis = basis if basis is not None else choose_basis_for_charge(charge)[0]
    mol = build_pyscf_mol(symbols, coords_ang, basis=eff_basis, charge=charge, spin=spin)
    mf = dft.RKS(mol) if int(spin) == 0 else dft.UKS(mol)
    mf = mf.density_fit(auxbasis=auxbasis)
    mf.xc = xc
    mf.conv_tol = float(conv_tol)
    mf.max_cycle = int(max_cycle)
    mf.grids.level = int(grid_level)
    mf.verbose = 0

    if solvent_model is not None:
        sm = solvent_model.upper()
        if sm in ("IEF-PCM", "IEFPCM", "PCM"):
            mf = mf.PCM()
            mf.with_solvent.method = "IEF-PCM"
            mf.with_solvent.eps = float(eps)
            mf.with_solvent.lebedev_order = int(lebedev_order)
            mf.with_solvent.verbose = 0
        elif sm == "DDCOSMO":
            mf = mf.ddCOSMO()
            mf.with_solvent.eps = float(eps)
            mf.with_solvent.lebedev_order = int(lebedev_order)
            mf.with_solvent.verbose = 0
        else:
            raise ValueError(f"Unsupported solvent_model: {solvent_model!r}")

    if dm0 is not None:
        mf.kernel(dm0=dm0)
    else:
        mf.kernel()

    if not mf.converged:
        mf.level_shift = 0.25
        mf.damp = 0.30
        mf.max_cycle = max(int(max_cycle), 220)
        mf.kernel()
        if mf.converged:
            mf.level_shift = 0.0
            mf.damp = 0.0
            mf.kernel(dm0=mf.make_rdm1())

    return mf


def native_pyscf_thermo_summary(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    energy_ha: float,
    hessian_ha_bohr2: np.ndarray,
    basis: str = OPT_BASIS_NEUTRAL,
    charge: int = 0,
    spin: int = 0,
    T_K: float = 298.15,
    P_atm: float = 1.0,
) -> Dict[str, Any]:
    """Run PySCF native harmonic analysis + RRHO thermo safely for both valleys and TS hilltops."""
    mol = build_pyscf_mol(symbols, coords_ang, basis=basis, charge=charge, spin=spin)

    class _MockMF:
        def __init__(self, m: gto.Mole, e: float) -> None:
            self.mol = m
            self.e_tot = float(e)
            self.spin = m.spin

    h_4d = hess_2d_to_4d(hessian_ha_bohr2, len(symbols))
    har = pyscf_thermo.harmonic_analysis(mol, h_4d)
    freq_au_pos, n_filtered = filter_positive_real_freqs_au(har["freq_au"])
    th = pyscf_thermo.thermo(_MockMF(mol, energy_ha), freq_au_pos, float(T_K), float(P_atm) * 101325.0)
    return {
        "G_tot_ha": float(th["G_tot"][0]),
        "H_tot_ha": float(th["H_tot"][0]),
        "ZPE_ha": float(th["ZPE"][0]),
        "n_positive_modes": int(len(freq_au_pos)),
        "n_imag_or_nonpos_filtered": int(n_filtered),
        "sym_number": int(th["sym_number"][0]) if "sym_number" in th else 1,
    }


def formula_counts(symbols: Sequence[str]) -> Dict[str, int]:
    """Return element symbol counts dictionary sorted alphabetically."""
    counts: Dict[str, int] = {}
    for s in symbols:
        sym = str(s).strip()
        counts[sym] = counts.get(sym, 0) + 1
    return dict(sorted(counts.items()))


def formula_str(symbols: Sequence[str], charge: int = 0) -> str:
    """Return standard Hill-system chemical formula string with optional charge suffix."""
    fc = formula_counts(symbols)
    parts: List[str] = []
    if "C" in fc:
        parts.append("C" if fc["C"] == 1 else f"C{fc['C']}")
        if "H" in fc:
            parts.append("H" if fc["H"] == 1 else f"H{fc['H']}")
        for k in sorted(fc.keys()):
            if k not in ("C", "H"):
                parts.append(k if fc[k] == 1 else f"{k}{fc[k]}")
    else:
        for k in sorted(fc.keys()):
            parts.append(k if fc[k] == 1 else f"{k}{fc[k]}")

    q = int(charge)
    if q == 0:
        suffix = ""
    elif q == -1:
        suffix = "-"
    elif q < -1:
        suffix = f"{abs(q)}-"
    elif q == 1:
        suffix = "+"
    else:
        suffix = f"{q}+"

    return "".join(parts) + suffix


def format_xyz(symbols: Sequence[str], coords_ang: np.ndarray, comment: str = "") -> str:
    """Format standard XYZ geometry string for inspection or checkpoint storage."""
    coords = np.asarray(coords_ang, dtype=float)
    lines = [str(len(symbols)), str(comment)]
    for sym, xyz in zip(symbols, coords):
        lines.append(f"{sym:<2s}  {xyz[0]:12.7f}  {xyz[1]:12.7f}  {xyz[2]:12.7f}")
    return "\n".join(lines)

