"""
Unified Cross-Scale Physics & Chemistry Orchestration Bridge for Cosmic Engine.

Connects a single consistent `UniverseState` (cosmological, inflationary, nuclear,
and microphysical parameters) across all 6 physical epochs and engines:
  1. Inflation            -> `src.inflation` (Klein-Gordon + Mukhanov-Sasaki)
  2. Big Bang Nucleosynthesis -> `external/PRyMordial` (thermal decoupling + 12/63-net)
  3. CMB & Growth/BG      -> `src.cosmology` + `src.growth` (fast) & `camb` (exact Boltzmann)
  4. Dark Matter Halos    -> `colossus` (Press-Schechter / Tinker08 / halo collapse)
  5. Stellar Nuclear      -> `pynucastro` (JINA ReacLib 3-alpha Hoyle & C12(a,g)O16)
  6. Quantum Chemistry    -> `ase` + `pyscf` (RHF/DFT ab initio H2O + constant scaling)

Designed for Phase 7 (BBN & First Three Minutes) and Phase 8 (Counterfactual Universes
& Habitability) with strict global-state isolation and unit-conversion safety.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import importlib
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.special import erfc, zeta

from src.cosmology import E_flat_general, cmb_early_observables_exact
from src.growth import compute_uncoupled_growth
from src.inflation import solve_inflation_observables

# =============================================================================
# Standard Model / Planck 2018 / PDG Baseline Constants
# =============================================================================

SM_H0 = 67.36
SM_OMBH2 = 0.02237
SM_OMCH2 = 0.1200
SM_SUM_MNU_EV = 0.06
SM_TAU_REIO = 0.0544
SM_LOGA = 3.0448
SM_NS = 0.9649
SM_T_CMB_K = 2.7255
SM_NEFF_BASE = 3.0444

SM_TAU_N_S = 878.4
SM_ALPHA_EM = 1.0 / 137.035999084
SM_M_E_MEV = 0.51099895
SM_M_N_MEV = 939.56542052
SM_M_P_MEV = 938.27208816
SM_GN_MEV2 = 6.70883e-45  # 6.70883 * 1e-39 * 1e-6 MeV^-2 (PRyM_init.py)

HA_TO_EV = 27.211386245988
KB_MEV_PER_K = 8.617333262e-11

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PRYM_ROOT = REPO_ROOT / "external" / "PRyMordial"

# Module-level lazy caches for expensive static data loads (read-only)
_REACLIB_CO_CACHE: dict[str, Any] = {}
_CHEM_CACHE: dict[tuple[str, str, bool], dict[str, float]] = {}
_COLOSSUS_COUNTER = 0


# =============================================================================
# Unified Universe State
# =============================================================================

@dataclass
class UniverseState:
    """Single consistent parameter vector across cosmology, nuclear, and atomic scales."""

    name: str = "Planck18"

    # Inflation
    inflation_model: str = "Starobinsky_R2"
    inflation_params: tuple[float, ...] = ()
    n_star: float = 55.0
    logA: float = SM_LOGA
    n_s: float | None = None
    alpha_s: float = 0.0

    # Cosmology & Dark Energy
    H0: float = SM_H0
    ombh2: float = SM_OMBH2
    omch2: float = SM_OMCH2
    sum_mnu_ev: float = SM_SUM_MNU_EV
    tau_reio: float = SM_TAU_REIO
    w0: float = -1.0
    wa: float = 0.0
    t_cmb_k: float = SM_T_CMB_K
    delta_neff: float = 0.0

    # Nuclear & Microphysics
    tau_n_s: float = SM_TAU_N_S
    alpha_em: float = SM_ALPHA_EM
    m_e_mev: float = SM_M_E_MEV
    m_n_mev: float = SM_M_N_MEV
    m_p_mev: float = SM_M_P_MEV
    g_newton_ratio: float = 1.0
    hoyle_energy_shift_mev: float = 0.0

    # Cross-Domain Varying-Constant Coupling (Phase 9)
    zeta_alpha: float = 0.0
    gut_R_mu: float = 0.0
    de_coupling_model: str = "none"

    @property
    def h(self) -> float:
        return self.H0 / 100.0

    @property
    def n_eff(self) -> float:
        return SM_NEFF_BASE + self.delta_neff

    @property
    def omnu_h2(self) -> float:
        return self.sum_mnu_ev / 93.14 if self.sum_mnu_ev > 0.0 else 0.0

    @property
    def omm_h2(self) -> float:
        return self.ombh2 + self.omch2 + self.omnu_h2

    @property
    def omega_m(self) -> float:
        return self.omm_h2 / (self.h ** 2)

    @property
    def omega_b(self) -> float:
        return self.ombh2 / (self.h ** 2)

    @property
    def omega_c(self) -> float:
        return self.omch2 / (self.h ** 2)

    @property
    def omega_r_h2(self) -> float:
        return 2.469e-5 * ((self.t_cmb_k / 2.7255) ** 4) * (1.0 + 0.22710731766 * self.n_eff)

    @property
    def omega_r(self) -> float:
        return self.omega_r_h2 / (self.h ** 2)

    @property
    def omega_de(self) -> float:
        return 1.0 - self.omega_m - self.omega_r

    @property
    def A_s(self) -> float:
        return 1.0e-10 * float(np.exp(self.logA))

    @property
    def effective_ns(self) -> float:
        return SM_NS if self.n_s is None else float(self.n_s)

    @property
    def eta10_approx(self) -> float:
        return 273.9 * self.ombh2 * ((2.7255 / self.t_cmb_k) ** 3)

    @classmethod
    def planck18(cls) -> UniverseState:
        return cls()

    @classmethod
    def desi_dr2_w0wa(cls) -> UniverseState:
        return cls(
            name="DESI_DR2_w0wa",
            H0=SM_H0,
            ombh2=SM_OMBH2,
            omch2=SM_OMCH2,
            w0=-0.84,
            wa=-0.64,
        )

    @classmethod
    def counterfactual(cls, name: str = "Counterfactual", **overrides: Any) -> UniverseState:
        return replace(cls.planck18(), name=name, **overrides)


# =============================================================================
# Stage Result Dataclasses
# =============================================================================

@dataclass
class InflationStageResult:
    model_name: str
    is_valid: bool
    n_star: float
    n_s: float
    r_005: float
    alpha_s: float
    v_star_quarter_gev: float
    h_star_gev: float
    delta_phi_mpl: float
    runtime_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BBNStageResult:
    n_eff: float
    omega_nu_rel_h2: float
    yp_cmb: float
    yp_bbn: float
    d_over_h: float
    he3_over_h: float
    li7_over_h: float
    eta10: float
    smallnet: bool
    recomputed_weak_rates: bool
    runtime_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CMBBackgroundStageResult:
    theta_100_fast: float
    r_drag_fast: float
    R_shift_fast: float
    l_A_fast: float
    sigma8_fast: float
    S8_fast: float
    used_camb: bool
    r_drag_camb: float | None
    z_star_camb: float | None
    theta_100_camb: float | None
    sigma8_camb: float | None
    S8_camb: float | None
    r_drag_rel_diff_pct: float | None
    sigma8_rel_diff_pct: float | None
    runtime_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class HaloStageResult:
    halo_model: str
    halo_mass_msun_h: float
    r_lagrangian_mpc_h: float
    age_gyr: float
    redshifts: tuple[float, ...]
    sigma_m: dict[float, float]
    dn_dlnm: dict[float, float]
    f_coll_ps: dict[float, float]
    runtime_s: float

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["redshifts"] = list(self.redshifts)
        d["sigma_m"] = {str(k): v for k, v in self.sigma_m.items()}
        d["dn_dlnm"] = {str(k): v for k, v in self.dn_dlnm.items()}
        d["f_coll_ps"] = {str(k): v for k, v in self.f_coll_ps.items()}
        return d


@dataclass
class StellarNuclearStageResult:
    temp_k: float
    binding_he4_mev_per_nucleon: float
    binding_c12_mev_per_nucleon: float
    binding_o16_mev_per_nucleon: float
    rate_3alpha_sm: float
    rate_3alpha_effective: float
    hoyle_boltzmann_factor: float
    rate_c12_ag: float
    ratio_3alpha_to_c12ag: float
    runtime_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ChemistryStageResult:
    method: str
    basis: str
    use_x2c: bool
    h2o_e_tot_ha: float
    h2o_dipole_debye_sm: float
    h2o_atomization_ev_sm: float
    oh_bond_angstrom_sm: float
    hartree_scale: float
    bohr_scale: float
    dipole_scale: float
    h2o_atomization_ev_scaled: float
    oh_bond_angstrom_scaled: float
    h2o_dipole_debye_scaled: float
    bo_ratio_me_over_mp: float
    z_alpha_oxygen: float
    runtime_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class UniverseReport:
    state: UniverseState
    inflation: InflationStageResult | None = None
    bbn: BBNStageResult | None = None
    cmb: CMBBackgroundStageResult | None = None
    halos: HaloStageResult | None = None
    stellar: StellarNuclearStageResult | None = None
    chemistry: ChemistryStageResult | None = None
    total_runtime_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": asdict(self.state),
            "derived": {
                "h": self.state.h,
                "omega_m": self.state.omega_m,
                "omega_b": self.state.omega_b,
                "omega_c": self.state.omega_c,
                "omega_r": self.state.omega_r,
                "omega_de": self.state.omega_de,
                "n_eff": self.state.n_eff,
                "A_s": self.state.A_s,
                "effective_ns": self.state.effective_ns,
            },
            "inflation": self.inflation.to_dict() if self.inflation else None,
            "bbn": self.bbn.to_dict() if self.bbn else None,
            "cmb": self.cmb.to_dict() if self.cmb else None,
            "halos": self.halos.to_dict() if self.halos else None,
            "stellar": self.stellar.to_dict() if self.stellar else None,
            "chemistry": self.chemistry.to_dict() if self.chemistry else None,
            "total_runtime_s": self.total_runtime_s,
        }

    def summary_table(self) -> str:
        s = self.state
        lines = [
            f"=== Cosmic Engine UniverseReport: {s.name} ===",
            (
                f"Cosmology : H0={s.H0:.2f}, Om={s.omega_m:.4f} "
                f"(ombh2={s.ombh2:.5f}, omch2={s.omch2:.4f}), "
                f"w0={s.w0:.3f}, wa={s.wa:.3f}, Neff={s.n_eff:.4f}"
            ),
        ]
        if self.inflation is not None:
            inf = self.inflation
            lines.append(
                f"[1] Inflation  ({inf.model_name}): valid={inf.is_valid}, "
                f"n_s={inf.n_s:.5f}, r_005={inf.r_005:.5f}, alpha_s={inf.alpha_s:.2e} "
                f"({inf.runtime_s:.2f}s)"
            )
        if self.bbn is not None:
            b = self.bbn
            lines.append(
                f"[2] BBN        (PRyMordial): eta10={b.eta10:.3f}, Neff={b.n_eff:.4f}, "
                f"Yp_BBN={b.yp_bbn:.5f}, D/H={b.d_over_h:.4e}, Li7/H={b.li7_over_h:.3e} "
                f"({b.runtime_s:.2f}s)"
            )
        if self.cmb is not None:
            c = self.cmb
            camb_str = (
                f" | CAMB: r_d={c.r_drag_camb:.3f} Mpc ({c.r_drag_rel_diff_pct:+.3f}%), "
                f"sigma8={c.sigma8_camb:.4f} ({c.sigma8_rel_diff_pct:+.3f}%), z*={c.z_star_camb:.2f}"
                if c.used_camb and c.r_drag_camb is not None
                else ""
            )
            lines.append(
                f"[3] CMB & LSS  (Fast+CAMB): fast r_d={c.r_drag_fast:.3f} Mpc, "
                f"sigma8={c.sigma8_fast:.4f}, S8={c.S8_fast:.4f}{camb_str} ({c.runtime_s:.2f}s)"
            )
        if self.halos is not None:
            h_res = self.halos
            z0 = 0.0 if 0.0 in h_res.redshifts else h_res.redshifts[0]
            lines.append(
                f"[4] Halos      (Colossus {h_res.halo_model}): M={h_res.halo_mass_msun_h:.1e} Msun/h, "
                f"age={h_res.age_gyr:.2f} Gyr, z={z0:g} sigma={h_res.sigma_m[z0]:.3f}, "
                f"dn/dlnM={h_res.dn_dlnm[z0]:.3e}, f_coll={h_res.f_coll_ps[z0]:.3f} "
                f"({h_res.runtime_s:.2f}s)"
            )
        if self.stellar is not None:
            st = self.stellar
            lines.append(
                f"[5] Stellar    (pynucastro T={st.temp_k:.1e}K): "
                f"3alpha={st.rate_3alpha_effective:.3e}, C12(a,g)={st.rate_c12_ag:.3e}, "
                f"ratio={st.ratio_3alpha_to_c12ag:.3e} ({st.runtime_s:.2f}s)"
            )
        if self.chemistry is not None:
            ch = self.chemistry
            lines.append(
                f"[6] Chemistry  (PySCF {ch.method.upper()}/{ch.basis}): "
                f"E_H2O={ch.h2o_e_tot_ha:.5f} Ha, D_0={ch.h2o_atomization_ev_scaled:.3f} eV, "
                f"r_OH={ch.oh_bond_angstrom_scaled:.4f} A, mu={ch.h2o_dipole_debye_scaled:.3f} D, "
                f"Z*alpha={ch.z_alpha_oxygen:.4f} ({ch.runtime_s:.2f}s)"
            )
        lines.append(f"Total bridge runtime: {self.total_runtime_s:.2f}s")
        return "\n".join(lines)


# =============================================================================
# Stage 1: Inflation Adapter (src.inflation)
# =============================================================================

def run_inflation(state: UniverseState) -> InflationStageResult:
    t0 = time.perf_counter()
    obs = solve_inflation_observables(
        state.inflation_model,
        list(state.inflation_params),
        n_star=state.n_star,
    )
    return InflationStageResult(
        model_name=obs.model_name,
        is_valid=obs.is_valid,
        n_star=obs.n_star,
        n_s=obs.n_s,
        r_005=obs.r_005,
        alpha_s=obs.alpha_s,
        v_star_quarter_gev=obs.v_star_quarter_gev,
        h_star_gev=obs.h_star_gev,
        delta_phi_mpl=obs.delta_phi_mpl,
        runtime_s=time.perf_counter() - t0,
    )


# =============================================================================
# Stage 2: Big Bang Nucleosynthesis Adapter (external/PRyMordial)
# =============================================================================

_PRYM_SM_WEAK_FILES = (
    "nTOp_frwrd_HT.txt",
    "nTOp_bkwrd_HT.txt",
    "nTOp_frwrd_MT.txt",
    "nTOp_bkwrd_MT.txt",
    "nTOp_frwrd_LT.txt",
    "nTOp_bkwrd_LT.txt",
)


def run_bbn(
    state: UniverseState,
    smallnet: bool = True,
    nuclear_rates: str = "primat",
    recompute_weak_rates: bool = False,
    prym_root: Path | None = None,
) -> BBNStageResult:
    """
    Execute PRyMordial Big Bang Nucleosynthesis safely from any working directory,
    synchronizing all derived PRyM_init globals (including eta0b, sW2, Mpl, rhocOverh2,
    nuclear rate compilation 'primat'/'nacreii', and Numba JIT reload when m_e changes)
    and restoring original globals in `finally`.
    """
    t0 = time.perf_counter()
    rate_choice = nuclear_rates.lower()
    if rate_choice not in ("primat", "nacreii"):
        raise ValueError(f"Unsupported nuclear_rates={nuclear_rates!r}; expected 'primat' or 'nacreii'")

    root = Path(prym_root) if prym_root is not None else DEFAULT_PRYM_ROOT
    if not (root / "PRyM" / "PRyM_main.py").exists():
        raise FileNotFoundError(
            f"PRyMordial not found at {root}. Run `bash scripts/setup_physics_stack.sh` first."
        )

    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    ntop_dir = root / "PRyMrates" / "nTOp"
    sm_cache_complete = all((ntop_dir / fname).is_file() for fname in _PRYM_SM_WEAK_FILES)

    is_sm_weak = (
        abs(state.alpha_em - SM_ALPHA_EM) < 1e-12
        and abs(state.m_e_mev - SM_M_E_MEV) < 1e-9
        and abs(state.m_n_mev - SM_M_N_MEV) < 1e-9
        and abs(state.m_p_mev - SM_M_P_MEV) < 1e-9
        and abs(state.delta_neff) < 1e-9
        and abs(state.t_cmb_k - SM_T_CMB_K) < 1e-9
        and abs(state.g_newton_ratio - 1.0) < 1e-9
    )

    if is_sm_weak and sm_cache_complete and not recompute_weak_rates:
        compute_weak = False
        save_weak = False
    elif is_sm_weak:
        compute_weak = True
        save_weak = True
    else:
        # Never overwrite the Standard Model weak-rate disk cache during counterfactual runs
        compute_weak = True
        save_weak = False

    me_changed = abs(state.m_e_mev - SM_M_E_MEV) > 1e-9

    orig_cwd = os.getcwd()
    os.chdir(root)
    saved_attrs: dict[str, Any] = {}
    PRyMini = None
    swapped_nuclear_rates = False

    try:
        import PRyM.PRyM_init as PRyMini  # type: ignore

        snapshot_keys = (
            "verbose_flag",
            "numba_flag",
            "aTid_flag",
            "compute_bckg_flag",
            "save_bckg_flag",
            "compute_nTOp_flag",
            "save_nTOp_flag",
            "tau_n_flag",
            "smallnet_flag",
            "nacreii_flag",
            "T0CMB",
            "s0CMB",
            "n0CMB",
            "GN",
            "Mpl",
            "rhocOverh2",
            "Omegabh2",
            "Omegabh2_to_eta0b",
            "eta0b",
            "DeltaNeff",
            "tau_n",
            "alphaem",
            "sW2",
            "geL",
            "geR",
            "gmuL",
            "gmuR",
            "me",
            "mn",
            "mp",
        )
        saved_attrs = {k: getattr(PRyMini, k) for k in snapshot_keys}

        # Apply clean settings
        PRyMini.verbose_flag = False
        PRyMini.aTid_flag = True
        PRyMini.compute_bckg_flag = True
        PRyMini.save_bckg_flag = False
        PRyMini.compute_nTOp_flag = compute_weak
        PRyMini.save_nTOp_flag = save_weak
        masses_changed = (
            abs(state.m_n_mev - SM_M_N_MEV) > 1e-9
            or abs(state.m_p_mev - SM_M_P_MEV) > 1e-9
            or abs(state.m_e_mev - SM_M_E_MEV) > 1e-9
        )
        PRyMini.tau_n_flag = not masses_changed
        PRyMini.smallnet_flag = bool(smallnet)

        want_nacreii = rate_choice == "nacreii"
        if bool(PRyMini.nacreii_flag) != want_nacreii:
            PRyMini.nacreii_flag = want_nacreii
            PRyMini.ReloadKeyRates()
            swapped_nuclear_rates = True

        # Synchronize microphysical & electroweak constants
        PRyMini.alphaem = float(state.alpha_em)
        sW2 = 0.5 * (1.0 - math.sqrt(1.0 - 2.0 * math.sqrt(2.0) * math.pi * PRyMini.alphaem / (PRyMini.GF * (PRyMini.mZ ** 2))))
        PRyMini.sW2 = sW2
        PRyMini.geL = 0.5 + sW2
        PRyMini.geR = sW2
        PRyMini.gmuL = -0.5 + sW2
        PRyMini.gmuR = sW2

        PRyMini.me = float(state.m_e_mev)
        PRyMini.mn = float(state.m_n_mev)
        PRyMini.mp = float(state.m_p_mev)
        PRyMini.tau_n = float(state.tau_n_s) * PRyMini.second
        PRyMini.DeltaNeff = float(state.delta_neff)

        # Synchronize CMB photon temperature, Newton G, and baryon-to-photon ratio eta0b
        PRyMini.T0CMB = float(state.t_cmb_k) * PRyMini.Kelvin
        t_cmb_mev = PRyMini.T0CMB / PRyMini.MeV_to_Kelvin
        PRyMini.s0CMB = PRyMini.s0bar * (t_cmb_mev ** 3)
        PRyMini.n0CMB = (2.0 * float(zeta(3)) / (math.pi ** 2)) * (t_cmb_mev ** 3)

        PRyMini.GN = SM_GN_MEV2 * float(state.g_newton_ratio)
        PRyMini.Mpl = 1.0 / math.sqrt(PRyMini.GN)
        PRyMini.rhocOverh2 = 3.0 / (8.0 * math.pi * PRyMini.GN) * (PRyMini.HubbleOverh ** 2)

        PRyMini.Omegabh2 = float(state.ombh2)
        PRyMini.Omegabh2_to_eta0b = (PRyMini.rhocOverh2 / PRyMini.n0CMB) / (PRyMini.ma / PRyMini.maOvermB)
        PRyMini.eta0b = PRyMini.Omegabh2_to_eta0b * PRyMini.Omegabh2

        # PRyM_thermo.py bakes PRyMini.me into @njit functions when numba_flag=True.
        # Disable numba and reload PRyM_thermo whenever m_e changes from Standard Model.
        if me_changed:
            PRyMini.numba_flag = False
            if "PRyM.PRyM_thermo" in sys.modules:
                importlib.reload(sys.modules["PRyM.PRyM_thermo"])

        import PRyM.PRyM_main as PRyMmain  # type: ignore

        run = PRyMmain.PRyMclass()
        eta10 = float(PRyMini.eta0b * 1e10)
        return BBNStageResult(
            n_eff=float(run.Neff()),
            omega_nu_rel_h2=float(run.Omeganurel()),
            yp_cmb=float(run.YPCMB()),
            yp_bbn=float(run.YPBBN()),
            d_over_h=float(run.DoH()),
            he3_over_h=float(run.He3oH()),
            li7_over_h=float(run.Li7oH()),
            eta10=eta10,
            smallnet=bool(smallnet),
            recomputed_weak_rates=compute_weak,
            runtime_s=time.perf_counter() - t0,
        )
    finally:
        if PRyMini is not None and saved_attrs:
            for k, v in saved_attrs.items():
                setattr(PRyMini, k, v)
            if swapped_nuclear_rates:
                PRyMini.ReloadKeyRates()
            if me_changed and "PRyM.PRyM_thermo" in sys.modules:
                importlib.reload(sys.modules["PRyM.PRyM_thermo"])
        os.chdir(orig_cwd)


# =============================================================================
# Stage 3: CMB & Linear Structure Growth Adapter (src.cosmology/growth + CAMB)
# =============================================================================

def run_cmb_and_background(
    state: UniverseState,
    n_s_override: float | None = None,
    alpha_s_override: float | None = None,
    yhe_override: float | None = None,
    use_camb: bool = True,
    lmax: int = 2000,
) -> CMBBackgroundStageResult:
    """
    Evaluate CMB acoustic scales and linear structure growth (sigma8, S8).

    Note: fast native `cmb_early_observables_exact` assumes SM (N_eff=3.044, T_CMB=2.7255 K),
    whereas `use_camb=True` tracks full variations in (delta_neff, t_cmb_k, YHe, w0, wa).
    """
    t0 = time.perf_counter()
    ns_use = state.effective_ns if n_s_override is None else float(n_s_override)
    as_run = state.alpha_s if alpha_s_override is None else float(alpha_s_override)

    # Fast native Cosmic Engine solvers (used inside MCMC/IS loops)
    theta_100_fast, r_drag_fast, R_fast, l_A_fast = cmb_early_observables_exact(
        state.ombh2,
        state.omch2,
        state.h,
        w0=state.w0,
        wa=state.wa,
        sum_mnu=state.sum_mnu_ev,
        code="camb",
    )
    ez_fn = lambda z: E_flat_general(z, state.omega_m, w0=state.w0, wa=state.wa, omega_r=state.omega_r)
    gh = compute_uncoupled_growth(
        state.omega_m,
        state.h,
        state.ombh2,
        ez_fn,
        logA=state.logA,
        n_s=ns_use,
        alpha_s=as_run,
        poisson_norm=True,
    )

    r_drag_camb = None
    z_star_camb = None
    theta_100_camb = None
    sigma8_camb = None
    S8_camb = None
    r_drag_rel_diff_pct = None
    sigma8_rel_diff_pct = None

    if use_camb:
        import camb  # type: ignore

        camb_kwargs: dict[str, Any] = {
            "H0": state.H0,
            "ombh2": state.ombh2,
            "omch2": state.omch2,
            "mnu": state.sum_mnu_ev,
            "omk": 0.0,
            "tau": state.tau_reio,
            "As": state.A_s,
            "ns": ns_use,
            "nrun": as_run,
            "TCMB": state.t_cmb_k,
            "nnu": state.n_eff,
            "lmax": int(lmax),
        }
        if yhe_override is not None:
            camb_kwargs["YHe"] = float(yhe_override)

        pars = camb.set_params(**camb_kwargs)
        if abs(state.w0 + 1.0) > 1e-9 or abs(state.wa) > 1e-9:
            # PPF is required to safely cross the w = -1 phantom divide
            pars.set_dark_energy(w=state.w0, wa=state.wa, dark_energy_model="ppf")
        pars.set_matter_power(redshifts=[0.0], kmax=2.0)

        results = camb.get_results(pars)
        derived = results.get_derived_params()
        r_drag_camb = float(derived["rdrag"])
        z_star_camb = float(derived["zstar"])
        theta_100_camb = float(derived["thetastar"])
        sigma8_camb = float(results.get_sigma8_0())
        S8_camb = float(sigma8_camb * math.sqrt(max(state.omega_m, 0.0) / 0.3))

        r_drag_rel_diff_pct = 100.0 * (r_drag_fast - r_drag_camb) / r_drag_camb
        sigma8_rel_diff_pct = 100.0 * (gh.sigma8_0 - sigma8_camb) / sigma8_camb

    return CMBBackgroundStageResult(
        theta_100_fast=float(theta_100_fast),
        r_drag_fast=float(r_drag_fast),
        R_shift_fast=float(R_fast),
        l_A_fast=float(l_A_fast),
        sigma8_fast=float(gh.sigma8_0),
        S8_fast=float(gh.S8),
        used_camb=bool(use_camb),
        r_drag_camb=r_drag_camb,
        z_star_camb=z_star_camb,
        theta_100_camb=theta_100_camb,
        sigma8_camb=sigma8_camb,
        S8_camb=S8_camb,
        r_drag_rel_diff_pct=r_drag_rel_diff_pct,
        sigma8_rel_diff_pct=sigma8_rel_diff_pct,
        runtime_s=time.perf_counter() - t0,
    )


# =============================================================================
# Stage 4: Dark Matter Halos & Structure Collapse Adapter (Colossus)
# =============================================================================

def run_halos(
    state: UniverseState,
    sigma8_override: float | None = None,
    n_s_override: float | None = None,
    redshifts: tuple[float, ...] = (0.0, 1.0, 2.0),
    halo_mass_msun_h: float = 1.0e12,
    model: str = "tinker08",
) -> HaloStageResult:
    global _COLOSSUS_COUNTER
    t0 = time.perf_counter()

    from colossus.cosmology import cosmology as col_cosmo  # type: ignore
    from colossus.lss import mass_function, peaks  # type: ignore

    ns_use = state.effective_ns if n_s_override is None else float(n_s_override)
    if sigma8_override is not None:
        sigma8_use = float(sigma8_override)
    else:
        ez_fn = lambda z: E_flat_general(z, state.omega_m, w0=state.w0, wa=state.wa, omega_r=state.omega_r)
        sigma8_use = float(
            compute_uncoupled_growth(
                state.omega_m,
                state.h,
                state.ombh2,
                ez_fn,
                logA=state.logA,
                n_s=ns_use,
                alpha_s=state.alpha_s,
                poisson_norm=True,
            ).sigma8_0
        )

    params: dict[str, Any] = {
        "flat": True,
        "H0": state.H0,
        "Om0": state.omega_m,
        "Ob0": state.omega_b,
        "sigma8": sigma8_use,
        "ns": ns_use,
        "relspecies": True,
        "Tcmb0": state.t_cmb_k,
        "Neff": state.n_eff,
    }
    if abs(state.w0 + 1.0) <= 1e-9 and abs(state.wa) <= 1e-9:
        params["de_model"] = "lambda"
    else:
        params["de_model"] = "w0wa"
        params["w0"] = state.w0
        params["wa"] = state.wa

    _COLOSSUS_COUNTER += 1
    cosmo_name = f"bridge_{_COLOSSUS_COUNTER}"
    cosmo = col_cosmo.setCosmology(
        cosmo_name,
        params=params,
        persistence="",
        print_info=False,
        print_warnings=False,
    )
    # Prevent unbounded memory accumulation in Colossus global registry across sweeps
    for old_name in list(col_cosmo.cosmologies.keys()):
        if old_name.startswith("bridge_") and old_name != cosmo_name:
            del col_cosmo.cosmologies[old_name]

    r_lag = float(peaks.lagrangianR(halo_mass_msun_h))
    age_gyr = float(cosmo.age(0.0))

    sigma_m: dict[float, float] = {}
    dn_dlnm: dict[float, float] = {}
    f_coll_ps: dict[float, float] = {}
    for z in redshifts:
        zf = float(z)
        sig = float(cosmo.sigma(r_lag, zf))
        dndlnm = float(mass_function.massFunction(halo_mass_msun_h, zf, mdef="200m", model=model, q_out="dndlnM"))
        f_ps = float(erfc(1.686 / (math.sqrt(2.0) * max(sig, 1e-12))))
        sigma_m[zf] = sig
        dn_dlnm[zf] = dndlnm
        f_coll_ps[zf] = f_ps

    return HaloStageResult(
        halo_model=model,
        halo_mass_msun_h=float(halo_mass_msun_h),
        r_lagrangian_mpc_h=r_lag,
        age_gyr=age_gyr,
        redshifts=tuple(float(z) for z in redshifts),
        sigma_m=sigma_m,
        dn_dlnm=dn_dlnm,
        f_coll_ps=f_coll_ps,
        runtime_s=time.perf_counter() - t0,
    )


# =============================================================================
# Stage 5: Stellar Nuclear Forging Adapter (pynucastro)
# =============================================================================

def _get_reaclib_co() -> dict[str, Any]:
    if _REACLIB_CO_CACHE:
        return _REACLIB_CO_CACHE
    import pynucastro as pyna  # type: ignore

    rl = pyna.ReacLibLibrary()
    sub = rl.linking_nuclei(["he4", "c12", "o16"])
    rates_by_fname = {r.fname: r for r in sub.get_rates()}
    _REACLIB_CO_CACHE["pyna"] = pyna
    _REACLIB_CO_CACHE["rates"] = rates_by_fname
    _REACLIB_CO_CACHE["nuc"] = {
        "he4": pyna.Nucleus("he4"),
        "c12": pyna.Nucleus("c12"),
        "o16": pyna.Nucleus("o16"),
    }
    return _REACLIB_CO_CACHE


def run_stellar_nuclear(state: UniverseState, temp_k: float = 1.5e8) -> StellarNuclearStageResult:
    t0 = time.perf_counter()
    cache = _get_reaclib_co()
    rates = cache["rates"]
    nuc = cache["nuc"]

    r_3alpha = rates["He4_He4_He4_to_C12_reaclib"]
    r_c12ag = rates["C12_He4_to_O16_reaclib"]

    rate_3alpha_sm = float(r_3alpha.eval(temp_k))
    rate_c12_ag = float(r_c12ag.eval(temp_k))

    # Resonant Hoyle-state sensitivity: rate_3alpha ~ exp(-Delta E_R / (k_B T))
    exponent = -float(state.hoyle_energy_shift_mev) / (KB_MEV_PER_K * float(temp_k))
    hoyle_boltzmann = float(math.exp(max(min(exponent, 700.0), -700.0)))
    rate_3alpha_eff = rate_3alpha_sm * hoyle_boltzmann

    return StellarNuclearStageResult(
        temp_k=float(temp_k),
        binding_he4_mev_per_nucleon=float(nuc["he4"].nucbind),
        binding_c12_mev_per_nucleon=float(nuc["c12"].nucbind),
        binding_o16_mev_per_nucleon=float(nuc["o16"].nucbind),
        rate_3alpha_sm=rate_3alpha_sm,
        rate_3alpha_effective=rate_3alpha_eff,
        hoyle_boltzmann_factor=hoyle_boltzmann,
        rate_c12_ag=rate_c12_ag,
        ratio_3alpha_to_c12ag=rate_3alpha_eff / max(rate_c12_ag, 1e-300),
        runtime_s=time.perf_counter() - t0,
    )


# =============================================================================
# Stage 6: Ab Initio Quantum Chemistry Adapter (ASE + PySCF)
# =============================================================================

def _compute_sm_h2o_baseline(method: str, basis: str, use_x2c: bool) -> dict[str, float]:
    key = (method.lower(), basis.lower(), bool(use_x2c))
    if key in _CHEM_CACHE:
        return _CHEM_CACHE[key]

    from ase.build import molecule  # type: ignore
    from pyscf import dft, gto, scf  # type: ignore

    h2o = molecule("H2O")
    syms = h2o.get_chemical_symbols()
    pos = h2o.get_positions()
    atom_str = "; ".join(f"{s} {x:.6f} {y:.6f} {z:.6f}" for s, (x, y, z) in zip(syms, pos))
    # O is index 0, H are indices 1 and 2 in ASE H2O
    oh_bond_ang = float(np.linalg.norm(pos[1] - pos[0]))

    mol_h2o = gto.M(atom=atom_str, basis=basis, verbose=0)
    mol_h = gto.M(atom="H 0 0 0", basis=basis, spin=1, verbose=0)
    mol_o = gto.M(atom="O 0 0 0", basis=basis, spin=2, verbose=0)

    def _solve(mol: Any, open_shell: bool) -> Any:
        if method.lower() == "rhf":
            mf = scf.UHF(mol) if open_shell else scf.RHF(mol)
        elif method.lower() == "b3lyp":
            mf = dft.UKS(mol) if open_shell else dft.RKS(mol)
            mf.xc = "b3lyp"
        else:
            raise ValueError(f"Unsupported quantum chemistry method: {method!r} (expected 'rhf' or 'b3lyp')")
        if use_x2c:
            mf = mf.x2c()
        mf.kernel()
        return mf

    mf_h2o = _solve(mol_h2o, open_shell=False)
    mf_h = _solve(mol_h, open_shell=True)
    mf_o = _solve(mol_o, open_shell=True)

    dip = mf_h2o.dip_moment(verbose=0)
    dip_debye = float(np.linalg.norm(dip))
    atomization_ev = (2.0 * float(mf_h.e_tot) + float(mf_o.e_tot) - float(mf_h2o.e_tot)) * HA_TO_EV

    res = {
        "h2o_e_tot_ha": float(mf_h2o.e_tot),
        "h2o_dipole_debye": dip_debye,
        "h2o_atomization_ev": float(atomization_ev),
        "oh_bond_angstrom": oh_bond_ang,
    }
    _CHEM_CACHE[key] = res
    return res


def run_chemistry(
    state: UniverseState,
    method: str = "rhf",
    basis: str = "6-31g",
    use_x2c: bool = False,
) -> ChemistryStageResult:
    t0 = time.perf_counter()
    base = _compute_sm_h2o_baseline(method=method, basis=basis, use_x2c=use_x2c)

    alpha_ratio = state.alpha_em / SM_ALPHA_EM
    me_ratio = state.m_e_mev / SM_M_E_MEV

    hartree_scale = (alpha_ratio ** 2) * me_ratio
    bohr_scale = 1.0 / (alpha_ratio * me_ratio)
    dipole_scale = (alpha_ratio ** -0.5) / me_ratio

    return ChemistryStageResult(
        method=method.lower(),
        basis=basis,
        use_x2c=bool(use_x2c),
        h2o_e_tot_ha=base["h2o_e_tot_ha"],
        h2o_dipole_debye_sm=base["h2o_dipole_debye"],
        h2o_atomization_ev_sm=base["h2o_atomization_ev"],
        oh_bond_angstrom_sm=base["oh_bond_angstrom"],
        hartree_scale=float(hartree_scale),
        bohr_scale=float(bohr_scale),
        dipole_scale=float(dipole_scale),
        h2o_atomization_ev_scaled=base["h2o_atomization_ev"] * hartree_scale,
        oh_bond_angstrom_scaled=base["oh_bond_angstrom"] * bohr_scale,
        h2o_dipole_debye_scaled=base["h2o_dipole_debye"] * dipole_scale,
        bo_ratio_me_over_mp=float(state.m_e_mev / state.m_p_mev),
        z_alpha_oxygen=float(8.0 * state.alpha_em),
        runtime_s=time.perf_counter() - t0,
    )


# =============================================================================
# Unified End-to-End Orchestrator
# =============================================================================

def evaluate_universe(
    state: UniverseState,
    stages: tuple[str, ...] = ("inflation", "bbn", "cmb", "halos", "stellar", "chemistry"),
    propagate_inflation_ns: bool = False,
    smallnet_bbn: bool = True,
    use_camb: bool = True,
    chem_method: str = "rhf",
) -> UniverseReport:
    """
    Evaluate a single UniverseState sequentially across any subset of the 6 physical
    epochs, chaining physical outputs cleanly downstream (BBN Y_p -> CAMB YHe;
    CAMB sigma8 -> Colossus halos; optional inflation (n_s, alpha_s) -> CMB & halos).
    """
    t0 = time.perf_counter()
    stage_set = set(stages)

    inf_res = run_inflation(state) if "inflation" in stage_set else None
    bbn_res = run_bbn(state, smallnet=smallnet_bbn) if "bbn" in stage_set else None

    ns_chain = state.n_s
    as_chain = state.alpha_s
    if propagate_inflation_ns and state.n_s is None and inf_res is not None and inf_res.is_valid:
        ns_chain = inf_res.n_s
        as_chain = inf_res.alpha_s

    yhe_chain = bbn_res.yp_cmb if bbn_res is not None else None

    cmb_res = (
        run_cmb_and_background(
            state,
            n_s_override=ns_chain,
            alpha_s_override=as_chain,
            yhe_override=yhe_chain,
            use_camb=use_camb,
        )
        if "cmb" in stage_set
        else None
    )

    sigma8_chain = None
    if cmb_res is not None:
        sigma8_chain = cmb_res.sigma8_camb if (use_camb and cmb_res.sigma8_camb is not None) else cmb_res.sigma8_fast

    halos_res = (
        run_halos(state, sigma8_override=sigma8_chain, n_s_override=ns_chain)
        if "halos" in stage_set
        else None
    )
    stellar_res = run_stellar_nuclear(state) if "stellar" in stage_set else None
    chem_res = run_chemistry(state, method=chem_method) if "chemistry" in stage_set else None

    return UniverseReport(
        state=state,
        inflation=inf_res,
        bbn=bbn_res,
        cmb=cmb_res,
        halos=halos_res,
        stellar=stellar_res,
        chemistry=chem_res,
        total_runtime_s=time.perf_counter() - t0,
    )
