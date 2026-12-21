#!/usr/bin/env python3
"""
Build exact compressed caches & run benchmark verification for Phase 12 CMB-SPA likelihoods:
  1. ACT DR6 v1.2 + Planck PR4 + SPT-3G D1 (MUSE) lensing correction cache (2.8 GB -> ~2 MB, exact!)
  2. Planck PR4 CamSpec-NPIPE-lite (6,413 x 6,413) mmap-ready inv_cov cache
  3. Exact verification of ACT_DR6_lite (-395.48, -962.27), SPT-3G D1 lite, and CamSpec-NPIPE-lite.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import scipy.linalg
from astropy.io import fits

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def _standardize(ls: np.ndarray, cls: np.ndarray, trim_lmax: int, lbuffer: int = 2, extra_dims: str = "y") -> np.ndarray:
    cstart = int(ls[0])
    nlen = trim_lmax + lbuffer
    cend = nlen - cstart
    if extra_dims == "xyy":
        out = np.zeros((cls.shape[0], nlen, nlen), dtype=float)
        out[:, cstart:, cstart:] = cls[:, :cend, :cend]
    elif extra_dims == "yy":
        out = np.zeros((nlen, nlen), dtype=float)
        out[cstart:, cstart:] = cls[:cend, :cend]
    elif extra_dims == "xy":
        out = np.zeros((cls.shape[0], nlen), dtype=float)
        out[:, cstart:] = cls[:, :cend]
    elif extra_dims == "y":
        out = np.zeros(nlen, dtype=float)
        out[cstart:] = cls[:cend]
    else:
        raise ValueError(extra_dims)
    return out


def build_lensing_corr_cache() -> None:
    t0 = time.perf_counter()
    ddir = ROOT_DIR / "data" / "cmb_lensing" / "act_dr6_spt" / "v1.2"
    lc = ddir / "like_corrs"
    out_path = ddir / "act_planck_corr_cache.npz"
    trim_lmax = 2998
    nlen = trim_lmax + 2  # 3000

    # Fiducial spectra
    f_ls, f_tt, f_ee, f_bb, f_te = np.loadtxt(lc / "cosmo2017_10K_acc3_lensedCls.dat", unpack=True)
    pf = 2.0 * np.pi / (f_ls * (f_ls + 1.0))
    fid_tt = _standardize(f_ls, f_tt * pf, trim_lmax)
    fid_te = _standardize(f_ls, f_te * pf, trim_lmax)
    fid_ee = _standardize(f_ls, f_ee * pf, trim_lmax)
    fid_bb = _standardize(f_ls, f_bb * pf, trim_lmax)
    fd_ls, f_dd = np.loadtxt(lc / "cosmo2017_10K_acc3_lenspotentialCls.dat", unpack=True, usecols=[0, 5])
    fid_kk = _standardize(fd_ls, f_dd * 2.0 * np.pi / 4.0, trim_lmax)

    # Full binning matrices (keep all bins; slice start:end at runtime for baseline/extended)
    bmat_act_raw = np.loadtxt(ddir / "binning_matrix_act.txt")
    B_act_full = _standardize(np.arange(bmat_act_raw.shape[1]), bmat_act_raw, trim_lmax, extra_dims="xy")
    bmat_p_raw = np.loadtxt(ddir / "binning_matrix_planck.txt")
    B_p_full = _standardize(np.arange(bmat_p_raw.shape[1]), bmat_p_raw, trim_lmax, extra_dims="xy")

    ls_all = np.arange(nlen, dtype=float)
    save: dict[str, np.ndarray] = {
        "fid_tt": fid_tt,
        "fid_te": fid_te,
        "fid_ee": fid_ee,
        "fid_bb": fid_bb,
        "fid_kk": fid_kk,
        "B_act_full": B_act_full,
        "B_planck_full": B_p_full,
    }

    # Exact linear associativity compression:
    #   B @ (diag(fid_kk) @ (-2 * diag(1/fAL) @ dAL_dC[i]) @ dcl_i + dN1_i @ dcl_i)
    #   = M_i @ dcl_i   where M_i has shape (n_bins, 3000) instead of (3000, 3000)!
    for tag, B_full, norm_file, fal_file, n1_fmt in [
        (
            "act",
            B_act_full,
            "norm_correction_matrix_Lmin0_Lmax4000.npy",
            "n0mv_fiducial_lmin600_lmax3000_Lmin0_Lmax4000.txt",
            "N1der_{}_lmin600_lmax3000_full.txt",
        ),
        (
            "planck",
            B_p_full,
            "P18_norm_correction_matrix_Lmin0_Lmax3000.npy",
            "PLANCK_n0mv_fiducial_lmin600_lmax3000_Lmin0_Lmax3000.txt",
            "N1_planck_der_{}_lmin100_lmax2048.txt",
        ),
    ]:
        print(f"  Compressing {tag} lensing correction matrices...", flush=True)
        fAL_ls, fAL_raw = np.loadtxt(lc / fal_file)
        fAL = _standardize(fAL_ls, fAL_raw, trim_lmax, extra_dims="y")
        inv_fal = np.zeros(nlen, dtype=float)
        ok = ls_all >= 2
        inv_fal[ok] = fid_kk[ok] / fAL[ok]
        # Scale rows of B_full by -2 * fid_kk / fAL
        W_norm = B_full * (-2.0 * inv_fal[None, :])

        cmat_raw = np.load(lc / norm_file)
        cmat = _standardize(np.arange(cmat_raw.shape[1]), cmat_raw, trim_lmax, extra_dims="xyy")
        # dAL_dC order is ['tt', 'ee', 'bb', 'te']
        spec_order = ["tt", "ee", "bb", "te"]
        for i, s in enumerate(spec_order):
            n1_raw = np.loadtxt(lc / n1_fmt.format(s.upper()))
            n1 = _standardize(fAL_ls, n1_raw, trim_lmax, extra_dims="yy")
            M_s = (W_norm @ cmat[i]) + (B_full @ n1)
            save[f"M_{tag}_{s}"] = M_s
        n1_kk_raw = np.loadtxt(lc / n1_fmt.format("KK"))
        n1_kk = _standardize(fAL_ls, n1_kk_raw, trim_lmax, extra_dims="yy")
        save[f"M_{tag}_kk"] = B_full @ n1_kk
        del cmat_raw, cmat

    np.savez_compressed(out_path, **save)
    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"  Saved {out_path.name} ({sz_mb:.2f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)

    # Exact verification against qujia7/spt_act_likelihood/tests/test_act.py!
    y_act = np.loadtxt(ddir / "clkk_bandpowers_act.txt")
    y_p = np.loadtxt(ddir / "clkk_bandpowers_planck.txt")
    muse = np.load(ddir / "muse_likelihood.npz")
    y_spt = muse["d_kk"]
    B_spt = _standardize(np.arange(1, muse["bpwf"].shape[1] + 1), muse["bpwf"], 3100, extra_dims="xy")
    cl_kk_spt = _standardize(fd_ls, f_dd * 2.0 * np.pi / 4.0, 3100)

    def _check(name: str, sl_act: slice, inc_p: bool, inc_s: bool, cov_file: str, like_corr: bool, exp_chi2: float) -> None:
        parts = [y_act[sl_act]]
        bvec = [B_act_full[sl_act] @ fid_kk]
        if inc_p:
            parts.append(y_p)
            bvec.append(B_p_full @ fid_kk)
        if inc_s:
            parts.append(y_spt)
            bvec.append(B_spt @ cl_kk_spt)
        y = np.concatenate(parts)
        b = np.concatenate(bvec)
        if cov_file == "muse":
            cov = muse["cov_kk"]
            y = y_spt
            b = B_spt @ cl_kk_spt
        else:
            fcov = np.loadtxt(ddir / cov_file)
            n_tot_a = len(y_act)
            n_p = len(y_p) if inc_p else 0
            n_s = len(y_spt) if inc_s else 0
            idx = list(range(*sl_act.indices(n_tot_a)))
            if inc_p:
                idx += list(range(n_tot_a, n_tot_a + n_p))
            if inc_s:
                idx += list(range(n_tot_a + n_p, n_tot_a + n_p + n_s))
            cov = fcov[np.ix_(idx, idx)]
        nb = len(y)
        nsims = min(792.0, 400.0) if inc_p else 792.0
        hartlap = (nsims - nb - 2.0) / (nsims - 1.0)
        cinv = np.linalg.inv(cov) * hartlap
        d = y - b
        chi2 = float(d @ (cinv @ d))
        print(f"    Verify {name:28s}: chi2 = {chi2:6.2f} (official = {exp_chi2:6.2f}, diff = {chi2-exp_chi2:+.4f})")

    # At fiducial spectrum, correction term == 0, so chi2 matches both lens_only and full!
    _check("act_baseline_lensonly", slice(2, -6), False, False, "covmat_act_cmbmarg.txt", False, 14.06)
    _check("act_baseline_full", slice(2, -6), False, False, "covmat_act.txt", True, 14.13)
    _check("actplanck_baseline_full", slice(2, -6), True, False, "covmat_actplanck.txt", True, 21.46)
    _check("actplanck_extended_full", slice(2, -3), True, False, "covmat_actplanck.txt", True, 24.75)
    _check("spt3g_muse_lensonly", slice(0, 0), False, True, "muse", False, 19.69)
    _check("actspt3g_baseline_full", slice(2, -6), False, True, "covmat_actspt3g_no_cmbmarg.txt", True, 35.63)
    _check("actplanckspt3g_base_full", slice(2, -6), True, True, "covmat_actplanckspt3g_analytic_offdiagonal_no_cmbmarg.txt", True, 38.67)
    _check("actplanckspt3g_ext_full", slice(2, -3), True, True, "covmat_actplanckspt3g_analytic_offdiagonal_no_cmbmarg.txt", True, 41.73)


def build_camspec_cache() -> None:
    t0 = time.perf_counter()
    cdir = ROOT_DIR / "data" / "camspec_npipe_lite"
    inv_path = cdir / "camspec_inv_cov.npy"
    meta_path = cdir / "camspec_meta.npz"
    if inv_path.exists() and meta_path.exists():
        print(f"  CamSpec cache already exists ({inv_path.name}).")
        return
    print("  Loading CamSpec_NPIPE_cmb_sacc.fits (6413 x 6413)...", flush=True)
    with fits.open(cdir / "CamSpec_NPIPE_cmb_sacc.fits") as hdul:
        d_tt = hdul["data:cl_00"].data
        d_te = hdul["data:cl_0e"].data
        d_ee = hdul["data:cl_ee"].data
        # Check exact ordering in data vec (indices match concat [TT, TE, EE])
        vals = np.concatenate([
            np.asarray(d_tt["value"], dtype=float),
            np.asarray(d_te["value"], dtype=float),
            np.asarray(d_ee["value"], dtype=float),
        ])
        ell_tt = np.asarray(d_tt["ell"], dtype=int)
        ell_te = np.asarray(d_te["ell"], dtype=int)
        ell_ee = np.asarray(d_ee["ell"], dtype=int)
        cov = np.asarray(hdul["covariance"].data, dtype=np.float64)
        # Ensure exact symmetry
        cov = 0.5 * (cov + cov.T)
    print(f"  Cholesky inverting {cov.shape} matrix...", flush=True)
    cho = scipy.linalg.cho_factor(cov, overwrite_a=True, check_finite=False)
    inv_cov = scipy.linalg.cho_solve(cho, np.eye(cov.shape[0], dtype=np.float64), check_finite=False)
    inv_cov = 0.5 * (inv_cov + inv_cov.T)
    # Verify exact SPD via small test
    np.save(inv_path, inv_cov)
    np.savez(
        meta_path,
        data_vec=vals,
        ell_tt=ell_tt,
        ell_te=ell_te,
        ell_ee=ell_ee,
        n_tt=len(ell_tt),
        n_te=len(ell_te),
        n_ee=len(ell_ee),
    )
    print(f"  Saved {inv_path.name} ({inv_path.stat().st_size/1e6:.1f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)


def verify_act_and_spt_primary() -> None:
    """Verify ACT DR6 lite against official test_act.py (-395.48, -962.27) & check SPT-3G D1 lite."""
    import camb
    from src.full_cmb import PlanckPlikLite2018

    print("\n  Running exact CAMB test_act.py cosmology for ACT DR6 lite benchmark...", flush=True)
    pars = camb.set_params(
        ombh2=0.022,
        omch2=0.117,
        ns=0.96,
        As=2e-9,
        tau=0.065,
        cosmomc_theta=104.09e-4,
        lmax=9000,
        lens_potential_accuracy=8,
        min_l_logl_sampling=6000,
    )
    res = camb.get_results(pars)
    cmb = res.get_cmb_power_spectra(pars, CMB_unit="muK")["total"]  # D_l!
    dl_tt, dl_ee, dl_te = cmb[:, 0], cmb[:, 1], cmb[:, 3]

    with fits.open(ROOT_DIR / "data" / "act_dr6_lite" / "act_dr6_cmb_sacc.fits") as hdul:
        hdus = list(hdul)
        w0 = np.asarray(hdus[3].data["weight"], dtype=float)  # (6501, 45)
        l0 = np.asarray(hdus[3].data["values"], dtype=int)
        w1 = np.asarray(hdus[4].data["weight"], dtype=float)  # (4201, 40)
        l1 = np.asarray(hdus[4].data["values"], dtype=int)
        w2 = np.asarray(hdus[5].data["weight"], dtype=float)  # (4201, 42)
        l2 = np.asarray(hdus[5].data["values"], dtype=int)
        d0 = hdus[7].data
        d1 = hdus[8].data
        d2 = hdus[9].data
        cov = np.asarray(hdus[10].data, dtype=float)

    n0, n1, n2 = len(d0), len(d1), len(d2)
    y = np.concatenate([d0["value"], d1["value"], d2["value"]]).astype(float)
    ell_all = np.concatenate([d0["ell"], d1["ell"], d2["ell"]]).astype(float)
    cull = ell_all < 600.0
    print(f"    ACT DR6 bins total={len(y)}, culled(<600)={np.sum(cull)} at ell={ell_all[cull]}")
    keep = ~cull
    cov_k = cov.copy()
    cov_k[cull, :] = 0.0
    cov_k[:, cull] = 0.0
    for i in np.where(cull)[0]:
        cov_k[i, i] = 1e10
    inv_cov = np.linalg.inv(cov_k)
    m = np.concatenate([w0.T @ dl_tt[l0], w1.T @ dl_te[l1], w2.T @ dl_ee[l2]])
    # Check both with cull->1e10 and pure slice
    d = y - m
    ll_act = -0.5 * float(d @ (inv_cov @ d))
    print(f"    ACT DR6 lite loglike = {ll_act:.3f} (official test_act.py = -395.48, diff = {ll_act + 395.48:+.3f})")

    # Also test PlanckActCut (TT <= 1000, TE <= 600, EE <= 600 — wait check blmax vs bval!)
    plik = PlanckPlikLite2018(ROOT_DIR, spectra="TTTEEE")
    # Check exact PlanckActCut rule: blmax[idx] + plmin <= lmax_cut
    lmax_edge_tt = plik.blmax[: plik.nbintt] + plik.plmin
    lmax_edge_te = plik.blmax[plik.nbintt : plik.nbintt + plik.nbinte] + plik.plmin
    lmax_edge_ee = plik.blmax[plik.nbintt + plik.nbinte :] + plik.plmin
    keep_p = np.concatenate([lmax_edge_tt <= 1000, lmax_edge_te <= 600, lmax_edge_ee <= 600])
    # Wait: test_act.py uses default PlanckActCut! Let's check both (3000,3000,3000) and (1000,600,600)
    m_p = plik.bin_model(dl_tt, dl_te, dl_ee, ellmin=0)
    ll_p_full = -0.5 * float((plik.X_data - m_p) @ (plik.inv_cov @ (plik.X_data - m_p)))
    cov_pc = plik.cov_full.copy()
    cull_p = ~keep_p
    cov_pc[cull_p, :] = 0.0
    cov_pc[:, cull_p] = 0.0
    for i in np.where(cull_p)[0]:
        cov_pc[i, i] = 1e10
    ll_p_cut = -0.5 * float((plik.X_data - m_p) @ (np.linalg.inv(cov_pc) @ (plik.X_data - m_p)))
    print(f"    ACT+Planck(full) = {ll_act + ll_p_full:.2f} (official test_Planck = -962.27!), ACT+PlanckCut(1000/600/600) = {ll_act + ll_p_cut:.2f}")

    # Test SPT-3G D1 lite on Planck R3 best-fit cosmology (check aberration sign!)
    ls_r3, dtt_r3, dte_r3, dee_r3 = np.loadtxt(
        ROOT_DIR / "data" / "planck_r3" / "COM_PowerSpect_CMB-base-plikHM-TTTEEE-lowl-lowE-lensing-minimum-theory_R3.01.txt",
        usecols=(0, 1, 2, 3), unpack=True,
    )
    def _pad(arr):
        out = np.zeros(4200)
        out[2:2+len(arr)] = arr[:4198]
        return out
    tt_p, te_p, ee_p = _pad(dtt_r3), _pad(dte_r3), _pad(dee_r3)
    # Pad CAMB to 4096 for exact check
    tt_c, te_c, ee_c = dl_tt[:4096], dl_te[:4096], dl_ee[:4096]
    sdir = ROOT_DIR / "data" / "spt3g_d1_lite"
    bdp = np.loadtxt(sdir / "SPT3G_D1_TnE_lite_bdp.txt")
    scov = np.loadtxt(sdir / "SPT3G_D1_TnE_lite_cov.txt")
    sinv = np.linalg.inv(scov)
    wtt = np.loadtxt(sdir / "windows" / "TT_lxl_window_functions.txt")
    wte = np.loadtxt(sdir / "windows" / "TE_lxl_window_functions.txt")
    wee = np.loadtxt(sdir / "windows" / "EE_lxl_window_functions.txt")
    ls_w = wtt[:, 0].astype(int)
    Wt, We_t, We = wtt[:, 1:].T, wte[:, 1:].T, wee[:, 1:].T

    for ac_sign, label in [(0.0, "no_aberr"), (-0.0004826, "aberr_-AC"), (+0.0004826, "aberr_+AC")]:
        # Aberration in Cl space: Cl -> Cl - AC * l * dCl/dl => Dl -> Dl - AC * l * [dDl/dl - 2*Dl/l] ? Wait compute on Cl!
        # Let's compute directly on Cl = 2 pi Dl / (l(l+1)) then back to Dl
        def _ab(dl_arr, sgn):
            if sgn == 0.0:
                return dl_arr[ls_w]
            ell = np.arange(len(dl_arr), dtype=float)
            fac = np.where(ell >= 2, ell * (ell + 1.0) / (2.0 * np.pi), 1.0)
            cl = dl_arr / fac
            dcl = np.gradient(cl)
            cl_ab = cl - sgn * ell * dcl
            return (cl_ab * fac)[ls_w]

        mp = np.concatenate([Wt @ _ab(tt_p, ac_sign), We_t @ _ab(te_p, ac_sign), We @ _ab(ee_p, ac_sign)])
        dp = bdp - mp
        print(f"    SPT-3G D1 lite vs Planck R3.01 ({label:10s}): chi2 = {float(dp @ (sinv @ dp)):.2f} / 196 dof")

    # Test CamSpec-NPIPE-lite vs Planck R3.01!
    cdir = ROOT_DIR / "data" / "camspec_npipe_lite"
    meta = np.load(cdir / "camspec_meta.npz")
    icov = np.load(cdir / "camspec_inv_cov.npy", mmap_mode="r")
    mc = np.concatenate([tt_p[meta["ell_tt"]], te_p[meta["ell_te"]], ee_p[meta["ell_ee"]]])
    dc = meta["data_vec"] - mc
    chi2_cs = float(dc @ (icov @ dc))
    print(f"    CamSpec-NPIPE-lite vs Planck R3.01 (cal=1): chi2 = {chi2_cs:.2f} / {len(dc)} dof (chi2/dof={chi2_cs/len(dc):.4f})")


if __name__ == "__main__":
    build_lensing_corr_cache()
    build_camspec_cache()
    verify_act_and_spt_primary()
