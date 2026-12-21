#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "[1/6] Fetching DESI DR2 BAO (CobayaSampler/bao_data)..."
mkdir -p "$ROOT_DIR/data/desi_dr2"
gh api repos/CobayaSampler/bao_data/contents/desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_mean.txt \
  -H "Accept: application/vnd.github.raw" \
  > "$ROOT_DIR/data/desi_dr2/desi_gaussian_bao_ALL_GCcomb_mean.txt"
gh api repos/CobayaSampler/bao_data/contents/desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_cov.txt \
  -H "Accept: application/vnd.github.raw" \
  > "$ROOT_DIR/data/desi_dr2/desi_gaussian_bao_ALL_GCcomb_cov.txt"

echo "[2/6] Fetching Pantheon+SH0ES Supernovae (PantheonPlusSH0ES/DataRelease)..."
mkdir -p "$ROOT_DIR/data/pantheon_plus"
gh api "repos/PantheonPlusSH0ES/DataRelease/contents/Pantheon+_Data/4_DISTANCES_AND_COVAR/Pantheon+SH0ES.dat" \
  -H "Accept: application/vnd.github.raw" \
  > "$ROOT_DIR/data/pantheon_plus/Pantheon+SH0ES.dat"
curl -fsSL --max-time 60 "https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/Pantheon%2B_Data/4_DISTANCES_AND_COVAR/Pantheon%2BSH0ES_STAT%2BSYS.cov" \
  -o "$ROOT_DIR/data/pantheon_plus/Pantheon+SH0ES_STAT+SYS.cov"

echo "[3/6] Fetching DES-SN5YR / DES-Dovekie Supernovae (des-science/DES-SN5YR)..."
mkdir -p "$ROOT_DIR/data/des_sn5yr"
gh api "repos/des-science/DES-SN5YR/contents/4_DISTANCES_COVMAT/DES-Dovekie_HD.csv" \
  -H "Accept: application/vnd.github.raw" \
  > "$ROOT_DIR/data/des_sn5yr/DES-Dovekie_HD.csv"
curl -fsSL --max-time 60 "https://raw.githubusercontent.com/des-science/DES-SN5YR/main/4_DISTANCES_COVMAT/STAT%2BSYS.npz" \
  -o "$ROOT_DIR/data/des_sn5yr/STAT+SYS.npz"

echo "[4/6] Fetching Legacy DES-SN5YR Vincenzi+24 Supernovae (CobayaSampler/sn_data)..."
mkdir -p "$ROOT_DIR/data/des_sn5yr_legacy"
curl -fsSL --max-time 30 "https://raw.githubusercontent.com/CobayaSampler/sn_data/master/DESY5/config.dataset" \
  -o "$ROOT_DIR/data/des_sn5yr_legacy/config.dataset"
curl -fsSL --max-time 30 "https://raw.githubusercontent.com/CobayaSampler/sn_data/master/DESY5/DES-SN5YR_HD.csv" \
  -o "$ROOT_DIR/data/des_sn5yr_legacy/DES-SN5YR_HD.csv"
curl -fsSL --max-time 60 "https://raw.githubusercontent.com/CobayaSampler/sn_data/master/DESY5/covsys_000.txt" \
  -o "$ROOT_DIR/data/des_sn5yr_legacy/covsys_000.txt"

echo "[5/6] Fetching Union3 Supernovae (CobayaSampler/sn_data)..."
mkdir -p "$ROOT_DIR/data/union3"
curl -fsSL --max-time 30 "https://raw.githubusercontent.com/CobayaSampler/sn_data/master/Union3/full_long.dataset" \
  -o "$ROOT_DIR/data/union3/full_long.dataset"
curl -fsSL --max-time 30 "https://raw.githubusercontent.com/CobayaSampler/sn_data/master/Union3/lcparam_full.txt" \
  -o "$ROOT_DIR/data/union3/lcparam_full.txt"
curl -fsSL --max-time 30 "https://raw.githubusercontent.com/CobayaSampler/sn_data/master/Union3/mag_covmat.txt" \
  -o "$ROOT_DIR/data/union3/mag_covmat.txt"

echo "[6/6] Fetching Cosmic Chronometers 32 H(z) + Moresco 2020 covariance data..."
mkdir -p "$ROOT_DIR/data/cosmic_chronometers"
curl -fsSL --max-time 30 "https://raw.githubusercontent.com/Ahmadmehrabi/Cosmic_chronometer_data/main/HzTable_MM_BC32.txt" \
  -o "$ROOT_DIR/data/cosmic_chronometers/HzTable_MM_BC32.txt"
curl -fsSL --max-time 30 "https://gitlab.com/mmoresco/CCcovariance/-/raw/master/data/data_MM20.dat" \
  -o "$ROOT_DIR/data/cosmic_chronometers/data_MM20.dat"

echo "[7/8] Fetching Cosmic Structure Growth f*sigma8(z) benchmark + covariance blocks..."
mkdir -p "$ROOT_DIR/data/growth_rsd"
curl -fsSL --max-time 30 "https://raw.githubusercontent.com/AparajeetS/fsigma8-growth-consistency/master/data/fsigma8_benchmark_catalogue.csv" \
  -o "$ROOT_DIR/data/growth_rsd/fsigma8_benchmark_catalogue.csv"
curl -fsSL --max-time 30 "https://raw.githubusercontent.com/AparajeetS/fsigma8-growth-consistency/master/data/covariance_blocks/wigglez_fsigma8_covariance.csv" \
  -o "$ROOT_DIR/data/growth_rsd/wigglez_fsigma8_covariance.csv"
curl -fsSL --max-time 30 "https://raw.githubusercontent.com/AparajeetS/fsigma8-growth-consistency/master/data/covariance_blocks/eboss_dr14_qso_fsigma8_covariance.csv" \
  -o "$ROOT_DIR/data/growth_rsd/eboss_dr14_qso_fsigma8_covariance.csv"

echo "[8/9] Fetching Phase 6 Primordial Inflation & CMB/B-Mode Archives (Planck, ACT DR6, SPT-3G D1, BK18, DESI DR2)..."
mkdir -p "$ROOT_DIR/data/inflation/raw"
curl -fsSL --max-time 60 "https://raw.githubusercontent.com/Lbalkenhol/r_ns_2025/main/chains/SPA_BK.zip" \
  -o "$ROOT_DIR/data/inflation/raw/SPA_BK.zip"
curl -fsSL --max-time 60 "https://raw.githubusercontent.com/Lbalkenhol/r_ns_2025/main/chains/SPA_BK_DESI.zip" \
  -o "$ROOT_DIR/data/inflation/raw/SPA_BK_DESI.zip"
curl -fsSL --max-time 30 "https://raw.githubusercontent.com/Lbalkenhol/r_ns_2025/main/contour_lines/SPA_BK_r_ns_contour_lines.txt" \
  -o "$ROOT_DIR/data/inflation/SPA_BK_r_ns_contour_lines.txt"
curl -fsSL --max-time 30 "https://raw.githubusercontent.com/Lbalkenhol/r_ns_2025/main/contour_lines/SPA_BK_DESI_r_ns_contour_lines.txt" \
  -o "$ROOT_DIR/data/inflation/SPA_BK_DESI_r_ns_contour_lines.txt"
curl -fsSL --max-time 30 "http://bicepkeck.org/BK18_datarelease/BK18_r_likelihood_20210607.txt" \
  -o "$ROOT_DIR/data/inflation/BK18_r_likelihood_20210607.txt"
curl -fsSL --max-time 30 "http://bicepkeck.org/BK18_datarelease/BK18_bandpowers_20210607.txt" \
  -o "$ROOT_DIR/data/inflation/BK18_bandpowers_20210607.txt"
curl -fsSL --max-time 60 "http://bicepkeck.org/BK18_datarelease/rns_code.tgz" \
  -o "$ROOT_DIR/data/inflation/raw/rns_code.tgz"
tar -xzf "$ROOT_DIR/data/inflation/raw/rns_code.tgz" -C "$ROOT_DIR/data/inflation/raw/"
for fname in \
  "r/p-actlite-bk-l-b_r_camb.tar.gz" \
  "r/p-actlite-bk_r_camb.tar.gz" \
  "r/planck-bk-l-b_r_camb.tar.gz" \
  "r/planck-bk_r_camb.tar.gz" \
  "r/actlite-bk_r_camb.tar.gz" \
  "nrun/p-actlite-l-b_nrun_camb.tar.gz" \
  "nrun/p-actlite_nrun_camb.tar.gz" \
  "nrun/planck-l-b_nrun_camb.tar.gz"; do
  curl -fsSL --max-time 90 "https://lambda.gsfc.nasa.gov/data/act/chains/$fname" \
    -o "$ROOT_DIR/data/inflation/raw/$(basename "$fname")"
done

echo "[9/9] Fetching Stage 6 Planck 2018 Release 3 Full & Binned TT/TE/EE Power Spectra (NASA/Caltech IRSA)..."
mkdir -p "$ROOT_DIR/data/planck_r3"
for pf in \
  "COM_PowerSpect_CMB-TT-full_R3.01.txt" \
  "COM_PowerSpect_CMB-TT-binned_R3.01.txt" \
  "COM_PowerSpect_CMB-TE-binned_R3.02.txt" \
  "COM_PowerSpect_CMB-EE-binned_R3.02.txt" \
  "COM_PowerSpect_CMB-base-plikHM-TTTEEE-lowl-lowE-lensing-minimum-theory_R3.01.txt"; do
  curl -fsSL --max-time 30 "https://irsa.ipac.caltech.edu/data/Planck/release_3/ancillary-data/cosmoparams/$pf" \
    -o "$ROOT_DIR/data/planck_r3/$pf"
done

echo "[10/10] Fetching Phase 10 Full-Sky CMB (Planck 2018 plik_lite_v22, low-l TT+EE, PR4 NPIPE lensing & ISW-lensing)..."
mkdir -p "$ROOT_DIR/data/planck_full/planck2018_plik_lite" "$ROOT_DIR/data/planck_full/planck2018_low_ell" "$ROOT_DIR/data/planck_full/planck_low_py" "$ROOT_DIR/data/cmb_lensing/planck_pr4/isw_lmax99"
for f in blmax.dat blmin.dat bweight.dat c_matrix_plik_v22.dat cl_cmb_plik_v22.dat readme.txt; do
  curl -fsSL --max-time 60 "https://raw.githubusercontent.com/heatherprince/planck-lite-py/master/data/planck2018_plik_lite/$f" \
    -o "$ROOT_DIR/data/planck_full/planck2018_plik_lite/$f"
done
for f in CTT_bin_low_ell_2018.dat blmax_low_ell.dat blmin_low_ell.dat bweight_low_ell.dat plmin_low_ell.dat readme.txt; do
  curl -fsSL --max-time 30 "https://raw.githubusercontent.com/heatherprince/planck-lite-py/master/data/planck2018_low_ell/$f" \
    -o "$ROOT_DIR/data/planck_full/planck2018_low_ell/$f"
done
curl -fsSL --max-time 30 "https://raw.githubusercontent.com/heatherprince/planck-lite-py/master/data/Dl_planck2015fit.dat" \
  -o "$ROOT_DIR/data/planck_full/Dl_planck2015fit.dat"
for f in lognormal_fit_2bins_TT.txt lognormal_fit_3bins_EE.txt; do
  curl -fsSL --max-time 30 "https://raw.githubusercontent.com/heatherprince/planck-low-py/master/data/$f" \
    -o "$ROOT_DIR/data/planck_full/planck_low_py/$f"
done
PR4_RAW="https://raw.githubusercontent.com/carronj/planck_PR4_lensing/main/planckpr4lensing/data_pr4"
PR4_PRE="pp_consext8_npipe_smicaed_TiPi_jTP_pre30T_kfilt_rdn0cov_PS1"
for f in \
  "${PR4_PRE}.dataset" "${PR4_PRE}_bandpowers.dat" "${PR4_PRE}_cov.dat" \
  "${PR4_PRE}_lensing_fiducial_correction.dat" "${PR4_PRE}_CMBmarged.dataset" \
  "${PR4_PRE}_CMBmarged_cov.dat" "${PR4_PRE}_CMBmarged_lensing_fiducial_correction.dat" \
  "FFP10_wdipole_lensedCls.dat" "FFP10_wdipole_lenspotentialCls.dat"; do
  curl -fsSL --max-time 30 "$PR4_RAW/$f" -o "$ROOT_DIR/data/cmb_lensing/planck_pr4/$f"
done
for sub in "${PR4_PRE}_window" "${PR4_PRE}_lens_delta_window"; do
  mkdir -p "$ROOT_DIR/data/cmb_lensing/planck_pr4/$sub"
  for i in $(seq 1 9); do
    curl -fsSL --max-time 30 "$PR4_RAW/$sub/window${i}.dat" -o "$ROOT_DIR/data/cmb_lensing/planck_pr4/$sub/window${i}.dat"
  done
done
for fn in meas.txt Dl_fids.txt cov.txt bmmcs.txt Rfid.txt binarr_tt.txt binarr_pt.txt binarr_pp.txt README.txt; do
  curl -fsSL --max-time 30 "$PR4_RAW/iswliks/jtlik_data_lmax99_PR4_July25/$fn" \
    -o "$ROOT_DIR/data/cmb_lensing/planck_pr4/isw_lmax99/$fn"
done

echo "[11/11] Fetching Phase 12 CMB-SPA Multi-Telescope Archives (CamSpec-NPIPE-lite PR4, ACT DR6 lite, SPT-3G D1 lite, ACT+SPT+Planck lensing)..."
mkdir -p "$ROOT_DIR/data/camspec_npipe_lite" "$ROOT_DIR/data/act_dr6_lite" "$ROOT_DIR/data/spt3g_d1_lite/windows" "$ROOT_DIR/data/cmb_lensing/act_dr6_spt/v1.2"
curl -fsSL --max-time 120 "https://github.com/HTJense/camspec_npipe-lite/releases/download/v1.0/CamSpec_NPIPE_cmb_sacc.tar.gz" \
  -o /tmp/camspec_npipe.tgz && tar -xzf /tmp/camspec_npipe.tgz -C "$ROOT_DIR/data/camspec_npipe_lite" && rm -f /tmp/camspec_npipe.tgz
curl -fsSL --max-time 60 "https://raw.githubusercontent.com/ACTCollaboration/DR6-ACT-lite/main/act_dr6_cmbonly/data/act_dr6_cmb_sacc.fits" \
  -o "$ROOT_DIR/data/act_dr6_lite/act_dr6_cmb_sacc.fits"
for f in SPT3G_D1_TnE_lite.yaml SPT3G_D1_TnE_lite_bdp.txt SPT3G_D1_TnE_lite_cov.txt; do
  curl -fsSL --max-time 30 "https://raw.githubusercontent.com/SouthPoleTelescope/spt_candl_data/main/spt_candl_data/SPT3G_D1_TnE_v0/lite/$f" \
    -o "$ROOT_DIR/data/spt3g_d1_lite/$f"
done
for wf in TT_lxl_window_functions.txt TE_lxl_window_functions.txt EE_lxl_window_functions.txt; do
  curl -fsSL --max-time 60 "https://raw.githubusercontent.com/SouthPoleTelescope/spt_candl_data/main/spt_candl_data/SPT3G_D1_TnE_v0/lite/windows/$wf" \
    -o "$ROOT_DIR/data/spt3g_d1_lite/windows/$wf"
done
SPT_LENS_RAW="https://raw.githubusercontent.com/qujia7/spt_act_likelihood/main/act_dr6_spt_lenslike/data/v1.2"
for f in README binning_matrix_act.txt binning_matrix_planck.txt clkk_bandpowers_act.txt clkk_bandpowers_planck.txt \
  covmat_act.txt covmat_act_cmbmarg.txt covmat_actplanck.txt covmat_actplanck_cmbmarg.txt \
  covmat_actplanckspt3g_analytic_offdiagonal.txt covmat_actplanckspt3g_analytic_offdiagonal_no_cmbmarg.txt \
  covmat_actspt3g.txt covmat_actspt3g_no_cmbmarg.txt muse_likelihood.npz; do
  curl -fsSL --max-time 30 "$SPT_LENS_RAW/$f" -o "$ROOT_DIR/data/cmb_lensing/act_dr6_spt/v1.2/$f"
done
if [ ! -f "$ROOT_DIR/data/cmb_lensing/act_dr6_spt/v1.2/act_planck_corr_cache.npz" ]; then
  curl -fsSL --max-time 180 "https://lambda.gsfc.nasa.gov/data/suborbital/ACT/ACT_dr6/likelihood/data/ACT_dr6_likelihood_v1.2.tgz" \
    -o /tmp/act_dr6_lens.tgz && tar -xzf /tmp/act_dr6_lens.tgz -C "$ROOT_DIR/data/cmb_lensing/act_dr6_spt" && rm -f /tmp/act_dr6_lens.tgz
fi
if [ -x "/home/antigravity/.venv-cosmo/bin/python" ]; then
  /home/antigravity/.venv-cosmo/bin/python "$ROOT_DIR/scripts/build_cmb_spa_caches.py"
fi

echo "All 11 public astrophysics dataset suites downloaded successfully!"
