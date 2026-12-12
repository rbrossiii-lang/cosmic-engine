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

echo "[7/7] Fetching Cosmic Structure Growth f*sigma8(z) benchmark + covariance blocks..."
mkdir -p "$ROOT_DIR/data/growth_rsd"
curl -fsSL --max-time 30 "https://raw.githubusercontent.com/AparajeetS/fsigma8-growth-consistency/main/data/fsigma8_benchmark_catalogue.csv" \
  -o "$ROOT_DIR/data/growth_rsd/fsigma8_benchmark_catalogue.csv"
curl -fsSL --max-time 30 "https://raw.githubusercontent.com/AparajeetS/fsigma8-growth-consistency/main/data/covariance_blocks/wigglez_fsigma8_covariance.csv" \
  -o "$ROOT_DIR/data/growth_rsd/wigglez_fsigma8_covariance.csv"
curl -fsSL --max-time 30 "https://raw.githubusercontent.com/AparajeetS/fsigma8-growth-consistency/main/data/covariance_blocks/eboss_dr14_qso_fsigma8_covariance.csv" \
  -o "$ROOT_DIR/data/growth_rsd/eboss_dr14_qso_fsigma8_covariance.csv"

echo "All 7 public datasets downloaded successfully!"
