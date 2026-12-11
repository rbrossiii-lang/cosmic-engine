#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "[1/3] Fetching DESI DR2 BAO (CobayaSampler/bao_data)..."
mkdir -p "$ROOT_DIR/data/desi_dr2"
gh api repos/CobayaSampler/bao_data/contents/desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_mean.txt \
  -H "Accept: application/vnd.github.raw" \
  > "$ROOT_DIR/data/desi_dr2/desi_gaussian_bao_ALL_GCcomb_mean.txt"
gh api repos/CobayaSampler/bao_data/contents/desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_cov.txt \
  -H "Accept: application/vnd.github.raw" \
  > "$ROOT_DIR/data/desi_dr2/desi_gaussian_bao_ALL_GCcomb_cov.txt"

echo "[2/3] Fetching Pantheon+SH0ES Supernovae (PantheonPlusSH0ES/DataRelease)..."
mkdir -p "$ROOT_DIR/data/pantheon_plus"
gh api "repos/PantheonPlusSH0ES/DataRelease/contents/Pantheon+_Data/4_DISTANCES_AND_COVAR/Pantheon+SH0ES.dat" \
  -H "Accept: application/vnd.github.raw" \
  > "$ROOT_DIR/data/pantheon_plus/Pantheon+SH0ES.dat"
curl -fsSL "https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/Pantheon%2B_Data/4_DISTANCES_AND_COVAR/Pantheon%2BSH0ES_STAT%2BSYS.cov" \
  -o "$ROOT_DIR/data/pantheon_plus/Pantheon+SH0ES_STAT+SYS.cov"

echo "[3/3] Fetching DES-SN5YR / DES-Dovekie Supernovae (des-science/DES-SN5YR)..."
mkdir -p "$ROOT_DIR/data/des_sn5yr"
gh api "repos/des-science/DES-SN5YR/contents/4_DISTANCES_COVMAT/DES-Dovekie_HD.csv" \
  -H "Accept: application/vnd.github.raw" \
  > "$ROOT_DIR/data/des_sn5yr/DES-Dovekie_HD.csv"
curl -fsSL "https://raw.githubusercontent.com/des-science/DES-SN5YR/main/4_DISTANCES_COVMAT/STAT%2BSYS.npz" \
  -o "$ROOT_DIR/data/des_sn5yr/STAT+SYS.npz"

echo "All public datasets downloaded successfully!"
