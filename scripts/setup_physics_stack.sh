#!/usr/bin/env bash
# Reproducibly set up the Cosmic Engine physics, nuclear, and quantum chemistry stack.
# Usage: bash scripts/setup_physics_stack.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${COSMO_VENV:-/home/antigravity/.venv-cosmo}"

echo "[1/3] Ensuring Python virtual environment at ${VENV_DIR}..."
if [ ! -x "${VENV_DIR}/bin/python" ]; then
    python3 -m venv "${VENV_DIR}"
fi
"${VENV_DIR}/bin/pip" install --upgrade pip
"${VENV_DIR}/bin/pip" install -r "${REPO_ROOT}/requirements.txt"

echo "[2/3] Ensuring external/PRyMordial (precision BBN solver)..."
mkdir -p "${REPO_ROOT}/external"
if [ ! -d "${REPO_ROOT}/external/PRyMordial/.git" ]; then
    git clone --depth 1 https://github.com/vallima/PRyMordial.git "${REPO_ROOT}/external/PRyMordial"
else
    echo "      external/PRyMordial already present."
fi

echo "[3/3] Verifying core physics & chemistry imports..."
"${VENV_DIR}/bin/python" - <<'PY'
import sys
from pathlib import Path
import camb
import colossus
import pynucastro
import pyscf
import ase
import sympy
import numba
repo_root = Path.cwd()
prym_dir = repo_root / "external" / "PRyMordial"
assert (prym_dir / "PRyM" / "PRyM_main.py").exists(), f"Missing PRyMordial at {prym_dir}"
print("All Cosmic Engine physics & chemistry engines verified:")
print(f"  camb={camb.__version__}, pynucastro={pynucastro.__version__}, pyscf={pyscf.__version__}, ase={ase.__version__}, sympy={sympy.__version__}")
print(f"  PRyMordial={prym_dir}")
PY
