#!/bin/bash
# setup.sh — Run this once after cloning the repo.
# It creates a virtual environment, installs all packages, and registers the Jupyter kernel.
#
# HOW TO RUN (Mac / Linux):
#   1. Open Terminal
#   2. Navigate to the project folder:  cd ~/Desktop/ml-group3-brain-tumor
#   3. Run this script:                 bash setup.sh

set -e  # stop immediately if any command fails

echo ""
echo "======================================================"
echo "  Brain Tumor ML — Environment Setup"
echo "======================================================"
echo ""

# ── Step 1: Check Python ────────────────────────────────────────────────────
echo "Checking Python..."
if ! command -v python3 &>/dev/null; then
    echo ""
    echo "ERROR: Python 3 is not installed."
    echo "Download it from https://www.python.org/downloads/"
    echo "Install it, then run this script again."
    exit 1
fi

PYTHON_VERSION=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "  Found Python $PYTHON_VERSION"

if python3 -c "import sys; exit(0 if sys.version_info >= (3,9) else 1)"; then
    echo "  Version OK (3.9+)"
else
    echo ""
    echo "ERROR: Python 3.9 or higher is required. You have $PYTHON_VERSION."
    echo "Download a newer version from https://www.python.org/downloads/"
    exit 1
fi

# ── Step 2: Create virtual environment ──────────────────────────────────────
echo ""
echo "Creating virtual environment (.venv)..."
if [ -d ".venv" ]; then
    echo "  .venv already exists — skipping creation"
else
    python3 -m venv .venv
    echo "  Created .venv"
fi

# ── Step 3: Upgrade pip ──────────────────────────────────────────────────────
echo ""
echo "Upgrading pip..."
.venv/bin/pip install --upgrade pip --quiet

# ── Step 4: Install packages ─────────────────────────────────────────────────
echo ""
echo "Installing packages from requirements.txt..."
echo "  (PyTorch is large — this may take 5-10 minutes on first run)"
echo ""
.venv/bin/pip install -r requirements.txt

# ── Step 5: Register Jupyter kernel ─────────────────────────────────────────
echo ""
echo "Registering Jupyter kernel for VS Code..."
.venv/bin/python -m ipykernel install --user \
    --name=ml-brain-tumor \
    --display-name "Brain Tumor ML (.venv)"

# ── Done ─────────────────────────────────────────────────────────────────────
echo ""
echo "======================================================"
echo "  Setup complete!"
echo "======================================================"
echo ""
echo "Next steps:"
echo "  1. Open VS Code"
echo "  2. Open your notebook in the notebooks/ folder"
echo "  3. Click 'Select Kernel' (top right) and choose:"
echo "     'Brain Tumor ML (.venv)'"
echo "  4. Run the pre-flight check cell at the top of your notebook"
echo ""
