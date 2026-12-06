#!/usr/bin/env bash
set -euo pipefail
VENV="$HOME/venv_ddi"
source "$VENV/bin/activate"

echo "=== Stage 1: PyTorch (CUDA 12.1) ==="
pip3 install torch --index-url https://download.pytorch.org/whl/cu121

echo "=== Torch version ==="
TORCH_VER=$(python3 -c 'import torch; print(torch.__version__)' | cut -d+ -f1)
echo "torch $TORCH_VER"

echo "=== Stage 2: PyTorch Geometric ==="
pip3 install torch_geometric
pip3 install torch_scatter torch_sparse torch_cluster -f "https://data.pyg.org/whl/torch-${TORCH_VER}+cu121.html"

echo "=== Stage 3: Other requirements ==="
pip3 install numpy pandas scipy scikit-learn networkx sqlalchemy psycopg2-binary python-dotenv tqdm rdkit

echo "=== Smoke test ==="
python3 -c 'import torch; print("torch", torch.__version__, "cuda:", torch.cuda.is_available())'
python3 -c 'import torch_geometric; print("torch_geometric", torch_geometric.__version__)'
echo "=== Install complete ==="
