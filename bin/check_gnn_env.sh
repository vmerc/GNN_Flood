#!/bin/bash
#SBATCH --job-name=versions-gnn
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:05:00

set -euo pipefail

image=${1:?Indique le chemin du fichier SIF suivi des modules à vérifier.}
shift
# PhysicsNeMo 1.3.0, torch_scatter et Hydra, installés par install_pyg_env.sh pour l'image PyG.
pyg_env=/work/m24046/m24046mrcr/gnn_flood_env
printf 'Image SIF %s\nPaquets ajoutés %s\n' "$image" "$pyg_env"
if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=driver_version --format=csv || true
fi

srun apptainer exec --bind /tmpdir,/work --env PYTHONUSERBASE="$pyg_env" --nv "$image" python -u - "$@" <<'PY'
import importlib
import platform
import subprocess
import sys

import torch

print(f"Python {sys.version.split()[0]}, architecture {platform.machine()}")
print(f"PyTorch {torch.__version__}, CUDA du build {torch.version.cuda}")
subprocess.run([sys.executable, "-m", "pip", "freeze"], check=True)

for name in sys.argv[1:]:
    importlib.import_module(name)
    print(f"Import OK {name}")

print(f"GPU {torch.cuda.get_device_name()}")
print(f"Calcul CUDA OK, résultat {torch.ones(1, device='cuda').item()}")
PY
