#!/bin/sh
#SBATCH --job-name=create-multimesh
#SBATCH --output=create_multimesh-%j.out
#SBATCH --error=create_multimesh-%j.err
#SBATCH -p shared
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --cpus-per-task 4
#SBATCH --gres=gpu:0

if [ "$#" -eq 0 ]; then
  echo "Usage: sbatch create_multimesh.sh --base-graph BASE.pt --fine-mesh FINE.slf --coarse-mesh COARSE.slf [COARSE.slf ...] --output MULTIMESH.pt [--keep-self-loops]"
  exit 1
fi

image=/work/conteneurs/calmip/build_container/physicsnemo.sif
# PhysicsNeMo 1.3.0, torch_scatter et Hydra, installés par install_pyg_env.sh.
pyg_env=/work/m24046/m24046mrcr/gnn_flood_env

srun apptainer exec --bind /tmpdir,/work,/users --env PYTHONUSERBASE="$pyg_env" --nv "$image" \
  python "create_multimesh.py" "$@"
