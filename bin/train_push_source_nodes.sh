#!/bin/bash
#SBATCH --output=%x-%j-gnn.out
#SBATCH --error=%x-%j-gnn.err
#SBATCH -N 4
#SBATCH --gpus-per-node=2
#SBATCH -p small
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=2
#SBATCH --time=04:00:00

set -euo pipefail

submit_dir=${SLURM_SUBMIT_DIR:?Répertoire de soumission Slurm absent}
if [ -d "$submit_dir/conf/papier_ghost" ]; then
  bin_dir=$submit_dir
else
  bin_dir=$submit_dir/bin
fi
cd -- "$bin_dir"

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
  echo "Usage: sbatch train_push_source_nodes.sh papier_ghost/E1 [resume]" >&2
  exit 1
fi
if [ "$#" -eq 2 ] && [ "$2" != resume ]; then
  echo "Usage: sbatch train_push_source_nodes.sh papier_ghost/E1 [resume]" >&2
  exit 1
fi

git_commit=${TURPAN_COMMIT:-$(git -C "$bin_dir/.." rev-parse --short HEAD)}
echo "Commit: $git_commit"
echo "Entrypoint: bin/train_push_source_nodes.py"
echo "Configuration: $1"
echo "Mode: ${2:-new}"

image=/work/conteneurs/calmip/build_container/physicsnemo.sif
# PhysicsNeMo 1.3.0, torch_scatter et Hydra, installés par install_pyg_env.sh.
pyg_env=/work/m24046/m24046mrcr/gnn_flood_env

module load gnu/11.2.0
module load openmpi/gnu/4.1.4-gpu
srun --kill-on-bad-exit=1 apptainer exec --bind /tmpdir,/work --env PYTHONUSERBASE="$pyg_env" --pwd "$bin_dir" --nv "$image" \
  python -u train_push_source_nodes.py "$@"
