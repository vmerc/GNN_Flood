#!/usr/bin/env bash
#SBATCH --job-name=analyze-tet-graphs
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00

set -euo pipefail

submit_dir=${SLURM_SUBMIT_DIR:?Répertoire de soumission Slurm absent}
if [ -d "$submit_dir/conf/papier_ghost" ]; then
  bin_dir=$submit_dir
else
  bin_dir=$submit_dir/bin
fi
cd -- "$bin_dir"

git_commit=$(git -C "$bin_dir/.." rev-parse --short HEAD)
echo "Commit: $git_commit"
echo "Entrypoint: bin/analyze_tet_ghost_graphs.py"
image=/work/conteneurs/calmip/build_container/physicsnemo.sif
# PhysicsNeMo 1.3.0, torch_scatter et Hydra, installés par install_pyg_env.sh.
pyg_env=/work/m24046/m24046mrcr/gnn_flood_env

srun apptainer exec --bind /tmpdir,/work,/users --env PYTHONUSERBASE="$pyg_env" --pwd "$bin_dir" "$image" \
  python -u analyze_tet_ghost_graphs.py
