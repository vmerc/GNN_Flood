#!/bin/sh
#SBATCH --job-name=prepare-x8-ghost
#SBATCH --output=prepare_x8_ghost-%j.out
#SBATCH --error=prepare_x8_ghost-%j.err
#SBATCH -p shared
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --cpus-per-task 4

set -eu

submit_dir=${SLURM_SUBMIT_DIR:?Répertoire de soumission Slurm absent}
if [ -d "$submit_dir/conf/papier_ghost" ]; then
  bin_dir=$submit_dir
else
  bin_dir=$submit_dir/bin
fi
cd -- "$bin_dir"
image=/work/conteneurs/calmip/build_container/physicsnemo.sif
# PhysicsNeMo 1.3.0, torch_scatter et Hydra, installés par install_pyg_env.sh.
pyg_env=/work/m24046/m24046mrcr/gnn_flood_env
srun apptainer exec --bind /tmpdir,/work \
  --env PYTHONUSERBASE="$pyg_env" \
  --pwd "$bin_dir" \
  "$image" \
  python -u prepare_x8_short_ghost_dataset.py
