#!/bin/bash
#SBATCH --output=%x-%j-gnn.out
#SBATCH --error=%x-%j-gnn.err
#SBATCH -N 4
#SBATCH --gpus-per-node=2
#SBATCH -p small
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00

set -euo pipefail

submit_dir=${SLURM_SUBMIT_DIR:?Répertoire de soumission Slurm absent}
if [ -d "$submit_dir/conf/papier_ghost" ]; then
  bin_dir=$submit_dir
else
  bin_dir=$submit_dir/bin
fi
cd -- "$bin_dir"

if [ "$#" -lt 1 ]; then
  echo "Usage: sbatch train_push_source_nodes.sh CONFIG [resume] [clé=valeur ...]" >&2
  exit 1
fi

git_commit=${TURPAN_COMMIT:-$(git -C "$bin_dir/.." rev-parse --short HEAD)}
echo "Commit: $git_commit"
echo "Entrypoint: bin/train_push_source_nodes.py"
echo "Arguments: $*"

image=/work/conteneurs/calmip/build_container/physicsnemo.sif
# PhysicsNeMo 1.3.0, torch_scatter et Hydra, installés par install_pyg_env.sh.
pyg_env=/work/m24046/m24046mrcr/gnn_flood_env

module load gnu/11.2.0
module load openmpi/gnu/4.1.4-gpu
# srun n'hérite pas de --cpus-per-task : sans lui, chaque tâche est liée à un seul cœur, que NCCL partage
# avec la boucle d'entraînement, et un pas sur 4 nœuds passe de 59 à 205 ms (jobs 141199 et 141275).
srun --kill-on-bad-exit=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" apptainer exec --bind /tmpdir,/work --env PYTHONUSERBASE="$pyg_env" --pwd "$bin_dir" --nv "$image" \
  python -u train_push_source_nodes.py "$@"
