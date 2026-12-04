#!/usr/bin/env bash
# Installe une fois, depuis la frontale Turpan, les paquets Python absents de l'image PyG :
#   bash install_pyg_env.sh
# L'image reste intacte : les paquets vont dans pyg_env, que les lanceurs ajoutent
# à Python par PYTHONUSERBASE.
set -euo pipefail

image=/work/conteneurs/calmip/build_container/physicsnemo.sif
pyg_env=/work/m24046/m24046mrcr/gnn_flood_env

if [ -e "$pyg_env" ]; then
  echo "$pyg_env existe déjà. Supprime ce dossier pour réinstaller." >&2
  exit 1
fi
mkdir -p "$pyg_env"

in_image() {
  apptainer exec --bind /work --env PYTHONUSERBASE="$pyg_env" "$image" "$@"
}

# torch_scatter n'a pas de wheel aarch64 : compilation CPU avec le PyTorch de l'image.
# La somme utilisée par MeshGraphNet passe par scatter_add_ de PyTorch, sur GPU aussi.
in_image env FORCE_ONLY_CPU=1 python -m pip install --user --no-build-isolation --no-deps torch-scatter==2.1.2

# --no-deps : PhysicsNeMo demande packaging et setuptools plus récents que ceux de l'image.
in_image python -m pip install --user --no-deps nvidia-physicsnemo==1.3.0

# Paquets importés par les modules PhysicsNeMo utilisés, et Hydra aux versions de l'image DGL.
in_image python -m pip install --user hydra-core==1.3.2 omegaconf==2.3.0 s3fs==2025.2.0 \
  timm==1.0.15 huggingface_hub==0.29.3 treelib==1.7.1 termcolor==2.5.0

in_image python - <<'PY'
import site
import sys
from importlib import metadata

from packaging.utils import canonicalize_name

# L'import du modèle charge aussi cuML de l'image, prévu pour un nœud GPU :
# il est vérifié par check_gnn_env.sh.
import hydra
import physicsnemo.distributed
import physicsnemo.launch.utils
import timm
import torch
import torch_scatter


def versions(paths):
    return {
        canonicalize_name(dist.name): dist.version
        for dist in metadata.distributions(path=paths) if dist.name
    }


user_site = site.getusersitepackages()
added = versions([user_site])
image = versions([path for path in sys.path if path != user_site])
# Un paquet de l'image masqué par une autre version changerait l'environnement sans erreur.
replaced = {name: (image[name], version) for name, version in added.items() if name in image}
assert not replaced, f"Paquets de l'image remplacés (version image, version installée) : {replaced}"
print(f"Paquets ajoutés dans {user_site} : {added}")
print(f"PyTorch {torch.__version__}, PhysicsNeMo {physicsnemo.__version__}, "
      f"torch_scatter {torch_scatter.__version__}, Hydra {hydra.__version__}, timm {timm.__version__}")
PY
