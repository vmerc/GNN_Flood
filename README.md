
# MeshGraphNet pour la prévision de crues

La campagne active reprend les expériences E1 à E9 de la Têt avec des ghost nodes pour les débits amont et des encodeurs distincts pour les nœuds physiques et les ghost nodes.

- [Préparer les données, entraîner et évaluer E1–E9 sur Turpan](docs/tet-ghost.md)
- [Soumettre un job et récupérer ses logs](docs/turpan.md)

## Organisation du code

| Fichier | Rôle |
| --- | --- |
| `python/mesh_graph.py` | Du maillage TELEMAC au graphe : arêtes, attributs, multimaillage, interpolation depuis le maillage fin |
| `python/ghost_nodes.py` | Ghost node de chaque entrée de débit et ses arêtes vers le maillage |
| `python/telemac_dataset.py` | Jeu de données : états sur le maillage ×8, hydrogrammes, normalisation |
| `python/CustomMeshGraphNet.py` | Modèle : un encodeur pour les nœuds physiques, un pour les ghost nodes, processeur, décodeur |
| `python/rollout.py` | Passage d’un pas au suivant, commun au pushforward et au rollout |
| `bin/prepare_tet_ghost_graphs.py` | Graphes ×8 et multimaillage, section d’entrée, parts du débit mesurées sur TELEMAC |
| `bin/prepare_x8_short_ghost_dataset.py` | Projection des crues TELEMAC sur le maillage ×8 |
| `bin/train_push_source_nodes.py` | Entraînement à un pas, puis pushforward |
| `bin/eval_tet_ghost.py` | Rollout sur les crues de test : MAE, CSI, diagnostics |
| `bin/analyze_tet_ghost_graphs.py`, `bin/plot_tet_ghost_*.py` | Tableau 1 et figures du manuscrit |
| `bin/conf/papier_ghost/` | Réglages de chaque expérience ; `base.yaml` porte les chemins, les crues et les réglages communs |

Chaque point d’entrée de `bin/` a son lanceur Slurm `.sh` du même nom. `python/python_code/` est le lecteur de fichiers TELEMAC, repris tel quel.

## Origine

Ce dépôt porte vers PyTorch Geometric le code du dépôt DGL `gnn_modulus_test`, répertoire frère `../gnn_modulus_test` sur le Mac, pris sur la branche `research/aube-multiinput` au commit `872a62eb9745d2d5deb59595db4ac8128f162f8d`. Les expériences historiques et les travaux sur l’Aube restent dans le dossier `archive/` de ce dépôt DGL. L’historique Git commence avec ce portage et celui qui précède reste dans le dépôt DGL. Le code ne dépend plus de DGL. Les contrôles qui ont établi la parité avec la campagne DGL sont au commit `58aade5` et ont été retirés ensuite. Depuis, les graphes donnent au modèle la cote du fond, nulle dans la campagne DGL, et le Strickler du sommet fin le plus proche aux trois sommets ×8 situés hors du maillage fin, où il valait 0.
