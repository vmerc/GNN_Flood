
# MeshGraphNet pour la prévision de crues

La campagne active reprend les six expériences de la Têt avec des ghost nodes pour les débits amont et des encodeurs distincts pour les nœuds physiques et les ghost nodes.

- [Préparer les données, entraîner et évaluer E1–E6 sur Turpan](docs/tet-ghost.md)
- [Soumettre un job et récupérer ses logs](docs/turpan.md)

## Origine

Ce dépôt porte vers PyTorch Geometric le code du dépôt DGL `gnn_modulus_test`, répertoire frère `../gnn_modulus_test` sur le Mac, pris sur la branche `research/aube-multiinput` au commit `872a62eb9745d2d5deb59595db4ac8128f162f8d`. Les expériences historiques et les travaux sur l’Aube restent dans le dossier `archive/` de ce dépôt DGL. L’historique Git commence avec ce portage et celui qui précède reste dans le dépôt DGL. Le code ne dépend plus de DGL. Les contrôles qui ont établi la parité avec la campagne DGL sont au commit `58aade5` et ont été retirés ensuite. Depuis, les graphes donnent au modèle la cote du fond, nulle dans la campagne DGL, et le Strickler du sommet fin le plus proche aux trois sommets ×8 situés hors du maillage fin, où il valait 0.
