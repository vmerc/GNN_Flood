"""Du maillage TELEMAC au graphe : arêtes, attributs, multimaillage et interpolation du maillage fin."""
import numpy as np
import torch
from scipy.spatial import Delaunay, KDTree

# Colonnes du type de nœud en one-hot : 0 nœud courant, puis les trois types de bord.
PRESCRIBED_H, PRESCRIBED_Q, WALL = 1, 2, 3
# Codes (LIHBOR, LIUBOR, LIVBOR) du fichier de conditions aux limites de TELEMAC.
BOUNDARY_CODES = {(5, 4, 4): PRESCRIBED_H, (4, 5, 5): PRESCRIBED_Q, (2, 2, 2): WALL}


def find_one(directory, *patterns):
    """Seul fichier du dossier qui correspond à l'un des motifs."""
    matches = sorted({path for pattern in patterns for path in directory.glob(pattern)})
    if len(matches) != 1:
        raise FileNotFoundError(f"{directory} : un seul fichier attendu parmi {patterns}, trouvé {matches}")
    return matches[0]


def result_path(directory, event):
    """Résultat TELEMAC d'une crue, nommé <crue>.res ou <crue>_<crue>.res."""
    return find_one(directory, f"{event}.res", f"{event}_{event}.res")


def node_positions(mesh):
    """Coordonnées (x, y) des nœuds d'un fichier TELEMAC."""
    return np.column_stack((mesh.tri.x, mesh.tri.y))


def node_types(result):
    """Type de chaque nœud en one-hot, lu dans les conditions aux limites du résultat TELEMAC."""
    nodes, lihbor, liubor, livbor, _ = result.get_bnd_info()
    types = np.zeros((len(result.tri.x), 4), dtype=np.float32)
    types[:, 0] = 1
    for node, code in zip(nodes, zip(lihbor, liubor, livbor)):
        types[node] = np.eye(4)[BOUNDARY_CODES[tuple(int(value) for value in code)]]
    return types


def triangle_edges(triangles):
    """Arêtes des triangles dans les deux sens, sans doublon : tableau trié (2, n) source → destination."""
    triangles = np.asarray(triangles, dtype=np.int64)
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    return np.unique(np.concatenate([edges, edges[:, ::-1]]), axis=0).T


def edge_features(xy, edge_index):
    """Attributs d'une arête source → destination : déplacement xy[source] − xy[destination] et sa norme."""
    offset = xy[edge_index[0]] - xy[edge_index[1]]
    return np.column_stack((offset, np.linalg.norm(offset, axis=1))).astype(np.float32)


def mesh_graph(tri):
    """Graphe d'une triangulation : nombre de nœuds, arêtes source → destination et leurs attributs."""
    edge_index = triangle_edges(tri.triangles)
    return {
        "num_nodes": len(tri.x),
        "edge_index": torch.tensor(edge_index),
        "edge_attr": torch.tensor(edge_features(np.column_stack((tri.x, tri.y)), edge_index)),
    }


def multimesh_graph(graph, xy, coarse_meshes):
    """Ajoute au graphe les arêtes de maillages plus grossiers, projetés sur ses sommets les plus proches.

    Deux sommets d'un triangle grossier projetés sur le même sommet donnent une boucle. Elles sont
    conservées, comme dans la campagne : 39 boucles sur le multimaillage ×8–×16–×32 de la Têt.
    """
    tree = KDTree(xy)
    edges = [graph["edge_index"].numpy().T]
    for mesh in coarse_meshes:
        _, nearest = tree.query(node_positions(mesh))
        edges.append(triangle_edges(nearest[mesh.tri.triangles]).T)
    edge_index = np.unique(np.concatenate(edges), axis=0).T
    return {
        **graph,
        "edge_index": torch.tensor(edge_index),
        "edge_attr": torch.tensor(edge_features(xy, edge_index)),
    }


def boundary_edges(triangles):
    """Arêtes de bord, celles qui n'appartiennent qu'à un triangle : tableau (n, 2) de sommets triés."""
    triangles = np.asarray(triangles, dtype=np.int64)
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    edges, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    return edges[counts == 1]


def interpolation_plan(fine_xy, coarse_xy):
    """Prépare l'interpolation linéaire du maillage fin vers d'autres points.

    Renvoie, pour chaque point, les trois sommets fins du triangle de Delaunay qui le contient, leurs
    poids barycentriques et un booléen qui vaut False hors de l'enveloppe du maillage fin.
    """
    triangulation = Delaunay(fine_xy)
    simplex = triangulation.find_simplex(coarse_xy)
    inside = simplex >= 0
    transform = triangulation.transform[simplex[inside]]
    barycentric = np.einsum("nij,nj->ni", transform[:, :2], coarse_xy[inside] - transform[:, 2])

    vertices = np.zeros((len(coarse_xy), 3), dtype=np.int64)
    weights = np.zeros((len(coarse_xy), 3), dtype=np.float32)
    vertices[inside] = triangulation.simplices[simplex[inside]]
    weights[inside] = np.column_stack((barycentric, 1.0 - barycentric.sum(axis=1)))
    return vertices, weights, inside


def interpolate(values, plan):
    """Interpole des champs nodaux fins (n_fin, n_champs) aux points du plan, avec zéro hors de l'enveloppe."""
    vertices, weights, inside = plan
    values = np.asarray(values, dtype=np.float32)
    output = np.zeros((len(weights), values.shape[1]), dtype=np.float32)
    output[inside] = np.einsum("ij,ijk->ik", weights[inside], values[vertices[inside]])
    return output
