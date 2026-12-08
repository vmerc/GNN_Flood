"""Ghost nodes : un nœud fictif par entrée de débit, relié aux sommets du maillage où le débit entre."""
from math import fsum

import numpy as np
import torch
import yaml
from torch_geometric.data import Data


def load_inlets(cfg):
    """Sommets reliés à chaque ghost node, avec leurs longueurs de section et leurs parts du débit.

    E1 à E7 lisent les sommets dans `inlet_node_lists` : leurs arêtes ghost n'ont pas d'attribut, et les
    longueurs et les parts valent None. E8 et E9 lisent dans `inlet_section_path` les longueurs P1 de
    chaque sommet de la section d'entrée, qui répartissent le débit sauf si `inlet_flow_fractions`
    donne des parts mesurées sur TELEMAC (E9). `inlet_point_node` concentre toute la section sur un
    sommet (témoin E8_point).
    """
    path = cfg.get("inlet_section_path")
    if path is None:
        return [list(nodes) for nodes in cfg.inlet_node_lists], None, None

    with open(path) as handle:
        sections = yaml.safe_load(handle)["inlet_sections"]  # par entrée : [[sommet, longueur], ...]
    point = cfg.get("inlet_point_node")
    if point is not None:
        sections = [[(point, fsum(length for _, length in sections[0]))]]
    fractions = cfg.get("inlet_flow_fractions")

    nodes, lengths, weights = [], [], []
    for index, section in enumerate(sections):
        nodes.append([node for node, _ in section])
        lengths.append(np.array([length for _, length in section], dtype=float))
        shares = lengths[-1] if fractions is None else np.array([fractions[index][node] for node in nodes[-1]])
        weights.append(shares / shares.sum())
    return nodes, np.concatenate(lengths), np.concatenate(weights)


def add_ghost_nodes(graph, inlet_nodes):
    """Ajoute un ghost node par entrée, avec une arête ghost → sommet vers chaque sommet de l'entrée.

    Les ghosts suivent les nœuds physiques et leurs arêtes suivent les arêtes physiques, dans l'ordre
    des entrées. Leurs attributs d'arête sont nuls : E8 et E9 y écrivent l'apport de chaque pas.
    """
    ghost_edges = torch.tensor(
        [[graph.num_nodes + ghost, node] for ghost, nodes in enumerate(inlet_nodes) for node in nodes]
    ).T
    ghost_attr = graph.edge_attr.new_zeros(ghost_edges.shape[1], graph.edge_attr.shape[1])
    is_source = torch.zeros(graph.num_nodes + len(inlet_nodes), dtype=torch.bool)
    is_source[graph.num_nodes:] = True
    return Data(
        # num_nodes compte les ghosts pour que le batch décale correctement les indices.
        num_nodes=len(is_source),
        edge_index=torch.cat((graph.edge_index, ghost_edges), dim=1),
        edge_attr=torch.cat((graph.edge_attr, ghost_attr)),
        is_source=is_source,
    )
