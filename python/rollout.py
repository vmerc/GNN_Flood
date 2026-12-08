"""Passage d'un pas au suivant, commun au pushforward de l'entraînement et au rollout de l'évaluation."""
from typing import NamedTuple

import torch

from python.mesh_graph import PRESCRIBED_H
from python.telemac_dataset import DELTA, STATE, STATIC_DIM


class Normalization(NamedTuple):
    """Moyennes et écarts-types de l'état (h, u, v) et de ses incréments."""
    state_mean: torch.Tensor
    state_std: torch.Tensor
    delta_mean: torch.Tensor
    delta_std: torch.Tensor


def load_normalization(node_stats, device):
    def tensor(names, suffix=""):
        return torch.tensor([node_stats[name + suffix] for name in names], device=device)

    return Normalization(tensor(STATE), tensor(STATE, "_std"), tensor(DELTA), tensor(DELTA, "_std"))


def physical_state(x_phys, norm):
    """État (h, u, v) en unités physiques, lu dans l'entrée normalisée des nœuds physiques."""
    return x_phys[:, STATIC_DIM:STATIC_DIM + 3] * norm.state_std + norm.state_mean


def physical_delta(delta, norm):
    """Incrément de (h, u, v) en unités physiques."""
    return delta * norm.delta_std + norm.delta_mean


def next_input(x_phys, prediction, next_x_phys, norm):
    """Entrée normalisée du pas suivant, construite avec l'état prédit (modifié sur place).

    Comme la condition aval de TELEMAC-2D, la hauteur des nœuds à hauteur prescrite vient de l'entrée de
    référence du pas suivant. Cette entrée fournit aussi le débit donné aux nœuds physiques.
    """
    prescribed_h = x_phys[:, PRESCRIBED_H] == 1
    prediction[prescribed_h, 0] = next_x_phys[prescribed_h, STATIC_DIM] * norm.state_std[0] + norm.state_mean[0]
    state = (prediction - norm.state_mean) / norm.state_std
    return torch.cat((x_phys[:, :STATIC_DIM], state, next_x_phys[:, STATIC_DIM + 3:]), dim=1)


def rollout(model, sequence, norm, n_steps, report_every):
    """Déroule le modèle sur n_steps depuis le premier état, sans y réinjecter les états de référence.

    Produit (pas, prédiction, référence) en unités physiques tous les `report_every` pas (jamais si 0).
    """
    x_phys = sequence[0].x_phys
    prescribed_h = x_phys[:, PRESCRIBED_H] == 1
    for step in range(1, n_steps + 1):
        sample = sequence[step - 1]
        state = physical_state(x_phys, norm)
        delta = model(sample, x_phys, sample.x_src, sample.edge_attr)
        prediction = state + physical_delta(delta, norm)

        if report_every and step % report_every == 0:
            if step < len(sequence):
                target = physical_state(sequence[step].x_phys, norm)
            else:  # dernier pas d'une crue complète : état d'entrée plus incrément de référence
                target = physical_state(sample.x_phys, norm) + physical_delta(sample.y, norm)
            # La hauteur aval est prescrite : la prédiction et la référence portent celle de l'entrée.
            prediction[prescribed_h, 0] = target[prescribed_h, 0] = state[prescribed_h, 0]
            yield step, prediction, target

        if step < n_steps:
            x_phys = next_input(x_phys, prediction, sequence[step].x_phys, norm)
