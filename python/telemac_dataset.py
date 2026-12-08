"""Jeu de données : états TELEMAC sur le maillage ×8, hydrogrammes des entrées et normalisation."""
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch, Data

from python.ghost_nodes import add_ghost_nodes, load_inlets

STATIC_DIM = 6  # colonnes statiques de x_phys : type de nœud (4), Strickler, cote du fond
STATE = ("h", "u", "v")
DELTA = ("delta_h", "delta_u", "delta_v")
EDGE = ("xrel", "yrel", "norm")
STATS_FILES = ("node_stats.json", "edge_stats.json", "source_stats.json")
INLET_Q_REF = 1000.0  # m³/s
INLET_LENGTH_REF = 100.0  # m


def trajectory_path(dataset_dir, event, full):
    """Fichier des pas (x, y, ts) d'une crue : crue complète (pas 0 à 79) ou fenêtre de 15 h (pas 35 à 64)."""
    folder, window = ("x8_full", "0-80") if full else ("x8_short", "35-64")
    return Path(dataset_dir) / folder / f"{event}_{event}_0_{window}_interpolated.pkl"


def load_hydrograph(path):
    """Temps (s) et débits (m³/s) des entrées, lus dans les colonnes Q d'un fichier .liq de TELEMAC."""
    with open(path, encoding="utf-8", errors="ignore") as handle:
        lines = [line.split() for line in handle if line.strip() and not line.lstrip().startswith("#")]
    names, _units, *rows = lines
    data = np.asarray([[float(value) for value in row] for row in rows], dtype=np.float32)
    if np.any(np.diff(data[:, 0]) <= 0):
        raise ValueError(f"{path} : les temps doivent être strictement croissants.")
    return data[:, 0], data[:, [column for column, name in enumerate(names) if name.upper().startswith("Q")]]


def flow_at(hydrograph, time):
    """Débit de chaque entrée à un instant (s), interpolé linéairement dans l'hydrogramme."""
    times, flows = hydrograph
    if not times[0] <= time <= times[-1]:
        raise ValueError(f"Instant {time:g} s hors de l'hydrogramme [{times[0]:g}, {times[-1]:g}] s.")
    return np.array([np.interp(time, times, flow) for flow in flows.T], dtype=np.float32)


def mean_flow(hydrograph, start, duration):
    """Débit moyen de chaque entrée sur un pas : intégrale exacte de l'hydrogramme linéaire par morceaux."""
    times, flows = hydrograph
    stop = start + duration
    if not times[0] <= start < stop <= times[-1]:
        raise ValueError(f"Pas [{start:g}, {stop:g}] s hors de l'hydrogramme [{times[0]:g}, {times[-1]:g}] s.")
    # Bornes du pas et dates intermédiaires de l'hydrogramme.
    step_times = np.concatenate(([start], times[(times > start) & (times < stop)], [stop]))
    step_flows = np.column_stack([np.interp(step_times, times, flow) for flow in flows.T])
    volume = np.sum(0.5 * (step_flows[:-1] + step_flows[1:]) * np.diff(step_times)[:, None], axis=0)
    return volume / duration


def mean_std(arrays):
    """Moyenne et écart-type d'une variable, cumulés tableau par tableau en float32."""
    total, total_sq, count = torch.zeros(1), torch.zeros(1), 0
    for array in arrays:
        total += array.mean()
        total_sq += (array * array).mean()
        count += 1
    mean = total / count
    std = torch.sqrt(torch.clamp(total_sq / count - mean * mean, min=0.0))
    return mean.item(), std.item()


def normalize(values, stats, name):
    """Centre et réduit une variable ; une variable constante (écart-type nul) reste inchangée."""
    std = stats[f"{name}_std"]
    return (values - stats[name]) / std if std != 0 else values


def load_stats(path):
    """Moyenne `nom` et écart-type `nom_std` de chaque variable (valeur seule ou liste d'une valeur)."""
    with open(path) as handle:
        return {name: float(np.ravel(value)[0]) for name, value in json.load(handle).items()}


def collate_sequences(batch):
    """Regroupe des séquences pas par pas : un Batch PyG par pas."""
    return [Batch.from_data_list(steps) for steps in zip(*batch)]


class TelemacDatasetWithSourceNodes(torch.utils.data.Dataset):
    """Séquences d'états TELEMAC ×8 sur le graphe physique complété d'un ghost node par entrée de débit.

    Un élément est une liste de `sequence_length` pas consécutifs. Chaque pas est un graphe PyG :
      edge_index  arêtes physiques puis arêtes ghost → sommet, orientées source → destination
      edge_attr   [n_arêtes, 3]  déplacement et longueur ; sur les arêtes ghost d'E8 et E9, apport du pas
      is_source   [n_nœuds]      vrai pour les ghost nodes, placés après les nœuds physiques
      x_phys      [n_phys, 9+]   type de nœud, Strickler, cote du fond, h, u, v (et Q de chaque entrée)
      x_src       [n_ghosts, 1 ou 2]  Q(t) (et Q(t+Δt)) de l'entrée
      y           [n_phys, 3]    incréments de h, u, v sur le pas
      ts          indice temporel du pas dans la simulation TELEMAC
    Les variables sont centrées et réduites avec les statistiques des crues d'entraînement, calculées
    avec `compute_stats` puis relues dans le dossier des poids `ckpt_path`.
    """

    def __init__(self, cfg, events, sequence_length=1, overlap=0, full=False, compute_stats=False):
        self.dt = cfg.dt_seconds
        self.sequence_length = sequence_length
        self.use_q_feature = cfg.use_q_feature
        self.use_next_q = cfg.get("use_next_q", False)
        self.inlet_nodes, self.inlet_lengths, self.inlet_weights = load_inlets(cfg)

        # Par crue : pas (x, y, ts) de la crue complète ou de la fenêtre de 15 h, et hydrogramme.
        self.samples = []
        for event in events:
            with open(trajectory_path(cfg.dataset_dir, event, full), "rb") as handle:
                self.samples.append([(torch.tensor(x), torch.tensor(y), ts) for x, y, ts in pickle.load(handle)])
        self.hydrographs = [
            load_hydrograph(Path(cfg.hydro_data_dir) / f"generated_hydrographs_{event}.liq") for event in events
        ]
        # Fenêtres glissantes, décalées de sequence_length − overlap états (au moins un).
        stride = max(1, sequence_length - overlap)
        self.sequences = [
            (flood, start)
            for flood, samples in enumerate(self.samples)
            for start in range(0, len(samples) - sequence_length + 1, stride)
        ]

        graph = torch.load(cfg.graph_path, weights_only=True)  # num_nodes, edge_index, edge_attr, static
        static, edge_attr = graph["static"], graph["edge_attr"]
        stats_dir = Path(cfg.ckpt_path)
        if compute_stats:
            self._compute_stats(static, edge_attr)
            for name, stats in zip(STATS_FILES, (self.node_stats, self.edge_stats, self.source_stats)):
                with open(stats_dir / name, "w") as handle:
                    json.dump(stats, handle)
        else:
            self.node_stats, self.edge_stats, self.source_stats = (load_stats(stats_dir / name) for name in STATS_FILES)

        for column, name in ((4, "strickler"), (5, "z")):
            static[:, column] = normalize(static[:, column], self.node_stats, name)
        for column, name in enumerate(EDGE):
            edge_attr[:, column] = normalize(edge_attr[:, column], self.edge_stats, name)
        for x, y, _ in (sample for samples in self.samples for sample in samples):
            for column in range(3):
                x[:, column] = normalize(x[:, column], self.node_stats, STATE[column])
                y[:, column] = normalize(y[:, column], self.node_stats, DELTA[column])
        self.static = static
        self.graph = add_ghost_nodes(
            Data(num_nodes=graph["num_nodes"], edge_index=graph["edge_index"], edge_attr=edge_attr), self.inlet_nodes
        )

    def _compute_stats(self, static, edge_attr):
        """Statistiques de normalisation des variables brutes, sur tous les états du jeu de données."""
        samples = [sample for samples in self.samples for sample in samples]
        sources = [
            torch.tensor(self._source_flows(flood, ts))
            for flood, samples in enumerate(self.samples) for _, _, ts in samples
        ]
        columns = {"strickler": [static[:, 4:5]], "z": [static[:, 5:6]]}
        for column in range(3):
            columns[STATE[column]] = [x[:, column:column + 1] for x, _, _ in samples]
            columns[DELTA[column]] = [y[:, column:column + 1] for _, y, _ in samples]
        if self.use_q_feature:  # Q(t) de chaque entrée, donné à tous les nœuds physiques
            for inlet in range(len(self.inlet_nodes)):
                columns[f"q_{inlet}"] = [flows[inlet:inlet + 1, :1] for flows in sources]
        self.node_stats = self._stats(columns)
        self.edge_stats = self._stats({name: [edge_attr[:, column:column + 1]] for column, name in enumerate(EDGE)})
        self.source_stats = self._stats({
            name: [flows[:, column:column + 1] for flows in sources]
            for column, name in enumerate(self._source_names())
        })

    @staticmethod
    def _stats(columns):
        stats = {}
        for name, arrays in columns.items():
            stats[name], stats[f"{name}_std"] = mean_std(arrays)
        return stats

    def _source_names(self):
        return ("q", "q_next") if self.use_next_q else ("q",)

    def _source_flows(self, flood, ts):
        """Débit de chaque entrée au début du pas et, avec `use_next_q`, à la fin du pas : [n_entrées, 1 ou 2]."""
        times = [ts * self.dt, (ts + 1) * self.dt] if self.use_next_q else [ts * self.dt]
        return np.column_stack([flow_at(self.hydrographs[flood], time) for time in times])

    def _ghost_edge_features(self, flood, ts):
        """Attributs des arêtes ghost d'E8 et E9 : part du débit moyen du pas et longueur de section."""
        flow = mean_flow(self.hydrographs[flood], ts * self.dt, self.dt)
        # Les arêtes ghost sont ordonnées par entrée, puis par sommet de la section.
        flow = np.repeat(flow, [len(nodes) for nodes in self.inlet_nodes])
        features = np.zeros((len(flow), 3), dtype=np.float32)
        features[:, 0] = self.inlet_weights * flow / INLET_Q_REF
        features[:, 1] = self.inlet_lengths / INLET_LENGTH_REF
        return torch.from_numpy(features)

    def _step(self, flood, x, y, ts):
        flows = torch.tensor(self._source_flows(flood, ts))
        x_phys = [self.static, x]
        if self.use_q_feature:
            q_global = [normalize(flows[inlet, 0], self.node_stats, f"q_{inlet}") for inlet in range(len(flows))]
            x_phys.append(torch.stack(q_global).expand(len(x), -1))
        for column, name in enumerate(self._source_names()):
            flows[:, column] = normalize(flows[:, column], self.source_stats, name)

        step = self.graph.clone()
        if self.inlet_lengths is not None:
            step.edge_attr[-len(self.inlet_lengths):] = self._ghost_edge_features(flood, ts)
        step.x_phys, step.x_src, step.y, step.ts = torch.cat(x_phys, dim=1), flows, y, ts
        return step

    def __getitem__(self, index):
        flood, start = self.sequences[index]
        return [self._step(flood, *sample) for sample in self.samples[flood][start:start + self.sequence_length]]

    def __len__(self):
        return len(self.sequences)
