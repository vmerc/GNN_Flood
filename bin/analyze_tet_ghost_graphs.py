"""Tailles et longueurs d'arête des graphes de la Têt : tableau 1 et figure 2 du manuscrit.

    python analyze_tet_ghost_graphs.py

Les chemins viennent de conf/papier_ghost/base.yaml.
"""
import csv
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

BIN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BIN_DIR.parent))

from python.mesh_graph import find_one, mesh_graph  # noqa: E402
from python.python_code.data_manip.extraction.telemac_file import TelemacFile  # noqa: E402


def summarize(name, graph):
    """Taille du graphe et rayon parcouru en 10 passages de messages, par nœud.

    Ce rayon vaut 10 fois la longueur moyenne des arêtes sortantes du nœud.
    """
    sources = graph["edge_index"][0].numpy()
    lengths = graph["edge_attr"][:, 2].numpy()
    degree = np.bincount(sources, minlength=graph["num_nodes"])
    mean_outgoing = np.bincount(sources, weights=lengths, minlength=graph["num_nodes"]) / degree
    r10 = 10 * mean_outgoing
    return {
        "graph": name,
        "nodes": graph["num_nodes"],
        "directed_edges": len(sources),
        "mean_edge_m": lengths.mean(),
        "r10_median_m": np.median(r10),
        "r10_mean_m": r10.mean(),
        "r10_max_m": r10.max(),
    }


def main():
    cfg = OmegaConf.load(BIN_DIR / "conf" / "papier_ghost" / "base.yaml")
    with closing(TelemacFile(str(find_one(Path(cfg.fine_res_dir), "*.slf", "*.geo")))) as fine_mesh:
        graphs = {"original": mesh_graph(fine_mesh.tri)}
    graphs["x8"] = torch.load(cfg.graph_path, weights_only=True)
    graphs["x8_multimesh"] = torch.load(cfg.multimesh_path, weights_only=True)

    output_dir = Path(cfg.article_results_dir) / "graph"
    output_dir.mkdir(parents=True)  # un résultat existant n'est jamais remplacé
    rows = [summarize(name, graph) for name, graph in graphs.items()]
    with open(output_dir / "graph_summary_table1.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(
        output_dir / "edge_lengths_figure2.npz",
        **{name: np.unique(graph["edge_attr"][:, 2].numpy()) for name, graph in graphs.items()},
    )

    for row in rows:
        print(
            f"{row['graph']} : {row['nodes']} nœuds, {row['directed_edges']} arêtes dirigées, arête moyenne "
            f"{row['mean_edge_m']:.3f} m, r10 médian/moyen/max "
            f"{row['r10_median_m']:.3f}/{row['r10_mean_m']:.3f}/{row['r10_max_m']:.3f} m"
        )
    print(f"Résultats : {output_dir}")


if __name__ == "__main__":
    main()
