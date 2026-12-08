"""Prépare les graphes de la Têt et la section où le débit entre dans le maillage ×8.

    python prepare_tet_ghost_graphs.py                         graphe ×8 et multimaillage ×8–×16–×32
    python prepare_tet_ghost_graphs.py --export-inlet-section  longueurs P1 de la section d'entrée (E8, E9)
    python prepare_tet_ghost_graphs.py --inspect-inlet-flux    flux TELEMAC à travers la section (fractions d'E9)

Les chemins viennent de conf/papier_ghost/base.yaml.
"""
import argparse
import csv
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
import yaml
from omegaconf import OmegaConf
from scipy.spatial import KDTree

BIN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BIN_DIR.parent))

from python.mesh_graph import (  # noqa: E402
    PRESCRIBED_Q, boundary_edges, find_one, interpolate, interpolation_plan, mesh_graph, multimesh_graph,
    node_positions, node_types, result_path,
)
from python.python_code.data_manip.extraction.telemac_file import TelemacFile  # noqa: E402
from python.telemac_dataset import load_hydrograph  # noqa: E402

SAMPLE_EVENT = "Group_1_peak_1000"  # ce résultat fin est lu avec le fichier de conditions aux limites
INLET_MIDPOINTS = (np.arange(32) + 0.5) / 32  # milieux des 32 parts d'une arête fine de la section
FLUX_EVENTS = [(group, peak) for group in range(1, 5) for peak in (1800, 3200)]  # groupe et débit de pointe


def open_fine_result(cfg):
    """Résultat fin d'une crue, ouvert avec les conditions aux limites du maillage fin."""
    fine_dir = Path(cfg.fine_res_dir)
    boundary_file = find_one(fine_dir, "cli", "*.cli")
    return closing(TelemacFile(str(result_path(fine_dir, SAMPLE_EVENT)), bnd_file=str(boundary_file)))


def build_graphs(cfg):
    """Écrit le graphe ×8 et le multimaillage, avec les attributs statiques des nœuds ×8.

    Le maillage ×8 ne porte ni types de bord, ni frottement, ni fond. Le type d'un nœud de bord ×8 est
    celui du nœud de bord fin le plus proche. Le Strickler et la cote du fond sont interpolés du
    maillage fin, avec la valeur du nœud fin le plus proche hors de son enveloppe.
    """
    graph_dir = Path(cfg.graph_dir)
    graph_dir.mkdir(parents=True)  # des graphes existants ne sont jamais remplacés
    with (
        closing(TelemacFile(str(find_one(Path(cfg.fine_res_dir), "*.slf", "*.geo")))) as fine_mesh,
        open_fine_result(cfg) as fine_result,
        closing(TelemacFile(cfg.x8_mesh_path)) as x8_mesh,
        closing(TelemacFile(cfg.x16_mesh_path)) as x16_mesh,
        closing(TelemacFile(cfg.x32_mesh_path)) as x32_mesh,
    ):
        fine_xy, x8_xy = node_positions(fine_mesh), node_positions(x8_mesh)

        fine_types = node_types(fine_result)
        fine_boundary = fine_types[:, 0] == 0
        x8_boundary = np.unique(boundary_edges(x8_mesh.tri.triangles))
        _, nearest = KDTree(node_positions(fine_result)[fine_boundary]).query(x8_xy[x8_boundary])
        types = np.zeros((len(x8_xy), 4), dtype=np.float32)
        types[:, 0] = 1
        types[x8_boundary] = fine_types[fine_boundary][nearest]
        counts = types.sum(axis=0).astype(int)
        print("Nœuds ×8 par type (courant, hauteur prescrite, débit prescrit, paroi) :", counts)
        print("Nœuds ×8 à débit prescrit, pour inlet_node_lists :", np.flatnonzero(types[:, PRESCRIBED_Q]))

        plan = interpolation_plan(fine_xy, x8_xy)
        outside = ~plan[2]
        _, nearest = KDTree(fine_xy).query(x8_xy[outside])
        fields = []
        for name in ("FROTTEMENT", "FOND"):
            fine_values = fine_mesh.get_data_value(name, 0).astype(np.float32)[:, None]
            values = interpolate(fine_values, plan)
            values[outside] = fine_values[nearest]
            fields.append(values)
        friction, bottom = fields
        print(
            f"Strickler ×8 de {friction.min():.2f} à {friction.max():.2f}, cote du fond de {bottom.min():.2f} à "
            f"{bottom.max():.2f} m, nœuds hors du maillage fin : {np.flatnonzero(outside).tolist()}"
        )
        # Un fond constant passerait inaperçu : la normalisation le laisse tel quel.
        if bottom.min() == bottom.max():
            raise ValueError("Cote du fond constante sur le graphe ×8 : vérifier FOND dans le maillage fin.")

        graph = mesh_graph(x8_mesh.tri)
        graph["static"] = torch.tensor(np.concatenate([types, friction, bottom], axis=1))
        multimesh = multimesh_graph(graph, x8_xy, [x16_mesh, x32_mesh])

    torch.save(graph, graph_dir / "Mesh8_base.pt")
    torch.save(multimesh, cfg.multimesh_path)
    for name, edge_index in (("×8", graph["edge_index"]), ("multimaillage", multimesh["edge_index"])):
        loops = int((edge_index[0] == edge_index[1]).sum())
        print(f"Graphe {name} : {graph['num_nodes']} nœuds, {edge_index.shape[1]} arêtes dirigées, {loops} boucles")
    print(f"Graphes écrits dans {graph_dir}")


def inlet_line(fine_result):
    """Nœuds fins à débit prescrit, ordonnés le long de la section depuis l'extrémité de plus petit indice."""
    inlet = np.flatnonzero(node_types(fine_result)[:, PRESCRIBED_Q]).tolist()
    edges = boundary_edges(fine_result.tri.triangles)
    neighbors = {node: [] for node in inlet}
    for a, b in edges[np.isin(edges, inlet).all(axis=1)].tolist():
        neighbors[a].append(b)
        neighbors[b].append(a)
    # La section est une ligne ouverte : une extrémité n'a qu'un voisin, et chaque nœud mène au suivant.
    line = [next(node for node in inlet if len(neighbors[node]) == 1)]
    while len(line) < len(inlet):
        line.append(next(node for node in neighbors[line[-1]] if node not in line[-2:]))
    return line


def project_inlet(line_xy, x8_mesh):
    """Répartit la longueur de la section fine sur les nœuds ×8 avec les fonctions de forme P1.

    Chaque arête fine est découpée en 32 parts. Le milieu d'une part est projeté sur l'arête de bord ×8
    la plus proche, à l'abscisse ξ, et sa longueur est partagée entre les deux nœuds de cette arête selon
    1 − ξ et ξ. Renvoie ces nœuds et ces longueurs, de forme (arêtes fines, 32, 2).
    """
    xy = node_positions(x8_mesh)
    edges = boundary_edges(x8_mesh.tri.triangles)
    starts = xy[edges[:, 0]]
    directions = xy[edges[:, 1]] - starts
    squared_lengths = np.sum(directions**2, axis=1)

    sample_nodes, sample_lengths, max_distance = [], [], 0.0
    for start, end in zip(line_xy, line_xy[1:]):
        points = start + INLET_MIDPOINTS[:, None] * (end - start)
        offsets = points[:, None, :] - starts
        fractions = np.clip(np.sum(offsets * directions, axis=2) / squared_lengths, 0, 1)
        distances = np.linalg.norm(offsets - fractions[:, :, None] * directions, axis=2)
        closest = distances.argmin(axis=1)
        rows = np.arange(len(points))
        max_distance = max(max_distance, distances[rows, closest].max())
        fraction = fractions[rows, closest]
        part_length = np.linalg.norm(end - start) / len(points)
        sample_nodes.append(edges[closest])
        sample_lengths.append(part_length * np.column_stack((1 - fraction, fraction)))
    print(f"Section projetée sur le bord ×8, écart maximal {max_distance:.3f} m")
    return np.stack(sample_nodes), np.stack(sample_lengths)


def inward_normals(line, xy, triangles):
    """Normale unitaire de chaque arête de la section, orientée vers l'intérieur du domaine."""
    segments = np.diff(xy[line], axis=0)
    normals = np.column_stack((-segments[:, 1], segments[:, 0])) / np.linalg.norm(segments, axis=1)[:, None]
    for edge, (a, b) in enumerate(zip(line, line[1:])):
        # Une arête de bord n'appartient qu'à un triangle : son troisième sommet est à l'intérieur.
        triangle, = triangles[(triangles == a).any(axis=1) & (triangles == b).any(axis=1)]
        opposite, = set(triangle.tolist()) - {a, b}
        if normals[edge] @ (xy[opposite] - xy[a]) < 0:
            normals[edge] *= -1
    return normals


def inspect_inlet_flux(cfg, line, xy, triangles, sample_nodes, sample_lengths):
    """Mesure sur TELEMAC la part du débit qui entre par chaque nœud ×8 de la section.

    Pour deux crues d'entraînement par groupe, à 50 % et 75 % de la montée puis au pic, le flux normal
    h (u·n) est interpolé aux mêmes points que la projection de la section, puis réparti sur les nœuds ×8
    avec les mêmes fonctions de forme. La moyenne des parts donne `inlet_flow_fractions` d'E9.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    events = [f"Group_{group}_peak_{peak}" for group, peak in FLUX_EVENTS]
    if not set(events) <= set(cfg.train_events):
        raise ValueError("Les fractions d'E9 se mesurent sur des crues d'entraînement.")
    output_dir = Path(cfg.article_results_dir) / "inlet_flux"
    output_dir.mkdir(parents=True)  # un diagnostic existant n'est jamais remplacé

    lengths = np.linalg.norm(np.diff(xy[line], axis=0), axis=1)
    normals = inward_normals(line, xy, triangles)
    abscissas = np.cumsum(lengths) - lengths / 2  # milieu de chaque arête fine
    node_lengths = np.bincount(sample_nodes.ravel(), weights=sample_lengths.ravel())
    x8_nodes = np.flatnonzero(node_lengths)
    length_shares = node_lengths[x8_nodes] / node_lengths[x8_nodes].sum()  # répartition d'E8

    node_rows, profile_rows, all_shares = [], [], []
    fig, axes = plt.subplots(4, 2, figsize=(10, 10), sharex=True, sharey="col", constrained_layout=True)
    for event, (group, peak_flow), ax in zip(events, FLUX_EVENTS, axes.flat):
        liq_times, liq_flows = load_hydrograph(Path(cfg.hydro_data_dir) / f"generated_hydrographs_{event}.liq")
        with closing(TelemacFile(str(result_path(Path(cfg.fine_res_dir), event)))) as result:
            if not np.array_equal(node_positions(result)[line], xy[line]):
                raise ValueError(f"{event} : le maillage diffère de celui qui porte la section.")
            # Enregistrements couverts par l'hydrogramme : 50 % et 75 % de la montée, puis le pic.
            records = np.flatnonzero((result.times >= liq_times[0]) & (result.times <= liq_times[-1]))
            discharges = np.interp(result.times[records], liq_times, liq_flows[:, 0])
            peak = int(discharges.argmax())
            rise = discharges[peak] - discharges[0]
            stages = [
                (f"Montée {part:.0%}", int(np.argmin(abs(discharges[:peak] - (discharges[0] + part * rise)))))
                for part in (0.5, 0.75)
            ]
            for stage, index in [*stages, ("Pic", peak)]:
                record = int(records[index])
                hour, q_liq = result.times[record] / 3600, discharges[index]
                fields = np.column_stack([
                    result.get_data_value(name, record)[line] for name in ("HAUTEUR D'EAU", "VITESSE U", "VITESSE V")
                ])
                at_midpoints = fields[:-1, None] + INLET_MIDPOINTS[None, :, None] * np.diff(fields, axis=0)[:, None]
                flux = at_midpoints[..., 0] * (at_midpoints[..., 1:] * normals[:, None]).sum(axis=2)  # h (u·n)

                edge_flows = flux.mean(axis=1) * lengths
                q_fine = edge_flows.sum()
                node_flows = np.bincount(sample_nodes.ravel(), weights=(sample_lengths * flux[..., None]).ravel())
                q_nodes = node_flows[x8_nodes]
                shares = q_nodes / q_fine
                all_shares.append(shares)
                reverse_flow = np.maximum(-flux, 0).mean(axis=1) @ lengths
                delta_q = q_fine - q_liq
                delta_q_pct = 100 * delta_q / q_liq
                print(
                    f"{event}, {stage} à {hour:g} h, Q .res = {q_fine:.3f}, Q .liq = {q_liq:.3f} m³/s, "
                    f"écart = {delta_q:+.3f} m³/s ({delta_q_pct:+.2f} %), flux sortant = {reverse_flow:.3f} m³/s, "
                    f"parts ×8 = {dict(zip(x8_nodes.tolist(), np.round(100 * shares, 2).tolist()))} %"
                )
                for node, q_node, share, length_share in zip(x8_nodes, q_nodes, shares, length_shares):
                    node_rows.append((
                        event, stage, hour, q_liq, q_fine, delta_q, delta_q_pct, reverse_flow,
                        node, q_node, share, length_share, 100 * (share - length_share),
                    ))
                for a, b, abscissa, q_edge, length in zip(line, line[1:], abscissas, edge_flows, lengths):
                    profile_rows.append((event, stage, hour, a, b, abscissa, q_edge / length, q_edge))
                ax.plot(abscissas, edge_flows / lengths, label=f"{stage} ({hour:g} h)")
            ax.axhline(q_liq / lengths.sum(), color="0.45", linestyle="--", label="E8 uniforme au pic")
        ax.set_title(f"Groupe {group}, pic {peak_flow} m³/s")
        ax.legend(fontsize=7)
    for ax in axes[:, 0]:
        ax.set_ylabel("Flux normal (m²/s)")
    for ax in axes[-1]:
        ax.set_xlabel(f"Abscisse sur la section fine depuis le nœud {line[0]} (m)")
    fig.savefig(output_dir / "inlet_flux_profile.pdf")

    with open(output_dir / "inlet_flux_by_node.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow((
            "event", "stage", "time_h", "q_liq_m3s", "q_fine_m3s", "delta_q_m3s", "delta_q_pct", "reverse_flow_m3s",
            "x8_node", "q_node_m3s", "share", "e8_share", "delta_share_pp",
        ))
        writer.writerows(node_rows)
    with open(output_dir / "inlet_flux_profile.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("event", "stage", "time_h", "start_node", "end_node", "s_mid_m", "q_normal_m2s", "q_edge_m3s"))
        writer.writerows(profile_rows)
    fractions = dict(zip(x8_nodes.tolist(), np.mean(all_shares, axis=0).tolist()))
    print(f"Fractions moyennes des {len(all_shares)} instantanés (inlet_flow_fractions d'E9) : {fractions}")
    print(f"Diagnostic du flux d'entrée : {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Prépare les graphes et la section d'entrée de la Têt.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--export-inlet-section", action="store_true", help="enregistre les longueurs P1 de la section")
    modes.add_argument("--inspect-inlet-flux", action="store_true", help="mesure sur TELEMAC les parts du débit")
    args = parser.parse_args()
    cfg = OmegaConf.load(BIN_DIR / "conf" / "papier_ghost" / "base.yaml")
    if not (args.export_inlet_section or args.inspect_inlet_flux):
        build_graphs(cfg)
        return

    with open_fine_result(cfg) as fine_result, closing(TelemacFile(cfg.x8_mesh_path)) as x8_mesh:
        xy, triangles = node_positions(fine_result), fine_result.tri.triangles
        line = inlet_line(fine_result)
        sample_nodes, sample_lengths = project_inlet(xy[line], x8_mesh)
    node_lengths = np.bincount(sample_nodes.ravel(), weights=sample_lengths.ravel())
    section = [[int(node), float(node_lengths[node])] for node in np.flatnonzero(node_lengths)]
    print(
        f"Section fine de {len(line)} nœuds, du nœud {line[0]} au nœud {line[-1]}, "
        f"longueur {node_lengths.sum():.3f} m"
    )
    for node, length in section:
        print(f"  nœud ×8 {node} : longueur {length:.3f} m, part {length / node_lengths.sum():.6f}")

    if args.export_inlet_section:
        path = Path(cfg.graph_dir) / "inlet_section.yaml"
        with open(path, "x") as handle:  # une section existante n'est jamais remplacée
            yaml.safe_dump({"inlet_sections": [section]}, handle)
        print(f"Section ×8 enregistrée dans {path}")
    else:
        inspect_inlet_flux(cfg, line, xy, triangles, sample_nodes, sample_lengths)


if __name__ == "__main__":
    main()
