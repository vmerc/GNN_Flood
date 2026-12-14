"""Évalue un checkpoint sur les crues de test de la Têt.

    python eval_tet_ghost.py CONFIG [ÉPOQUE] [--one-step | --select | --diagnostic-against CONFIG] [clé=valeur ...]

Sans option, le modèle est déroulé 12 h depuis le début de la fenêtre courte : MAE de h, u et v à chaque
heure, CSI sur la grille de 25 m pour les expériences à débit global (avec le plafond de projection, CSI de
la cible ×8 sans GNN), puis rollout de 40 h sur les crues complètes (annexe A). `--one-step` mesure l'erreur de chaque pas depuis l'état de référence.
`--select` choisit l'époque : MAE de h du même rollout de 12 h sur les crues de validation, pour les
checkpoints de toutes les 10 époques de la dernière phase.
`--diagnostic-against` compare, sommet par sommet, les erreurs de deux expériences. Un couple
clé=valeur remplace une valeur du YAML, par exemple seed=1.
"""
import argparse
import csv
import sys
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from hydra import compose, initialize_config_dir

BIN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BIN_DIR.parent))

from python.CustomMeshGraphNet import build_model  # noqa: E402
from python.mesh_graph import PRESCRIBED_H, edge_features, node_positions, result_path  # noqa: E402
from python.python_code.data_manip.extraction.telemac_file import TelemacFile  # noqa: E402
from python.python_code.data_manip.formats.regular_grid import interpolate_on_grid  # noqa: E402
from python.rollout import load_normalization, rollout  # noqa: E402
from python.telemac_dataset import EDGE, TelemacDatasetWithSourceNodes, normalize  # noqa: E402

SHORT_FIRST_STEP = 35  # premier état de la fenêtre courte, à 17,5 h
MAIN_HOURS = 12
FULL_HOURS = 40
LONG_EXPERIMENTS = {"E5", "E6", "E7", "E8", "E8_point", "E9"}  # évaluées aussi sur 40 h
GRID_STEP_M = 25.0
THRESHOLDS = (0.05, 0.30)  # seuils d'inondation du CSI, en mètres
STATE_METRICS = ("mae_h", "mae_u", "mae_v")
CSI_METRICS = ("csi_5cm", "csi_30cm", "csi_5cm_proj", "csi_30cm_proj")  # _proj : plafond de projection
MAP_EVENT = "Group_3_peak_3400"  # figure 8 : carte d'inondation à 6 h
LONG_MAP_EVENT = "Group_3_peak_2800"  # figure 10 : cartes du rollout de 40 h
LONG_MAP_HOURS = (6, 12, 24, 36)


def load_model(cfg, epoch, device):
    weights = Path(cfg.ckpt_path) / f"MeshGraphNet.0.{epoch}.mdlus"
    print(f"Évaluation de {cfg.experiment}, graine {cfg.seed}, poids {weights}")
    model = build_model(cfg)
    model.load(str(weights))
    return model.to(device).eval()


def test_dataset(cfg, sequence_length, coarse_mesh, full=False, events=None):
    """Crues de test, ou `events`, avec les contrôles qui évitent une évaluation fausse sans erreur visible."""
    splits = (cfg.train_events, cfg.val_events, cfg.test_events)
    if len(set().union(*splits)) != sum(map(len, splits)):
        raise ValueError("Une crue figure deux fois parmi les crues d'entraînement, de validation et de test.")
    events = cfg.test_events if events is None else events
    dataset = TelemacDatasetWithSourceNodes(cfg, events, sequence_length, full=full)
    if dataset.sequences != [(flood, 0) for flood in range(len(events))]:
        raise ValueError(f"Chaque crue de test doit fournir une seule séquence de {sequence_length} états.")

    # Une arête retournée ou décalée fausserait les messages : sur le maillage ×8, ses attributs
    # doivent valoir xy[source] − xy[destination].
    graph = dataset.graph
    physical = ~graph.is_source[graph.edge_index[0]]  # les arêtes ghost partent d'un ghost node
    expected = torch.from_numpy(edge_features(node_positions(coarse_mesh), graph.edge_index[:, physical].numpy()))
    for column, name in enumerate(EDGE):
        expected[:, column] = normalize(expected[:, column], dataset.edge_stats, name)
    if not torch.allclose(expected, graph.edge_attr[physical], rtol=1e-5, atol=2e-5):
        raise ValueError("Les attributs d'arête du graphe ne correspondent pas au maillage ×8.")
    return dataset


def test_sequence(dataset, index, first_step, device):
    """Séquence d'une crue de test, placée sur le GPU après contrôle de ses indices temporels."""
    sequence = [sample.to(device) for sample in dataset[index]]
    # Une fenêtre décalée comparerait le modèle à d'autres instants de la crue, sans erreur visible.
    last_step = first_step + len(sequence) - 1
    if [sample.ts for sample in sequence] != list(range(first_step, last_step + 1)):
        raise ValueError(f"Crue de test {index} : indices temporels différents de {first_step}–{last_step}.")
    return sequence


def one_step_error(model, sample):
    """Erreur normalisée de l'incrément prédit depuis l'état de référence du pas."""
    return model(sample, sample.x_phys, sample.x_src, sample.edge_attr) - sample.y


def make_grid(tri):
    """Grille régulière de 25 m qui couvre le maillage fin."""
    axes = [
        coords.min() + GRID_STEP_M * np.arange(int(np.ceil(np.ptp(coords) / GRID_STEP_M)) + 1)
        for coords in (tri.x, tri.y)
    ]
    return np.meshgrid(*axes)


def reference_depths(path, fine_tri, grid, records, dt):
    """Hauteurs d'eau TELEMAC du maillage fin sur la grille, aux enregistrements demandés (NaN hors maillage)."""
    with closing(TelemacFile(str(path))) as result:
        # La triangulation de la première crue interpole toutes les crues.
        if not all(
            np.array_equal(getattr(result.tri, name), getattr(fine_tri, name)) for name in ("x", "y", "triangles")
        ):
            raise ValueError(f"{path} : maillage différent de celui de la première crue de test.")
        depths = []
        for record in records:
            if not np.isclose(result.get_data_time(record), record * dt, rtol=0, atol=1e-3):
                raise ValueError(f"{path} : l'enregistrement {record} n'est pas à {record * dt:g} s.")
            depth = result.get_data_value("HAUTEUR D'EAU", record).astype(np.float64)
            depths.append(interpolate_on_grid(fine_tri, depth, grid=grid)[0].filled(np.nan))
    return depths


def critical_success_index(flooded, reference_flooded):
    """CSI : mailles inondées dans la prédiction et la référence, sur celles inondées dans l'une des deux."""
    union = np.count_nonzero(flooded | reference_flooded)
    return np.count_nonzero(flooded & reference_flooded) / union if union else np.nan


def time_rollout(model, sequence, norm, n_steps, device, output_dir):
    """Durée du rollout de 6 h, mesurée trois fois après un passage d'échauffement."""
    gpu = torch.cuda.get_device_name(device)
    seconds = []
    for _ in range(4):
        start = perf_counter()
        for _ in rollout(model, sequence, norm, n_steps, report_every=0):
            pass
        torch.cuda.synchronize(device)
        seconds.append(perf_counter() - start)
    seconds = seconds[1:]
    print(f"Rollout 6 h sur {gpu} : médiane {np.median(seconds):.6f} s après un échauffement")
    with open(output_dir / "timing_6h.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("event", "gpu", "horizon_h", "repeat", "seconds"))
        writer.writerows((MAP_EVENT, gpu, 6, repeat, value) for repeat, value in enumerate(seconds, start=1))


@torch.inference_mode()
def evaluate(model, dataset, cfg, coarse_tri, device, output_dir, full=False):
    """MAE (et CSI) du rollout de chaque crue de test : à chaque heure, ou à chaque pas des crues complètes."""
    norm = load_normalization(dataset.node_stats, device)
    steps_per_hour = round(3600 / cfg.dt_seconds)
    n_steps = (FULL_HOURS if full else MAIN_HOURS) * steps_per_hour
    first_step = 0 if full else SHORT_FIRST_STEP
    report_every = 1 if full else steps_per_hour
    fine_csi = not full and cfg.use_q_feature
    figure8 = not full and cfg.experiment in {"E3", "E6"}
    figure10 = full and cfg.experiment == "E5"

    if fine_csi:
        with closing(TelemacFile(str(result_path(Path(cfg.fine_res_dir), cfg.test_events[0])))) as result:
            fine_tri = result.tri
        grid = make_grid(fine_tri)
        print(f"Grille fine {grid[0].shape}, pas de {GRID_STEP_M:g} m")
        # Enregistrements TELEMAC des horizons horaires du rollout.
        hourly_records = range(first_step + steps_per_hour, first_step + n_steps + 1, steps_per_hour)

    rows, long_maps, common_points = [], [], None
    for index, event in enumerate(cfg.test_events):
        print(f"Rollout {'complet' if full else 'sur fenêtre courte'} {event}")
        sequence = test_sequence(dataset, index, first_step, device)
        if fine_csi:
            fine_depths = reference_depths(
                result_path(Path(cfg.fine_res_dir), event), fine_tri, grid, hourly_records, cfg.dt_seconds
            )
        if figure8 and event == MAP_EVENT:
            time_rollout(model, sequence, norm, 6 * steps_per_hour, device, output_dir)

        for step, prediction, target in rollout(model, sequence, norm, n_steps, report_every):
            hour = step * cfg.dt_seconds / 3600
            mae = (prediction - target).abs().mean(dim=0)  # norme L1 du manuscrit, pour h, u et v
            if not torch.isfinite(mae).all():
                raise ValueError(f"{event} : erreur non finie à {hour:g} h.")

            csi = []
            if fine_csi:
                depth = prediction[:, 0].cpu().numpy().astype(np.float64)
                predicted = interpolate_on_grid(coarse_tri, depth, grid=grid)[0].filled(np.nan)
                reference = fine_depths[step // steps_per_hour - 1]
                # Le CSI porte sur les points de grille couverts par les deux maillages.
                valid = np.isfinite(predicted) & np.isfinite(reference)
                if common_points is None:
                    common_points = np.count_nonzero(valid)
                    print(f"CSI sur {common_points} points communs au maillage fin et au maillage ×8")
                for threshold in THRESHOLDS:
                    flooded = (predicted >= threshold) & valid
                    reference_flooded = (reference >= threshold) & valid
                    csi.append(critical_success_index(flooded, reference_flooded))
                    if figure8 and event == MAP_EVENT and hour == 6 and threshold == 0.30:
                        np.savez_compressed(
                            output_dir / "map_figure8.npz", event=event, hour=hour, threshold_m=threshold,
                            x=grid[0][0], y=grid[1][:, 0], valid=valid,
                            flooded=flooded, reference_flooded=reference_flooded, csi=csi[-1],
                        )
                # Plafond de projection : CSI de la cible ×8, TELEMAC projeté sans GNN, interpolé de la même façon.
                depth = target[:, 0].cpu().numpy().astype(np.float64)
                projected = interpolate_on_grid(coarse_tri, depth, grid=grid)[0].filled(np.nan)
                csi += [critical_success_index((projected >= t) & valid, (reference >= t) & valid) for t in THRESHOLDS]
            if figure10 and event == LONG_MAP_EVENT and hour in LONG_MAP_HOURS:
                flooded = prediction[:, 0].cpu().numpy() >= 0.10
                reference_flooded = target[:, 0].cpu().numpy() >= 0.10
                long_maps.append((flooded, reference_flooded, critical_success_index(flooded, reference_flooded)))
            rows.append((event, hour, *mae.tolist(), *csi))

    if figure10:
        flooded, reference_flooded, csi = zip(*long_maps)
        np.savez_compressed(
            output_dir / "map_figure10.npz", event=LONG_MAP_EVENT, hours=LONG_MAP_HOURS, threshold_m=0.10,
            x=coarse_tri.x, y=coarse_tri.y, triangles=coarse_tri.triangles,
            flooded=np.stack(flooded), reference_flooded=np.stack(reference_flooded), csi=csi,
        )
    return rows


@torch.inference_mode()
def validation_mae_h(model, dataset, cfg, device):
    """MAE de h du rollout de 12 h, moyenne sur les heures 1 à 12 et les crues de validation."""
    norm = load_normalization(dataset.node_stats, device)
    steps_per_hour = round(3600 / cfg.dt_seconds)
    errors = []
    for index in range(len(cfg.val_events)):
        sequence = test_sequence(dataset, index, SHORT_FIRST_STEP, device)
        for _, prediction, target in rollout(model, sequence, norm, MAIN_HOURS * steps_per_hour, steps_per_hour):
            errors.append((prediction[:, 0] - target[:, 0]).abs().mean().item())
    mae = float(np.mean(errors))
    return mae if np.isfinite(mae) else np.inf  # un rollout divergé n'est jamais retenu


@torch.inference_mode()
def evaluate_one_step(model, dataset, cfg, device):
    """Erreur de chaque pas de la fenêtre courte, pris isolément depuis l'état de référence."""
    norm = load_normalization(dataset.node_stats, device)
    rows = []
    for index, event in enumerate(cfg.test_events):
        for sample in test_sequence(dataset, index, SHORT_FIRST_STEP, device):
            error_normalized = one_step_error(model, sample)
            mse = error_normalized.square().mean()
            # Depuis le même état initial, l'erreur sur l'état est celle sur l'incrément. La hauteur aval
            # est imposée dans la prédiction comme dans la référence, donc sans erreur.
            error = error_normalized.abs() * norm.delta_std
            error[sample.x_phys[:, PRESCRIBED_H] == 1, 0] = 0
            metrics = torch.cat((error.mean(dim=0), mse.view(1)))
            start_time_h = sample.ts * cfg.dt_seconds / 3600
            if not torch.isfinite(metrics).all():
                raise ValueError(f"{event} : erreur non finie pour un départ à {start_time_h:g} h.")
            rows.append((event, start_time_h, *metrics.tolist()))
    return rows


@torch.inference_mode()
def spatial_errors(model, dataset, cfg, device, last_hour):
    """Erreurs par sommet ×8 de chaque crue : u à un pas (MAE et biais), h en rollout à chaque heure."""
    norm = load_normalization(dataset.node_stats, device)
    steps_per_hour = round(3600 / cfg.dt_seconds)
    mae_u, bias_u, mae_h = [], [], []
    for index, event in enumerate(cfg.test_events):
        sequence = test_sequence(dataset, index, SHORT_FIRST_STEP, device)
        error_u = torch.stack([one_step_error(model, sample)[:, 1] for sample in sequence[:-1]]) * norm.delta_std[1]
        mae_u.append(error_u.abs().mean(dim=0).cpu().numpy())
        bias_u.append(error_u.mean(dim=0).cpu().numpy())
        error_h = torch.stack([
            (prediction[:, 0] - target[:, 0]).abs()
            for _, prediction, target in rollout(model, sequence, norm, last_hour * steps_per_hour, steps_per_hour)
        ])
        mae_h.append(error_h.cpu().numpy())
        print(f"Erreurs spatiales calculées pour {event}")

    fields = tuple(np.stack(series) for series in (mae_u, bias_u, mae_h))
    if not all(np.isfinite(field).all() for field in fields):
        raise ValueError("Erreurs non finies dans le diagnostic spatial.")
    return fields


def write_results(rows, output_dir, prefix, metrics, time_column="horizon_h"):
    """Écrit une ligne par crue et par instant, puis la moyenne et l'écart-type sur les crues."""
    with open(output_dir / f"{prefix}_by_event.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("event", time_column, *metrics))
        writer.writerows(rows)

    by_time = defaultdict(list)
    for _, time, *values in rows:
        by_time[time].append(values)
    header = [time_column, *(f"{name}_{stat}" for name in metrics for stat in ("mean", "std"))]
    with open(output_dir / f"{prefix}_summary.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        print(f"{prefix}_summary.csv")
        print(",".join(header))
        for time, values in sorted(by_time.items()):
            summary = [time]
            for column in np.asarray(values, dtype=float).T:
                finite = column[np.isfinite(column)]  # le CSI est indéfini sans maille inondée
                summary.extend((finite.mean(), finite.std()) if len(finite) else ("", ""))
            writer.writerow(summary)
            print(",".join(str(value) for value in summary))


def main():
    parser = argparse.ArgumentParser(description="Évalue un checkpoint sur les crues de test de la Têt.")
    parser.add_argument("config", help="YAML de bin/conf, sans extension")
    parser.add_argument("epoch", type=int, nargs="?", default=900)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--one-step", action="store_true", help="erreur de chaque pas depuis l'état de référence")
    modes.add_argument("--select", action="store_true", help="époque retenue sur les crues de validation")
    modes.add_argument(
        "--diagnostic-against", metavar="CONFIG", help="compare les erreurs par sommet à une autre expérience"
    )
    overrides = [argument for argument in sys.argv[1:] if "=" in argument]
    args = parser.parse_args([argument for argument in sys.argv[1:] if "=" not in argument])
    with initialize_config_dir(config_dir=str(BIN_DIR / "conf"), version_base=None):
        configs = [compose(name, overrides) for name in (args.config, args.diagnostic_against) if name]
    cfg = configs[0]

    device = torch.device("cuda")
    steps_per_hour = round(3600 / cfg.dt_seconds)
    n_steps = MAIN_HOURS * steps_per_hour
    output_dir = Path(cfg.article_results_dir) / cfg.experiment / f"Seed{cfg.seed}"
    with closing(TelemacFile(cfg.x8_mesh_path)) as coarse_mesh:
        if args.diagnostic_against:
            from plot_tet_ghost_diagnostics import write_diagnostics

            output_dir /= f"diagnostic-{args.epoch}-vs-{configs[1].experiment}"
            output_dir.mkdir(parents=True)  # un résultat existant n'est jamais remplacé
            horizons = tuple(range(1, 7))
            inlet_nodes, errors = set(), []
            for config in configs:
                model = load_model(config, args.epoch, device)
                dataset = test_dataset(config, n_steps + 1, coarse_mesh)
                inlet_nodes.update(node for nodes in dataset.inlet_nodes for node in nodes)
                errors.append(spatial_errors(model, dataset, config, device, horizons[-1]))
            mae_u, bias_u, mae_h = (np.stack(pair) for pair in zip(*errors))
            write_diagnostics(
                output_dir, coarse_mesh.tri, sorted(inlet_nodes), tuple(cfg.test_events), horizons,
                tuple(config.experiment for config in configs), mae_u, bias_u, mae_h,
                step_hours=cfg.dt_seconds / 3600,
            )
        elif args.one_step:
            model = load_model(cfg, args.epoch, device)
            dataset = test_dataset(cfg, n_steps, coarse_mesh)
            output_dir /= f"eval-{args.epoch}-one-step"
            output_dir.mkdir(parents=True)
            rows = evaluate_one_step(model, dataset, cfg, device)
            write_results(rows, output_dir, "metrics", STATE_METRICS + ("mse_delta_norm",), time_column="start_time_h")
        elif args.select:
            dataset = test_dataset(cfg, n_steps + 1, coarse_mesh, events=cfg.val_events)
            output_dir /= "selection"
            output_dir.mkdir(parents=True)
            rows = []
            for epoch in range(cfg.get("init_epoch", 0) + 10, cfg.epochs, 10):  # dernière phase seulement
                rows.append((epoch, validation_mae_h(load_model(cfg, epoch, device), dataset, cfg, device)))
                print(f"Époque {epoch} : MAE h de validation {rows[-1][1]:.5f} m")
            with open(output_dir / "selection.csv", "w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(("epoch", "val_mae_h"))
                writer.writerows(rows)
            print(f"Époque retenue : {min(rows, key=lambda row: row[1])[0]}")
        else:
            model = load_model(cfg, args.epoch, device)
            dataset = test_dataset(cfg, n_steps + 1, coarse_mesh)
            output_dir /= f"eval-{args.epoch}"
            output_dir.mkdir(parents=True)
            rows = evaluate(model, dataset, cfg, coarse_mesh.tri, device, output_dir)
            write_results(rows, output_dir, "metrics", STATE_METRICS + (CSI_METRICS if cfg.use_q_feature else ()))
            if cfg.experiment in LONG_EXPERIMENTS:
                dataset = test_dataset(cfg, FULL_HOURS * steps_per_hour, coarse_mesh, full=True)
                rows = evaluate(model, dataset, cfg, coarse_mesh.tri, device, output_dir, full=True)
                write_results(rows, output_dir, "metrics_long", STATE_METRICS)
    print(f"Résultats : {output_dir}")


if __name__ == "__main__":
    main()
