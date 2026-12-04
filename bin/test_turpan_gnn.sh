#!/bin/bash
#SBATCH --job-name=test-tet-ghost
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00

set -euo pipefail

submit_dir=${SLURM_SUBMIT_DIR:?Répertoire de soumission Slurm absent}
if [ -d "$submit_dir/conf/papier_ghost" ]; then
  bin_dir=$submit_dir
else
  bin_dir=$submit_dir/bin
fi
cd -- "$bin_dir"
image=/work/conteneurs/calmip/build_container/physicsnemo.sif
# PhysicsNeMo 1.3.0, torch_scatter et Hydra, installés par install_pyg_env.sh.
pyg_env=/work/m24046/m24046mrcr/gnn_flood_env

srun apptainer exec --bind /tmpdir,/work --env PYTHONUSERBASE="$pyg_env" --pwd "$bin_dir" --nv "$image" python -u - "$bin_dir" "$@" <<'PY'
import argparse
import pickle
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

parser = argparse.ArgumentParser()
parser.add_argument("bin_dir", type=Path)
group = parser.add_mutually_exclusive_group()
group.add_argument("--e8", action="store_true", help="Contrôler E8 et son témoin ponctuel.")
group.add_argument("--e9", action="store_true", help="Contrôler E9 et ses fractions de débit TELEMAC.")
group.add_argument(
    "--dgl-reference", type=Path, nargs=2, metavar=("REFERENCE", "RESULTAT"),
    help="Contrôler E9, rejouer la référence DGL avec ses poids et écrire les tenseurs PyG dans RESULTAT.",
)
group.add_argument(
    "--dgl-campaign", type=Path, metavar="DOSSIER",
    help="Comparer la normalisation des 40 crues d'entraînement à celle de la campagne DGL.",
)
args = parser.parse_args()
if args.dgl_reference is not None:
    # Chemins absolus : l'import du dataset change de répertoire courant.
    args.dgl_reference = [path.resolve() for path in args.dgl_reference]
    if not args.dgl_reference[0].is_file() or args.dgl_reference[1].exists():
        parser.error("REFERENCE doit exister et RESULTAT ne doit pas encore exister.")
check_e9 = args.e9 or args.dgl_reference is not None
check_section = args.e8 or check_e9
bin_dir = args.bin_dir.resolve()
sys.path.insert(0, str(bin_dir))

import hydra
import numpy as np
import torch
from torch_geometric.data import Data

import train_push_source_nodes as training
from eval_tet_ghost import TEST_EVENTS, check_projected_geometry, rollout
from train_push_source_nodes import SourceNodeTrainer, seed_everything
from physicsnemo.distributed.manager import DistributedManager
from physicsnemo.launch.logging import PythonLogger, RankZeroLoggingWrapper
from physicsnemo.launch.utils import save_checkpoint
from python.create_dgl_dataset import NodeType, collate_source_sequences, load_json
from python.eval_rollout import RolloutContext, build_rollout_context
from python.ghost_nodes import edge_features_with_ghost_forcing
from python.python_code.data_manip.extraction.telemac_file import TelemacFile

DistributedManager.initialize()
dist = DistributedManager()
assert dist.device.type == "cuda", "CUDA indisponible dans le conteneur"
logger = RankZeroLoggingWrapper(PythonLogger("test"), dist)

conf_dir = Path(training.__file__).resolve().parent / "conf"
print(f"Configuration Hydra: {conf_dir}")
if not conf_dir.is_dir():
    raise FileNotFoundError(f"Dossier de configuration introuvable: {conf_dir}")

with hydra.initialize_config_dir(version_base=None, config_dir=str(conf_dir)):
    e1 = hydra.compose(config_name="papier_ghost/E1")
    e5 = hydra.compose(config_name="papier_ghost/E5")
    if args.dgl_campaign is not None:
        # Les phases à un pas écrivent la normalisation ; les pushforward la reprennent.
        names = ("E2", "E4", "E7_one_step", "E8_point_one_step", "E8_one_step", "E9_one_step")
        configs = [e1, e5, *(hydra.compose(config_name=f"papier_ghost/{name}") for name in names)]
    elif check_section:
        names = ("E9_one_step", "E9") if check_e9 else ("E8_one_step", "E8", "E8_point_one_step", "E8_point")
        configs = [hydra.compose(config_name=f"papier_ghost/{name}") for name in names]
    else:
        names = ("E6", "E7_one_step", "E7")
        configs = [e1, e5, *(hydra.compose(config_name=f"papier_ghost/{name}") for name in names)]

dataset_dir = Path(e1.dataset_dir)
if not dataset_dir.is_dir():
    raise FileNotFoundError(f"Dataset historique introuvable: {dataset_dir}")

def load_samples(path, expected_timestamps):
    with open(path, "rb") as data_file:
        samples = pickle.load(data_file)
    timestamps = [int(ts) for _, _, ts in samples]
    assert timestamps == list(expected_timestamps), (path, timestamps)
    return samples

for path in e1.dynamic_dir:
    load_samples(path, range(35, 65))
for event in TEST_EVENTS:
    load_samples(dataset_dir / "x8_short" / f"{event}_{event}_0_35-64_interpolated.pkl", range(35, 65))
    load_samples(dataset_dir / "x8_full" / f"{event}_{event}_0_0-80_interpolated.pkl", range(80))

simple_graph = torch.load(e1.data_dir, weights_only=True)
multimesh_graph = torch.load(e5.data_dir, weights_only=True)
assert (simple_graph["num_nodes"], simple_graph["edge_index"].shape[1]) == (16222, 96984), (
    "Taille du graphe ×8 inattendue"
)
assert (multimesh_graph["num_nodes"], multimesh_graph["edge_index"].shape[1]) == (16222, 130601), (
    "Taille du multimaillage inattendue"
)
if not torch.equal(simple_graph["static"][:, :4], multimesh_graph["static"][:, :4]):
    raise ValueError("Les types de frontière diffèrent entre les graphes ×8 et multimesh.")
torch.testing.assert_close(simple_graph["static"][:, 4:], multimesh_graph["static"][:, 4:])
simple_edges = set(zip(*simple_graph["edge_index"].tolist()))
multimesh_edges = set(zip(*multimesh_graph["edge_index"].tolist()))
assert simple_edges.issubset(multimesh_edges), "Le multimaillage ne contient pas toutes les arêtes ×8"
src, dst = multimesh_graph["edge_index"]
assert torch.count_nonzero(src == dst) == 39, "Nombre de self-loops multimesh inattendu"

with closing(TelemacFile(str(e1.coarse_mesh_path))) as coarse_mesh:
    coarse_tri = coarse_mesh.tri


def check_inlet_forcing(dataset, cfg, event_size, start):
    first_sequence = dataset[0]
    # PyG déplace le graphe en place : la copie laisse celui du dataset sur CPU.
    graph = dataset.base_graph_with_sources.clone().to(dist.device)
    src, dst = graph.edge_index
    mask = graph.is_source[src, 0]
    nodes = dst[mask].tolist()
    expected_q = {
        "E8": {3751: 89.417, 3756: 1.820, 12770: 489.305},
        "E8_point": {12770: 580.543},
        "E9": {3751: 114.353, 3756: 0.234, 12770: 465.955},
    }[cfg.experiment]
    expected_lengths = (
        {12770: 159.987} if cfg.experiment == "E8_point"
        else {3751: 24.642, 3756: 0.502, 12770: 134.844}
    )
    assert set(nodes) == expected_q.keys(), nodes
    types = dataset.base_graph.static[nodes, :NodeType.SIZE]
    print(f"{cfg.experiment}: types des sommets d’entrée {list(zip(nodes, types.tolist()))}")
    assert not torch.any(types[:, NodeType.PRESCRIBED_H]), "Une destination impose une hauteur"

    rows = first_sequence[0]["ghost_edge_features"]
    np.testing.assert_allclose(rows[:, 0].numpy() * 1000, [expected_q[node] for node in nodes], atol=0.001, rtol=0)
    np.testing.assert_allclose(
        rows[:, 1].numpy() * 100, [expected_lengths[node] for node in nodes], atol=0.001, rtol=0,
    )

    # VÉRIFIER le volume de chaque crue après insertion des lignes dans le batch PyG.
    batched = collate_source_sequences([first_sequence, dataset[event_size]])[0]
    batch_graph = batched["graph"].to(dist.device)
    batch_src, batch_dst = batch_graph.edge_index
    batch_mask = batch_graph.is_source[batch_src, 0]
    features = edge_features_with_ghost_forcing(batch_graph, batched["ghost_edge_features"])
    destinations = batch_dst[batch_mask].reshape(2, -1)
    # Le décalage de la seconde crue compte le ghost de la première.
    assert destinations.tolist() == [nodes, [node + graph.num_nodes for node in nodes]]
    volumes = features[batch_mask, 0].reshape(2, -1).sum(dim=1).cpu().numpy() * 1000 * cfg.dt_seconds
    stop = start + cfg.dt_seconds
    expected_volumes = []
    for path in cfg.hydro_dir:
        hydro = dataset.hydrographs[path]
        times = hydro["time_seconds"]
        step = np.r_[start, times[(times > start) & (times < stop)], stop]
        expected_volumes.append(np.trapz(np.interp(step, times, hydro["q_values"][:, 0]), step))
    assert not np.isclose(*expected_volumes), "Les deux crues doivent avoir des volumes différents"
    np.testing.assert_allclose(volumes, expected_volumes, rtol=1e-6)

    # CONTRÔLER les attributs vus par le modèle à deux pas successifs, y compris le dernier.
    sequence = [
        (step["x_phys"].to(dist.device), step["x_src"].to(dist.device), step["y_phys"], step["ghost_edge_features"])
        for step in first_sequence[:2]
    ]
    seen = []

    def record_forcing(*, graph, x_phys, x_src, edge_features):
        seen.append(edge_features[mask].cpu())
        return torch.zeros_like(x_phys[:, :3])

    context = build_rollout_context(dataset, dist.device, dataset.use_q_feature)
    predictions = list(rollout(record_forcing, graph, sequence, context, n_steps=2, report_every=1))
    expected = torch.stack([step[3] for step in sequence])
    assert len(predictions) == 2 and not torch.allclose(expected[0], expected[1])
    torch.testing.assert_close(torch.stack(seen), expected)
    print(f"{cfg.experiment}: apports vérifiés par sommet, par crue dans le batch et aux deux pas du rollout")


def compare_stats_with_dgl(cfg):
    """Compare la normalisation du jeu d'entraînement complet à celle écrite par l'entraînement DGL."""
    reference_dir = args.dgl_campaign / cfg.experiment / f"Seed{cfg.seed}"
    for filename in ("node_stats.json", "edge_stats.json", "source_stats.json"):
        new, old = (
            {key: value.item() for key, value in load_json(folder / filename).items()}
            for folder in (Path(cfg.ckpt_path), reference_dir)
        )
        assert new.keys() == old.keys(), (cfg.experiment, filename, sorted(new.keys() ^ old.keys()))
        gaps = {}
        for key in old:
            # Écart rapporté à l'échelle de la variable : une moyenne peut être proche de zéro.
            name = key.removesuffix("_std")
            scale = max(abs(old[name]), old[f"{name}_std"])
            gaps[key] = abs(new[key] - old[key]) / (scale or 1.0)
        worst = max(gaps, key=gaps.get)
        print(f"{cfg.experiment}: {filename} comparé à DGL, {len(gaps)} valeurs, "
              f"écart max {gaps[worst]:.1e} de l'échelle ({worst})")
        # « not gap <= seuil » refuse aussi une statistique devenue NaN.
        outside = {key: (new[key], old[key]) for key, gap in gaps.items() if not gap <= 1e-5}
        assert not outside, (cfg.experiment, filename, outside)


@torch.inference_mode()
def replay_dgl_reference(reference_path, result_path, replay_path, trainer, event_size, start):
    """Rejoue avec les poids DGL les deux pas de rollout figés sur deux crues."""
    reference = torch.load(reference_path, map_location="cpu", weights_only=True)
    expected = reference["checks"]
    dataset = trainer.dataset
    assert reference["hydrographs"] == dataset.hydro_data_files, "Crues différentes de la référence DGL"
    assert reference["time_indices"] == [start, start + 1], "Indices temporels différents de la référence DGL"
    torch.backends.cuda.matmul.allow_tf32 = False
    model = trainer.model.eval()
    # strict=True exige que chaque tenseur DGL trouve son paramètre PyG, sans clé en trop.
    model.load_state_dict(reference["weights"], strict=True)
    print(f"Poids DGL chargés dans le modèle PyG : {len(reference['weights'])} tenseurs")

    def two_steps(graph, sequence, context):
        edge_features, increments = [], []

        def record_forward(**inputs):
            delta = model(**inputs)
            edge_features.append(inputs["edge_features"].cpu())
            increments.append(delta.cpu())
            return delta

        # Cloner l'état à chaque pas, avant que le rollout y écrive la hauteur aval suivante.
        states = [state.cpu().clone() for _, state, _ in rollout(record_forward, graph, sequence, context, 2, 1)]
        return {
            "edge_index": graph.edge_index.cpu(),
            "is_source": graph.is_source.flatten().cpu(),
            "edge_features": torch.stack(edge_features),
            "increments": torch.stack(increments),
            "states": torch.stack(states),
        }

    # 1. Tenseurs exportés par DGL : seuls le modèle et le rollout sont en jeu.
    is_source = expected["is_source"][:, None]
    graph = Data(
        edge_index=expected["edge_index"], edge_attr=expected["edge_features"][0],
        is_physical=~is_source, is_source=is_source, num_nodes=len(is_source),
    ).to(dist.device)
    ghost_edges = expected["is_source"][expected["edge_index"][0]]
    sequence = [
        (x_phys.to(dist.device), x_src.to(dist.device), y_phys, edge_features[ghost_edges])
        for x_phys, x_src, y_phys, edge_features in zip(
            expected["x_phys"], expected["x_src"], expected["y_phys"], expected["edge_features"]
        )
    ]
    context = RolloutContext(
        device=dist.device, dyn_start=reference["dyn_start"],
        dyn_len=expected["x_phys"].shape[-1] - reference["dyn_start"],
        **{key: reference[key].to(dist.device) for key in ("state_mean", "state_std", "delta_mean", "delta_std")},
    )
    replay = two_steps(graph, sequence, context)
    replay.update({key: expected[key] for key in ("x_phys", "x_src", "y_phys")})
    torch.save(replay, replay_path)

    # 2. Batch reconstruit depuis les trajectoires et les hydrogrammes : contrôle aussi le dataset.
    batch = collate_source_sequences([dataset[0], dataset[event_size]])[:2]
    graph = batch[0]["graph"].to(dist.device)
    sequence = [
        (step["x_phys"].to(dist.device), step["x_src"].to(dist.device), step["y_phys"], step["ghost_edge_features"])
        for step in batch
    ]
    result = two_steps(graph, sequence, build_rollout_context(dataset, dist.device, dataset.use_q_feature))
    result.update({key: torch.stack([step[key] for step in batch]) for key in ("x_phys", "x_src", "y_phys")})
    with result_path.open("xb") as handle:
        torch.save(result, handle)
    print(f"Résultat PyG enregistré : {result_path.resolve()}")

    failed = []
    # Graphes régénérés depuis les SLF : mêmes arêtes, attributs et nœuds que ceux exportés par DGL.
    for name, graph in (("x8", simple_graph), ("multimesh", multimesh_graph)):
        exported = reference["physical_graphs"][name]
        same = {"edge_index": torch.equal(graph["edge_index"], exported["edge_index"])}
        for key in ("edge_attr", "static"):
            same[key] = graph[key].shape == exported[key].shape and torch.allclose(
                graph[key], exported[key], rtol=1e-6, atol=1e-6
            )
        print(f"Graphe {name} régénéré, comparé à la référence DGL : {same}")
        if not all(same.values()):
            failed.append(f"graphe {name}")
    for label, path in (("tenseurs exportés", replay_path), ("batch reconstruit par le dataset", result_path)):
        print(f"Comparaison à la référence DGL, {label} :")
        command = [sys.executable, str(bin_dir / "compare_tet_pyg.py"), str(reference_path), str(path)]
        if subprocess.run(command).returncode != 0:
            failed.append(label)
    assert not failed, f"Parité DGL/PyG non vérifiée : {failed}"


with TemporaryDirectory(prefix=".check-") as temp_dir:
    run_dir = Path(temp_dir)
    for cfg in configs:
        experiment = cfg.experiment
        for path in [cfg.data_dir, *cfg.dynamic_dir, *cfg.hydro_dir]:
            assert Path(path).is_file(), path

        samples = load_samples(cfg.dynamic_dir[0], range(35, 65))
        timestamps = [int(ts) for _, _, ts in samples]
        inlet = cfg.inlet_node_lists[0][0]
        inlet_states = np.stack([x[inlet] for x, _, _ in samples])
        inlet_deltas = np.stack([y[inlet] for _, y, _ in samples])
        assert np.any(inlet_deltas[:, 1:] != 0), "Incréments de vitesse nuls à l'entrée Q"
        np.testing.assert_allclose(inlet_states[:-1] + inlet_deltas[:-1], inlet_states[1:], atol=1e-5)

        event_count = 2 if check_section else 1
        if args.dgl_campaign is not None:
            event_count = len(cfg.dynamic_dir)
        cfg.dynamic_dir = cfg.dynamic_dir[:event_count]
        cfg.hydro_dir = cfg.hydro_dir[:event_count]
        cfg.ckpt_path = str(run_dir / f"test-{experiment}")
        if experiment == "E6":
            cfg.init_ckpt_path = str(run_dir / "test-E5")
        elif cfg.sequence_length > 1:
            resume_epoch = training.configure_resume(cfg, Path(cfg.ckpt_path))
            assert resume_epoch == 600
        cfg.num_dataloader_workers = 0
        seed_everything(cfg.seed)
        trainer = SourceNodeTrainer(cfg, logger)
        dataset = trainer.dataset
        event_size = len(samples) - cfg.sequence_length + 1
        assert len(dataset) == event_size * event_count
        check_projected_geometry(dataset, coarse_tri)
        if args.dgl_campaign is not None:
            compare_stats_with_dgl(cfg)

        hydro = dataset.hydrographs[cfg.hydro_dir[0]]
        seen_q = np.array([dataset[i][0]["x_src"][0].tolist() for i in range(event_size)])
        for offset, feature in enumerate(dataset.source_feature_names):
            times = (np.array(timestamps) + offset) * cfg.dt_seconds
            expected_q = np.interp(times, hydro["time_seconds"], hydro["q_values"][:, 0])
            mean = dataset.source_stats[feature].item()
            std = dataset.source_stats[f"{feature}_std"].item()
            assert std > 0, "Hydrogramme de contrôle constant"
            np.testing.assert_allclose(
                seen_q[:, offset] * std + mean, expected_q[:event_size], rtol=1e-5, atol=1e-4
            )

        test_epoch = trainer.pf_start_epoch + cfg.get("pf_warmup_epochs", 0)
        if cfg.sequence_length > 1:
            assert trainer.epoch_init == cfg.init_epoch + 1 == cfg.pf_start_epoch
            assert trainer.p_tf(trainer.epoch_init) == 1 and trainer.p_tf(test_epoch) == 0
            if check_section:
                check_inlet_forcing(dataset, cfg, event_size, timestamps[0] * cfg.dt_seconds)
        if experiment == "E6":
            for filename in ("node_stats.json", "edge_stats.json", "source_stats.json"):
                assert (Path(cfg.ckpt_path) / filename).read_bytes() == (Path(cfg.init_ckpt_path) / filename).read_bytes()

        loss = trainer.train_batch(next(iter(trainer.dataloader)), epoch=test_epoch)
        assert torch.isfinite(loss), loss
        print(f"{experiment}: {len(dataset)} fenêtres, {dataset.source_feature_names} et états amont vérifiés, "
              f"loss={loss.item():.6g}")
        if args.dgl_reference is not None and cfg.sequence_length > 1:
            replay_dgl_reference(
                *args.dgl_reference, run_dir / "tet-pyg-replay.pt", trainer, event_size, timestamps[0]
            )
        if experiment != "E1" and cfg.sequence_length == 1:
            save_checkpoint(
                cfg.ckpt_path, models=trainer.model, optimizer=trainer.optimizer,
                scheduler=trainer.scheduler, scaler=trainer.scaler, epoch=600,
            )
        if experiment == "E5":
            (Path(cfg.ckpt_path) / f"{trainer.model.meta.name}.0.610.mdlus").touch()
            resume_epoch = training.configure_resume(cfg, Path(cfg.ckpt_path))
            assert resume_epoch == 600
            resumed = SourceNodeTrainer(cfg, logger)
            assert resumed.epoch_init == 601
            print("E5: reprise du dernier checkpoint complet vérifiée")
            del resumed
PY
