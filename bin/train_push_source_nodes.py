"""Entraîne le MeshGraphNet à ghost nodes, à un pas puis en pushforward.

    python train_push_source_nodes.py CONFIG [resume] [clé=valeur ...]

CONFIG désigne un YAML de bin/conf sans extension, par exemple papier_ghost/E9_one_step. `resume`
reprend au dernier checkpoint du dossier de l'expérience. Un couple clé=valeur remplace une valeur du
YAML, par exemple seed=1.
"""
import logging
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from torch.cuda.amp import GradScaler, autocast
from torch.nn.functional import mse_loss
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

BIN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BIN_DIR.parent))

from python.CustomMeshGraphNet import build_model  # noqa: E402
from python.rollout import load_normalization, next_input, physical_delta, physical_state  # noqa: E402
from python.telemac_dataset import STATS_FILES, TelemacDatasetWithSourceNodes, collate_sequences  # noqa: E402

from physicsnemo.distributed.manager import DistributedManager  # noqa: E402
from physicsnemo.launch.utils import load_checkpoint, save_checkpoint  # noqa: E402

try:  # Adam de NVIDIA Apex quand l'image le fournit, celui de PyTorch sinon
    from apex.optimizers import FusedAdam as Adam  # noqa: E402
except ImportError:
    from torch.optim import Adam  # noqa: E402


def complete_epochs(ckpt_dir):
    """Époques dont le dossier contient à la fois les poids et l'état de l'optimiseur."""
    def epochs(pattern):
        return {int(path.name.split(".")[-2]) for path in ckpt_dir.glob(pattern)}

    return epochs("MeshGraphNet.0.*.mdlus") & epochs("checkpoint.0.*.pt")


def teacher_forcing_probability(cfg, epoch):
    """Probabilité de repartir de l'état de référence plutôt que de l'état prédit.

    Elle vaut 1 à `pf_start_epoch`, décroît linéairement pendant `pf_warmup_epochs` époques, puis reste
    nulle : le pushforward repart alors toujours de la prédiction.
    """
    warmup = cfg.get("pf_warmup_epochs", 0)
    if warmup <= 0:
        return 0.0
    return max(0.0, 1.0 - max(0, epoch - cfg.pf_start_epoch) / warmup)


def train_step(model, sequence, norm, p_tf, optimizer, scaler, amp):
    """Un pas d'optimisation sur un lot de séquences, et sa perte.

    Une séquence d'un seul état s'entraîne à un pas. Une séquence de n états déroule n − 1 pas de
    pushforward : chaque pas part de l'état prédit par le précédent, sans gradient à travers lui, et la
    perte est la moyenne des pas. Le dernier état de la séquence n'est pas utilisé.
    """
    n_steps = max(1, len(sequence) - 1)
    x_phys = sequence[0].x_phys
    loss = 0.0
    optimizer.zero_grad()
    for step in range(n_steps):
        sample = sequence[step]
        with autocast(enabled=amp):
            delta = model(sample, x_phys, sample.x_src, sample.edge_attr)
            loss = loss + mse_loss(delta, sample.y)

        if step + 1 < n_steps:
            next_x_phys = sequence[step + 1].x_phys
            if torch.rand(1, device=x_phys.device).item() < p_tf:
                x_phys = next_x_phys
            else:
                with torch.no_grad():
                    prediction = physical_state(x_phys, norm) + physical_delta(delta, norm)
                    x_phys = next_input(x_phys, prediction, next_x_phys, norm)

    loss = loss / n_steps
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    return loss.item()


def main():
    config_name, *options = sys.argv[1:]
    resume = "resume" in options
    with initialize_config_dir(config_dir=str(BIN_DIR / "conf"), version_base=None):
        cfg = compose(config_name, overrides=[option for option in options if option != "resume"])

    DistributedManager.initialize()
    dist = DistributedManager()
    # PhysicsNeMo 1.x ne configure plus la sortie de ses loggers : sans cette ligne, aucun message INFO
    # n'apparaît. Seul le rang 0 écrit, sur stderr, au format des logs de la campagne DGL.
    logging.basicConfig(
        level=logging.INFO if dist.rank == 0 else logging.WARNING, force=True,
        format="[%(asctime)s - %(name)s - %(levelname)s] %(message)s", datefmt="%H:%M:%S",
    )
    log = logging.getLogger("train")

    # Checkpoint de départ : son dossier et sa dernière époque entraînée, 0 sans checkpoint.
    ckpt_dir = Path(cfg.ckpt_path)
    init_epoch = cfg.get("init_epoch", 0)  # dernière époque à un pas, exigée avant le pushforward
    if resume:
        init_dir, last_epoch = ckpt_dir, max(complete_epochs(ckpt_dir), default=0)
    elif "init_ckpt_path" in cfg:  # poids d'une autre expérience : E3 et E6 partent d'E2 et E5
        init_dir, last_epoch = Path(cfg.init_ckpt_path), init_epoch
    elif init_epoch:
        raise ValueError(f"{config_name} poursuit la phase à un pas de son dossier : le lancer avec `resume`.")
    else:
        init_dir, last_epoch = None, 0
    # load_checkpoint ignore sans erreur un fichier absent : l'époque de départ doit être complète.
    if init_dir is not None and (last_epoch < init_epoch or last_epoch not in complete_epochs(init_dir)):
        raise FileNotFoundError(
            f"{init_dir} : aucun checkpoint complet (poids et optimiseur) à l'époque {init_epoch} ou après."
        )

    if dist.rank == 0 and not resume:
        ckpt_dir.mkdir(parents=True)  # un nouvel entraînement n'écrit pas dans un dossier existant
        if init_dir is not None:  # la normalisation reste celle de l'expérience de départ
            for name in STATS_FILES:
                shutil.copy(init_dir / name, ckpt_dir)
    if dist.world_size > 1:
        torch.distributed.barrier()

    seed = cfg.seed + dist.rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    dataset = TelemacDatasetWithSourceNodes(
        cfg, cfg.train_events, cfg.sequence_length, cfg.overlap, compute_stats=init_dir is None
    )
    # Sur plusieurs GPU, l'ordre des séquences dépend de la graine et change à chaque époque (set_epoch).
    sampler = DistributedSampler(dataset, shuffle=True, seed=cfg.seed, drop_last=True) if dist.world_size > 1 else None
    dataloader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        sampler=sampler,
        shuffle=sampler is None,
        drop_last=sampler is None,
        pin_memory=True,
        num_workers=cfg.num_dataloader_workers,
        collate_fn=collate_sequences,
    )
    norm = load_normalization(dataset.node_stats, dist.device)

    model = build_model(cfg).to(dist.device)
    if dist.world_size > 1:
        model = DistributedDataParallel(
            model,
            device_ids=[dist.local_rank],
            output_device=dist.device,
            broadcast_buffers=dist.broadcast_buffers,
            find_unused_parameters=dist.find_unused_parameters,
        )
    model.train()
    optimizer = Adam(model.parameters(), lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda epoch: cfg.lr_decay_rate**epoch)
    scaler = GradScaler(enabled=cfg.amp)
    if init_dir is not None:
        load_checkpoint(
            str(init_dir), models=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
            epoch=last_epoch, device=dist.device,
        )

    origin = "nouvel entraînement" if init_dir is None else f"suite de l'époque {last_epoch} de {init_dir}"
    log.info(f"Graine {cfg.seed}, {origin}, poids dans {ckpt_dir}")
    log.info(f"Optimiseur {Adam.__module__}.{Adam.__name__}, len(dataloader) = {len(dataloader)}")
    for epoch in range(last_epoch + 1, cfg.epochs):
        start = time.time()
        p_tf = teacher_forcing_probability(cfg, epoch)
        lr = optimizer.param_groups[0]["lr"]
        loss = 0.0
        if sampler is not None:
            sampler.set_epoch(epoch)
        for sequence in dataloader:
            sequence = [sample.to(dist.device) for sample in sequence]
            loss += train_step(model, sequence, norm, p_tf, optimizer, scaler, cfg.amp)
        scheduler.step()
        log.info(
            f"epoch: {epoch}, p_tf={p_tf:.3f}, lr: {lr:.3e}, "
            f"loss: {loss / len(dataloader):10.3e}, time/epoch: {time.time() - start:.2f}s"
        )

        if dist.world_size > 1:
            torch.distributed.barrier()
        if dist.rank == 0 and epoch % 10 == 0:
            save_checkpoint(
                str(ckpt_dir), models=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler, epoch=epoch
            )
    log.info("Entraînement terminé.")


if __name__ == "__main__":
    main()
