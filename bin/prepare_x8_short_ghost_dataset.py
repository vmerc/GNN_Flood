"""Projette les crues TELEMAC du maillage fin sur le maillage ×8.

    python prepare_x8_short_ghost_dataset.py

Pour chaque crue des YAML, écrit dans `dataset_dir` les 80 pas de la crue complète et la fenêtre de 15 h
qui sert à l'entraînement (pas 35 à 64). Un pas est un triplet (x, y, ts) : l'état (h, u, v) à l'instant
ts × 30 min, son incrément jusqu'à l'instant suivant et l'indice temporel ts. Les chemins viennent de
conf/papier_ghost/base.yaml.
"""
import pickle
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

BIN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BIN_DIR.parent))

from python.mesh_graph import (  # noqa: E402
    PRESCRIBED_H, find_one, interpolate, interpolation_plan, node_positions, node_types, result_path,
)
from python.python_code.data_manip.extraction.telemac_file import TelemacFile  # noqa: E402
from python.telemac_dataset import trajectory_path  # noqa: E402

FULL_STEPS = 80  # une crue complète : 40 h en pas de 30 min
SHORT_WINDOW = slice(35, 65)  # fenêtre d'entraînement, de 17,5 h à 32,5 h


def read_state(result, record):
    """État (h, u, v) d'un enregistrement, avec des vitesses nulles là où il n'y a pas d'eau."""
    h, u, v = (result.get_data_value(name, record) for name in ("HAUTEUR D'EAU", "VITESSE U", "VITESSE V"))
    dry = h == 0.0
    return np.stack([h, np.where(dry, 0.0, u), np.where(dry, 0.0, v)], axis=1).astype(np.float32)


def main():
    cfg = OmegaConf.load(BIN_DIR / "conf" / "papier_ghost" / "base.yaml")
    fine_dir = Path(cfg.fine_res_dir)
    events = [*cfg.train_events, *cfg.val_events, *cfg.test_events]
    for full in (True, False):
        trajectory_path(cfg.dataset_dir, events[0], full).parent.mkdir(parents=True)  # jamais d'écrasement

    boundary_file = str(find_one(fine_dir, "cli", "*.cli"))
    with (
        closing(TelemacFile(str(find_one(fine_dir, "*.slf", "*.geo")))) as fine_mesh,
        closing(TelemacFile(str(result_path(fine_dir, events[0])), bnd_file=boundary_file)) as fine_result,
        closing(TelemacFile(cfg.x8_mesh_path)) as x8_mesh,
    ):
        fine_xy = node_positions(fine_mesh)
        plan = interpolation_plan(fine_xy, node_positions(x8_mesh))
        prescribed_h = node_types(fine_result)[:, PRESCRIBED_H] == 1

    times = cfg.dt_seconds * np.arange(FULL_STEPS + 1)
    for event in events:
        with closing(TelemacFile(str(result_path(fine_dir, event)))) as result:
            # Un enregistrement manquant ou des nœuds renumérotés décaleraient les états sans erreur visible.
            if len(result.times) != len(times) or not np.allclose(result.times, times, rtol=0, atol=1e-3):
                raise ValueError(
                    f"{event} : {len(times)} enregistrements espacés de {cfg.dt_seconds:g} s attendus depuis t = 0."
                )
            if not np.allclose(node_positions(result), fine_xy, rtol=0, atol=1e-4):
                raise ValueError(f"{event} : nœuds différents de ceux du maillage fin.")

            samples = []
            state = read_state(result, 0)
            for ts in range(FULL_STEPS):
                next_state = read_state(result, ts + 1)
                # La hauteur aval est prescrite : l'entrée du pas porte déjà celle de l'instant suivant,
                # et son incrément est nul.
                state[prescribed_h, 0] = next_state[prescribed_h, 0]
                samples.append((interpolate(state, plan), interpolate(next_state - state, plan), ts))
                state = next_state

        for full, window in ((True, samples), (False, samples[SHORT_WINDOW])):
            with open(trajectory_path(cfg.dataset_dir, event, full), "wb") as handle:
                pickle.dump(window, handle)
        print(f"{event} : {len(samples)} pas, dont {len(samples[SHORT_WINDOW])} dans la fenêtre courte")
    print(f"Trajectoires ×8 écrites dans {cfg.dataset_dir}")


if __name__ == "__main__":
    main()
