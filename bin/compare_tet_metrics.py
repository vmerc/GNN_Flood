import argparse
import csv
import math
from pathlib import Path


def read_metrics(path):
    with path.open(newline="") as handle:
        header, *rows = csv.reader(handle)
    return header, {(event, float(time)): [float(value) for value in values] for event, time, *values in rows}


def compare_metrics(reference_dir, result_dir, rtol=1e-3, atol=1e-6):
    """Compare chaque *_by_event.csv de la référence au fichier de même nom du résultat."""
    reference_dir, result_dir = Path(reference_dir), Path(result_dir)
    names = sorted(path.name for path in reference_dir.glob("*_by_event.csv"))
    if not names:
        raise FileNotFoundError(f"Aucun fichier *_by_event.csv dans {reference_dir}")
    outside = 0
    for name in names:
        header, reference = read_metrics(reference_dir / name)
        result_header, result = read_metrics(result_dir / name)
        if result_header != header or result.keys() != reference.keys():
            raise ValueError(f"{name} : colonnes, crues ou instants différents de la référence.")
        for column, metric in enumerate(header[2:]):
            rows = []
            for key, values in reference.items():
                expected, value = values[column], result[key][column]
                # Un CSI sans maille inondée vaut NaN : il doit l'être des deux côtés.
                if math.isnan(expected) != math.isnan(value):
                    raise ValueError(f"{name}, {metric}, {key} : NaN d'un seul côté.")
                if not math.isnan(expected):
                    rows.append((abs(value - expected), abs(expected), key))
            gap, _, (event, time) = max(rows)
            relative = max((gap / scale for gap, scale, _ in rows if scale), default=0.0)
            count = sum(gap > atol + rtol * scale for gap, scale, _ in rows)
            outside += count
            print(
                f"{name} {metric} : écart absolu max {gap:.1e} ({event}, {header[1]}={time:g}), "
                f"relatif max {relative:.1e}, {count} ligne(s) sur {len(rows)} hors tolérance"
            )
    if outside:
        raise AssertionError(f"{outside} valeur(s) au-delà de rtol={rtol:g} et atol={atol:g} : {result_dir}")
    print(f"Métriques identiques à la référence à rtol={rtol:g} et atol={atol:g} : {result_dir}")


def main():
    parser = argparse.ArgumentParser(description="Compare les métriques par crue de deux évaluations Têt.")
    parser.add_argument("reference", help="Dossier d'évaluation de référence, par exemple DGL")
    parser.add_argument("resultat", help="Dossier d'évaluation à contrôler")
    args = parser.parse_args()
    compare_metrics(args.reference, args.resultat)


if __name__ == "__main__":
    main()
